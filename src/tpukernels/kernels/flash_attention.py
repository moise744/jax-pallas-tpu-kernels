"""FlashAttention forward and backward kernels for TPU, written in Pallas.

Shapes follow the usual ``(batch, heads, seq, head_dim)`` convention. Batch and heads are
flattened into the leading grid axis, which is ``parallel``.

Forward (grid ``(B*H, Sq/bq, Sk/bk)``)
  Online softmax (Milakov & Gimelshein 2018; Dao et al. 2022). For each query tile the
  kernel streams key/value tiles through VMEM, keeping a running row max ``m``, running
  denominator ``l`` and an unnormalised float32 accumulator in VMEM scratch. The
  ``(Sq, Sk)`` score matrix is never materialised in HBM, so memory is ``O(S * d)``
  instead of ``O(S^2)``. The kernel also emits ``lse = m + log(l)`` for the backward pass.

Backward (FlashAttention-2 style, two kernels)
  * ``dkv`` kernel, grid ``(B*H, Sk/bk, Sq/bq)``: each key/value tile accumulates
    ``dV += P^T dO`` and ``dK += dS^T Q`` while streaming query tiles.
  * ``dq`` kernel, grid ``(B*H, Sq/bq, Sk/bk)``: each query tile accumulates
    ``dQ += dS K``.
  ``P`` is recomputed from the saved ``lse``; ``D = rowsum(dO * O)`` is computed in-kernel.
  Splitting dQ from dK/dV avoids atomics: each output tile is owned by exactly one
  program along the parallel grid axes.

Causal masking
  Tiles strictly above the diagonal are skipped with ``pl.when``. In addition the
  ``index_map`` clamps the streamed tile index to the last tile that is actually needed;
  when consecutive grid steps request the same block index the TPU pipeline does not
  re-issue the DMA, so skipped tiles cost neither FLOPs nor HBM bandwidth.

Row statistics (``lse``) are stored lane-broadcast with a trailing dimension of 128 so
that loads and stores are full-width vreg operations on TPU.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpukernels._config import resolve_interpret

_LANES = 128
# Finite mask value: avoids inf - inf = nan in the running-max update.
_MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)

_NT_DIMS = (((1,), (1,)), ((), ()))  # a @ b.T
_TN_DIMS = (((0,), (0,)), ((), ()))  # a.T @ b


def _row_stat(x):
    """(rows, 128) lane-broadcast statistic -> (rows, 1).

    All lanes hold the same value, so a lane reduction recovers it without a 1-wide lane
    slice (which Mosaic would have to relayout).
    """
    return jnp.max(x, axis=1, keepdims=True)


def _causal_mask(s, q_start, k_start):
    bq, bk = s.shape
    q_idx = q_start + jax.lax.broadcasted_iota(jnp.int32, (bq, bk), 0)
    k_idx = k_start + jax.lax.broadcasted_iota(jnp.int32, (bq, bk), 1)
    return jnp.where(q_idx >= k_idx, s, _MASK_VALUE)


# --------------------------------------------------------------------------- forward


def _fwd_kernel(q_ref, k_ref, v_ref, o_ref, lse_ref, m_sc, l_sc, acc_sc,
                *, sm_scale: float, causal: bool, bq: int, bk: int):
    qi = pl.program_id(1)
    kj = pl.program_id(2)

    @pl.when(kj == 0)
    def _init():
        m_sc[...] = jnp.full(m_sc.shape, -jnp.inf, jnp.float32)
        l_sc[...] = jnp.zeros(l_sc.shape, jnp.float32)
        acc_sc[...] = jnp.zeros(acc_sc.shape, jnp.float32)

    def _step():
        q = q_ref[...]
        k = k_ref[...]
        v = v_ref[...]
        s = jax.lax.dot_general(q, k, _NT_DIMS, preferred_element_type=jnp.float32)
        s = s * sm_scale
        if causal:
            s = _causal_mask(s, qi * bq, kj * bk)
        m_prev = _row_stat(m_sc[...])
        l_prev = _row_stat(l_sc[...])
        m_new = jnp.maximum(m_prev, jnp.max(s, axis=1, keepdims=True))
        alpha = jnp.exp(m_prev - m_new)
        p = jnp.exp(s - m_new)
        l_new = alpha * l_prev + jnp.sum(p, axis=1, keepdims=True)
        acc_sc[...] = acc_sc[...] * alpha + jnp.dot(
            p.astype(v.dtype), v, preferred_element_type=jnp.float32)
        m_sc[...] = jnp.broadcast_to(m_new, m_sc.shape)
        l_sc[...] = jnp.broadcast_to(l_new, l_sc.shape)

    if causal:
        # Skip key tiles that lie entirely in the future of every query in this tile.
        pl.when(kj * bk <= qi * bq + (bq - 1))(_step)
    else:
        _step()

    @pl.when(kj == pl.num_programs(2) - 1)
    def _finalize():
        denom = _row_stat(l_sc[...])
        row_max = _row_stat(m_sc[...])
        o_ref[...] = (acc_sc[...] / denom).astype(o_ref.dtype)
        lse_ref[...] = jnp.broadcast_to(row_max + jnp.log(denom), lse_ref.shape)


def _last_kv_block(qi, bq, bk):
    return (qi * bq + bq - 1) // bk


def _fwd(q, k, v, causal, sm_scale, bq, bk, interpret):
    bh, sq, d = q.shape
    sk = k.shape[1]

    def kv_map(b, i, j):
        if causal:
            j = jnp.minimum(j, _last_kv_block(i, bq, bk))
        return (b, j, 0)

    kernel = functools.partial(_fwd_kernel, sm_scale=sm_scale, causal=causal, bq=bq, bk=bk)
    flops = 4 * bh * sq * sk * d // (2 if causal else 1)
    bytes_accessed = (q.size + k.size + v.size + q.size) * q.dtype.itemsize
    return pl.pallas_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((bh, sq, d), q.dtype),
                   jax.ShapeDtypeStruct((bh, sq, _LANES), jnp.float32)),
        grid=(bh, sq // bq, sk // bk),
        in_specs=[
            pl.BlockSpec((None, bq, d), lambda b, i, j: (b, i, 0)),
            pl.BlockSpec((None, bk, d), kv_map),
            pl.BlockSpec((None, bk, d), kv_map),
        ],
        out_specs=(
            pl.BlockSpec((None, bq, d), lambda b, i, j: (b, i, 0)),
            pl.BlockSpec((None, bq, _LANES), lambda b, i, j: (b, i, 0)),
        ),
        scratch_shapes=[
            pltpu.VMEM((bq, _LANES), jnp.float32),  # running max m
            pltpu.VMEM((bq, _LANES), jnp.float32),  # running denominator l
            pltpu.VMEM((bq, d), jnp.float32),       # unnormalised output
        ],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        cost_estimate=pl.CostEstimate(flops=flops, transcendentals=bh * sq * sk,
                                      bytes_accessed=bytes_accessed),
        interpret=resolve_interpret(interpret),
        name="tpukernels_flash_fwd",
    )(q, k, v)


# -------------------------------------------------------------------------- backward


def _recompute_p_ds(q, k, v, o, do, lse, sm_scale, causal, q_start, k_start):
    """Recompute P = softmax(S) from the saved lse and dS = P * (dP - D)."""
    s = jax.lax.dot_general(q, k, _NT_DIMS, preferred_element_type=jnp.float32) * sm_scale
    if causal:
        s = _causal_mask(s, q_start, k_start)
    p = jnp.exp(s - lse)
    dp = jax.lax.dot_general(do, v, _NT_DIMS, preferred_element_type=jnp.float32)
    delta = jnp.sum(do.astype(jnp.float32) * o.astype(jnp.float32), axis=1, keepdims=True)
    ds = p * (dp - delta)
    return p, ds


def _dkv_kernel(q_ref, k_ref, v_ref, o_ref, do_ref, lse_ref, dk_ref, dv_ref, dk_sc, dv_sc,
                *, sm_scale: float, causal: bool, bq: int, bk: int):
    kj = pl.program_id(1)
    qi = pl.program_id(2)

    @pl.when(qi == 0)
    def _init():
        dk_sc[...] = jnp.zeros(dk_sc.shape, jnp.float32)
        dv_sc[...] = jnp.zeros(dv_sc.shape, jnp.float32)

    def _step():
        q = q_ref[...]
        do = do_ref[...]
        p, ds = _recompute_p_ds(q, k_ref[...], v_ref[...], o_ref[...], do,
                                _row_stat(lse_ref[...]), sm_scale, causal, qi * bq, kj * bk)
        dv_sc[...] += jax.lax.dot_general(p.astype(do.dtype), do, _TN_DIMS,
                                          preferred_element_type=jnp.float32)
        dk_sc[...] += jax.lax.dot_general(ds.astype(q.dtype), q, _TN_DIMS,
                                          preferred_element_type=jnp.float32) * sm_scale

    if causal:
        # Query tiles entirely before this key tile contribute nothing.
        pl.when(qi * bq + (bq - 1) >= kj * bk)(_step)
    else:
        _step()

    @pl.when(qi == pl.num_programs(2) - 1)
    def _finalize():
        dk_ref[...] = dk_sc[...].astype(dk_ref.dtype)
        dv_ref[...] = dv_sc[...].astype(dv_ref.dtype)


def _dq_kernel(q_ref, k_ref, v_ref, o_ref, do_ref, lse_ref, dq_ref, dq_sc,
               *, sm_scale: float, causal: bool, bq: int, bk: int):
    qi = pl.program_id(1)
    kj = pl.program_id(2)

    @pl.when(kj == 0)
    def _init():
        dq_sc[...] = jnp.zeros(dq_sc.shape, jnp.float32)

    def _step():
        k = k_ref[...]
        _, ds = _recompute_p_ds(q_ref[...], k, v_ref[...], o_ref[...], do_ref[...],
                                _row_stat(lse_ref[...]), sm_scale, causal, qi * bq, kj * bk)
        dq_sc[...] += jnp.dot(ds.astype(k.dtype), k,
                              preferred_element_type=jnp.float32) * sm_scale

    if causal:
        pl.when(kj * bk <= qi * bq + (bq - 1))(_step)
    else:
        _step()

    @pl.when(kj == pl.num_programs(2) - 1)
    def _finalize():
        dq_ref[...] = dq_sc[...].astype(dq_ref.dtype)


def _bwd(q, k, v, o, lse, do, causal, sm_scale, bq, bk, interpret):
    bh, sq, d = q.shape
    sk = k.shape[1]
    interpret = resolve_interpret(interpret)
    common = dict(sm_scale=sm_scale, causal=causal, bq=bq, bk=bk)
    sem = pltpu.CompilerParams(dimension_semantics=("parallel", "parallel", "arbitrary"))

    # ---- dK, dV: parallel over key tiles, stream query tiles.
    def q_map(b, j, i):
        if causal:
            i = jnp.maximum(i, (j * bk) // bq)  # first query tile that sees key tile j
        return (b, i, 0)

    q_spec = pl.BlockSpec((None, bq, d), q_map)
    lse_spec = pl.BlockSpec((None, bq, _LANES), q_map)
    kv_spec = pl.BlockSpec((None, bk, d), lambda b, j, i: (b, j, 0))
    dk, dv = pl.pallas_call(
        functools.partial(_dkv_kernel, **common),
        out_shape=(jax.ShapeDtypeStruct(k.shape, k.dtype),
                   jax.ShapeDtypeStruct(v.shape, v.dtype)),
        grid=(bh, sk // bk, sq // bq),
        in_specs=[q_spec, kv_spec, kv_spec, q_spec, q_spec, lse_spec],
        out_specs=(kv_spec, kv_spec),
        scratch_shapes=[pltpu.VMEM((bk, d), jnp.float32), pltpu.VMEM((bk, d), jnp.float32)],
        compiler_params=sem,
        interpret=interpret,
        name="tpukernels_flash_bwd_dkv",
    )(q, k, v, o, do, lse)

    # ---- dQ: parallel over query tiles, stream key tiles.
    def kv_map(b, i, j):
        if causal:
            j = jnp.minimum(j, _last_kv_block(i, bq, bk))
        return (b, j, 0)

    q_spec2 = pl.BlockSpec((None, bq, d), lambda b, i, j: (b, i, 0))
    lse_spec2 = pl.BlockSpec((None, bq, _LANES), lambda b, i, j: (b, i, 0))
    kv_spec2 = pl.BlockSpec((None, bk, d), kv_map)
    dq = pl.pallas_call(
        functools.partial(_dq_kernel, **common),
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(bh, sq // bq, sk // bk),
        in_specs=[q_spec2, kv_spec2, kv_spec2, q_spec2, q_spec2, lse_spec2],
        out_specs=q_spec2,
        scratch_shapes=[pltpu.VMEM((bq, d), jnp.float32)],
        compiler_params=sem,
        interpret=interpret,
        name="tpukernels_flash_bwd_dq",
    )(q, k, v, o, do, lse)
    return dq, dk, dv


# ----------------------------------------------------------------------- public API


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7))
def _flash(q, k, v, causal, sm_scale, bq, bk, interpret):
    return _fwd(q, k, v, causal, sm_scale, bq, bk, interpret)[0]


def _flash_fwd(q, k, v, causal, sm_scale, bq, bk, interpret):
    o, lse = _fwd(q, k, v, causal, sm_scale, bq, bk, interpret)
    return o, (q, k, v, o, lse)


def _flash_bwd(causal, sm_scale, bq, bk, interpret, res, do):
    q, k, v, o, lse = res
    return _bwd(q, k, v, o, lse, do.astype(q.dtype), causal, sm_scale, bq, bk, interpret)


_flash.defvjp(_flash_fwd, _flash_bwd)


def flash_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    causal: bool = False,
    sm_scale: float | None = None,
    block_q: int = 128,
    block_k: int = 128,
    interpret: Any = None,
) -> jax.Array:
    """Memory-efficient exact attention. ``q``: (B, H, Sq, D); ``k``, ``v``: (B, H, Sk, D).

    Differentiable via FlashAttention-2 style Pallas backward kernels. Sequence lengths
    must be multiples of the (clipped) block sizes.
    """
    if q.ndim != 4 or k.shape != v.shape or q.shape[:2] != k.shape[:2] or q.shape[3] != k.shape[3]:
        raise ValueError(f"expected q (B,H,Sq,D), k/v (B,H,Sk,D); got {q.shape}, {k.shape}, "
                         f"{v.shape}")
    b, h, sq, d = q.shape
    sk = k.shape[2]
    if causal and sq != sk:
        raise ValueError("causal attention requires Sq == Sk")
    bq, bk = min(block_q, sq), min(block_k, sk)
    if sq % bq or sk % bk:
        raise ValueError(f"sequence lengths ({sq}, {sk}) must be multiples of the block sizes "
                         f"({bq}, {bk})")
    sm_scale = float(sm_scale if sm_scale is not None else 1.0 / math.sqrt(d))
    flat = lambda x: x.reshape(b * h, x.shape[2], d)
    o = _flash(flat(q), flat(k), flat(v), bool(causal), sm_scale, bq, bk, interpret)
    return o.reshape(b, h, sq, d)


def mha_reference(q, k, v, *, causal: bool = False, sm_scale: float | None = None):
    """Plain XLA attention (materialises the full score matrix). Used as ground truth."""
    d = q.shape[-1]
    sm_scale = sm_scale if sm_scale is not None else 1.0 / math.sqrt(d)
    s = jnp.einsum("bhqd,bhkd->bhqk", q, k, preferred_element_type=jnp.float32) * sm_scale
    if causal:
        sq, sk = s.shape[-2:]
        mask = jnp.tril(jnp.ones((sq, sk), dtype=bool))
        s = jnp.where(mask, s, _MASK_VALUE)
    p = jax.nn.softmax(s, axis=-1)
    return jnp.einsum("bhqk,bhkd->bhqd", p.astype(v.dtype), v,
                      preferred_element_type=jnp.float32).astype(q.dtype)
