"""Tiled matrix multiplication for the TPU MXU, written in Pallas.

Design
------
* Grid ``(M/bm, N/bn, K/bk)``. The two output dimensions are ``parallel`` (they can be
  split across TensorCores on megacore chips); the reduction dimension ``K`` is
  ``arbitrary`` because consecutive steps accumulate into the same VMEM scratch.
* The accumulator lives in a float32 VMEM scratch buffer for the whole K loop and is only
  written back to HBM (cast to the output dtype) on the last K step, so each output tile
  makes exactly one HBM round trip.
* Inputs are fed to the MXU in their storage dtype (usually bfloat16) with
  ``preferred_element_type=float32``, which is the native bf16 x bf16 -> f32 MXU mode.
* The Pallas TPU pipeline double-buffers every ``BlockSpec`` input, so the HBM->VMEM DMA
  of tile ``k+1`` overlaps the matmul on tile ``k``.
* Shapes that are not multiples of the tile are zero-padded (zero rows/cols in K do not
  change the result) and the output is sliced back.

The backward pass reuses the same kernel: ``dA = dC @ B^T`` and ``dB = A^T @ dC``.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpukernels._config import resolve_interpret, round_up

# Sublane / lane granularity of a TPU vreg (8 x 128 for 32-bit types).
_SUBLANE = 8
_LANE = 128


def _matmul_kernel(a_ref, b_ref, o_ref, acc_ref):
    k = pl.program_id(2)

    @pl.when(k == 0)
    def _init():
        acc_ref[...] = jnp.zeros(acc_ref.shape, jnp.float32)

    acc_ref[...] += jnp.dot(a_ref[...], b_ref[...], preferred_element_type=jnp.float32)

    @pl.when(k == pl.num_programs(2) - 1)
    def _store():
        o_ref[...] = acc_ref[...].astype(o_ref.dtype)


def _pick_block(dim: int, preferred: int, granule: int) -> tuple[int, int]:
    """Return (block, padded_dim): the block is at most ``preferred`` and a multiple of
    ``granule`` unless the whole (padded) dimension fits in one block."""
    padded = round_up(dim, granule)
    block = min(preferred, padded)
    return block, round_up(padded, block)


def vmem_bytes(block_m: int, block_n: int, block_k: int, in_bytes: int, out_bytes: int) -> int:
    """VMEM footprint of one grid step: double-buffered A, B and O tiles + f32 accumulator."""
    a = block_m * block_k * in_bytes
    b = block_k * block_n * in_bytes
    o = block_m * block_n * out_bytes
    return 2 * (a + b + o) + block_m * block_n * 4


def _matmul_impl(a, b, block_m, block_n, block_k, out_dtype, interpret):
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"matmul expects (M,K) @ (K,N), got {a.shape} @ {b.shape}")
    m, k = a.shape
    _, n = b.shape
    bm, mp = _pick_block(m, block_m, _SUBLANE)
    bn, np_ = _pick_block(n, block_n, _LANE)
    bk, kp = _pick_block(k, block_k, _LANE)
    if (mp, kp) != (m, k):
        a = jnp.pad(a, ((0, mp - m), (0, kp - k)))
    if (kp, np_) != (k, n):
        b = jnp.pad(b, ((0, kp - k), (0, np_ - n)))

    flops = 2 * mp * np_ * kp
    bytes_accessed = (a.size * a.dtype.itemsize + b.size * b.dtype.itemsize
                      + mp * np_ * jnp.dtype(out_dtype).itemsize)
    out = pl.pallas_call(
        _matmul_kernel,
        out_shape=jax.ShapeDtypeStruct((mp, np_), out_dtype),
        grid=(mp // bm, np_ // bn, kp // bk),
        in_specs=[
            pl.BlockSpec((bm, bk), lambda i, j, kk: (i, kk)),
            pl.BlockSpec((bk, bn), lambda i, j, kk: (kk, j)),
        ],
        out_specs=pl.BlockSpec((bm, bn), lambda i, j, kk: (i, j)),
        scratch_shapes=[pltpu.VMEM((bm, bn), jnp.float32)],
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary")),
        cost_estimate=pl.CostEstimate(flops=flops, transcendentals=0,
                                      bytes_accessed=bytes_accessed),
        interpret=resolve_interpret(interpret),
        name="tpukernels_matmul",
    )(a, b)
    return out[:m, :n]


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4, 5, 6))
def _matmul(a, b, block_m, block_n, block_k, out_dtype, interpret):
    return _matmul_impl(a, b, block_m, block_n, block_k, out_dtype, interpret)


def _matmul_fwd(a, b, block_m, block_n, block_k, out_dtype, interpret):
    out = _matmul_impl(a, b, block_m, block_n, block_k, out_dtype, interpret)
    return out, (a, b)


def _matmul_bwd(block_m, block_n, block_k, out_dtype, interpret, res, g):
    a, b = res
    g = g.astype(a.dtype)
    da = _matmul_impl(g, b.T, block_m, block_n, block_k, a.dtype, interpret)
    db = _matmul_impl(a.T, g, block_m, block_n, block_k, b.dtype, interpret)
    return da, db


_matmul.defvjp(_matmul_fwd, _matmul_bwd)


def matmul(
    a: jax.Array,
    b: jax.Array,
    *,
    block_m: int = 256,
    block_n: int = 256,
    block_k: int = 512,
    out_dtype: Any = None,
    interpret: Any = None,
) -> jax.Array:
    """``a @ b`` with a Pallas TPU kernel. Differentiable (custom VJP reusing the kernel).

    Default tiles (256, 256, 512) keep the per-step VMEM footprint at ~2.3 MiB in bf16,
    well inside the 16 MiB default scoped VMEM limit, while giving the MXU 256-wide
    operands.
    """
    out_dtype = jnp.dtype(out_dtype or jnp.result_type(a.dtype, b.dtype))
    return _matmul(a, b, block_m, block_n, block_k, out_dtype, interpret)


def matmul_reference(a: jax.Array, b: jax.Array, out_dtype: Any = None) -> jax.Array:
    out_dtype = out_dtype or jnp.result_type(a.dtype, b.dtype)
    return jnp.dot(a, b, preferred_element_type=jnp.float32).astype(out_dtype)
