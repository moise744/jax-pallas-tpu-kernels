"""Fused RMSNorm forward and backward kernels.

``y = x * rsqrt(mean(x^2, -1) + eps) * w``

Forward: one grid step normalises a ``(block_rows, d)`` tile entirely in VMEM, computing
in float32 and storing in the input dtype. The per-row reciprocal RMS is saved as a
residual (lane-broadcast to 128 so the store is a full-width vreg write), so the backward
pass never recomputes the reduction.

Backward, for ``r = rsqrt(mean(x^2) + eps)`` and ``gw = g * w``::

    dx = r * gw - x * r^3 * mean(gw * x)
    dw = sum_rows(g * x * r)

``dw`` is a reduction over every row, so the backward grid axis is ``arbitrary``
(sequential) and the ``(1, d)`` output block stays resident in VMEM, accumulating in
float32 across grid steps. This trades megacore parallelism for a single-pass kernel; for
very large row counts a two-stage (per-block partials + sum) variant would be preferable.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

from tpukernels._config import resolve_interpret, round_up

_LANES = 128


def _fwd_kernel(x_ref, w_ref, y_ref, rinv_ref, *, eps: float):
    x = x_ref[...].astype(jnp.float32)
    rinv = jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    y_ref[...] = (x * rinv * w_ref[...].astype(jnp.float32)).astype(y_ref.dtype)
    rinv_ref[...] = jnp.broadcast_to(rinv, rinv_ref.shape)


def _bwd_kernel(x_ref, w_ref, rinv_ref, g_ref, dx_ref, dw_ref):
    @pl.when(pl.program_id(0) == 0)
    def _init():
        dw_ref[...] = jnp.zeros(dw_ref.shape, jnp.float32)

    x = x_ref[...].astype(jnp.float32)
    w = w_ref[...].astype(jnp.float32)
    g = g_ref[...].astype(jnp.float32)
    r = jnp.max(rinv_ref[...], axis=1, keepdims=True)  # lane-broadcast -> (rows, 1)
    gw = g * w
    c = jnp.mean(gw * x, axis=-1, keepdims=True)
    dx_ref[...] = (r * gw - x * (r * r * r) * c).astype(dx_ref.dtype)
    dw_ref[...] += jnp.sum(g * x * r, axis=0, keepdims=True)


def _prep(x, block_rows):
    d = x.shape[-1]
    x2 = x.reshape(-1, d)
    n = x2.shape[0]
    br = min(block_rows, round_up(n, 8))
    n_pad = round_up(n, br)
    if n_pad != n:
        x2 = jnp.pad(x2, ((0, n_pad - n), (0, 0)))
    return x2, n, br


def _forward(x, w, eps, block_rows, interpret):
    if w.shape != (x.shape[-1],):
        raise ValueError(f"weight must have shape ({x.shape[-1]},), got {w.shape}")
    d = x.shape[-1]
    x2, n, br = _prep(x, block_rows)
    n_pad = x2.shape[0]
    y, rinv = pl.pallas_call(
        functools.partial(_fwd_kernel, eps=eps),
        out_shape=(jax.ShapeDtypeStruct((n_pad, d), x.dtype),
                   jax.ShapeDtypeStruct((n_pad, _LANES), jnp.float32)),
        grid=(n_pad // br,),
        in_specs=[pl.BlockSpec((br, d), lambda i: (i, 0)),
                  pl.BlockSpec((1, d), lambda i: (0, 0))],
        out_specs=(pl.BlockSpec((br, d), lambda i: (i, 0)),
                   pl.BlockSpec((br, _LANES), lambda i: (i, 0))),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=resolve_interpret(interpret),
        name="tpukernels_rmsnorm_fwd",
    )(x2, w.reshape(1, d))
    return y[:n].reshape(x.shape), (x2, rinv, n)


def _backward(x2, w, rinv, g, n, block_rows, interpret):
    d = x2.shape[-1]
    n_pad = x2.shape[0]
    br = min(block_rows, n_pad)
    g2 = g.reshape(-1, d)
    if g2.shape[0] != n_pad:
        g2 = jnp.pad(g2, ((0, n_pad - g2.shape[0]), (0, 0)))
    dx, dw = pl.pallas_call(
        _bwd_kernel,
        out_shape=(jax.ShapeDtypeStruct((n_pad, d), x2.dtype),
                   jax.ShapeDtypeStruct((1, d), jnp.float32)),
        grid=(n_pad // br,),
        in_specs=[pl.BlockSpec((br, d), lambda i: (i, 0)),
                  pl.BlockSpec((1, d), lambda i: (0, 0)),
                  pl.BlockSpec((br, _LANES), lambda i: (i, 0)),
                  pl.BlockSpec((br, d), lambda i: (i, 0))],
        out_specs=(pl.BlockSpec((br, d), lambda i: (i, 0)),
                   pl.BlockSpec((1, d), lambda i: (0, 0))),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=resolve_interpret(interpret),
        name="tpukernels_rmsnorm_bwd",
    )(x2, w.reshape(1, d), rinv, g2)
    return dx[:n], dw.reshape(d).astype(w.dtype)


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _rmsnorm(x, w, eps, block_rows, interpret):
    return _forward(x, w, eps, block_rows, interpret)[0]


def _rmsnorm_fwd(x, w, eps, block_rows, interpret):
    y, (x2, rinv, _) = _forward(x, w, eps, block_rows, interpret)
    return y, (x2, w, rinv)


def _rmsnorm_bwd(eps, block_rows, interpret, res, g):
    x2, w, rinv = res
    n = g.size // g.shape[-1]
    dx, dw = _backward(x2, w, rinv, g, n, block_rows, interpret)
    return dx.reshape(g.shape), dw


_rmsnorm.defvjp(_rmsnorm_fwd, _rmsnorm_bwd)


def rmsnorm(
    x: jax.Array,
    weight: jax.Array,
    *,
    eps: float = 1e-6,
    block_rows: int = 256,
    interpret: Any = None,
) -> jax.Array:
    """Fused RMSNorm over the last axis of ``x`` (any leading shape). Differentiable."""
    return _rmsnorm(x, weight, float(eps), int(block_rows), interpret)


def rmsnorm_reference(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    xf = x.astype(jnp.float32)
    y = xf * jax.lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + eps)
    return (y * weight.astype(jnp.float32)).astype(x.dtype)
