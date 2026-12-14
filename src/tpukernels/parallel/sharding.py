"""Data + tensor parallelism on a 2-D device mesh ``('data', 'model')``.

Parameter layout (Megatron-LM style, Shoeybi et al. 2019):

==============  ===================  ==========================================
parameter       PartitionSpec        why
==============  ===================  ==========================================
wq, wk, wv      (L, -, 'model')      column-parallel: each device owns whole heads
wo              (L, 'model', -)      row-parallel: one all-reduce per attention block
w_gate, w_up    (L, -, 'model')      column-parallel
w_down          (L, 'model', -)      row-parallel: one all-reduce per MLP block
embed, norms    replicated           small; avoids a gather on every lookup
==============  ===================  ==========================================

Activations are sharded over ``'data'`` on the batch axis. Everything else (the
all-reduces after row-parallel matmuls, the gradient all-reduce over ``'data'``) is
inserted by the XLA SPMD partitioner from these annotations; ``tools/hlo.py`` counts the
resulting collectives so the layout can be checked rather than assumed.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import optax
from jax.sharding import AxisType, Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from tpukernels.model.transformer import Params, TransformerConfig, loss_fn

_LAYER_SPECS = {
    "attn_norm": P(None, None),
    "mlp_norm": P(None, None),
    "wq": P(None, None, "model"),
    "wk": P(None, None, "model"),
    "wv": P(None, None, "model"),
    "wo": P(None, "model", None),
    "w_gate": P(None, None, "model"),
    "w_up": P(None, None, "model"),
    "w_down": P(None, "model", None),
}


def make_mesh(data: int, model: int) -> Mesh:
    """A 2-D mesh with GSPMD ("auto") axis semantics."""
    return jax.make_mesh((data, model), ("data", "model"), axis_types=(AxisType.Auto,) * 2)


def param_specs(params: Params) -> Params:
    return {
        "embed": P(None, None),
        "final_norm": P(None),
        "layers": {name: _LAYER_SPECS[name] for name in params["layers"]},
    }


def shard_params(params: Params, mesh: Mesh) -> Params:
    specs = param_specs(params)
    return jax.tree.map(lambda x, s: jax.device_put(x, NamedSharding(mesh, s)), params, specs)


def batch_sharding(mesh: Mesh) -> NamedSharding:
    return NamedSharding(mesh, P("data", None))


def make_train_step(
    cfg: TransformerConfig,
    optimizer: optax.GradientTransformation,
    mesh: Mesh | None = None,
) -> Callable[..., tuple[Params, Any, jax.Array]]:
    """Return a jitted ``step(params, opt_state, tokens, targets, mask)``.

    Parameters and optimizer state are donated, so the update happens in place in HBM.
    """

    def step(params, opt_state, tokens, targets, mask):
        loss, grads = jax.value_and_grad(loss_fn)(params, tokens, targets, mask, cfg, mesh)
        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)
        return params, opt_state, loss

    return jax.jit(step, donate_argnums=(0, 1))


# ------------------------------------------------------------- collective matmul


def collective_matmul_allgather(x: jax.Array, w: jax.Array, mesh: Mesh,
                                axis: str = "model") -> jax.Array:
    """``all_gather(x) @ w`` with the all-gather decomposed into a ring of ppermutes.

    ``x`` is (M, K) sharded on rows over ``axis``; ``w`` is (K, N) sharded on columns.
    A naive implementation all-gathers ``x`` and then multiplies, leaving the MXU idle
    during the collective. Here each of the ``n`` steps multiplies the chunk currently held
    while passing it to the next device, so on TPU XLA can overlap the ICI transfer of
    step ``i+1`` with the matmul of step ``i`` (Wang et al., ASPLOS 2023, "Overlap
    Communication with Dependent Computation via Decomposition").
    """
    n = mesh.shape[axis]
    perm = [(i, (i + 1) % n) for i in range(n)]

    def local(x_blk, w_blk):
        m_loc = x_blk.shape[0]
        idx = jax.lax.axis_index(axis)
        out = jnp.zeros((m_loc * n, w_blk.shape[1]), jnp.float32)
        chunk = x_blk
        for step in range(n):
            # After `step` shifts, this device holds the chunk that started on idx - step.
            src = (idx - step) % n
            part = jnp.dot(chunk, w_blk, preferred_element_type=jnp.float32)
            out = jax.lax.dynamic_update_slice(out, part, (src * m_loc, 0))
            if step < n - 1:
                chunk = jax.lax.ppermute(chunk, axis, perm)
        return out.astype(x_blk.dtype)

    return jax.shard_map(local, mesh=mesh, in_specs=(P(axis, None), P(None, axis)),
                         out_specs=P(None, axis))(x, w)
