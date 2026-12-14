"""A decoder-only transformer in plain JAX with swappable XLA / Pallas kernels.

* Parameters are a pytree of arrays; layers are stacked along a leading axis and executed
  with ``jax.lax.scan`` so compile time does not grow with depth.
* ``attention_impl`` / ``norm_impl`` select between XLA reference ops and the Pallas
  kernels in :mod:`tpukernels.kernels`. Both paths share all other code, so any
  difference in loss is attributable to the kernels alone (see ``tests/test_model.py``).
* Pallas kernels are opaque to the XLA SPMD partitioner, so when a ``mesh`` is supplied
  they are wrapped in ``jax.shard_map``: attention is sharded over batch (``data``) and
  heads (``model``), RMSNorm over batch.
* Compute runs in ``compute_dtype`` (bfloat16 by default) with float32 master weights,
  float32 softmax statistics and float32 logits for the loss.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from tpukernels.kernels.flash_attention import flash_attention, mha_reference
from tpukernels.kernels.rmsnorm import rmsnorm, rmsnorm_reference

Params = dict[str, Any]


@dataclasses.dataclass(frozen=True)
class TransformerConfig:
    vocab_size: int = 256
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024
    max_seq_len: int = 512
    attention_impl: str = "xla"  # "xla" | "pallas"
    norm_impl: str = "xla"  # "xla" | "pallas"
    compute_dtype: Any = jnp.bfloat16
    block_q: int = 128
    block_k: int = 128
    rope_base: float = 10_000.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        for name in ("attention_impl", "norm_impl"):
            if getattr(self, name) not in ("xla", "pallas"):
                raise ValueError(f"{name} must be 'xla' or 'pallas'")

    def num_params(self) -> int:
        d, f, v, n = self.d_model, self.d_ff, self.vocab_size, self.n_layers
        return v * d + n * (4 * d * d + 3 * d * f + 2 * d) + d

    def flops_per_token(self, seq_len: int) -> float:
        """Training FLOPs/token: 6N for the dense weights + causal attention (PaLM appx. B)."""
        n_dense = self.num_params() - self.vocab_size * self.d_model
        n_dense += self.vocab_size * self.d_model  # tied LM head is a real matmul
        attn = 6 * self.n_layers * self.d_model * seq_len  # 12 * L * d * S / 2 (causal)
        return 6 * n_dense + attn


def init_params(cfg: TransformerConfig, key: jax.Array) -> Params:
    d, f, L = cfg.d_model, cfg.d_ff, cfg.n_layers
    ks = jax.random.split(key, 8)
    normal = lambda k, shape, fan_in: (jax.random.normal(k, shape, jnp.float32)
                                       / math.sqrt(fan_in))
    # Residual-branch output projections scaled by 1/sqrt(2L) (GPT-2 style).
    out_scale = 1.0 / math.sqrt(2 * L)
    return {
        "embed": jax.random.normal(ks[0], (cfg.vocab_size, d), jnp.float32) * 0.02,
        "layers": {
            "attn_norm": jnp.ones((L, d), jnp.float32),
            "wq": normal(ks[1], (L, d, d), d),
            "wk": normal(ks[2], (L, d, d), d),
            "wv": normal(ks[3], (L, d, d), d),
            "wo": normal(ks[4], (L, d, d), d) * out_scale,
            "mlp_norm": jnp.ones((L, d), jnp.float32),
            "w_gate": normal(ks[5], (L, d, f), d),
            "w_up": normal(ks[6], (L, d, f), d),
            "w_down": normal(ks[7], (L, f, d), f) * out_scale,
        },
        "final_norm": jnp.ones((d,), jnp.float32),
    }


def _rope(x: jax.Array, base: float) -> jax.Array:
    """Rotary position embedding on (B, H, S, Dh), rotating halves of the head dim."""
    _, _, s, dh = x.shape
    half = dh // 2
    inv_freq = base ** (-jnp.arange(half, dtype=jnp.float32) / half)
    ang = jnp.arange(s, dtype=jnp.float32)[:, None] * inv_freq[None, :]
    cos, sin = jnp.cos(ang), jnp.sin(ang)
    x1, x2 = x[..., :half].astype(jnp.float32), x[..., half:].astype(jnp.float32)
    out = jnp.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
    return out.astype(x.dtype)


def _norm(x, w, cfg: TransformerConfig, mesh: Mesh | None):
    if cfg.norm_impl == "xla":
        return rmsnorm_reference(x, w)
    fn = lambda x, w: rmsnorm(x, w)
    if mesh is not None:
        fn = jax.shard_map(fn, mesh=mesh, in_specs=(P("data"), P()), out_specs=P("data"),
                           check_vma=False)
    return fn(x, w.astype(x.dtype))


def _attention(q, k, v, cfg: TransformerConfig, mesh: Mesh | None):
    if cfg.attention_impl == "xla":
        return mha_reference(q, k, v, causal=True)
    fn = functools.partial(flash_attention, causal=True, block_q=cfg.block_q,
                           block_k=cfg.block_k)
    if mesh is not None:
        spec = P("data", "model")
        fn = jax.shard_map(fn, mesh=mesh, in_specs=(spec, spec, spec), out_specs=spec,
                           check_vma=False)
    return fn(q, k, v)


def _block(cfg: TransformerConfig, mesh: Mesh | None, x, lp):
    b, s, d = x.shape
    h, dh = cfg.n_heads, cfg.head_dim
    cd = cfg.compute_dtype

    y = _norm(x, lp["attn_norm"], cfg, mesh)
    split = lambda t: t.reshape(b, s, h, dh).transpose(0, 2, 1, 3)
    q = _rope(split(y @ lp["wq"].astype(cd)), cfg.rope_base)
    k = _rope(split(y @ lp["wk"].astype(cd)), cfg.rope_base)
    v = split(y @ lp["wv"].astype(cd))
    a = _attention(q, k, v, cfg, mesh).transpose(0, 2, 1, 3).reshape(b, s, d)
    x = x + a @ lp["wo"].astype(cd)

    y = _norm(x, lp["mlp_norm"], cfg, mesh)
    gate = jax.nn.silu(y @ lp["w_gate"].astype(cd))
    x = x + (gate * (y @ lp["w_up"].astype(cd))) @ lp["w_down"].astype(cd)
    return x, None


def forward(params: Params, tokens: jax.Array, cfg: TransformerConfig,
            mesh: Mesh | None = None) -> jax.Array:
    """tokens (B, S) int32 -> logits (B, S, V) float32."""
    x = params["embed"][tokens].astype(cfg.compute_dtype)
    block = jax.checkpoint(functools.partial(_block, cfg, mesh))  # rematerialise per layer
    x, _ = jax.lax.scan(block, x, params["layers"])
    x = _norm(x, params["final_norm"], cfg, mesh)
    return jnp.einsum("bsd,vd->bsv", x, params["embed"].astype(cfg.compute_dtype),
                      preferred_element_type=jnp.float32)


def loss_fn(params: Params, tokens: jax.Array, targets: jax.Array, mask: jax.Array,
            cfg: TransformerConfig, mesh: Mesh | None = None) -> jax.Array:
    """Masked next-token cross entropy (mean over unmasked positions)."""
    logits = forward(params, tokens, cfg, mesh)
    logp = jax.nn.log_softmax(logits, axis=-1)
    nll = -jnp.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    mask = mask.astype(jnp.float32)
    return jnp.sum(nll * mask) / jnp.maximum(jnp.sum(mask), 1.0)
