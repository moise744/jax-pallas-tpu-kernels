import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from tpukernels.data import copy_task
from tpukernels.model.transformer import TransformerConfig, forward, init_params, loss_fn
from tpukernels.parallel.sharding import make_train_step

TINY = TransformerConfig(vocab_size=32, d_model=64, n_heads=2, n_layers=2, d_ff=128,
                         max_seq_len=128, compute_dtype=jnp.float32, block_q=64, block_k=64)


@pytest.fixture(autouse=True)
def _generic_interpreter(monkeypatch):
    # Model-level tests exercise wiring, not kernel semantics (covered elsewhere): use the
    # faster generic interpreter.
    monkeypatch.setenv("TPUKERNELS_INTERPRET", "generic")


def test_pallas_and_xla_paths_agree():
    params = init_params(TINY, jax.random.key(0))
    tokens = jax.random.randint(jax.random.key(1), (2, 128), 0, TINY.vocab_size)
    pallas_cfg = dataclasses.replace(TINY, attention_impl="pallas", norm_impl="pallas")
    ref = forward(params, tokens, TINY)
    out = forward(params, tokens, pallas_cfg)
    np.testing.assert_allclose(out, ref, atol=2e-4, rtol=2e-4)

    data = copy_task(np.random.default_rng(0), 2, 128, TINY.vocab_size)
    g_ref = jax.grad(loss_fn)(params, *data, TINY)
    g_pal = jax.grad(loss_fn)(params, *data, pallas_cfg)
    for a, b in zip(jax.tree.leaves(g_pal), jax.tree.leaves(g_ref), strict=True):
        np.testing.assert_allclose(a, b, atol=2e-4, rtol=2e-3)


def test_training_reduces_loss_on_copy_task():
    cfg = dataclasses.replace(TINY, max_seq_len=32)
    params = init_params(cfg, jax.random.key(0))
    opt = optax.adamw(3e-3)
    opt_state = opt.init(params)
    step = make_train_step(cfg, opt)
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(150):
        params, opt_state, loss = step(params, opt_state, *copy_task(rng, 32, 32, cfg.vocab_size))
        losses.append(float(loss))
    assert np.mean(losses[:10]) > np.log(30) - 0.2  # starts near chance (30 payload tokens)
    assert np.mean(losses[-10:]) < 0.5 * np.mean(losses[:10])


def test_param_count_matches_pytree():
    params = init_params(TINY, jax.random.key(0))
    assert sum(x.size for x in jax.tree.leaves(params)) == TINY.num_params()
