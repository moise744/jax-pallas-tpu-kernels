import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from tpukernels.data import copy_task
from tpukernels.model.transformer import TransformerConfig, init_params, loss_fn
from tpukernels.parallel.sharding import (
    batch_sharding,
    collective_matmul_allgather,
    make_mesh,
    make_train_step,
    shard_params,
)
from tpukernels.tools.hlo import compile_report

CFG = TransformerConfig(vocab_size=32, d_model=64, n_heads=4, n_layers=2, d_ff=128,
                        max_seq_len=64, compute_dtype=jnp.float32, block_q=32, block_k=32)


@pytest.fixture(autouse=True)
def _generic_interpreter(monkeypatch):
    monkeypatch.setenv("TPUKERNELS_INTERPRET", "generic")


@pytest.fixture(scope="module")
def mesh():
    if len(jax.devices()) < 8:
        pytest.skip("needs 8 devices (8 virtual CPU devices, or e.g. a TPU v5e-8)")
    return make_mesh(2, 4)


def _batch(n=8, seq=64):
    return copy_task(np.random.default_rng(0), n, seq, CFG.vocab_size)


def test_sharded_step_matches_single_device(mesh):
    params = init_params(CFG, jax.random.key(0))
    opt = optax.sgd(0.1)
    data = _batch()

    p1, _, loss1 = make_train_step(CFG, opt)(params, opt.init(params), *data)

    sp = shard_params(init_params(CFG, jax.random.key(0)), mesh)
    sd = [jax.device_put(x, batch_sharding(mesh)) for x in data]
    p2, _, loss2 = make_train_step(CFG, opt, mesh)(sp, opt.init(sp), *sd)

    np.testing.assert_allclose(loss2, loss1, rtol=1e-5)
    for a, b in zip(jax.tree.leaves(p2), jax.tree.leaves(p1), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-4)
    assert p2["layers"]["wq"].sharding.spec == jax.sharding.PartitionSpec(None, None, "model")


def test_tensor_parallel_inserts_expected_collectives(mesh):
    sp = shard_params(init_params(CFG, jax.random.key(0)), mesh)
    sd = [jax.device_put(x, batch_sharding(mesh)) for x in _batch()]
    report = compile_report(jax.grad(lambda p, *d: loss_fn(p, *d, CFG)), sp, *sd)
    # Row-parallel wo / w_down need all-reduces; data parallelism needs gradient reduction.
    assert report.collectives["all-reduce"] > 0


def test_pallas_attention_under_shard_map(mesh):
    cfg = dataclasses.replace(CFG, attention_impl="pallas", norm_impl="pallas")
    params = init_params(CFG, jax.random.key(0))
    data = _batch()
    want_loss, want_g = jax.value_and_grad(loss_fn)(params, *data, CFG)

    sp = shard_params(params, mesh)
    sd = [jax.device_put(x, batch_sharding(mesh)) for x in data]
    got_loss, got_g = jax.jit(jax.value_and_grad(
        lambda p, *d: loss_fn(p, *d, cfg, mesh)))(sp, *sd)
    np.testing.assert_allclose(got_loss, want_loss, rtol=1e-5)
    for a, b in zip(jax.tree.leaves(got_g), jax.tree.leaves(want_g), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-3)


def test_collective_matmul(mesh):
    kx, kw = jax.random.split(jax.random.key(3))
    x = jax.random.normal(kx, (64, 32))
    w = jax.random.normal(kw, (32, 48))
    fn = lambda x, w: collective_matmul_allgather(x, w, mesh, axis="model")
    np.testing.assert_allclose(jax.jit(fn)(x, w), x @ w, atol=1e-4, rtol=1e-4)
    report = compile_report(fn, x, w)
    assert report.collectives["collective-permute"] >= 3  # n - 1 ring steps for n = 4
    assert report.collectives["all-gather"] == 0  # the gather was decomposed
