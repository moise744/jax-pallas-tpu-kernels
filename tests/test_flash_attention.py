import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpukernels import flash_attention, mha_reference


def _qkv(shape_q, shape_kv, dtype, seed=0):
    ks = jax.random.split(jax.random.key(seed), 3)
    q = jax.random.normal(ks[0], shape_q, dtype)
    k = jax.random.normal(ks[1], shape_kv, dtype)
    v = jax.random.normal(ks[2], shape_kv, dtype)
    return q, k, v


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("shape,bq,bk", [((1, 2, 128, 64), 64, 64),
                                         ((2, 1, 256, 128), 128, 64),
                                         ((1, 1, 256, 64), 64, 128)])
def test_forward_matches_reference(causal, shape, bq, bk):
    q, k, v = _qkv(shape, shape, jnp.float32)
    out = flash_attention(q, k, v, causal=causal, block_q=bq, block_k=bk)
    ref = mha_reference(q, k, v, causal=causal)
    np.testing.assert_allclose(out, ref, atol=2e-5, rtol=2e-5)


def test_cross_attention_different_lengths():
    q, k, v = _qkv((1, 2, 128, 64), (1, 2, 256, 64), jnp.float32)
    out = flash_attention(q, k, v, block_q=64, block_k=128)
    np.testing.assert_allclose(out, mha_reference(q, k, v), atol=2e-5, rtol=2e-5)


def test_bfloat16_forward():
    q, k, v = _qkv((1, 2, 256, 128), (1, 2, 256, 128), jnp.bfloat16)
    out = flash_attention(q, k, v, causal=True, block_q=128, block_k=128)
    ref = mha_reference(q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32),
                        causal=True)
    assert out.dtype == jnp.bfloat16
    np.testing.assert_allclose(out.astype(jnp.float32), ref, atol=3e-2, rtol=3e-2)


@pytest.mark.parametrize("causal", [False, True])
def test_gradients_match_reference(causal):
    shape = (1, 2, 128, 64)
    q, k, v = _qkv(shape, shape, jnp.float32, seed=1)
    do = jax.random.normal(jax.random.key(7), shape)

    def grads(fn):
        return jax.grad(lambda q, k, v: jnp.sum(fn(q, k, v) * do), argnums=(0, 1, 2))(q, k, v)

    got = grads(lambda q, k, v: flash_attention(q, k, v, causal=causal, block_q=64, block_k=32))
    want = grads(lambda q, k, v: mha_reference(q, k, v, causal=causal))
    for g, w, name in zip(got, want, "qkv", strict=True):
        np.testing.assert_allclose(g, w, atol=5e-5, rtol=5e-5, err_msg=f"d{name}")


def test_jit_and_custom_scale():
    q, k, v = _qkv((1, 1, 128, 64), (1, 1, 128, 64), jnp.float32)
    fn = jax.jit(lambda q, k, v: flash_attention(q, k, v, sm_scale=0.3, block_q=64,
                                                 block_k=64))
    np.testing.assert_allclose(fn(q, k, v), mha_reference(q, k, v, sm_scale=0.3),
                               atol=2e-5, rtol=2e-5)


def test_rejects_bad_shapes():
    q, k, v = _qkv((1, 1, 96, 64), (1, 1, 96, 64), jnp.float32)
    with pytest.raises(ValueError, match="multiples"):
        flash_attention(q, k, v, block_q=64, block_k=64)
    with pytest.raises(ValueError, match="causal"):
        q2, k2, v2 = _qkv((1, 1, 64, 64), (1, 1, 128, 64), jnp.float32)
        flash_attention(q2, k2, v2, causal=True)
