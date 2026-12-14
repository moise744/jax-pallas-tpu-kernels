import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpukernels import rmsnorm, rmsnorm_reference


@pytest.mark.parametrize("shape", [(4, 32, 128), (50, 96), (7, 256)])
def test_forward(shape):
    kx, kw = jax.random.split(jax.random.key(0))
    x = jax.random.normal(kx, shape)
    w = 1 + 0.1 * jax.random.normal(kw, shape[-1:])
    np.testing.assert_allclose(rmsnorm(x, w, block_rows=32), rmsnorm_reference(x, w),
                               atol=1e-5, rtol=1e-5)


def test_gradients():
    kx, kw = jax.random.split(jax.random.key(1))
    x = jax.random.normal(kx, (3, 40, 128))
    w = 1 + 0.1 * jax.random.normal(kw, (128,))
    f = lambda x, w: jnp.sum(jnp.cos(rmsnorm(x, w, block_rows=32)))
    g = lambda x, w: jnp.sum(jnp.cos(rmsnorm_reference(x, w)))
    for a, b in zip(jax.grad(f, (0, 1))(x, w), jax.grad(g, (0, 1))(x, w), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-4)


def test_bfloat16():
    x = jax.random.normal(jax.random.key(2), (64, 256), jnp.bfloat16)
    w = jnp.ones((256,), jnp.bfloat16)
    out = rmsnorm(x, w)
    assert out.dtype == jnp.bfloat16
    np.testing.assert_allclose(out.astype(jnp.float32),
                               rmsnorm_reference(x, w).astype(jnp.float32), atol=2e-2)
