import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tpukernels import matmul
from tpukernels.kernels.matmul import matmul_reference, vmem_bytes


@pytest.mark.parametrize("m,k,n", [(256, 512, 256), (200, 300, 130), (8, 128, 128)])
def test_matches_reference_f32(m, k, n):
    ka, kb = jax.random.split(jax.random.key(0))
    a = jax.random.normal(ka, (m, k), jnp.float32)
    b = jax.random.normal(kb, (k, n), jnp.float32)
    out = matmul(a, b, block_m=128, block_n=128, block_k=128)
    np.testing.assert_allclose(out, a @ b, atol=1e-3, rtol=1e-4)


def test_bfloat16_inputs_accumulate_in_f32():
    ka, kb = jax.random.split(jax.random.key(1))
    a = jax.random.normal(ka, (256, 1024), jnp.bfloat16)
    b = jax.random.normal(kb, (1024, 256), jnp.bfloat16)
    out = matmul(a, b, block_m=128, block_n=128, block_k=256, out_dtype=jnp.float32)
    np.testing.assert_allclose(out, matmul_reference(a, b, jnp.float32), atol=1e-2, rtol=1e-3)


def test_gradients():
    ka, kb = jax.random.split(jax.random.key(2))
    a = jax.random.normal(ka, (64, 256), jnp.float32)
    b = jax.random.normal(kb, (256, 128), jnp.float32)
    f = lambda a, b: jnp.sum(jnp.tanh(matmul(a, b, block_m=64, block_n=128, block_k=128)))
    g = lambda a, b: jnp.sum(jnp.tanh(a @ b))
    for x, y in zip(jax.grad(f, (0, 1))(a, b), jax.grad(g, (0, 1))(a, b), strict=True):
        np.testing.assert_allclose(x, y, atol=1e-4, rtol=1e-4)


def test_default_tiles_fit_scoped_vmem():
    # Default scoped VMEM limit on v4/v5e is 16 MiB; keep well under it.
    assert vmem_bytes(256, 256, 512, in_bytes=2, out_bytes=2) < 4 * 2**20
