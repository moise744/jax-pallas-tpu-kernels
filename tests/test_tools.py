import jax.numpy as jnp

from tpukernels import mha_reference
from tpukernels.tools.hlo import compile_report
from tpukernels.tools.roofline import attention_intensity, chip_spec, matmul_intensity


def test_cost_analysis_counts_matmul_flops():
    a = jnp.ones((128, 256), jnp.float32)
    b = jnp.ones((256, 64), jnp.float32)
    report = compile_report(jnp.dot, a, b)
    assert report.flops == 2 * 128 * 256 * 64


def test_reference_attention_memory_is_quadratic():
    """XLA's attention keeps the (S, S) score matrix: temp memory grows ~S^2.

    This is the cost the flash-attention kernel removes.
    """
    def temp(s):
        q = jnp.ones((1, 4, s, 64), jnp.float32)
        return compile_report(lambda q: mha_reference(q, q, q, causal=True), q).temp_bytes

    assert temp(1024) > 3 * temp(512)


def test_roofline_uses_jax_chip_specs():
    v5e = chip_spec("v5e")
    assert v5e.peak_bf16_flops > 1e14 and v5e.hbm_bandwidth > 1e11
    # Large square matmuls are compute-bound; tiny ones are memory-bound.
    assert matmul_intensity(4096, 4096, 4096) > v5e.ridge_point
    assert matmul_intensity(128, 128, 128) < v5e.ridge_point
    assert attention_intensity(8192, 128, causal=True) > v5e.ridge_point
