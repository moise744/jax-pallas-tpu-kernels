"""The TPU interpreter catches a classic kernel bug that the generic one can hide."""

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu


def _buggy_sum_kernel(x_ref, o_ref, acc_ref):
    # BUG: the accumulator is never zeroed before the first grid step.
    acc_ref[...] += x_ref[...]

    @pl.when(pl.program_id(0) == pl.num_programs(0) - 1)
    def _():
        o_ref[...] = acc_ref[...]


def _run(interpret):
    x = jnp.ones((4 * 8, 128), jnp.float32)
    return pl.pallas_call(
        _buggy_sum_kernel,
        out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
        grid=(4,),
        in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
        out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32)],
        interpret=interpret,
    )(x)


def test_tpu_interpreter_poisons_uninitialised_scratch():
    out = _run(pltpu.InterpretParams(uninitialized_memory="nan"))
    assert np.isnan(np.asarray(out)).all()
