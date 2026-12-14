"""Test configuration.

* 8 virtual CPU devices so the sharding tests run without TPUs (CPU backend only).
* Full-precision f32 matmuls: on TPU the default f32 matmul uses bf16 passes, which would
  make the f32 reference comparisons meaningless.
"""

import jax

jax.config.update("jax_num_cpu_devices", 8)
jax.config.update("jax_default_matmul_precision", "highest")
