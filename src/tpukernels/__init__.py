"""tpukernels: Pallas TPU kernels, a sharded JAX transformer and XLA analysis tools."""

from tpukernels.kernels.flash_attention import flash_attention, mha_reference
from tpukernels.kernels.matmul import matmul
from tpukernels.kernels.rmsnorm import rmsnorm, rmsnorm_reference

__all__ = [
    "flash_attention",
    "mha_reference",
    "matmul",
    "rmsnorm",
    "rmsnorm_reference",
]
__version__ = "0.1.0"
