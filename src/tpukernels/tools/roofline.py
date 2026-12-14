"""Roofline model and MFU using the chip specifications that ship with JAX.

Peak numbers come from ``jax.experimental.pallas.tpu.get_tpu_info_for_chip`` rather than
being hard-coded here, so they stay consistent with the compiler's own view of the chip.
"""

from __future__ import annotations

import dataclasses

import jax
from jax.experimental.pallas import tpu as pltpu

# device_kind strings reported by jax.devices() -> ChipVersion value.
_DEVICE_KIND = {
    "tpu v2": "v2", "tpu v3": "v3", "tpu v4": "v4", "tpu v4 lite": "v4i",
    "tpu v5 lite": "v5e", "tpu v5e": "v5e", "tpu v5": "v5p", "tpu v5p": "v5p",
    "tpu v6 lite": "v6e", "tpu v6e": "v6e", "tpu7x": "7x",
}


@dataclasses.dataclass(frozen=True)
class ChipSpec:
    name: str
    peak_bf16_flops: float  # per TensorCore, FLOP/s
    hbm_bandwidth: float  # bytes/s
    vmem_bytes: int

    @property
    def ridge_point(self) -> float:
        """Arithmetic intensity (FLOP/byte) above which a kernel is compute-bound."""
        return self.peak_bf16_flops / self.hbm_bandwidth

    def attainable_flops(self, intensity: float) -> float:
        return min(self.peak_bf16_flops, intensity * self.hbm_bandwidth)


def chip_spec(version: str) -> ChipSpec:
    info = pltpu.get_tpu_info_for_chip(pltpu.ChipVersion(version), 1)
    return ChipSpec(version, float(info.bf16_ops_per_second),
                    float(info.mem_bw_bytes_per_second), int(info.vmem_capacity_bytes))


def current_chip() -> ChipSpec | None:
    dev = jax.devices()[0]
    if dev.platform != "tpu":
        return None
    version = _DEVICE_KIND.get(dev.device_kind.lower())
    return chip_spec(version) if version else None


def matmul_intensity(m: int, n: int, k: int, bytes_per_el: int = 2) -> float:
    return 2 * m * n * k / ((m * k + k * n + m * n) * bytes_per_el)


def attention_intensity(seq: int, head_dim: int, causal: bool, bytes_per_el: int = 2) -> float:
    """Flash attention forward: FLOPs over the unavoidable Q, K, V, O HBM traffic."""
    flops = 4 * seq * seq * head_dim / (2 if causal else 1)
    return flops / (4 * seq * head_dim * bytes_per_el)


def mfu(model_flops_per_s: float, chip: ChipSpec, n_chips: int = 1) -> float:
    return model_flops_per_s / (chip.peak_bf16_flops * n_chips)
