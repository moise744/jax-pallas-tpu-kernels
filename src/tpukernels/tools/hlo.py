"""Inspect what XLA actually compiled: optimized HLO, fusions, collectives, cost, memory.

The point of these helpers is to turn claims like "XLA fused the norm into the matmul" or
"tensor parallelism costs one all-reduce per block" into numbers that tests can assert.
"""

from __future__ import annotations

import dataclasses
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

import jax

COLLECTIVES = ("all-reduce", "all-gather", "reduce-scatter", "collective-permute", "all-to-all")

# `%name = type[shape] opcode(...)` - the opcode is the token right before "(".
_INSTR_RE = re.compile(r"^\s*(?:ROOT\s+)?%?[\w.\-]+\s*=\s*.*?\s([a-z][\w\-]*)\(", re.M)
_FUSION_KIND_RE = re.compile(r"kind=(k\w+)")


@dataclasses.dataclass
class CompileReport:
    flops: float
    bytes_accessed: float
    argument_bytes: int
    output_bytes: int
    temp_bytes: int
    opcode_counts: Counter
    fusion_kinds: Counter
    collectives: dict[str, int]
    custom_calls: int
    hlo_text: str

    @property
    def arithmetic_intensity(self) -> float:
        return self.flops / max(self.bytes_accessed, 1.0)

    def summary(self) -> str:
        coll = ", ".join(f"{k}={v}" for k, v in self.collectives.items() if v) or "none"
        return (f"flops={self.flops:.3e}  bytes={self.bytes_accessed:.3e}  "
                f"AI={self.arithmetic_intensity:.1f} flop/B  "
                f"temp={self.temp_bytes / 2**20:.2f} MiB  "
                f"fusions={self.opcode_counts.get('fusion', 0)}  custom-calls={self.custom_calls}  "
                f"collectives: {coll}")


def opcode_counts(hlo_text: str) -> Counter:
    return Counter(_INSTR_RE.findall(hlo_text))


def compile_report(fn: Callable[..., Any], *args: Any, **jit_kwargs: Any) -> CompileReport:
    """Compile ``fn`` for ``args`` and summarise the optimized HLO."""
    compiled = jax.jit(fn, **jit_kwargs).lower(*args).compile()
    text = compiled.as_text()
    cost = compiled.cost_analysis() or {}
    if isinstance(cost, list):  # older JAX returned one dict per device
        cost = cost[0] if cost else {}
    mem = compiled.memory_analysis()
    ops = opcode_counts(text)
    return CompileReport(
        flops=float(cost.get("flops", 0.0)),
        bytes_accessed=float(cost.get("bytes accessed", 0.0)),
        argument_bytes=int(getattr(mem, "argument_size_in_bytes", 0)),
        output_bytes=int(getattr(mem, "output_size_in_bytes", 0)),
        temp_bytes=int(getattr(mem, "temp_size_in_bytes", 0)),
        opcode_counts=ops,
        fusion_kinds=Counter(_FUSION_KIND_RE.findall(text)),
        collectives={c: ops.get(c, 0) + ops.get(c + "-start", 0) for c in COLLECTIVES},
        custom_calls=ops.get("custom-call", 0),
        hlo_text=text,
    )
