"""Backend selection: compiled Mosaic kernels on TPU, interpreter everywhere else.

On a TPU backend every ``pallas_call`` is lowered through Mosaic to a ``tpu_custom_call``.
On CPU/GPU we run the same kernel bodies in an interpreter so the full test-suite runs in
CI without TPU hardware. Two interpreters are available:

* ``"tpu"`` (default): ``pltpu.InterpretParams`` simulates TPU semantics - scoped VMEM,
  DMA ordering, uninitialised scratch filled with NaN - so a kernel that forgets to
  initialise an accumulator fails loudly instead of passing by luck.
* ``"generic"``: the plain HLO interpreter (``interpret=True``); faster, less strict.

Override with the ``TPUKERNELS_INTERPRET`` environment variable.
"""

from __future__ import annotations

import os
from typing import Any

import jax
from jax.experimental.pallas import tpu as pltpu


def on_tpu() -> bool:
    return jax.default_backend() == "tpu"


def resolve_interpret(interpret: Any = None) -> Any:
    """Return the value to pass as ``pallas_call(interpret=...)``."""
    if interpret is not None:
        return interpret
    if on_tpu():
        return False
    mode = os.environ.get("TPUKERNELS_INTERPRET", "tpu").lower()
    if mode == "generic":
        return True
    if mode == "tpu":
        return pltpu.InterpretParams()
    raise ValueError(f"TPUKERNELS_INTERPRET must be 'tpu' or 'generic', got {mode!r}")


def round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m
