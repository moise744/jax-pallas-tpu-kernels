"""Benchmark the Pallas kernels against their XLA references.

On TPU this reports wall time, achieved TFLOP/s or GB/s, and the fraction of the chip's
roofline. Off TPU the Pallas kernels run in an interpreter, so their timings mean nothing;
the script then only times the XLA baselines unless ``--include-interpret`` is passed.

    python benchmarks/bench_kernels.py --out results/bench_tpu.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import jax
import jax.numpy as jnp

from tpukernels import flash_attention, matmul, mha_reference, rmsnorm, rmsnorm_reference
from tpukernels.kernels.matmul import matmul_reference
from tpukernels.tools.roofline import current_chip


def bench(fn: Callable, *args, warmup: int = 3, iters: int = 20) -> float:
    """Median wall time in seconds of a jitted call, excluding compilation."""
    fn = jax.jit(fn)
    for _ in range(warmup):
        jax.block_until_ready(fn(*args))
    times = []
    for _ in range(iters):
        t = time.perf_counter()
        jax.block_until_ready(fn(*args))
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def timed(fn: Callable, *args) -> float | str:
    """Median ms, or the error class (e.g. an out-of-memory RESOURCE_EXHAUSTED) as a string."""
    try:
        return bench(fn, *args) * 1e3
    except Exception as e:  # noqa: BLE001 - record and continue with the next case
        msg = str(e)
        return "OOM" if "RESOURCE_EXHAUSTED" in msg or "out of memory" in msg.lower() \
            else f"error: {type(e).__name__}"


def cases(small: bool):
    k = jax.random.key(0)
    bf = jnp.bfloat16
    mm = [(1024, 1024, 1024)] if small else [(2048, 2048, 2048), (4096, 4096, 4096),
                                             (8192, 8192, 8192)]
    for m, n, kk in mm:
        a = jax.random.normal(k, (m, kk), bf)
        b = jax.random.normal(k, (kk, n), bf)
        yield (f"matmul {m}x{kk}x{n} bf16", 2 * m * n * kk, None,
               lambda a, b: matmul_reference(a, b), lambda a, b: matmul(a, b), (a, b))
    attn = [(1, 4, 512, 128)] if small else [(4, 16, 2048, 128), (2, 16, 4096, 128),
                                             (1, 16, 8192, 128)]
    for shape in attn:
        q = jax.random.normal(k, shape, bf)
        bsz, h, s, d = shape
        flops = 4 * bsz * h * s * s * d // 2
        yield (f"causal attention fwd B{bsz} H{h} S{s} D{d}", flops, None,
               lambda q: mha_reference(q, q, q, causal=True),
               lambda q: flash_attention(q, q, q, causal=True), (q,))
        yield (f"causal attention fwd+bwd B{bsz} H{h} S{s} D{d}", 3.5 * flops, None,
               jax.grad(lambda q: mha_reference(q, q, q, causal=True).astype(jnp.float32).sum()),
               jax.grad(lambda q: flash_attention(q, q, q, causal=True).astype(jnp.float32).sum()),
               (q,))
    rows = [(4096, 1024)] if small else [(16384, 4096), (65536, 2048)]
    for n, d in rows:
        x = jax.random.normal(k, (n, d), bf)
        w = jnp.ones((d,), bf)
        yield (f"rmsnorm {n}x{d} bf16", None, 2 * x.size * 2,
               lambda x, w: rmsnorm_reference(x, w), lambda x, w: rmsnorm(x, w), (x, w))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--small", action="store_true", help="small shapes (CPU smoke test)")
    ap.add_argument("--include-interpret", action="store_true")
    args = ap.parse_args()

    chip = current_chip()
    run_pallas = chip is not None or args.include_interpret
    dev = jax.devices()[0]
    roof = (f"{chip.peak_bf16_flops / 1e12:.0f} TFLOP/s, {chip.hbm_bandwidth / 1e9:.0f} GB/s"
            if chip else "n/a")
    print(f"device: {dev.device_kind} ({dev.platform}); roofline: {roof}")
    rows = []
    for name, flops, nbytes, ref_fn, pallas_fn, inputs in cases(args.small or chip is None):
        row = {"case": name, "xla_ms": timed(ref_fn, *inputs)}
        if run_pallas:
            row["pallas_ms"] = timed(pallas_fn, *inputs)
            if all(isinstance(row[k], float) for k in ("xla_ms", "pallas_ms")):
                row["speedup"] = row["xla_ms"] / row["pallas_ms"]
        best_ms = row.get("pallas_ms", row["xla_ms"])
        if not isinstance(best_ms, float):
            rows.append(row)
            print(json.dumps(row))
            continue
        if flops:
            row["pallas_tflops" if run_pallas else "xla_tflops"] = flops / (best_ms / 1e3) / 1e12
            if chip:
                row["pct_peak"] = 100 * flops / (best_ms / 1e3) / chip.peak_bf16_flops
        if nbytes:
            row["pallas_gbps" if run_pallas else "xla_gbps"] = nbytes / (best_ms / 1e3) / 1e9
            if chip:
                row["pct_hbm_bw"] = 100 * nbytes / (best_ms / 1e3) / chip.hbm_bandwidth
        rows.append({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()})
        print(json.dumps(rows[-1]))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"device_kind": dev.device_kind, "platform": dev.platform,
                                        "jax": jax.__version__, "results": rows}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
