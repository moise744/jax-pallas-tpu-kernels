"""Write a report of what XLA compiles for the model: fusions, collectives, memory.

    python scripts/inspect_hlo.py --out results/hlo_report_cpu.md
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import jax

# 8 virtual CPU devices so the sharding section runs on a laptop. Only affects the CPU
# backend; on a TPU host the TPU devices are used.
jax.config.update("jax_num_cpu_devices", 8)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from tpukernels import mha_reference, rmsnorm_reference  # noqa: E402
from tpukernels.data import copy_task  # noqa: E402
from tpukernels.model.transformer import TransformerConfig, init_params, loss_fn  # noqa: E402
from tpukernels.parallel.sharding import batch_sharding, make_mesh, shard_params  # noqa: E402
from tpukernels.tools.hlo import compile_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("results/hlo_report.md"))
    ap.add_argument("--dump-dir", type=Path, default=None, help="also save optimized HLO text")
    args = ap.parse_args()
    lines = [f"# XLA compilation report ({jax.devices()[0].device_kind}, jax {jax.__version__})",
             ""]

    # 1. Attention memory: XLA reference vs sequence length.
    lines += ["## 1. XLA reference attention: temporary memory vs sequence length", "",
              "| seq | temp MiB | ratio vs previous |", "|---|---|---|"]
    prev = None
    for s in (512, 1024, 2048, 4096):
        q = jnp.ones((1, 8, s, 128), jnp.bfloat16)
        r = compile_report(lambda q: mha_reference(q, q, q, causal=True), q)
        mib = r.temp_bytes / 2**20
        lines.append(f"| {s} | {mib:.1f} | {'' if prev is None else f'{mib / prev:.2f}x'} |")
        prev = mib
    lines += ["", "Doubling the sequence roughly quadruples memory: the (S, S) score matrix is "
              "materialised. The flash-attention kernel keeps only O(S*d).", ""]

    # 2. RMSNorm fusion.
    x = jnp.ones((4096, 1024), jnp.bfloat16)
    w = jnp.ones((1024,), jnp.bfloat16)
    r = compile_report(rmsnorm_reference, x, w)
    lines += ["## 2. XLA RMSNorm", "", f"- {r.summary()}",
              f"- fusion kinds: {dict(r.fusion_kinds)}", ""]

    # 3. Sharded training step: collectives inserted by the SPMD partitioner.
    cfg = TransformerConfig(vocab_size=64, d_model=256, n_heads=8, n_layers=4, d_ff=1024,
                            max_seq_len=256)
    params = init_params(cfg, jax.random.key(0))
    data = copy_task(np.random.default_rng(0), 16, 256, cfg.vocab_size)
    grad_fn = jax.grad(lambda p, *d: loss_fn(p, *d, cfg))
    lines += ["## 3. Training step (forward + backward), collectives by mesh", "",
              "| mesh (data x model) | all-reduce | all-gather | reduce-scatter | "
              "collective-permute | fusions | temp MiB |", "|---|---|---|---|---|---|---|"]
    n_dev = len(jax.devices())
    for dm in [(1, 1), (n_dev, 1), (2, n_dev // 2), (1, n_dev)]:
        if dm[0] * dm[1] > n_dev:
            continue
        mesh = make_mesh(*dm)
        sp = shard_params(params, mesh)
        sd = [jax.device_put(x, batch_sharding(mesh)) for x in data]
        rep = compile_report(grad_fn, sp, *sd)
        c = rep.collectives
        lines.append(f"| {dm[0]} x {dm[1]} | {c['all-reduce']} | {c['all-gather']} | "
                     f"{c['reduce-scatter']} | {c['collective-permute']} | "
                     f"{rep.opcode_counts.get('fusion', 0)} | {rep.temp_bytes / 2**20:.1f} |")
        if args.dump_dir:
            args.dump_dir.mkdir(parents=True, exist_ok=True)
            (args.dump_dir / f"train_step_{dm[0]}x{dm[1]}.hlo.txt").write_text(rep.hlo_text)
    lines += ["", "Counts are static HLO instructions (inside `scan` the per-layer collectives "
              "appear once in the loop body).", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    os.environ.setdefault("TPUKERNELS_INTERPRET", "generic")
    main()
