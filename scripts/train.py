"""Train the transformer on the synthetic copy task; reports loss, throughput and MFU.

Examples:
    python scripts/train.py --steps 300                         # CPU, XLA kernels
    python scripts/train.py --attention pallas --norm pallas    # TPU, Pallas kernels
    python scripts/train.py --mesh 2,4 --batch 64               # data x tensor parallel
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from tpukernels.data import copy_task
from tpukernels.model.transformer import TransformerConfig, init_params
from tpukernels.parallel.sharding import batch_sharding, make_mesh, make_train_step, shard_params
from tpukernels.tools.roofline import current_chip, mfu


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--vocab", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--attention", choices=["xla", "pallas"], default="xla")
    ap.add_argument("--norm", choices=["xla", "pallas"], default="xla")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    ap.add_argument("--mesh", default=None, help="data,model mesh shape, e.g. 2,4")
    ap.add_argument("--cpu-devices", type=int, default=0,
                    help="simulate N CPU devices (to try --mesh without TPUs)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.cpu_devices:
        jax.config.update("jax_num_cpu_devices", args.cpu_devices)

    cfg = TransformerConfig(
        vocab_size=args.vocab, d_model=args.d_model, n_heads=args.heads, n_layers=args.layers,
        d_ff=args.d_ff, max_seq_len=args.seq, attention_impl=args.attention,
        norm_impl=args.norm, compute_dtype=jnp.dtype(args.dtype),
        block_q=min(128, args.seq), block_k=min(128, args.seq))
    mesh = make_mesh(*map(int, args.mesh.split(","))) if args.mesh else None

    params = init_params(cfg, jax.random.key(0))
    if mesh is not None:
        params = shard_params(params, mesh)
    schedule = optax.warmup_cosine_decay_schedule(0.0, args.lr, min(50, args.steps // 10),
                                                  args.steps)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=0.01))
    opt_state = opt.init(params)
    step = make_train_step(cfg, opt, mesh)
    rng = np.random.default_rng(0)

    def batch():
        data = copy_task(rng, args.batch, args.seq, args.vocab)
        if mesh is not None:
            return [jax.device_put(x, batch_sharding(mesh)) for x in data]
        return [jnp.asarray(x) for x in data]

    chip = current_chip()
    n_chips = len(jax.devices()) if mesh is None else mesh.size
    flops_per_step = cfg.flops_per_token(args.seq) * args.batch * args.seq
    print(f"backend={jax.default_backend()} devices={len(jax.devices())} "
          f"params={cfg.num_params() / 1e6:.2f}M attention={args.attention} norm={args.norm} "
          f"mesh={args.mesh or 'none'}")

    t0 = time.perf_counter()
    params, opt_state, loss = step(params, opt_state, *batch())
    loss.block_until_ready()
    compile_s = time.perf_counter() - t0
    log = []
    t_last, timed_steps = time.perf_counter(), 0
    for i in range(1, args.steps):
        params, opt_state, loss = step(params, opt_state, *batch())
        timed_steps += 1
        if i % args.log_every == 0 or i == args.steps - 1:
            loss_v = float(loss)  # blocks
            dt = time.perf_counter() - t_last
            tok_s = timed_steps * args.batch * args.seq / dt
            rec = {"step": i, "loss": round(loss_v, 4), "tokens_per_s": round(tok_s)}
            if chip is not None:
                rec["mfu"] = round(mfu(flops_per_step * timed_steps / dt, chip, n_chips), 4)
            log.append(rec)
            print(json.dumps(rec))
            t_last, timed_steps = time.perf_counter(), 0

    summary = {"backend": jax.default_backend(),
               "device_kind": jax.devices()[0].device_kind,
               "compile_seconds": round(compile_s, 2), "args": vars(args) | {"out": None},
               "params": cfg.num_params(), "final_loss": log[-1]["loss"],
               "chance_loss": round(float(np.log(args.vocab - 2)), 4), "log": log}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
