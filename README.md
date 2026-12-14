# tpukernels: Pallas TPU kernels, a sharded JAX transformer, and XLA analysis tools

[![CI](https://github.com/moise744/jax-pallas-tpu-kernels/actions/workflows/ci.yml/badge.svg)](https://github.com/moise744/jax-pallas-tpu-kernels/actions/workflows/ci.yml)

Hand-written **Pallas** kernels for the TPU memory hierarchy (HBM -> VMEM -> MXU),
integrated into a **data + tensor parallel** transformer, plus tooling that reads XLA's
**optimized HLO** to check what the compiler did. Every kernel has a custom VJP, a
pure-JAX reference, and tests for forward values and gradients.

| Component | What it shows |
|---|---|
| [`kernels/flash_attention.py`](src/tpukernels/kernels/flash_attention.py) | FlashAttention forward (online softmax) + FlashAttention-2 backward (separate dK/dV and dQ kernels), causal tile skipping that also skips the DMA via `index_map` clamping |
| [`kernels/matmul.py`](src/tpukernels/kernels/matmul.py) | Tiled MXU matmul: f32 VMEM accumulator, `parallel/arbitrary` grid semantics, `CostEstimate`, padding, backward reusing the kernel |
| [`kernels/rmsnorm.py`](src/tpukernels/kernels/rmsnorm.py) | Fused RMSNorm forward/backward with a VMEM-resident weight-gradient reduction |
| [`model/transformer.py`](src/tpukernels/model/transformer.py) | Decoder-only LM (RoPE, SwiGLU, `scan` over layers, remat), XLA and Pallas kernels switchable by config |
| [`parallel/sharding.py`](src/tpukernels/parallel/sharding.py) | Megatron-style column/row-parallel layout on a `('data','model')` mesh; Pallas kernels under `shard_map`; ring **collective matmul** with `ppermute` |
| [`tools/hlo.py`](src/tpukernels/tools/hlo.py), [`tools/roofline.py`](src/tpukernels/tools/roofline.py) | Optimized-HLO inspection (fusions, collectives, cost and memory analysis); roofline and MFU from JAX's own TPU chip specs |

Design rationale for every kernel: **[docs/DESIGN.md](docs/DESIGN.md)**.

## Quick start

```bash
pip install "jax[cpu]" -e ".[dev]"        # on a TPU VM: pip install -e ".[tpu,dev]"
pytest -q                                  # 34 tests; kernels run in the TPU interpreter off-TPU
python scripts/train.py --steps 400        # train on the synthetic copy task
python scripts/train.py --attention pallas --norm pallas --mesh 2,4 --cpu-devices 8
python scripts/inspect_hlo.py              # what XLA compiled: memory, fusions, collectives
python benchmarks/bench_kernels.py         # on TPU: Pallas vs XLA, % of roofline
```

```python
import jax.numpy as jnp
from tpukernels import flash_attention, matmul, rmsnorm

o = flash_attention(q, k, v, causal=True)  # (B, H, S, D), differentiable
y = matmul(a_bf16, b_bf16)                 # bf16 in, f32 MXU accumulation
z = rmsnorm(x, w)
```

## How correctness is established

* **Forward and gradients** of every kernel are compared with plain-JAX references in f32
  (tolerance ~1e-5) and bf16, including non-tile-multiple shapes and cross-attention.
* Kernels are tested under **`pltpu.InterpretParams`**, the TPU-semantics interpreter. It
  poisons uninitialised VMEM with NaN; `tests/test_interpret_mode.py` shows it catching a
  missing accumulator reset.
* The **Pallas model on a 2x4 mesh** (attention and norm under `shard_map`) reproduces the
  single-device XLA model's loss and every parameter gradient.
* The **sharded training step** reproduces the single-device step's updated parameters.
* The **collective matmul** compiles to `n-1` collective-permutes and no all-gather
  (checked by reading the HLO).

CI runs lint + tests + the HLO report on every push (Python 3.11 and 3.12).

## Results

### Measured on CPU (this repository, `results/`)

**XLA reference attention, temporary memory** (`results/hlo_report_cpu.md`; 8 heads,
d=128, bf16):

| seq | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| temp memory | 16 MiB | 64 MiB | 256 MiB | 1024 MiB |

Memory grows exactly 4x per doubling, which is the `(S, S)` matrix that flash attention
eliminates.

**Collectives in the compiled training step** (forward + backward, 4 layers in a `scan`):

| mesh (data x model) | all-reduce | all-gather | fusions |
|---|---|---|---|
| 1 x 1 | 0 | 0 | 196 |
| 8 x 1 (pure DP) | 3 | 0 | 208 |
| 2 x 4 (DP x TP) | 8 | 0 | 215 |
| 1 x 8 (pure TP) | 5 | 0 | 197 |

**Training on the copy task** (0.53M parameters; chance-level loss = 4.13 nats):

| run | final loss |
|---|---|
| XLA kernels, 1 device, 400 steps (`results/train_cpu_xla.json`) | 0.0019 |
| **Pallas attention + norm, 2x4 mesh**, 120 steps (`results/train_cpu_pallas_mesh2x4.json`) | 0.095 |

### On TPU

[`notebooks/tpu_validation.ipynb`](notebooks/tpu_validation.ipynb) runs the test-suite
**compiled on TPU** with Mosaic. It also benchmarks each kernel against XLA (time,
TFLOP/s, % of roofline), trains with the Pallas kernels (tokens/s, MFU), and dumps the
TPU HLO. It runs on the free TPUs on Kaggle (TPU VM v5e-8) or Colab. Results are saved to
`results/` with the device kind in the file name.

*Status: TPU results not yet committed. CPU interpreter timings are deliberately not
reported, because they say nothing about TPU performance.*

## Repository layout

```
src/tpukernels/
  kernels/      flash_attention.py, matmul.py, rmsnorm.py
  model/        transformer.py
  parallel/     sharding.py   (mesh, param specs, train step, collective matmul)
  tools/        hlo.py, roofline.py
  data.py       synthetic copy task
  _config.py    compiled-on-TPU / interpreter-elsewhere switch
benchmarks/     bench_kernels.py
scripts/        train.py, inspect_hlo.py
notebooks/      tpu_validation.ipynb
tests/          34 tests (kernels, model, sharding, tools)
docs/DESIGN.md
```

## References

* T. Dao et al., *FlashAttention* (2022) and T. Dao, *FlashAttention-2* (2023).
* M. Milakov, N. Gimelshein, *Online normalizer calculation for softmax* (2018).
* M. Shoeybi et al., *Megatron-LM* (2019): column/row-parallel layout.
* S. Wang et al., *Overlap Communication with Dependent Computation via Decomposition in
  Large Deep Learning Models*, ASPLOS 2023: collective matmul.
* JAX documentation: Pallas TPU, `shard_map`, distributed arrays.

## License

MIT
