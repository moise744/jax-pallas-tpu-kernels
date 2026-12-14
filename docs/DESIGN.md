# Design notes

These notes explain the decisions behind each kernel and the parallel layout, in the order
I would walk through them in a design review.

## 1. The TPU execution model these kernels target

* **Memory hierarchy.** HBM (16-95 GB per chip) -> VMEM (16-128 MiB of on-core scratchpad,
  explicitly managed) -> vector registers (8 sublanes x 128 lanes of 32-bit). A Pallas
  `BlockSpec` describes which HBM tile is copied into VMEM for each grid step. Pallas
  double-buffers it, so the DMA for step `i+1` overlaps compute on step `i`.
* **MXU.** The matrix unit consumes bf16 operands and accumulates in f32. Tiles should be
  multiples of 128 (256 on v6e) in the contracting and output-lane dimensions. The last two
  block dimensions must be divisible by (8, 128) or equal the full array dimension.
* **Grid semantics.** A grid axis marked `parallel` may be split across TensorCores
  (megacore). An `arbitrary` axis is executed in order on one core. Any axis that
  accumulates into scratch or revisits an output block must be `arbitrary`.

Chip numbers used by `tools/roofline.py` come from `pltpu.get_tpu_info_for_chip`
(per TensorCore). Example ridge points (FLOP/byte at which compute and bandwidth limits
meet): v4 224, v5e 240, v5p 187, v6e 561.

## 2. Tiled matmul (`kernels/matmul.py`)

| Choice | Reason |
|---|---|
| grid `(M/bm, N/bn, K/bk)`, semantics `(parallel, parallel, arbitrary)` | K is the reduction; output tiles are independent |
| f32 VMEM accumulator, written once on the last K step | one HBM write per output tile; full-precision accumulation |
| defaults `bm=bn=256, bk=512` | ~2.3 MiB VMEM per step in bf16 (A, B, O double-buffered + f32 acc), far below the 16 MiB default scoped limit; 256 matches the v6e MXU width |
| zero padding to tile multiples | zeros in K do not change the result; output is sliced |
| `CostEstimate` attached | lets XLA's scheduler reason about the custom call |
| backward reuses the kernel (`dA = dC Bᵀ`, `dB = Aᵀ dC`) | one kernel to tune instead of three |

Arithmetic intensity of an (m, n, k) tile in bf16 is `mnk / (mk + kn + mn)`. A
256x256x512 tile gives ~102 FLOP/byte *per step*. Since the accumulator stays resident,
the effective intensity over the whole K loop is much higher, which is what puts large
matmuls on the compute side of the roofline.

## 3. Flash attention (`kernels/flash_attention.py`)

**Forward.** Online softmax over key tiles: running max `m`, running sum `l`, and an
unnormalised f32 accumulator, all in VMEM. When a new tile raises the max, the
accumulator is rescaled by `exp(m_old - m_new)`. The kernel stores `lse = m + log l` per
row (lane-broadcast to 128 so the store is a full vreg), which is all the backward pass
needs.

**Backward.** FlashAttention-2 split into two kernels:

* `dkv`: parallel over key tiles, streams query tiles; accumulates `dV += Pᵀ dO`,
  `dK += dSᵀ Q`.
* `dq`: parallel over query tiles, streams key tiles; accumulates `dQ += dS K`.

`P` is recomputed from `lse`. `D = rowsum(dO ∘ O)` is computed in-kernel. Splitting the
work means every output tile has exactly one owner along the parallel axes, so there are
no cross-core atomics. The cost is recomputing `QKᵀ` twice, which is cheap compared with
writing the `(S, S)` matrix to HBM.

**Causal masking, three levels.**

1. Elementwise `iota` mask inside diagonal tiles.
2. `pl.when` skips compute for tiles strictly above the diagonal.
3. The `index_map` clamps the streamed tile index to the last useful tile. The Pallas TPU
   pipeline does not re-fetch a block whose index is unchanged since the previous step,
   so skipped tiles also cost no HBM bandwidth.

**Numerics.** The mask uses a finite large-negative value (`-0.7 * f32.max`) rather than
`-inf`, so a fully masked tile cannot produce `inf - inf = nan` in the max update.
Softmax statistics and accumulators are always f32, even for bf16 inputs.

**Memory.** `tools/hlo.py` measures XLA's reference attention: its temp buffer grows by
exactly 4.00x every time S doubles (16 -> 64 -> 256 -> 1024 MiB for S = 512 ... 4096, 8
heads; `results/hlo_report_cpu.md`). The kernel's footprint is `O(S * d)` plus a fixed
VMEM working set: `bq*d` accumulator + 2x128-lane row statistics + double-buffered
q/k/v/o tiles.

## 4. Fused RMSNorm (`kernels/rmsnorm.py`)

Memory-bound, so the aim is one read of `x` and one write of `y`. The forward kernel
stores `rsqrt(mean(x²)+eps)` per row so the backward pass skips the reduction. The weight
gradient sums over all rows. It is accumulated in a resident `(1, d)` f32 output block,
which forces that grid axis to be `arbitrary`. For very tall inputs, a two-stage version
(per-block partial sums, then an XLA reduction) would restore megacore parallelism; I
kept the single-pass version because RMSNorm is a small part of step time.

## 5. Making Pallas work under SPMD (`model/transformer.py`)

XLA's SPMD partitioner can propagate shardings through ordinary HLO, but a Pallas kernel is
an opaque custom call. With a mesh, the kernels are wrapped in `jax.shard_map`:

* attention: `P('data', 'model')`, batch on `data`, heads on `model`, matching the
  column-parallel `wq/wk/wv` layout so no resharding happens around the kernel;
* RMSNorm: `P('data')`, weight replicated.

`tests/test_parallel.py::test_pallas_attention_under_shard_map` checks that loss *and every
gradient* on a 2x4 mesh match the single-device XLA model.

## 6. Tensor + data parallel layout (`parallel/sharding.py`)

Megatron-style: column-parallel `wq, wk, wv, w_gate, w_up`; row-parallel `wo, w_down`.
Each transformer block then needs one all-reduce after attention and one after the MLP in
the forward pass, and the same in the backward pass. Data parallelism adds the gradient
reduction over `data`. `scripts/inspect_hlo.py` counts the collectives XLA actually
emitted for each mesh shape, rather than assuming them.

**Collective matmul.** `collective_matmul_allgather` decomposes `all_gather(x) @ w` into
`n` ring steps of `ppermute` + local matmul, so communication for step `i+1` can overlap
the matmul of step `i` (Wang et al., ASPLOS 2023). The test asserts the compiled HLO
contains `n-1` collective-permutes and **no** all-gather.

## 7. Testing strategy

* Every kernel is compared with a plain-JAX reference, forward **and** gradients, in f32
  (tight tolerance) and bf16 (loose tolerance), including non-tile-multiple shapes.
* Kernel tests run under `pltpu.InterpretParams`, the TPU-semantics interpreter. It fills
  uninitialised VMEM with NaN, so a missing accumulator reset fails the test instead of
  passing by luck (`tests/test_interpret_mode.py` shows this).
* Sharding tests use 8 virtual CPU devices (`jax_num_cpu_devices`).
* `tests/conftest.py` forces `highest` matmul precision, so the f32 comparisons are also
  meaningful on TPU (where the default f32 matmul uses bf16 passes).

## 8. Known limitations / next steps

* **No GQA/MQA or attention bias/segment ids yet.** Adding segment ids needs a
  scalar-prefetch grid spec (`PrefetchScalarGridSpec`).
* **Block sizes are static defaults.** A small autotuner over `(block_q, block_k)` per
  chip, keyed by `device_kind`, would be the next step.
* **No int8/fp8 matmul path.** v5e and v6e have int8 MXU throughput 2x bf16.
* **The RMSNorm backward axis is sequential** (see §4).
* **TPU numbers come from `notebooks/tpu_validation.ipynb`.** CI runs on CPU in interpret
  mode, which checks correctness but says nothing about speed.
