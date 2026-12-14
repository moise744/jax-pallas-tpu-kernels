# XLA compilation report (cpu, jax 0.12.1)

## 1. XLA reference attention: temporary memory vs sequence length

| seq | temp MiB | ratio vs previous |
|---|---|---|
| 512 | 16.0 |  |
| 1024 | 64.0 | 4.00x |
| 2048 | 256.0 | 4.00x |
| 4096 | 1024.0 | 4.00x |

Doubling the sequence roughly quadruples memory: the (S, S) score matrix is materialised. The flash-attention kernel keeps only O(S*d).

## 2. XLA RMSNorm

- flops=2.517e+07  bytes=1.679e+07  AI=1.5 flop/B  temp=0.00 MiB  fusions=2  custom-calls=0  collectives: none
- fusion kinds: {'kLoop': 1, 'kCustom': 1}

## 3. Training step (forward + backward), collectives by mesh

| mesh (data x model) | all-reduce | all-gather | reduce-scatter | collective-permute | fusions | temp MiB |
|---|---|---|---|---|---|---|
| 1 x 1 | 0 | 0 | 0 | 0 | 196 | 155.2 |
| 8 x 1 | 3 | 0 | 0 | 0 | 208 | 21.7 |
| 2 x 4 | 8 | 0 | 0 | 0 | 215 | 33.8 |
| 1 x 8 | 5 | 0 | 0 | 0 | 197 | 54.0 |

Counts are static HLO instructions (inside `scan` the per-layer collectives appear once in the loop body).
