# KernelAgent measured results

Generated 2026-12-23T09:00:39.611541+00:00 from `results/summary.json` at git `c4e4bbb`. Every number below is produced by the code in this repository on the machine described next; nothing here is estimated or placeholder.

## Machine and backend

- Machine: macOS-27.2.1-arm64-arm-64bit on Apple M3
- Cores: 8, memory: 16.0 GiB
- Compiler: clang++ - Apple clang version 21.0.0 (clang-2100.4.1.1)
- Backends present: nvcc=False, ncu=False, triton=False, torch=False, llm_provider=None

## Headline

- Problems: **16** (task, shape) pairs across 8 C++ kernel tasks.
- Measured search trials: **2944**; cache-miss compiles: **402**; compile wall time: **216.3 s**.
- Added exhaustive-oracle variants: **824**; total measured variants including oracle: **3768**.
- Main sweep budget: 8 variants per search, seeds [0, 1, 2]; ablation budget 8, seeds [0, 1].

## Strategy comparison

| Strategy | Solve rate | Geomean | Best task | Worst task | Trials to best | Compiles | Compile s | Wall s | Tokens |
|---|---|---|---|---|---|---|---|---|---|
| random | 75.0% | 1.835 | 7.694 | 1.001 | 3.9 | 130 | 70.5 | 233.2 | 0 |
| greedy | 68.8% | 1.326 | 1.973 | 0.999 | 4.8 | 35 | 19.2 | 124.8 | 0 |
| mutation | 62.5% | 2.020 | 13.606 | 1.000 | 6.5 | 46 | 24.7 | 119.8 | 0 |
| evolution | 68.8% | 2.111 | 13.962 | 0.999 | 5.1 | 113 | 59.7 | 193.8 | 0 |
| guided | 68.8% | 2.096 | 13.634 | 0.987 | 5.4 | 57 | 30.6 | 153.1 | 0 |

Solve rate counts problems whose confirmed best speedup is at least 1.05x. Geomean is over problems with a correct trial; winners were re-measured three times with `confirm_best`. Compile counts are cache misses, so later strategies benefit from variants an earlier strategy already built; treat the compile column as a lower bound on a cold-cache run.

### Per-task geomean speedup

| Task | random | greedy | mutation | evolution | guided |
|---|---|---|---|---|---|
| bias_relu_fused | 1.007 | 1.002 | 1.038 | 0.999 | 1.002 |
| conv1d_direct | 1.289 | 1.311 | 1.290 | 1.271 | 1.309 |
| layernorm_fwd | 7.694 | 1.825 | 5.892 | 7.461 | 7.524 |
| reduce_sum | 4.453 | 1.973 | 13.606 | 13.962 | 13.634 |
| sgemm_tiled | 2.161 | 1.512 | 2.153 | 2.158 | 2.159 |
| softmax_rows | 1.001 | 0.999 | 1.000 | 1.001 | 0.987 |
| spmv_csr | 1.105 | 1.159 | 1.075 | 1.159 | 1.103 |
| transpose_blocked | 1.209 | 1.156 | 1.116 | 1.193 | 1.178 |

### Speedup against hand-written and library kernels

The other tables use each task's default knobs as 1.0x. This one times the best variant found by any strategy next to a plain hand-written kernel (`handwritten.hpp`, built with `-O3 -march=native`) and the NumPy/SciPy equivalent, in 5 alternating rounds on the same inputs. Below 1.00x the best variant is slower. The C++ kernels are single-threaded; NumPy's BLAS uses whatever the platform library provides.

| Task | Shape | Default ms | Best found ms | Hand-written ms | Library ms | vs default | vs hand-written | vs library |
|---|---|---|---|---|---|---|---|---|
| bias_relu_fused | small | 0.074 | 0.074 | 0.074 | 0.384 | 1.00x | 1.00x | 5.18x |
| bias_relu_fused | large | 1.562 | 1.544 | 1.567 | 6.917 | 1.01x | 1.01x | 4.48x |
| conv1d_direct | small | 0.101 | 0.070 | 0.037 | 0.027 | 1.44x | 0.52x | 0.38x |
| conv1d_direct | large | 9.574 | 8.491 | 4.863 | 12.144 | 1.13x | 0.57x | 1.43x |
| layernorm_fwd | small | 0.748 | 0.105 | 0.132 | 0.555 | 7.15x | 1.26x | 5.30x |
| layernorm_fwd | large | 6.153 | 0.935 | 0.902 | 4.065 | 6.58x | 0.96x | 4.35x |
| reduce_sum | small | 0.606 | 0.039 | 0.043 | 0.127 | 15.57x | 1.11x | 3.26x |
| reduce_sum | large | 22.345 | 2.029 | 2.044 | 3.905 | 11.02x | 1.01x | 1.93x |
| sgemm_tiled | small | 2.272 | 1.140 | 0.594 | 0.025 | 1.99x | 0.52x | 0.02x |
| sgemm_tiled | large | 85.721 | 35.958 | 27.724 | 0.725 | 2.38x | 0.77x | 0.02x |
| softmax_rows | small | 1.327 | 1.321 | 0.387 | 0.910 | 1.00x | 0.29x | 0.69x |
| softmax_rows | large | 21.143 | 21.164 | 6.116 | 14.370 | 1.00x | 0.29x | 0.68x |
| spmv_csr | small | 0.043 | 0.037 | 0.042 | 0.062 | 1.16x | 1.14x | 1.69x |
| spmv_csr | large | 0.437 | 0.379 | 0.439 | 0.600 | 1.15x | 1.16x | 1.58x |
| transpose_blocked | small | 0.212 | 0.205 | 0.211 | 0.842 | 1.03x | 1.03x | 4.10x |
| transpose_blocked | large | 14.258 | 9.983 | 13.260 | 58.037 | 1.43x | 1.33x | 5.81x |

Geomean: 2.08x vs default, 0.80x vs hand-written, 1.22x vs library. The best variant is faster than the hand-written kernel on 9 of 16 problems and faster than the library on 11 of 16. Differences of 1-2% are within run-to-run noise.

### Cost per solved problem

| Strategy | Compile s / solved | Wall s / solved | Tokens / solved |
|---|---|---|---|
| random | 5.88 | 19.43 | - |
| greedy | 1.74 | 11.35 | - |
| mutation | 2.47 | 11.98 | - |
| evolution | 5.43 | 17.62 | - |
| guided | 2.78 | 13.91 | - |

![Per-task speedup](figures/strategy_speedup.png)

![Trials to best](figures/trials_to_best.png)

## Feedback-signal ablation

| Feedback signals | Solve rate | Geomean | Trials | Wall s |
|---|---|---|---|---|
| runtime | 62.5% | 1.538 | 256 | 62.0 |
| runtime+build_errors | 62.5% | 1.527 | 256 | 56.3 |
| runtime+build_errors+compiler_remarks | 68.8% | 2.085 | 256 | 53.4 |
| all+runtime+build_errors+compiler_remarks+profile_counters | 56.2% | 2.010 | 256 | 54.8 |

Changes when the next signal is enabled:

- runtime -> runtime+build_errors: solve rate +0.0 pp, geomean -0.011x
- runtime+build_errors -> runtime+build_errors+compiler_remarks: solve rate +6.2 pp, geomean +0.558x
- runtime+build_errors+compiler_remarks -> all+runtime+build_errors+compiler_remarks+profile_counters: solve rate -12.5 pp, geomean -0.075x

![Ablation](figures/ablation.png)

## Learned selection

| Model | Spearman | Kendall | Top-1 regret | NDCG@5 | MAE(log) |
|---|---|---|---|---|---|
| cost model | 0.143 | 0.121 | 0.234 | 0.721 | 0.460 |
| pairwise ranker | 0.167 | 0.100 | 0.225 | 0.786 | - |

Leave-one-task-out over 160 measured candidates from 8 tasks; leakage=False.

Compiles-to-best (build requests) with equal budget: random 3.94, model-guided 5.38 (guided saving -36.5%). Cache misses to best: random 1.50, guided 0.50.

Oracle: 14 small-space problems enumerated, mean oracle gap 0.015. Oracle winners are confirmed three times like every other winner; tiny kernels can have large confirmation spread, so gaps of a few percent are within measurement noise.

| Task | Shape | Variants | Oracle speedup | Oracle spread | Best found | Gap |
|---|---|---|---|---|---|---|
| bias_relu_fused | small | 48 | 1.210 | 7.3% | 1.054 | 0.129 |
| bias_relu_fused | large | 48 | 0.963 | 13.4% | 1.030 | 0.000 |
| conv1d_direct | small | 144 | 1.475 | 2.3% | 1.471 | 0.003 |
| conv1d_direct | large | 144 | 1.155 | 1.1% | 1.177 | 0.000 |
| layernorm_fwd | small | 72 | 7.744 | 0.2% | 7.806 | 0.000 |
| layernorm_fwd | large | 72 | 7.124 | 1.3% | 7.599 | 0.000 |
| reduce_sum | small | 48 | 16.726 | 4.0% | 17.085 | 0.000 |
| reduce_sum | large | 48 | 11.584 | 1.3% | 11.523 | 0.005 |
| softmax_rows | small | 32 | 0.999 | 0.1% | 1.002 | 0.000 |
| softmax_rows | large | 32 | 0.997 | 1.2% | 1.003 | 0.000 |
| spmv_csr | small | 36 | 1.159 | 1.2% | 1.168 | 0.000 |
| spmv_csr | large | 36 | 1.144 | 1.7% | 1.154 | 0.000 |
| transpose_blocked | small | 32 | 1.134 | 0.7% | 1.055 | 0.070 |
| transpose_blocked | large | 32 | 1.363 | 0.7% | 1.389 | 0.000 |

![Predicted vs actual](figures/predicted_vs_actual.png)

## GPU search

Measured on an NVIDIA L4 (driver 595.112.07, Build cuda_12.8.r12.8/compiler.35583870_0). Each strategy gets 8 trials per search and 3 seeds; cells are the mean confirmed speedup over the default variant. *Best possible* comes from timing every legal variant, and *Best ms* is that variant's time. *PyTorch ms* is `torch.matmul` or `torch.sum` on the same inputs.

| Task | Shape | Variants | Default ms | Best ms | PyTorch ms | Best possible | evolution | greedy | mutation | random |
|---|---|---|---|---|---|---|---|---|---|---|
| reduce_sum_cuda | small | 64 | 0.272 | 0.260 | 0.279 | 1.04x | 1.04x | 1.04x | 1.04x | 1.04x |
| reduce_sum_cuda | large | 64 | 4.247 | 4.079 | 4.096 | 1.04x | 1.04x | 1.04x | 1.04x | 1.04x |
| sgemm_cuda | small | 72 | 0.179 | 0.079 | 0.045 | 2.29x | 1.84x | 1.74x | 1.73x | 1.96x |
| sgemm_cuda | large | 72 | 5.216 | 1.873 | 0.610 | 2.78x | 1.97x | 1.82x | 2.55x | 2.41x |

Geomean: evolution 1.41x, greedy 1.36x, mutation 1.48x, random 1.50x; best possible 1.62x. 272 of 272 variants matched the NumPy reference.

Profile source of the search trials: derived (384).

## Tool-layer reliability

| Check | Result |
|---|---|
| compile failures (exp01) | 0 / 1920 |
| deliberate syntax error | structured failure |
| repair probes | 3 / 3 runs, 3 repair attempts |
| timeout probes | 3 / 3 timed out, 9 attempts |
| noise MAD/median | p50 0.0084, p90 0.0408, max 0.2419 |
| rerun geomean delta | 1.43% |

## Regressions

- bias_relu_fused / large: 1.030x (best mutation) - no headroom in the legal space: the exhaustive oracle over 48 variants reached only 0.963x (confirmed spread 13.4%)
- bias_relu_fused / small: 1.046x (best mutation) - search miss: the exhaustive oracle over 48 legal variants reached 1.210x, 12.9% above the best found; the budget did not locate it
- softmax_rows / large: 1.001x (best random) - no headroom in the legal space: the exhaustive oracle over 32 variants reached only 0.997x (confirmed spread 1.2%)
- softmax_rows / small: 1.001x (best evolution) - no headroom in the legal space: the exhaustive oracle over 32 variants reached only 0.999x (confirmed spread 0.1%)

Full diagnosis: [`results/regressions.md`](results/regressions.md).

## Backend coverage

- C++17: every number outside the GPU section.
- CUDA (nvcc): the GPU section, on an NVIDIA L4.
- Nsight Compute (`ncu`): no counters collected. Every profile in this file is derived from the FLOP/byte model and the measured time.
- LLM proposer: LLM proposer implemented and fixture-tested; no API key, so it did not run.

## Provenance

`results/summary.json` embeds the git SHA and environment fingerprint; per-trial evidence is in `results/exp01_strategies_trials.jsonl`, `results/exp02_ablation_trials.jsonl`, `results/rank_dataset.jsonl` and `results/trials.jsonl`.

