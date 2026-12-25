# KernelAgent

KernelAgent is an agent loop that optimises compute kernels from compiler
diagnostics and measured run times, together with the evaluation harness that
checks whether the loop works. It proposes kernel variants (tile sizes, loop order,
unrolling, vectorisation pragmas, blocking), compiles them, checks them against a
NumPy reference, times them, and feeds structured results into the next proposal.
Random, greedy, mutation, evolutionary, model-guided and LLM proposers share the
same loop, with an exhaustive oracle for small knob spaces.

On an NVIDIA L4, eight trials of search make a naive CUDA matrix multiply 2.55x
faster at the large size, and the best of all 72 variants is 2.78x faster. That is
still 3.1x slower than `torch.matmul`. On an Apple M3, search beats the default
C++ variants by about 2x and loses to a plain hand-written kernel on 7 of 16
problems.

It uses no hardware performance counters. The "profiler" signal is computed from
each kernel's FLOP/byte model and its measured time.

## Results

### CPU: Apple M3, 8 C++ kernels, 16 problems

Budget 8 per search, 3 seeds. Speedups are over each task's default variant, and
every winner is confirmed by three more measurements.

| Strategy | Solved (≥ 1.05x) | Geomean | Trials to best |
| --- | --- | --- | --- |
| random | 75.0% | 1.835x | 3.9 |
| greedy | 68.8% | 1.326x | 4.8 |
| mutation | 62.5% | 2.020x | 6.5 |
| evolution | 68.8% | **2.111x** | 5.1 |
| guided | 68.8% | 2.096x | 5.4 |

Some defaults are deliberately naive, so the default is a weak baseline. The best
variant found by any strategy, against stronger ones:

| Baseline | Geomean | Best variant is faster on |
| --- | --- | --- |
| task default | 2.08x | |
| plain hand-written kernel, `-O3 -march=native` | 0.80x | 9 of 16 |
| NumPy / SciPy | 1.22x | 11 of 16 |

- It loses to the hand-written kernel on GEMM (0.52x and 0.77x), convolution
  (0.52x and 0.57x) and softmax (0.29x).
- It loses to the BLAS on GEMM by about 50x. Accelerate uses several cores and the
  matrix units; these kernels use one core.
- The learned cost model does not help. Across unseen tasks its Kendall tau is
  0.121, and guided search needs 5.4 builds to reach its best against 3.9 for
  random.
- Compiler remarks add 0.558x geomean to the mutation strategy. Adding the derived
  profile on top costs 0.075x. That is with two seeds, and it says nothing about
  real counters.

### GPU: NVIDIA L4, 2 CUDA kernels, 4 problems

Budget 8 per search, 3 seeds, mean confirmed speedup over the default variant.
"Best possible" comes from timing every legal variant.

| Problem | Default | Best variant | PyTorch | Best possible | random | greedy | mutation | evolution |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sgemm_cuda` small | 0.179 ms | 0.079 ms | 0.045 ms | 2.29x | 1.96x | 1.74x | 1.73x | 1.84x |
| `sgemm_cuda` large | 5.22 ms | 1.87 ms | 0.61 ms | 2.78x | 2.41x | 1.82x | 2.55x | 1.97x |
| `reduce_sum_cuda` small | 0.272 ms | 0.260 ms | 0.279 ms | 1.04x | 1.04x | 1.04x | 1.04x | 1.04x |
| `reduce_sum_cuda` large | 4.25 ms | 4.08 ms | 4.10 ms | 1.04x | 1.04x | 1.04x | 1.04x | 1.04x |

- Random search has the best geomean (1.50x), ahead of mutation (1.48x), evolution
  (1.41x) and greedy (1.36x). With spaces this small, the smarter strategies earn
  nothing.
- The reduction has almost nothing to tune: its best variant is 4% faster than the
  default, about the same as PyTorch.
- All 272 variants matched the NumPy reference.

### LLM proposer: Gemini, live, on the CPU suite

The model sees the task, its knobs and the measured result of every earlier trial,
then submits one variant. Same budget as above: 8 trials, 3 seeds. All strategies in
a table ran in the same session on the M3.

All 16 problems, 48 searches per strategy:

| Strategy | Solved (≥ 1.05x) | Geomean | Trials to best | Different variants tried |
| --- | --- | --- | --- | --- |
| random | 65% | 1.75x | 4.4 | 8.0 of 8 |
| evolution | 71% | 1.73x | 4.5 | 8.0 of 8 |
| guided | **73%** | **2.05x** | 4.6 | 8.0 of 8 |
| Gemini 3.1 Flash-Lite | 71% | 1.59x | 6.2 | 5.9 of 8 |

Four problems, 12 searches per strategy, with a larger model as well:

| Strategy | Solved (≥ 1.05x) | Geomean | Tokens in / out | Cost per solved search |
| --- | --- | --- | --- | --- |
| random | 58% | 1.98x | | |
| evolution | 58% | 1.72x | | |
| guided | 67% | **1.99x** | | |
| Gemini 3.1 Flash-Lite | **75%** | 1.80x | 83k / 9k | $0.004 |
| Gemini 3 Flash (preview) | **75%** | 1.94x | 83k / 191k | $0.068 |

- **The LLM did not beat the simple searches.** Its solve rate is similar and its
  average speedup is lower than guided search on both sets.
- The small model repeats itself: about a quarter of its trials were variants it had
  already tried. On `reduce_sum` it stayed at 3.6x to 3.7x in all six searches, while
  guided search reached 11x to 16x.
- It did best on the large matrix multiply: 2.64x in all three searches, against at
  most 2.39x for the others. In the four-problem run, one of its three searches there
  reached only 1.82x.
- The larger model costs 18 times more per solved search, mostly for reasoning
  tokens. With 12 searches each, the difference in speedup between the two models
  is not conclusive.

Files: `results/exp07_llm_all.json`, `results/exp07_llm.json`, and every model turn
in [`results/transcripts/`](results/transcripts).

[`RESULTS.md`](RESULTS.md) has every table, and [`docs/REPORT.md`](docs/REPORT.md)
discusses them.

## How it works

```
                    +--------------------------------------+
                    | proposer: random | greedy |         |
                    | mutation | evolution | guided | LLM |
                    +------------------+-------------------+
                                       | KernelVariant
                    +------------------v-------------------+
                    | AgentLoop.solve                      |
                    | propose -> build -> repair           |
                    | -> correctness gate -> time          |
                    | -> profile -> structured feedback    |
                    +------------------+-------------------+
                                       | typed ToolResults only
                    +------------------v-------------------+
                    | typed tool layer                     |
                    | build | runner | checker | profiler  |
                    +------------------+-------------------+
                                       |
          +----------------------------+----------------------------+
          |                            |                            |
   clang++/g++ C++17           Triton / nvcc / ncu          NumPy / SciPy
   (default, always on)        (availability gated)         (references and
                                                            library baselines)
                                       |
                    +------------------v-------------------+
                    | results/trials.jsonl (run id, git    |
                    | SHA, environment fingerprint)        |
                    +------------------+-------------------+
                                       |
                    +------------------v-------------------+
                    | experiments -> results/summary.json  |
                    | report -> RESULTS.md, figures/,      |
                    | results/regressions.md               |
                    +--------------------------------------+
```

The agent never sees raw shell output. `build`, `run`, `check` and `profile` return
typed models, and a compile error is a `BuildResult(ok=False)` with parsed error
lines. Compiler flags are checked against a whitelist, builds are cached by content
hash, and subprocesses have hard timeouts. The LLM proposer gets the same operations
as JSON-schema tools with a tool-call budget. See [`docs/DESIGN.md`](docs/DESIGN.md).

## Task suite

Eight parameterised C++17 tasks for the CPU, each with a cache-resident small shape and an
out-of-cache large shape (16 problems total). Knob spaces range from 32 to 1728
legal variants.

| Task | Shapes | Knobs (space) | Workload character |
| --- | --- | --- | --- |
| `sgemm_tiled` | 256×256×256, 1024×1024×512 | 7 (1728) | compute-bound dense GEMM |
| `spmv_csr` | 20k×20k, 200k×200k (8 nnz/row) | 4 (36) | memory-bound sparse matvec |
| `softmax_rows` | 512×1024, 256×32768 | 4 (32) | memory-bound row reductions/exp |
| `layernorm_fwd` | 1024×512, 256×16384 | 5 (72) | memory-bound two-pass reduction |
| `conv1d_direct` | 8→16 ch, L=2048, K=5; 4→2 ch, L=4.2M, K=3 | 5 (144) | compute-bound small, bandwidth-bound large |
| `transpose_blocked` | 1024², 4096² | 4 (32) | pure data movement |
| `reduce_sum` | 1024², 2048×16384 | 4 (48) | memory-bound row reduction |
| `bias_relu_fused` | 1024², 4096² | 4 (48) | memory-bound fused elementwise |

Two CUDA tasks, `sgemm_cuda` (72 variants) and `reduce_sum_cuda` (64), form the GPU
suite.

## How to run

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"

.venv/bin/kernelagent doctor        # what this machine can run
.venv/bin/kernelagent search --task sgemm_tiled --shape large \
    --strategy mutation --budget 24
make smoke                          # 2 tasks, budget 4
make experiments && make report     # every CPU number above
make test && make lint
```

On a CUDA machine with `nvcc` on `PATH`:

```bash
.venv/bin/pip install -e ".[gpu,dev]"
.venv/bin/python -m pytest -m gpu
make gpu-experiment
```

With an LLM:

```bash
.venv/bin/pip install -e ".[llm]"
export ANTHROPIC_API_KEY=...          # or OPENAI_API_KEY, with OPENAI_BASE_URL for a compatible endpoint
.venv/bin/kernelagent search --task conv1d_direct --shape large --strategy llm --budget 8
```

Episodes are written to `results/transcripts/` and replay without a network call
through `--replay`. `KA_EXP_MODELS=<model> python -m experiments.exp07_llm` repeats the
comparison above.

## Validated and not validated

| Part | Status |
| --- | --- |
| CPU search, ablation, cost model, reliability | run on an Apple M3 |
| CUDA builds, correctness and search | run on an NVIDIA L4 |
| Triton builder | compiles, matches `torch.matmul` and benchmarks on the L4; not part of any search result |
| Hardware counters (`ncu`) | not validated: the cloud container denies counter access (`ERR_NVGPUCTRPERM`) |
| LLM proposer with a live model | run on the CPU suite with two Gemini models. The Anthropic transport has only run against scripted replies |

## Limitations

- CPU kernels are single-threaded.
- Search only chooses among each task's knobs. It cannot invent a schedule.
- The LLM comparison uses two small Gemini models and one prompt. It says nothing about
  larger models or the GPU kernels.
- Budgets are small: 8 trials per search. On the 14 problems with a full
  enumeration, the best found is 1.5% behind the best possible on average.
- Results come from one CPU, one GPU and one compiler each.
- Differences of 1–2% are within run-to-run noise.

## What I learned

- **A speedup depends on the baseline.** Search made my CUDA matrix multiply 2.55x faster, but the best variant is still 3.1x slower
  than `torch.matmul`.
- **Simple search is hard to beat in a small space.** On the GPU, random search had the best average (1.50x), ahead of mutation,
  evolution and greedy.
- **A learned model has to earn its place.** My cost model barely ranked kernels on unseen tasks (Kendall tau 0.121), and guided
  search needed more builds than random search to reach its best.
- **Some kernels have nothing left to tune.** The best of 64 reduction variants was only 4% faster than the default.
- **An LLM isn't automatically a better search.** Gemini Flash-Lite had the lowest average speedup of the four strategies on my
  16 problems, partly because it kept proposing variants it had already tried.
- **Scripted tests missed a real bug.** My tool schemas told the model to wrap its arguments one level too deep, so every live
  call was rejected. The scripted tests never read the schema, so they passed.
- **Correctness checks find surprises.** Triton's matmul used TF32 by default and was off by up to 0.084. I switched it to full
  FP32 instead of loosening the test.
