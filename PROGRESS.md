# Progress

| Phase | Status | Where |
| --- | --- | --- |
| Fix CI | done | `.github/workflows` |
| Run the agent with a live LLM | blocked | needs an API key with a spending cap; the proposer is only tested with scripted and replayed transports |
| Validate the GPU backends | done | `pytest -m gpu` (5 passed on an NVIDIA L4), `results/exp06_gpu_search.json` |
| Performance-counters claim | done | claim removed; `ncu` was tried on the L4 and the container denied counter access (`ERR_NVGPUCTRPERM`) |
| Speedups against strong baselines | done | `results/exp05_speedup_context.json` |
| README | done | `README.md` |

The first GPU test run had one failure: Triton's matmul defaulted to TF32, which was off
from `torch.matmul` by up to 0.084. The template now uses full FP32 (`allow_tf32=False`) and
the test tolerance is unchanged.

GPU time: one L4 for about 50 minutes, about $0.57.
