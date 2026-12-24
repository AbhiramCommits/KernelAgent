"""exp06: search the CUDA tasks on a real GPU.

Every trial is compiled by nvcc, checked against the NumPy reference and timed on
the device. An exhaustive sweep of the knob space gives the best reachable
speedup, and PyTorch's own kernel gives the library reference.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from kernelagent import config
from kernelagent.agent.loop import run_search
from kernelagent.eval.harness import (
    baseline_time,
    confirm_best,
    evaluate_variant,
    geomean,
    gpu_tasks,
    problem_index,
)
from kernelagent.tasks.registry import enumerate_variants
from kernelagent.tools.base import run_subprocess
from kernelagent.tools.checker import CorrectnessChecker
from kernelagent.tools.gpu import CudaTaskBuilder
from kernelagent.tools.runner import BenchRunner
from kernelagent.types import KernelTask, SearchRun, Shape, Trial

from .common import search_record, write_experiment

STRATEGIES = ("random", "greedy", "mutation", "evolution")


def gpu_info() -> dict[str, str]:
    """Card, driver and compiler behind the numbers."""
    query = run_subprocess(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], retries=0
    )
    name, _, driver = query.stdout.strip().partition(", ")
    nvcc = run_subprocess(["nvcc", "--version"], retries=0).stdout.strip().splitlines()
    return {"name": name, "driver": driver, "nvcc": nvcc[-1] if nvcc else ""}


def torch_ms(task: KernelTask, shape: Shape) -> float:
    """Median time of the PyTorch equivalent on the same inputs and device."""
    import torch

    directory = CorrectnessChecker(task).input_dir(shape)
    dims = shape.dims

    def load(name: str, *size: int) -> Any:
        return torch.from_numpy(np.fromfile(directory / name, np.float32).reshape(size)).cuda()

    if task.name == "sgemm_cuda":
        a, b = load("a.bin", dims["M"], dims["K"]), load("b.bin", dims["K"], dims["N"])
        out = torch.empty(dims["M"], dims["N"], device="cuda")

        def call() -> None:
            torch.matmul(a, b, out=out)
    elif task.name == "reduce_sum_cuda":
        x = load("x.bin", dims["M"], dims["N"])
        out = torch.empty(dims["M"], device="cuda")

        def call() -> None:
            torch.sum(x, dim=1, out=out)
    else:
        raise ValueError(f"no PyTorch equivalent for {task.name}")

    samples = []
    for index in range(60):
        started = time.perf_counter()
        call()
        torch.cuda.synchronize()
        if index >= 10:
            samples.append((time.perf_counter() - started) * 1000.0)
    return float(np.median(samples))


def main() -> dict[str, Any]:
    """Run the searches and the oracle, and write exp06 JSON."""
    budget = int(os.environ.get("KA_EXP_BUDGET", "8"))
    seeds = [int(part) for part in os.environ.get("KA_EXP_SEEDS", "0,1,2").split(",") if part]

    # Compile the whole space up front so later builds are cache hits.
    builder = CudaTaskBuilder()
    jobs = [(task, variant) for task in gpu_tasks().values() for variant in enumerate_variants(task)]
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        builds = list(pool.map(lambda job: builder.build(*job), jobs))
    failed = [build.error for build in builds if not build.ok]
    if failed:
        raise RuntimeError(f"{len(failed)} variants did not compile: {failed[0]}")

    problems: list[dict[str, Any]] = []
    runs: list[SearchRun] = []
    trials: list[Trial] = []
    for task, shape_name, shape in problem_index(gpu_tasks()):
        baseline = baseline_time(task, shape)
        oracle_trials = [
            evaluate_variant(
                task, shape, variant, strategy="oracle", do_profile=False, baseline_ms=baseline
            )
            for variant in enumerate_variants(task)
        ]
        trials.extend(oracle_trials)
        correct = [trial for trial in oracle_trials if trial.speedup is not None]
        oracle = confirm_best(max(correct, key=lambda trial: trial.speedup or 0.0))
        row: dict[str, Any] = {
            "task": task.name,
            "shape": shape_name,
            "variants": len(oracle_trials),
            "incorrect": len(oracle_trials) - len(correct),
            "oracle_speedup": oracle.speedup,
            "oracle_ms": oracle.ms_median,
            "oracle_variant": oracle.variant.knobs,
            "torch_ms": torch_ms(task, shape),
            "strategies": {},
        }
        for strategy in STRATEGIES:
            episodes = [
                run_search(task, shape, strategy=strategy, budget=budget, seed=seed, confirm=True)
                for seed in seeds
            ]
            runs.extend(episodes)
            for episode in episodes:
                trials.extend(episode.trials)
            confirmed = [e.confirmation.speedup for e in episodes if e.confirmation is not None]
            row["strategies"][strategy] = {
                "speedup_per_seed": confirmed,
                "mean": float(np.mean(confirmed)) if confirmed else None,
                "best": max(confirmed, default=None),
            }
        # Timed again last, so slow drift shows up as a gap from the first value.
        default = CudaTaskBuilder().build(task, task.default_variant())
        assert default.binary is not None
        row["default_ms"] = baseline
        row["default_ms_at_end"] = BenchRunner().run(default.binary, shape).ms_median
        problems.append(row)
        print(
            f"{task.name:16s} {shape_name:5s} default={baseline:.4g}ms "
            f"oracle={oracle.speedup:.2f}x torch={row['torch_ms']:.4g}ms "
            + " ".join(f"{k}={v['mean']:.2f}x" for k, v in row["strategies"].items() if v["mean"]),
            flush=True,
        )

    sources = Counter(
        trial.profile.source for run in runs for trial in run.trials if trial.profile is not None
    )
    payload = {
        "budget": budget,
        "seeds": seeds,
        "gpu": gpu_info(),
        "problems": problems,
        "profile_sources": dict(sources),
        "geomean": {
            strategy: geomean(
                row["strategies"][strategy]["mean"] or 0.0 for row in problems
            )
            for strategy in STRATEGIES
        },
        "oracle_geomean": geomean(row["oracle_speedup"] for row in problems),
        "solve_threshold": config.SPEEDUP_SOLVE_THRESHOLD,
        "runs": [search_record(run) for run in runs],
    }
    return write_experiment("exp06_gpu_search", payload, trials, runs)


if __name__ == "__main__":
    main()
