"""exp05: put the search speedups next to a hand-written kernel and a library.

Speedups elsewhere are relative to each task's default knobs. Here the default,
the best variant found in exp01, a plain hand-written kernel compiled with
``-O3 -march=native`` and the NumPy/SciPy equivalent are timed in alternating
rounds on the same inputs. Every C++ kernel passes the same correctness check.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from kernelagent import config
from kernelagent.eval.harness import geomean, problem_index
from kernelagent.eval.library_baseline import library_reference
from kernelagent.tools.build import CxxBuilder
from kernelagent.tools.checker import CorrectnessChecker
from kernelagent.tools.runner import BenchRunner
from kernelagent.types import BuildResult, KernelVariant

from .common import write_experiment

ROUNDS = 5
HANDWRITTEN_FLAGS = ["-march=native", "-DHANDWRITTEN=1"]


def best_found(exp01: dict[str, Any]) -> dict[tuple[str, str], dict[str, Any]]:
    """The variant with the highest confirmed exp01 speedup for each problem."""
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for run in exp01["runs"]:
        speedup = run.get("confirmed_speedup")
        key = (run["task"], run["shape"])
        if speedup and (key not in best or speedup > best[key]["confirmed_speedup"]):
            best[key] = run
    return best


def _built(build: BuildResult, label: str) -> str:
    if not build.ok or build.binary is None:
        raise RuntimeError(f"{label} did not compile: {build.error}\n{build.raw_stderr}")
    return build.binary


def main() -> dict[str, Any]:
    """Time all four implementations of every problem and write exp05 JSON."""
    exp01 = json.loads((config.RESULTS_DIR / "exp01_strategies.json").read_text(encoding="utf-8"))
    found = best_found(exp01)
    runner = BenchRunner()
    rows: list[dict[str, Any]] = []
    for task, shape_name, shape in problem_index():
        run = found[(task.name, shape.key())]
        variant = KernelVariant.model_validate(run["best_variant"])
        default = task.default_variant()
        # force=True: the build cache does not hash handwritten.hpp.
        handwritten = CxxBuilder(extra_flags=HANDWRITTEN_FLAGS).build(task, default, force=True)
        binaries = {
            "default": _built(CxxBuilder().build(task, default), "default"),
            "best_found": _built(CxxBuilder().build(task, variant), "best found"),
            "handwritten": _built(handwritten, "hand-written"),
        }
        checker = CorrectnessChecker(task)
        for label, binary in binaries.items():
            check = checker.check(shape, binary)
            if not check.passed:
                raise RuntimeError(f"{task.name}/{shape_name} {label}: {check.message}")
        input_dir, _ = checker.ensure_inputs(shape, binaries["default"])

        times: dict[str, list[float]] = {label: [] for label in [*binaries, "library"]}
        library_name = ""
        for _ in range(ROUNDS):
            for label, binary in binaries.items():
                times[label].append(runner.run(binary, shape).ms_median)
            library = library_reference(task, shape, input_dir)
            if library is None:
                raise RuntimeError(f"no library equivalent for {task.name}")
            library_name = library["name"]
            times["library"].append(library["ms_median"])
        ms = {label: float(np.median(values)) for label, values in times.items()}
        row = {
            "task": task.name,
            "shape": shape_name,
            "best_strategy": run["strategy"],
            "best_variant": run["best_variant"],
            "library_name": library_name,
            "ms": ms,
            "ms_rounds": times,
            "best_vs_default": ms["default"] / ms["best_found"],
            "best_vs_handwritten": ms["handwritten"] / ms["best_found"],
            "best_vs_library": ms["library"] / ms["best_found"],
        }
        rows.append(row)
        print(
            f"{task.name:18s} {shape_name:5s} "
            + " ".join(f"{label}={value:.4g}ms" for label, value in ms.items())
            + f" best/handwritten={row['best_vs_handwritten']:.2f}x"
            + f" best/library={row['best_vs_library']:.2f}x",
            flush=True,
        )
    payload = {
        "rounds": ROUNDS,
        "handwritten_flags": ["-O3", *HANDWRITTEN_FLAGS],
        "numpy": np.__version__,
        "rows": rows,
        "geomean": {
            key: geomean(row[key] for row in rows)
            for key in ("best_vs_default", "best_vs_handwritten", "best_vs_library")
        },
        "wins_vs_handwritten": sum(row["best_vs_handwritten"] > 1.0 for row in rows),
        "wins_vs_library": sum(row["best_vs_library"] > 1.0 for row in rows),
    }
    return write_experiment("exp05_speedup_context", payload, [], [])


if __name__ == "__main__":
    print(json.dumps(main()["geomean"], indent=2))
