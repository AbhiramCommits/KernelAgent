"""exp07: language models against the other strategies, with the same 8 timed variants each.

    export OPENAI_BASE_URL=... OPENAI_API_KEY=...       # any server with OpenAI's chat format
    export KA_EXP_MODELS="name=input_price/output_price,..."   # dollars per million tokens
    python -m experiments.exp07_llm

``KA_EXP_PROBLEMS=task:shape,...`` limits the problems and ``KA_EXP_OUT`` names the result file.
Strategies take turns on each problem, so slow drift of the machine hits all of them.
Every run's winner is timed again three times, and only that second number is reported.
"""

from __future__ import annotations

import os
from typing import Any

from kernelagent import config
from kernelagent.agent.loop import run_search
from kernelagent.agent.proposer import LLMProposer
from kernelagent.eval.harness import all_tasks, geomean, problem_index
from kernelagent.types import SearchRun, Trial

from .common import RESULTS, search_record, write_experiment

BASELINES = ("random", "evolution", "guided")


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Averages over runs, not over each problem's luckiest seed."""
    speedups = [row["confirmed_speedup"] or 1.0 for row in rows]  # no valid winner: keep the default
    solved = sum(value >= config.SPEEDUP_SOLVE_THRESHOLD for value in speedups)
    variants = [row["distinct_variants"] for row in rows]
    out: dict[str, Any] = {
        "runs": len(rows),
        "solve_rate": solved / len(rows),
        "geomean_speedup": geomean(speedups),
        "trials_to_best_mean": _mean([r["trials_to_best"] for r in rows if r["trials_to_best"]]),
        "distinct_variants_mean": _mean(variants),
        "trials_mean": _mean([row["trials"] for row in rows]),
    }
    if rows[0].get("dollars") is not None:
        dollars = sum(row["dollars"] for row in rows)
        out |= {
            "input_tokens": sum(row["input_tokens"] for row in rows),
            "output_tokens": sum(row["output_tokens"] for row in rows),
            "dollars": dollars,
            "dollars_per_solved_run": dollars / solved if solved else None,
        }
    return out


def main() -> dict[str, Any]:
    budget = int(os.environ.get("KA_EXP_BUDGET", "8"))
    seeds = [int(part) for part in os.environ.get("KA_EXP_SEEDS", "0,1,2").split(",")]
    wanted = {item for item in os.environ.get("KA_EXP_PROBLEMS", "").split(",") if item}
    out = os.environ.get("KA_EXP_OUT", "exp07_llm")
    prices: dict[str, tuple[float, float]] = {}
    for entry in os.environ["KA_EXP_MODELS"].split(","):
        model, _, price = entry.partition("=")
        cost_in, _, cost_out = price.partition("/")
        prices[model] = (float(cost_in), float(cost_out))
    problems = [
        (task, shape_name)
        for task, shape_name, _shape in problem_index(all_tasks())
        if not wanted or f"{task.name}:{shape_name}" in wanted
    ]
    logs = {model: RESULTS / "transcripts" / f"{out}_{model.split('/')[-1]}.jsonl" for model in prices}
    for log in logs.values():
        log.unlink(missing_ok=True)

    runs: list[SearchRun] = []
    trials: list[Trial] = []
    rows: list[dict[str, Any]] = []
    for task, shape_name in problems:
        for seed in seeds:
            for strategy in (*BASELINES, *prices):
                proposer = None
                if strategy in prices:
                    proposer = LLMProposer(
                        seed=seed, provider="openai", model=strategy, transcript_log=logs[strategy]
                    )
                    proposer.name = strategy
                run = run_search(
                    task=task.name,
                    shape=shape_name,
                    strategy=strategy,
                    budget=budget,
                    seed=seed,
                    proposer=proposer,
                    confirm=True,
                )
                row = search_record(run) | {
                    "shape_name": shape_name,
                    "distinct_variants": len({trial.variant.key() for trial in run.trials}),
                }
                if proposer is not None:
                    cost_in, cost_out = prices[strategy]
                    row["input_tokens"] = proposer.input_tokens
                    row["output_tokens"] = proposer.output_tokens
                    row["dollars"] = (
                        proposer.input_tokens * cost_in + proposer.output_tokens * cost_out
                    ) / 1e6
                runs.append(run)
                trials.extend(run.trials)
                rows.append(row)
                print(
                    f"{task.name:16s} {shape_name:5s} seed={seed} {strategy:32s} "
                    f"trials={row['trials']} distinct={row['distinct_variants']} "
                    f"confirmed={row['confirmed_speedup'] or 0:.3f} ${row.get('dollars', 0):.4f}",
                    flush=True,
                )

    payload = {
        "budget": budget,
        "seeds": seeds,
        "problems": len(problems),
        "prices_per_million_tokens": {m: {"input": a, "output": b} for m, (a, b) in prices.items()},
        "strategies": {
            name: summarise([row for row in rows if row["strategy"] == name])
            for name in (*BASELINES, *prices)
        },
        "runs": rows,
    }
    write_experiment(out, payload, trials, runs)
    return payload


if __name__ == "__main__":
    for name, entry in main()["strategies"].items():
        print(name, entry)
