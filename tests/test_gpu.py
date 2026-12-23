"""Optional-backend tests.

Tests marked ``gpu`` need a CUDA device with nvcc or Triton and are skipped
elsewhere. The rest check the same code paths on a machine without a GPU.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from kernelagent.agent.loop import run_search
from kernelagent.agent.proposer import make_proposer
from kernelagent.eval.harness import check_variant
from kernelagent.tasks.registry import enumerate_variants, load_gpu_tasks, load_tasks
from kernelagent.tools.gpu import CudaBuilder, CudaTaskBuilder, TritonBuilder
from kernelagent.types import KernelVariant

GPU_TASKS = load_gpu_tasks()


def test_cuda_builder_reports_unavailable_or_builds() -> None:
    if CudaBuilder.is_available():
        pytest.skip("nvcc present; covered by the gpu-marked tests")
    builder = CudaBuilder()
    result = builder.build("does-not-exist.cu")
    assert not result.ok
    assert "not available" in (result.error or "")


def test_triton_builder_reports_unavailable_or_compiles() -> None:
    if TritonBuilder.is_available():
        pytest.skip("Triton+CUDA present; covered by the gpu-marked tests")
    builder = TritonBuilder()
    result = builder.build(KernelVariant(knobs={"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}))
    assert not result.ok
    assert "not available" in (result.error or "")


def test_gpu_tasks_stay_out_of_the_cpu_suite() -> None:
    assert GPU_TASKS
    assert not set(GPU_TASKS) & set(load_tasks())
    assert {task.device for task in GPU_TASKS.values()} == {"cuda"}


@pytest.mark.parametrize("strategy", ["random", "greedy", "mutation", "evolution"])
def test_proposers_never_send_host_flags_to_cuda_tasks(strategy: str) -> None:
    task = GPU_TASKS["sgemm_cuda"]
    shape = task.shapes["small"]
    proposer = make_proposer(strategy, seed=0)
    for _ in range(40):
        for variant in proposer.propose(task, shape, [], "missed=0"):
            assert variant.cflags == []


def test_cuda_task_builder_rejects_flags() -> None:
    task = GPU_TASKS["sgemm_cuda"]
    variant = KernelVariant(knobs=dict(task.default_knobs), cflags=["-march=native"])
    result = CudaTaskBuilder().build(task, variant)
    assert not result.ok
    assert "not allowed" in (result.error or "")


@pytest.mark.gpu
@pytest.mark.parametrize("task_name", sorted(GPU_TASKS))
def test_every_cuda_variant_matches_the_reference(task_name: str) -> None:
    if not CudaBuilder.is_available():
        pytest.skip("nvcc not available")
    task = GPU_TASKS[task_name]
    variants = enumerate_variants(task)
    # Compile in parallel first; check_variant then finds every build in the cache.
    with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
        list(pool.map(lambda variant: CudaTaskBuilder().build(task, variant), variants))
    for variant in variants:
        trial = check_variant(task_name, "small", variant)
        assert trial.check is not None and trial.check.passed, f"{variant.key()}: {trial.error}"


@pytest.mark.gpu
def test_search_runs_end_to_end_on_a_cuda_task() -> None:
    if not CudaBuilder.is_available():
        pytest.skip("nvcc not available")
    run = run_search("sgemm_cuda", "small", strategy="greedy", budget=4)
    assert run.best is not None and run.best.speedup is not None
    assert all(trial.build.diagnostics["registers"] > 0 for trial in run.trials)


@pytest.mark.gpu
def test_cuda_builder_compiles_real_kernel(tmp_path) -> None:
    if not CudaBuilder.is_available():
        pytest.skip("nvcc not available")
    source = tmp_path / "add.cu"
    source.write_text(
        """
__global__ void add(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}
int main() { return 0; }
"""
    )
    result = CudaBuilder().build(source, {"BLOCK": 256})
    assert result.ok, result.raw_stderr
    assert result.diagnostics["registers"] > 0


@pytest.mark.gpu
def test_triton_builder_compiles_and_benchmarks() -> None:
    if not TritonBuilder.is_available():
        pytest.skip("Triton/CUDA not available")
    result = TritonBuilder().build(
        KernelVariant(knobs={"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "NUM_WARPS": 4})
    )
    assert result.ok, result.error
    assert result.diagnostics["gpu_ms_median"] > 0
