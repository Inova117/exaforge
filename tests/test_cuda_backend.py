"""Unit tests for EXAFORGE native CUDA C++/PTX NVRTC backend and KernelBench suite registration."""

from __future__ import annotations

import torch

from exaforge.domains.gpu_kernels.benchmarks import (
    CORE_TASK_IDS,
    KERNELBENCH_TASK_IDS,
    TASKS,
)
from exaforge.domains.gpu_kernels.cuda_backend import compile_cuda_source, get_device_arch


def test_task_registry_completeness() -> None:
    assert len(CORE_TASK_IDS) == 5
    assert len(KERNELBENCH_TASK_IDS) == 10
    assert len(TASKS) == 15
    for tid in list(CORE_TASK_IDS) + list(KERNELBENCH_TASK_IDS):
        spec = TASKS[tid]
        assert len(spec.benchmark_shapes) == 3
        assert len(spec.hidden_shapes) == 3
        assert spec.atol > 0 and spec.rtol > 0


def test_nvrtc_compile_and_launch_fp16() -> None:
    if not torch.cuda.is_available():
        return
    major, minor = get_device_arch()
    assert major >= 7

    src = r"""
    #include <cuda_fp16.h>
    extern "C" __global__ void scale_add_fp16(
        const half* __restrict__ x,
        half* __restrict__ y,
        float scale,
        float bias,
        int n
    ) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            float v = __half2float(x[i]) * scale + bias;
            y[i] = __float2half(v);
        }
    }
    """
    mod = compile_cuda_source(src, name="unit_test_scale_add.cu")
    fn = mod.get_function("scale_add_fp16")

    n = 4099  # prime dynamic length
    x = torch.randn(n, dtype=torch.float16, device="cuda")
    y = torch.empty_like(x)
    fn(((n + 255) // 256,), (256,), x, y, 2.5, -1.25, n)
    torch.cuda.synchronize()

    ref = (x.float() * 2.5 - 1.25).to(torch.float16)
    assert torch.allclose(y, ref, atol=1e-2, rtol=1e-2)
