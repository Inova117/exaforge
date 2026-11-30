"""Empirical GPU Roofline Profiler.

Measures true sustainable DRAM bandwidth (GB/s) and compute throughput (TFLOPs)
directly on the target silicon rather than trusting theoretical datasheet claims.
"""

from __future__ import annotations

import json
from pathlib import Path

from exaforge.core.types import HardwareProfile


def measure_hardware_profile(cache_path: Path | None = None, force: bool = False) -> HardwareProfile:
    """Profile GPU empirical bandwidth and FP16/TF32 TFLOPs with L2 cache flush."""
    if cache_path and cache_path.exists() and not force:
        return HardwareProfile.from_dict(json.loads(cache_path.read_text(encoding="utf-8")))

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available in this Python environment.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    props = torch.cuda.get_device_properties(0)
    device_name = props.name
    compute_cap = f"{props.major}.{props.minor}"
    vram_gb = round(props.total_memory / (1024**3), 2)

    # 1. Empirical DRAM Bandwidth via vectorized Triton STREAM copy sweep (512MB moved > L2)
    import triton
    import triton.language as tl

    @triton.jit
    def _stream_copy_vec4_kernel(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        val = tl.load(src_ptr + offs, mask=mask, cache_modifier=".cg")
        tl.store(dst_ptr + offs, val, mask=mask, cache_modifier=".cs")

    n_elems = 32 * 1024 * 1024  # 32M float32 = 128 MB src + 128 MB dst = 256 MB total (> L2)
    src = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    dst = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    src.normal_()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    bytes_moved = 2.0 * n_elems * 4.0  # read + write
    best_bw = 0.0

    for block, warps in ((512, 4), (1024, 4), (1024, 8), (2048, 8), (4096, 8)):
        grid = (triton.cdiv(n_elems, block),)
        for _ in range(5):
            _stream_copy_vec4_kernel[grid](src, dst, n_elems, BLOCK=block, num_warps=warps)
        torch.cuda.synchronize()

        iters = 25
        start_ev.record()
        for _ in range(iters):
            _stream_copy_vec4_kernel[grid](src, dst, n_elems, BLOCK=block, num_warps=warps)
        end_ev.record()
        torch.cuda.synchronize()
        avg_copy_s = (start_ev.elapsed_time(end_ev) / iters) / 1000.0
        bw = (bytes_moved / avg_copy_s) / 1e9
        best_bw = max(best_bw, bw)

    measured_bw_gb_s = round(best_bw, 2)
    del src, dst
    torch.cuda.empty_cache()

    # 2. Empirical FP16 Tensor Core TFLOPs (4096x4096x4096 GEMM)
    m = n = k = 4096
    a16 = torch.randn((m, k), dtype=torch.float16, device="cuda")
    b16 = torch.randn((k, n), dtype=torch.float16, device="cuda")
    for _ in range(10):
        _ = torch.mm(a16, b16)
    torch.cuda.synchronize()

    iters = 40
    start_ev.record()
    for _ in range(iters):
        _ = torch.mm(a16, b16)
    end_ev.record()
    torch.cuda.synchronize()
    avg_fp16_s = (start_ev.elapsed_time(end_ev) / iters) / 1000.0
    flops = 2.0 * m * n * k
    measured_fp16_tflops = round((flops / avg_fp16_s) / 1e12, 2)
    del a16, b16

    # 3. Empirical TF32 Tensor Core TFLOPs (4096x4096x4096 GEMM)
    a32 = torch.randn((m, k), dtype=torch.float32, device="cuda")
    b32 = torch.randn((k, n), dtype=torch.float32, device="cuda")
    for _ in range(10):
        _ = torch.mm(a32, b32)
    torch.cuda.synchronize()

    start_ev.record()
    for _ in range(iters):
        _ = torch.mm(a32, b32)
    end_ev.record()
    torch.cuda.synchronize()
    avg_tf32_s = (start_ev.elapsed_time(end_ev) / iters) / 1000.0
    measured_tf32_tflops = round((flops / avg_tf32_s) / 1e12, 2)
    del a32, b32
    torch.cuda.empty_cache()

    ridge_point_fp16 = round((measured_fp16_tflops * 1e12) / (measured_bw_gb_s * 1e9), 2)

    profile = HardwareProfile(
        device_name=device_name,
        compute_capability=compute_cap,
        vram_gb=vram_gb,
        measured_bw_gb_s=measured_bw_gb_s,
        measured_fp16_tflops=measured_fp16_tflops,
        measured_tf32_tflops=measured_tf32_tflops,
        ridge_point_fp16=ridge_point_fp16,
    )
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(profile.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return profile
