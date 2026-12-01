"""Lightweight Native CUDA C++ / PTX Backend via NVRTC + CUDA Driver API.

Enables EXAFORGE to compile and execute native CUDA C++ and inline PTX kernels
on any NVIDIA GPU (Blackwell sm_120, Hopper sm_90, B200 sm_100, Ada sm_89, etc.)
purely from Python packages (`nvidia-cuda-nvrtc-cu12` + `cuda-bindings`) with
zero dependency on a system `nvcc` installation.
"""

from __future__ import annotations

import ctypes
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from cuda.bindings import driver, nvrtc


def _check_nvrtc(err: Any, prog: Any | None = None, context: str = "NVRTC") -> None:
    if err == nvrtc.nvrtcResult.NVRTC_SUCCESS:
        return
    log_msg = ""
    if prog is not None:
        log_err, log_size = nvrtc.nvrtcGetProgramLogSize(prog)
        if log_err == nvrtc.nvrtcResult.NVRTC_SUCCESS and log_size > 1:
            buf = bytearray(log_size)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            log_msg = "\n" + buf.decode("utf-8", errors="replace").strip()
    raise RuntimeError(f"{context} failed with {err}{log_msg}")


def _check_driver(err: Any, context: str = "CUDA Driver") -> None:
    if err == driver.CUresult.CUDA_SUCCESS:
        return
    err2, name = driver.cuGetErrorName(err)
    err3, desc = driver.cuGetErrorString(err)
    name_s = name.decode() if err2 == driver.CUresult.CUDA_SUCCESS and name else str(err)
    desc_s = desc.decode() if err3 == driver.CUresult.CUDA_SUCCESS and desc else ""
    raise RuntimeError(f"{context} failed: {name_s} ({desc_s})")


def _discover_include_dirs() -> list[str]:
    dirs: list[str] = []
    for mod_name in ("nvidia.cuda_runtime", "nvidia.cuda_nvrtc"):
        try:
            mod = __import__(mod_name, fromlist=["__path__"])
            for p in getattr(mod, "__path__", []):
                inc = Path(p) / "include"
                if inc.is_dir():
                    dirs.append(str(inc))
        except ImportError:
            pass
    try:
        import triton

        triton_inc = Path(triton.__file__).resolve().parent / "backends" / "nvidia" / "include"
        if triton_inc.is_dir():
            dirs.append(str(triton_inc))
    except ImportError:
        pass
    # Deduplicate preserving order
    seen: set[str] = set()
    out: list[str] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            out.append(d)
    return out


def get_device_arch(device_index: int | None = None) -> tuple[int, int]:
    """Return (major, minor) compute capability for the active CUDA device."""
    idx = torch.cuda.current_device() if device_index is None else device_index
    return torch.cuda.get_device_capability(idx)


def _ensure_cuda_context() -> None:
    if not torch.cuda.is_initialized():
        torch.cuda.init()
    # Ensure a primary context is bound to the current thread
    err, ctx = driver.cuCtxGetCurrent()
    if err != driver.CUresult.CUDA_SUCCESS or int(ctx) == 0:
        _ = torch.empty(1, device="cuda")


class CudaFunction:
    """Thin, low-overhead handle for launching a compiled CUDA kernel on PyTorch's stream."""

    def __init__(self, func: Any, name: str, module_ref: Any) -> None:
        self._func = func
        self.name = name
        self._module_ref = module_ref  # Keep CUmodule alive as long as CudaFunction exists
        self._max_dyn_smem = 49152
        # Reusable ctypes arg-packing cache to eliminate per-launch heap allocations
        self._cached_sig: tuple[type, ...] | None = None
        self._c_vals: list[Any] | None = None
        self._c_ptrs: Any = None
        self._c_ptrs_addr: int = 0

    def _ensure_smem(self, smem_bytes: int) -> None:
        if smem_bytes > self._max_dyn_smem:
            err, = driver.cuFuncSetAttribute(
                self._func,
                driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem_bytes,
            )
            _check_driver(err, f"cuFuncSetAttribute({self.name}, smem={smem_bytes})")
            self._max_dyn_smem = smem_bytes

    def _prepare_arg_buffers(self, args: tuple[Any, ...] | list[Any]) -> tuple[list[Any], Any]:
        sig = tuple(type(a) for a in args)
        if sig == self._cached_sig and self._c_vals is not None:
            c_vals = self._c_vals
            for i, a in enumerate(args):
                t = sig[i]
                if t is torch.Tensor or issubclass(t, torch.Tensor):
                    c_vals[i].value = a.data_ptr()
                elif t is int:
                    c_vals[i].value = a
                elif t is float:
                    c_vals[i].value = a
                elif t is bool:
                    c_vals[i].value = int(a)
                else:
                    # ctypes._SimpleCData
                    c_vals[i].value = a.value
            return c_vals, self._c_ptrs

        n = len(args)
        c_vals = []
        c_ptrs = (ctypes.c_void_p * n)()
        for i, a in enumerate(args):
            if isinstance(a, torch.Tensor):
                v = ctypes.c_uint64(a.data_ptr())
            elif isinstance(a, ctypes._SimpleCData):
                v = type(a)(a.value)
            elif isinstance(a, bool):
                v = ctypes.c_int32(int(a))
            elif isinstance(a, int):
                v = ctypes.c_int32(a)
            elif isinstance(a, float):
                v = ctypes.c_float(a)
            else:
                raise TypeError(f"Unsupported CUDA kernel argument type at index {i}: {type(a).__name__}")
            c_vals.append(v)
            c_ptrs[i] = ctypes.addressof(v)

        self._cached_sig = sig
        self._c_vals = c_vals
        self._c_ptrs = c_ptrs
        return c_vals, c_ptrs

    def launch(
        self,
        grid: tuple[int, ...],
        block: tuple[int, ...],
        args: tuple[Any, ...] | list[Any],
        shared_mem_bytes: int = 0,
        stream: int | None = None,
    ) -> None:
        """Launch the kernel with Python scalars, ctypes scalars, or torch.Tensor arguments.

        Mapping for Python types:
          - `torch.Tensor` -> `uint64` device pointer (`tensor.data_ptr()`)
          - `int` -> `int32` (use `ctypes.c_int64` / `ctypes.c_uint64` explicitly for 64-bit ints)
          - `float` -> `float32` (use `ctypes.c_double` explicitly for FP64)
          - `ctypes._SimpleCData` -> passed directly by address
        """
        gx = grid[0]
        gy = grid[1] if len(grid) > 1 else 1
        gz = grid[2] if len(grid) > 2 else 1
        bx = block[0]
        by = block[1] if len(block) > 1 else 1
        bz = block[2] if len(block) > 2 else 1

        if shared_mem_bytes > self._max_dyn_smem:
            self._ensure_smem(shared_mem_bytes)

        _c_vals, c_ptrs = self._prepare_arg_buffers(args)

        cuda_stream = torch.cuda.current_stream().cuda_stream if stream is None else stream
        err, = driver.cuLaunchKernel(
            self._func,
            gx,
            gy,
            gz,
            bx,
            by,
            bz,
            shared_mem_bytes,
            cuda_stream,
            c_ptrs,
            0,
        )
        _check_driver(err, f"cuLaunchKernel({self.name})")

    def __call__(
        self,
        grid: tuple[int, ...],
        block: tuple[int, ...],
        *args: Any,
        shared_mem_bytes: int = 0,
        stream: int | None = None,
    ) -> None:
        self.launch(grid, block, args, shared_mem_bytes=shared_mem_bytes, stream=stream)


@dataclass
class CompiledCudaModule:
    """Loaded CUDA module exposing compiled `CudaFunction` entry points."""

    module: Any
    binary_bytes: bytes
    arch: str
    is_cubin: bool
    _functions: dict[str, CudaFunction]

    def get_function(self, name: str) -> CudaFunction:
        if name not in self._functions:
            err, fn = driver.cuModuleGetFunction(self.module, name.encode("utf-8"))
            _check_driver(err, f"cuModuleGetFunction({name})")
            self._functions[name] = CudaFunction(fn, name, self.module)
        return self._functions[name]


_MODULE_CACHE: dict[str, CompiledCudaModule] = {}


def compile_cuda_source(
    source: str,
    *,
    name: str = "exaforge_kernel.cu",
    fast_math: bool = False,
    maxrregcount: int | None = None,
    extra_flags: tuple[str, ...] = (),
    use_ptx: bool = False,
) -> CompiledCudaModule:
    """Compile CUDA C++ source via NVRTC and load it into the active CUDA context.

    Automatically targets the current GPU's compute capability (e.g., `sm_120` on
    RTX 5060 Blackwell, `sm_90` on H100, `sm_100` on B200) and caches the loaded
    module in-process by content hash.
    """
    _ensure_cuda_context()
    major, minor = get_device_arch()
    arch_prefix = "compute" if use_ptx else "sm"
    arch = f"{arch_prefix}_{major}{minor}"

    cache_key = hashlib.sha256(
        f"{arch}|{fast_math}|{maxrregcount}|{extra_flags}|{source}".encode("utf-8")
    ).hexdigest()
    if cache_key in _MODULE_CACHE:
        return _MODULE_CACHE[cache_key]

    inc_dirs = _discover_include_dirs()
    flags: list[str] = [
        f"--gpu-architecture={arch}",
        "--std=c++17",
    ]
    for d in inc_dirs:
        flags.append(f"-I{d}")
    if fast_math:
        flags.append("--use_fast_math")
    if maxrregcount is not None:
        flags.append(f"--maxrregcount={maxrregcount}")
    flags.extend(extra_flags)

    err, prog = nvrtc.nvrtcCreateProgram(source.encode("utf-8"), name.encode("utf-8"), 0, [], [])
    _check_nvrtc(err, None, "nvrtcCreateProgram")
    try:
        b_flags = [f.encode("utf-8") for f in flags]
        err, = nvrtc.nvrtcCompileProgram(prog, len(b_flags), b_flags)
        if err == nvrtc.nvrtcResult.NVRTC_ERROR_INVALID_OPTION and not use_ptx:
            # Fallback to virtual compute_XX PTX if direct sm_XX cubin is unsupported by NVRTC
            nvrtc.nvrtcDestroyProgram(prog)
            return compile_cuda_source(
                source,
                name=name,
                fast_math=fast_math,
                maxrregcount=maxrregcount,
                extra_flags=extra_flags,
                use_ptx=True,
            )
        _check_nvrtc(err, prog, f"nvrtcCompileProgram({name}, {arch})")

        if not use_ptx:
            err, size = nvrtc.nvrtcGetCUBINSize(prog)
            _check_nvrtc(err, prog, "nvrtcGetCUBINSize")
            buf = bytearray(size)
            err, = nvrtc.nvrtcGetCUBIN(prog, buf)
            _check_nvrtc(err, prog, "nvrtcGetCUBIN")
            binary = bytes(buf)
            is_cubin = True
        else:
            err, size = nvrtc.nvrtcGetPTXSize(prog)
            _check_nvrtc(err, prog, "nvrtcGetPTXSize")
            buf = bytearray(size)
            err, = nvrtc.nvrtcGetPTX(prog, buf)
            _check_nvrtc(err, prog, "nvrtcGetPTX")
            binary = bytes(buf)
            is_cubin = False
    finally:
        try:
            nvrtc.nvrtcDestroyProgram(prog)
        except Exception:
            pass

    err, mod = driver.cuModuleLoadData(binary)
    _check_driver(err, f"cuModuleLoadData({name})")

    compiled = CompiledCudaModule(
        module=mod,
        binary_bytes=binary,
        arch=arch,
        is_cubin=is_cubin,
        _functions={},
    )
    _MODULE_CACHE[cache_key] = compiled
    return compiled


def load_ptx_source(ptx_source: str, name: str = "exaforge_kernel.ptx") -> CompiledCudaModule:
    """Load raw PTX assembly directly via the CUDA Driver API."""
    _ensure_cuda_context()
    major, minor = get_device_arch()
    arch = f"ptx_sm_{major}{minor}"
    cache_key = hashlib.sha256(f"ptx|{arch}|{ptx_source}".encode("utf-8")).hexdigest()
    if cache_key in _MODULE_CACHE:
        return _MODULE_CACHE[cache_key]

    binary = ptx_source.encode("utf-8") + b"\x00"
    err, mod = driver.cuModuleLoadData(binary)
    _check_driver(err, f"cuModuleLoadData({name})")
    compiled = CompiledCudaModule(
        module=mod,
        binary_bytes=binary,
        arch=arch,
        is_cubin=False,
        _functions={},
    )
    _MODULE_CACHE[cache_key] = compiled
    return compiled
