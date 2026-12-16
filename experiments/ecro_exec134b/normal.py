"""Bounded NVRTC fusion for the source-measured per-order normal input path."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
from time import perf_counter

import torch

from runtime import O

ROOT = Path(__file__).resolve().parent
PTR = ct.c_void_p
UINT = ct.c_uint


def configure(lib, name, args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = ct.c_int
    return fn


def check(result, action):
    if result != 0:
        raise RuntimeError(f"{action} failed with {result}")


def compile_source(device):
    cuda = Path(os.environ.get("CUDA_PATH_V12_8", "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8")) / "bin"
    src = (ROOT / "normal.cu").read_bytes()
    with os.add_dll_directory(str(cuda)):
        dll = ct.WinDLL(str(cuda / "nvrtc64_120_0.dll"))
        create = configure(dll, "nvrtcCreateProgram", [ct.POINTER(PTR), ct.c_char_p, ct.c_char_p, ct.c_int, PTR, PTR])
        build = configure(dll, "nvrtcCompileProgram", [PTR, ct.c_int, ct.POINTER(ct.c_char_p)])
        ptx_size = configure(dll, "nvrtcGetPTXSize", [PTR, ct.POINTER(ct.c_size_t)])
        get_ptx = configure(dll, "nvrtcGetPTX", [PTR, PTR])
        log_size = configure(dll, "nvrtcGetProgramLogSize", [PTR, ct.POINTER(ct.c_size_t)])
        get_log = configure(dll, "nvrtcGetProgramLog", [PTR, PTR])
        destroy = configure(dll, "nvrtcDestroyProgram", [ct.POINTER(PTR)])
        program = PTR()
        major, minor = torch.cuda.get_device_capability(device)
        options = (ct.c_char_p * 2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--fmad=false")
        check(create(ct.byref(program), src, b"normal.cu", 0, None, None), "NVRTC program creation")
        try:
            status = build(program, len(options), options)
            n = ct.c_size_t()
            if status:
                check(log_size(program, ct.byref(n)), "NVRTC log size")
                log = ct.create_string_buffer(n.value)
                check(get_log(program, log), "NVRTC diagnostic log")
                raise RuntimeError(log.value.decode(errors="replace"))
            check(ptx_size(program, ct.byref(n)), "NVRTC PTX size")
            ptx = ct.create_string_buffer(n.value)
            check(get_ptx(program, ptx), "NVRTC PTX retrieval")
            return ptx
        finally:
            check(destroy(ct.byref(program)), "NVRTC program release")


@lru_cache(maxsize=None)
def kernel(device):
    start = perf_counter()
    ptx = compile_source(device)
    driver = ct.WinDLL("nvcuda.dll")
    module = PTR()
    function = PTR()
    load = configure(driver, "cuModuleLoadData", [ct.POINTER(PTR), PTR])
    get = configure(driver, "cuModuleGetFunction", [ct.POINTER(PTR), PTR, ct.c_char_p])
    launch = configure(driver, "cuLaunchKernel", [PTR, UINT, UINT, UINT, UINT, UINT, UINT, UINT, PTR, PTR, PTR])
    check(load(ct.byref(module), ptx), "CUDA module load")
    check(get(ct.byref(function), module, b"normal_input"), "CUDA normal-input symbol lookup")
    return launch, function, module, (perf_counter() - start) * 1000


class FusedNormal:
    """Apply the existing geometry descriptor without a host face-presence branch."""

    def __init__(self, boundary):
        self.boundary = boundary
        device = boundary.parameters.device
        with torch.cuda.device(device):
            self.launch, self.function, self.module, self.compile_ms = kernel(device)

    def __call__(self, position, face):
        output = torch.empty_like(position, memory_format=torch.contiguous_format)
        count = len(position)
        if count:
            meta = self.boundary.metadata
            param = self.boundary.parameters
            if position.dtype != torch.float64 or face.dtype != torch.int64:
                raise TypeError("The frozen normal-input precision and face types are FP64 and int64.")
            packed = [PTR(t.data_ptr()) for t in (position, face, meta, param, output)]
            spans = (count, len(meta), *position.stride(), face.stride(0), meta.stride(0), param.stride(0))
            packed.extend(ct.c_longlong(x) for x in spans)
            args = (PTR * len(packed))(*(ct.addressof(x) for x in packed))
            stream = torch.cuda.current_stream(position.device)
            check(self.launch(self.function, (count + 127) // 128, 1, 1, 128, 1, 1, 0,
                              PTR(stream.cuda_stream), args, None), "CUDA normal-input launch")
        return O.K.O.normalize(output)
