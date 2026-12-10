
"""NVRTC loader for the repository CUDA kernel; outputs are ordinary Torch tensors."""
import ctypes as ct
import os
from pathlib import Path

import torch

from block125a import HERE, NTEMPL

P=ct.c_void_p
I=ct.c_int
S=ct.c_size_t
U=ct.c_uint


def checked(lib,name,args,*values):
    call=getattr(lib,name)
    call.argtypes=args
    call.restype=I
    status=call(*values)
    if status:
        raise RuntimeError(f"{name} failed with status {status}")


class Kernel:
    def __init__(self):
        torch.empty(1,device="cuda")
        rt=Path(torch.__file__).parent/"lib"
        libs=[a for a in rt.glob("nvrtc64_*.dll") if ".alt." not in a.name]
        if len(libs)!=1:
            raise RuntimeError(f"Expected PyTorch's NVRTC, found {libs}")
        self.dll_directory=os.add_dll_directory(str(rt))
        nv=ct.CDLL(str(libs[0]))
        prog=P()
        code=(HERE/"gpu125a.cu").read_bytes()
        checked(nv,"nvrtcCreateProgram",[ct.POINTER(P),ct.c_char_p,ct.c_char_p,I,P,P],
                ct.byref(prog),code,b"gpu125a.cu",0,None,None)
        try:
            opt=(ct.c_char_p*2)(b"--gpu-architecture=compute_120",b"--std=c++14")
            nv.nvrtcCompileProgram.argtypes=[P,I,ct.POINTER(ct.c_char_p)]
            err=nv.nvrtcCompileProgram(prog,2,opt)
            if err:
                size=S()
                checked(nv,"nvrtcGetProgramLogSize",[P,ct.POINTER(S)],prog,ct.byref(size))
                msg=ct.create_string_buffer(size.value)
                checked(nv,"nvrtcGetProgramLog",[P,P],prog,msg)
                raise RuntimeError(msg.value.decode())
            count=S()
            checked(nv,"nvrtcGetPTXSize",[P,ct.POINTER(S)],prog,ct.byref(count))
            ptx=ct.create_string_buffer(count.value)
            checked(nv,"nvrtcGetPTX",[P,P],prog,ptx)
        finally:
            checked(nv,"nvrtcDestroyProgram",[ct.POINTER(P)],ct.byref(prog))
        self.driver=ct.WinDLL("nvcuda.dll")
        self.module=P()
        self.fun=P()
        checked(self.driver,"cuModuleLoadData",[ct.POINTER(P),P],ct.byref(self.module),ptx)
        checked(self.driver,"cuModuleGetFunction",[ct.POINTER(P),P,ct.c_char_p],
                ct.byref(self.fun),self.module,b"apply_blocks")

    def apply(self,p,bits,source):
        assert source.shape==(len(p.coeff),64,3)
        source=source.contiguous()
        out=torch.empty_like(source)
        tensors=(p.coeff,p.selector,bits,source,out)
        assert all(x.is_cuda and x.is_contiguous() for x in tensors)
        assert [x.dtype for x in tensors]==[torch.float32,torch.uint8,torch.uint16,torch.float32,torch.float32]
        values=[*(P(t.data_ptr()) for t in tensors),I(len(source)),I(NTEMPL),I(p.coeff.shape[-1]),I(p.mode=="smooth7")]
        args=(P*len(values))(*(ct.cast(ct.byref(x),P) for x in values))
        stream=P(torch.cuda.current_stream().cuda_stream)
        checked(self.driver,"cuLaunchKernel",[P,U,U,U,U,U,U,U,P,ct.POINTER(P),P],
                self.fun,(source.numel()+127)//128,1,1,128,1,1,0,stream,args,None)
        return out

