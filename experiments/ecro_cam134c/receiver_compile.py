"""One exact receiver-coordinate/address kernel with current layout metadata."""

import ctypes as ct
from functools import lru_cache
import inspect
from pathlib import Path
import sys

import torch

from candidate import CA, replacement

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_exec134b"))
from normal import check, compile_source, kernel

compile_receiver = replacement(compile_source, (('ROOT / "normal.cu"', 'ROOT / "receiver_address.cu"'),), ROOT=HERE)
load_receiver = replacement(inspect.unwrap(kernel), (
    ('b"normal_input"', 'b"receiver_address"'),
), compile_source=compile_receiver)


@lru_cache(maxsize=None)
def layout(device, spec):
    return torch.tensor(spec, dtype=torch.int64, device=device)


def compiled_address(face, u, v):
    assert face.ndim == u.ndim == v.ndim == 1
    assert face.dtype == torch.int64 and u.dtype == v.dtype == torch.float64
    result = torch.empty(face.shape, device=face.device, dtype=torch.int64)
    n = face.numel()
    if not n:
        return result
    spec = tuple((int(w), int(h), int(off)) for (w, h), off in zip(CA.S.FACE_NB, CA.S.FACE_OFF))
    current = layout(face.device, spec)
    launch, function, _, _ = load_receiver(face.device)
    values = [ct.c_void_p(x.data_ptr()) for x in (face, u, v, current, result)]
    values.extend(ct.c_longlong(x) for x in (n, len(spec), face.stride(0), u.stride(0), v.stride(0)))
    values.append(ct.c_double(1.0 / CA.S.HB_R))
    params = (ct.c_void_p * len(values))(*(ct.addressof(x) for x in values))
    stream = torch.cuda.current_stream(face.device)
    check(launch(function, (n + 127) // 128, 1, 1, 128, 1, 1, 0,
                 ct.c_void_p(stream.cuda_stream), params, None), "receiver address launch")
    return result
