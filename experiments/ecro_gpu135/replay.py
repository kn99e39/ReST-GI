"""NVRTC device-resident throughput replay for an ordered optical event tape."""

import ctypes as ct
from functools import lru_cache
import inspect
from pathlib import Path
import sys

import torch

from candidate import replacement

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_exec134b"))
from normal import check, compile_source, configure, kernel, PTR

compile_replay = replacement(compile_source, (('ROOT / "normal.cu"', 'ROOT / "replay.cu"'),), ROOT=HERE)
load_program = replacement(inspect.unwrap(kernel), (
    ('b"normal_input"', 'symbol'),
    ('def kernel(device):', 'def kernel(device, symbol):'),
), compile_source=compile_replay)


@lru_cache(maxsize=None)
def device_program(device):
    with torch.cuda.device(device):
        index = load_program(device, b"queue_index")
        driver = ct.WinDLL("nvcuda.dll")
        get = configure(driver, "cuModuleGetFunction", [ct.POINTER(PTR), PTR, ct.c_char_p])
        launch_kernel, _, module, compile_ms = index
        function = PTR()
        check(get(ct.byref(function), module, b"queue_replay"), "CUDA queue-replay symbol lookup")
    return index, (launch_kernel, function, module, compile_ms)


def launch(program, stream, count, tensors, *scalars):
    submit, function, _, _ = program
    values = [PTR(t.data_ptr()) for t in tensors]
    values.extend(scalars)
    args = (PTR * len(values))(*(ct.addressof(x) for x in values))
    check(submit(function, (count + 127) // 128, 1, 1, 128, 1, 1, 0,
                 PTR(stream.cuda_stream), args, None), "WL135 queue launch")


class ResidentQueue:
    """Per-frame, per-chunk state. Device modules survive query or scene edits."""

    def __init__(self, events, ends):
        size = ends[-1]
        if size > torch.iinfo(torch.int32).max:
            raise OverflowError("The admitted event tape exceeds the queue index width")
        sample = torch.cat([event.sample for event in events])
        self.device = sample.device
        self.count = ends[0]
        self.ends = ends
        index, self.program = device_program(self.device)
        offsets = torch.tensor(ends, dtype=torch.int64, device=self.device)
        self.attenuation = torch.cat([event.attenuation for event in events])
        self.slots = torch.full((len(ends), self.count), -1, device=self.device, dtype=torch.int32)
        self.index_bytes = self.slots.numel() * self.slots.element_size()
        launch(index, torch.cuda.current_stream(self.device), size, (sample, offsets, self.slots),
               ct.c_longlong(size), ct.c_longlong(self.count), ct.c_int(len(ends)))

    def __call__(self, events, weights, ends):
        result = weights.new_empty((ends[-1], 3))
        terminal = weights.new_empty((self.count, 3))
        launch(self.program, torch.cuda.current_stream(self.device), self.count,
               (self.slots, self.attenuation, weights, result, terminal),
               ct.c_longlong(self.count), ct.c_int(len(ends)))
        return result.split([len(x.sample) for x in events]), terminal.sum(0)
