"""Exact-capacity device event scheduling for the original smooth camera tape."""

import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
import inspect
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_gpu135"))
from measure import CA, C, Resident, execution as retained_execution
from candidate import replacement
from replay import launch
from normal import PTR, check, compile_source, configure, kernel
import tape

BASE_DOMAIN = tape.RS.O.Domain
INDEX_LIMIT = torch.iinfo(torch.int32).max
LEAVE_MIN = 1e-7  # optics128.Domain.leave

compile_schedule = replacement(compile_source, (('ROOT / "normal.cu"', 'ROOT / "schedule.cu"'),), ROOT=HERE)
load_count = replacement(inspect.unwrap(kernel), (('b"normal_input"', 'b"count_events"'),), compile_source=compile_schedule)


@lru_cache(maxsize=None)
def program(device):
    with torch.cuda.device(device):
        count = load_count(device)
        submit, _, module, elapsed = count
        get = configure(ct.WinDLL("nvcuda.dll"), "cuModuleGetFunction", [ct.POINTER(PTR), PTR, ct.c_char_p])
        emit = PTR()
        check(get(ct.byref(emit), module, b"emit_events"), "CUDA emit-events symbol lookup")
    return count, (submit, emit, module, elapsed)


class CapacityError(RuntimeError):
    """The queue allocation would exceed its documented integer range or test limit."""


def descriptor(dom):
    """Bind current constraint data through the known boundary backends."""
    lens = getattr(sys.modules.get("geom130b"), "LensDomain", None)
    if type(dom) is BASE_DOMAIN:
        rows = [torch.cat((axis, axis.new_tensor((b, k == "ball")))) for k, axis, b in dom.cons]
        return torch.stack(rows), 0
    if type(dom) is lens:
        # The historical rim uses the plane matrix directly, not normalized cons copies.
        balls = [torch.cat((center, center.new_tensor((radius, 1)))) for center, radius in dom.balls]
        planes = torch.cat((dom.A, dom.b[:, None], torch.zeros_like(dom.b[:, None])), dim=1)
        return torch.cat((torch.stack(balls), planes), dim=0), 1
    return None


@dataclass
class Scheduled:
    events: list
    reverse_entry: torch.Tensor
    faces: torch.Tensor
    counts: list
    bytes_dynamic: int
    descriptor_bytes: int
    readback_bytes: int


def geometry_stage(dom, origin, direction, order_limit, stop, binding, capacity=INDEX_LIMIT):
    """Count, scan in stable lane order, then emit without resampling or clipping."""
    lanes = len(origin)
    if lanes * (order_limit + 1) > INDEX_LIMIT:
        raise CapacityError("Worst-case event count exceeds checked int32 rank range")
    if origin.ndim != 2 or origin.shape != direction.shape or origin.shape[1] != 3:
        raise ValueError("The original boundary query takes two N×3 arrays")
    if origin.dtype != torch.float64 or direction.dtype != torch.float64:
        raise ValueError("The original optical state is FP64")
    if lanes == 0:
        return Scheduled([], origin, origin.new_empty((0,), dtype=torch.int32), [], 0, 0, 0)
    params, fused = binding
    origin, direction = origin.contiguous(), direction.contiguous()
    device = origin.device
    stream = torch.cuda.current_stream(device)
    count, emit = program(device)
    inputs = (origin, direction, params, dom.sigma_a)
    scalars = (ct.c_longlong(lanes), ct.c_int(len(params)), ct.c_int(fused), ct.c_int(order_limit), ct.c_double(dom.ior),
               ct.c_double(tape.RS.O.EPS), ct.c_double(LEAVE_MIN), ct.c_double(stop))
    counts = torch.empty(lanes, dtype=torch.int32, device=device)
    attempted = torch.empty_like(counts)
    launch(count, stream, lanes, (*inputs, counts, attempted), *scalars)
    orders = torch.arange(order_limit + 1, dtype=torch.int32, device=device)
    ranks = torch.cumsum(orders[:, None] < counts[None, :], 1, dtype=torch.int32)
    sizes = ranks[:, -1].contiguous()
    ends = sizes.cumsum(0, dtype=torch.int32)
    layout = torch.cat((sizes, attempted.max().reshape(1))).cpu().tolist()
    if layout[0] != lanes:
        raise ValueError("The current device query rejected a classified optical entry")
    groups = layout[:-1][:layout[-1]]
    total = sum(groups)
    if total > capacity:
        raise CapacityError(f"{total} optical events exceed capacity {capacity}")
    data = origin.new_empty((total, 16))
    sample = torch.empty(total, dtype=torch.int64, device=device)
    face = torch.empty(total, dtype=torch.int32, device=device)
    entry = torch.empty_like(origin)
    launch(emit, stream, lanes, (*inputs, ranks, ends, counts, data, sample, face, entry), *scalars, ct.c_longlong(total))
    events = [tape.Event(block[:, :3], block[:, 3:6], sid, block[:, 15], block[:, 9:12], block[:, 6:9], block[:, 12:15])
              for block, sid in zip(data.split(groups), sample.split(groups))]
    reverse_entry = tape.reverse_incidence(entry, events[0].normal, True, dom.ior)
    allocation = (data.numel() * data.element_size() + ranks.numel() * ranks.element_size()
                  + sample.numel() * sample.element_size() + face.numel() * face.element_size()
                  + entry.numel() * entry.element_size())
    return Scheduled(events, reverse_entry, face, groups, allocation, params.numel() * params.element_size(), len(layout) * 4)


class Scheduling:
    def __init__(self, records):
        self.original = tape.schedule
        self.records = records

    def __call__(self, dom, origin, direction, order_limit, stop):
        binding = descriptor(dom)
        if binding is None:
            self.records.append({"fallback": "unbound boundary backend", "lanes": len(origin)})
            return self.original(dom, origin, direction, order_limit, stop)
        try:
            result = geometry_stage(dom, origin, direction, order_limit, stop, binding)
        except CapacityError as fault:
            self.records.append({"fallback": str(fault), "lanes": len(origin)})
            return self.original(dom, origin, direction, order_limit, stop)
        self.records.append({"lanes": len(origin), "groups": result.counts, "schedule_device_launches": 2,
                             "layout_readbacks": 1, "readback_bytes": result.readback_bytes,
                             "schedule_buffer_bytes": result.bytes_dynamic, "descriptor_bytes": result.descriptor_bytes})
        return result.events, result.reverse_entry
