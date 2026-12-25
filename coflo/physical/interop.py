"""Dr.Jit / torch exchange and random streams for packet transport."""

import drjit as dr
import mitsuba as mi
import torch

from . import recording


def _taken_over_with(general):
    """drjit.detail.array_from_dlpack (a torch tensor as a Dr.Jit array, without a copy) for flat arrays. The function of
    Dr.Jit 0.4 leaves a reference cycle that holds the array: the torch memory stays in use until Python's collector
    happens to run (in the Playground's near room up to 1.2 GB of an old state after a build, WL148). The array made here
    is held by nobody else. Every other case goes to ``general``, Dr.Jit's own function."""
    def array_from_dlpack(t, capsule):
        d = dr.detail.from_dlpack(capsule)
        flat = not t.IsTensor and t.Depth == 1 and len(d["shape"]) == 1 and d["strides"] is not None
        if not flat or (d["strides"][0] != 1 and d["shape"][0] != 1) or d["dtype"] != t.Type or not t.IsCUDA or d["device_type"] != 2:
            return general(t, capsule)
        d["consume"](capsule)
        return t.map_(d["data"], d["shape"][0], d["release"])
    array_from_dlpack.general = general
    return array_from_dlpack


def install(on=True):
    """Put it in place (on=False: Dr.Jit's own again). Returns whether this Dr.Jit has the place for it (1.x does not)."""
    now = getattr(dr.detail, "array_from_dlpack", None)
    if now is None or not hasattr(dr.detail, "from_dlpack"):
        return False
    now = getattr(now, "general", now)
    dr.detail.array_from_dlpack = _taken_over_with(now) if on else now
    return True


recording.install()
install()


def to_torch3(v):
    return torch.stack([v.x.torch(), v.y.torch(), v.z.torch()], -1).to(torch.float64)


def to_torch_rgb(c):
    return torch.stack([c[0].torch(), c[1].torch(), c[2].torch()], -1).to(torch.float64)


def to_dr3(t, kind=mi.Vector3f):
    t = t.to(torch.float32).contiguous()
    return kind(mi.Float(t[:, 0].contiguous()), mi.Float(t[:, 1].contiguous()), mi.Float(t[:, 2].contiguous()))


def array(kind, x):
    """A tensor as a flat Dr.Jit array. One number stays data: Dr.Jit would make it a constant of the kernel, another kernel
    for every value, and a loop that is known never to run stops it."""
    x = x.reshape(-1).contiguous()
    return kind(x) if x.numel() != 1 else dr.opaque(kind, x.item())


def release_device_memory():
    """Return freed device memory of both allocators: torch's caching allocator and Dr.Jit's malloc cache. Each keeps
    the buffers it freed and the other cannot reuse them, so across launches and record builds the two caches together
    outgrow the device and the driver pages to host memory (WL139 Phase C, 2026-12-20)."""
    torch.cuda.empty_cache()
    dr.flush_malloc_cache()


def make_room(wanted):
    """release_device_memory(), if the device has less than ``wanted`` bytes left. Memory that is given back is asked for
    again by the next build: done every time it took 40 ms of a build of 570 (Playground's near room, WL148)."""
    if torch.cuda.mem_get_info()[0] < wanted:
        release_device_memory()


def compact(mask):
    """Indices of true lanes, compacted in torch (Dr.Jit 0.4.6 stream compaction hangs on the RTX 5080 above
    about 16k lanes). The torch indices pass through Int32 because Dr.Jit does not convert torch int64."""
    mask = mi.Bool(mask)
    dr.eval(mask)
    index = torch.nonzero(mask.torch())[:, 0].to(torch.int32)
    return mi.UInt32(mi.Int32(index)) if len(index) else mi.UInt32()


def index_torch(u):
    return mi.Int32(u).torch().long() if dr.width(u) else torch.zeros(0, dtype=torch.long, device="cuda")


def bool_torch(b):
    return b.torch().bool() if dr.width(b) else torch.zeros(0, dtype=torch.bool, device="cuda")


def rng(count, seed):
    """PCG32 streams of the given width, decorrelated per lane by a TEA hash of (seed, lane)."""
    v0, v1 = mi.sample_tea_32(dr.opaque(mi.UInt32, seed & 0xffffffff), dr.arange(mi.UInt32, count))
    return mi.PCG32(size=count, initstate=mi.UInt64(v0) | (mi.UInt64(v1) << 32), initseq=mi.UInt64(v1))


def gather_all(keep, *values):
    return tuple(dr.gather(type(x), x, keep) for x in values)
