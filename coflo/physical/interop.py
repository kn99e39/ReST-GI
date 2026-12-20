"""Dr.Jit / torch exchange and random streams for packet transport."""

import drjit as dr
import mitsuba as mi
import torch


def to_torch3(v):
    return torch.stack([v.x.torch(), v.y.torch(), v.z.torch()], -1).to(torch.float64)


def to_torch_rgb(c):
    return torch.stack([c[0].torch(), c[1].torch(), c[2].torch()], -1).to(torch.float64)


def to_dr3(t, kind=mi.Vector3f):
    t = t.to(torch.float32).contiguous()
    return kind(mi.Float(t[:, 0].contiguous()), mi.Float(t[:, 1].contiguous()), mi.Float(t[:, 2].contiguous()))


def release_device_memory():
    """Return freed device memory of both allocators: torch's caching allocator and Dr.Jit's malloc cache. Each keeps
    the buffers it freed and the other cannot reuse them, so across launches and record builds the two caches together
    outgrow the device and the driver pages to host memory (WL139 Phase C, 2026-12-20)."""
    torch.cuda.empty_cache()
    dr.flush_malloc_cache()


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
