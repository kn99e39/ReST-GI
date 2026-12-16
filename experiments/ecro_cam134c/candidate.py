"""Local variants of the retained camera call graph, each excluding unrelated changes."""

from contextlib import contextmanager
import inspect
import textwrap

import numpy as np
import torch

from measure_camera import CA, W, O

BASE_CHAIN = CA.smooth_chain
BASE_CAMERA = CA.camera_half
BASE_CONT = CA.continuation
BASE_WALK = W.walk_pt86
BASE_ROOM = CA.room_opt
BASE_READOUT = CA.opt_readout_ml
BASE_BIN = CA.S.bin_index


def replacement(fn, changes, **overrides):
    """Clone bounded original statements into a process-local namespace."""
    source = textwrap.dedent(inspect.getsource(fn))
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError(f"Expected one original statement in {fn.__name__}: {old}")
        source = source.replace(old, new)
    space = {**fn.__globals__, **overrides}
    exec(compile(source, f"<WL134C {fn.__name__}>", "exec"), space)
    return space[fn.__name__]


def rows(mask):
    return torch.nonzero(mask, as_tuple=False).flatten()


CHAIN = replacement(BASE_CHAIN, (
    ("if not bool(live.any()):\n            break\n        Pc, D, sid, plen, imp = Pc[live], D[live], sid[live], plen[live], imp[live]\n        thr = {a: v[live] for a, v in thr.items()}",
     "selected = rows(live)\n        if not selected.numel():\n            break\n        Pc, D, sid, plen, imp = (x.index_select(0, selected) for x in (Pc, D, sid, plen, imp))\n        thr = {a: v.index_select(0, selected) for a, v in thr.items()}"),
    ("Pc, D, sid, plen, imp, t2, f2 = Pc[ok], D[ok], sid[ok], plen[ok], imp[ok], t2[ok], f2[ok]\n            thr = {a: v[ok] for a, v in thr.items()}",
     "selected = rows(ok)\n            Pc, D, sid, plen, imp, t2, f2 = (x.index_select(0, selected) for x in (Pc, D, sid, plen, imp, t2, f2))\n            thr = {a: v.index_select(0, selected) for a, v in thr.items()}"),
), rows=rows)


def indexed_chain(pl, responses, origin, direction, *args, **kw):
    return CHAIN(pl, responses, origin, direction, *args, **kw)


def dispatch_continuation(*args, **kwargs):
    return CA.continuation(*args, **kwargs)


def dispatch_chain(*args, **kwargs):
    return CA.smooth_chain(*args, **kwargs)


CAMERA = replacement(BASE_CAMERA, (
    ("dm = cls == 0\n        if not bool(dm.any()):\n            continue\n        ol = pl.rigid.to_local_p(o[dm]); dl = pl.rigid.to_local_d(d[dm]); pixd = pix[dm]",
     "selected = rows(cls == 0)\n        if not selected.numel():\n            continue\n        ol = pl.rigid.to_local_p(o.index_select(0, selected))\n        dl = pl.rigid.to_local_d(d.index_select(0, selected))\n        pixd = pix.index_select(0, selected)"),
), rows=rows, smooth_chain=dispatch_chain, continuation=dispatch_continuation)


def indexed_camera(*args, **kwargs):
    return CAMERA(*args, **kwargs)


def native_ray_from_cuda(origin, direction):
    # One owning contiguous SoA buffer per input is retained by the caller through both fences.
    torch.cuda.current_stream(origin.device).synchronize()
    return W.mi.Ray3f(W.mi.Point3f(*(W.F(origin[i]) for i in range(3))),
                     W.mi.Vector3f(*(W.F(direction[i]) for i in range(3))))


def cuda_result(light, cls):
    W.dr.eval(light, cls)
    W.dr.sync_thread()
    owned = [torch.from_dlpack(light[i]) for i in range(3)]
    cls_owner = torch.from_dlpack(cls)
    rgb = torch.stack(owned, dim=-1).to(torch.float64)
    labels = cls_owner.to(torch.int64)
    # Retain Dr.Jit owners until Torch has consumed the imported views.
    torch.cuda.current_stream(rgb.device).synchronize()
    return rgb, labels


DEVICE_WALK = replacement(BASE_WALK, (
    ("n = o.shape[0]", "n = o.shape[1]"),
    ("ray = mi.Ray3f(mi.Point3f(*[F(np.ascontiguousarray(o[:, i], np.float32)) for i in range(3)]),\n                   mi.Vector3f(*[F(np.ascontiguousarray(d[:, i], np.float32)) for i in range(3)]))",
     "ray = native_ray_from_cuda(o, d)"),
    ("out = np.stack([np.array(L[c], np.float64) for c in range(3)], -1)\n    return out, np.array(cls, np.int64)",
     "return cuda_result(L, cls)"),
), native_ray_from_cuda=native_ray_from_cuda, cuda_result=cuda_result)


def device_walk(scene, ctx, origin, direction, seed):
    return DEVICE_WALK(scene, ctx, origin, direction, seed)


def dispatch_room(*args, **kwargs):
    return CA.room_opt(*args, **kwargs)


CONT = replacement(BASE_CONT, (
    ("o_np = (o + 1e-4 * w).float().cpu().numpy(); w_np = w.float().cpu().numpy()   # 0.1 mm: float32 OptiX must not re-hit the (convex) source domain at grazing exits",
     "o_np = (o + 1e-4 * w).float().T.contiguous()\n        w_np = w.float().T.contiguous()"),
    ("W.walk_pt86(ctx_dj.scene, ctx_dj.obj, o_np, w_np, seed_native + s)",
     "device_walk(ctx_dj.scene, ctx_dj.obj, o_np, w_np, seed_native + s)"),
), device_walk=device_walk, room_opt=dispatch_room)


def cuda_continuation(*args, **kwargs):
    return CONT(*args, **kwargs)


@contextmanager
def execution(arm):
    previous = (CA.smooth_chain, CA.camera_half, CA.continuation)
    try:
        if "B" in arm:
            CA.smooth_chain, CA.camera_half = indexed_chain, indexed_camera
        if "C" in arm:
            CA.continuation = cuda_continuation
        yield
    finally:
        CA.smooth_chain, CA.camera_half, CA.continuation = previous


def annotate(stages):
    stages.add(indexed_chain, "indexed_chain", {})
    stages.add(indexed_camera, "indexed_camera", {})
    stages.add(cuda_continuation, "cuda_continuation", {})
    stages.add(device_walk, "device_walk", {})
    stages.add(native_ray_from_cuda, "cuda_handoff_input", {})
    stages.add(cuda_result, "cuda_handoff_output", {})
