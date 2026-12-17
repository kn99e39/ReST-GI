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
    variant = space[fn.__name__]
    variant.__wl134c_source__ = source.splitlines()
    return variant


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


def staged_rays(origin, direction):
    # NumPy's transposed views leave every component contiguous for the existing Dr.Jit ray constructor.
    pack = torch.cat(((origin + 1e-4 * direction).float().T, direction.float().T), dim=0).cpu().numpy()
    return pack[:3].T, pack[3:].T


def staged_output(light, cls):
    rgb = np.array(W.dr.ravel(light, order="F"), dtype=np.float32).reshape(-1, 3)
    return rgb, np.array(cls, dtype=np.int32)


PACKED_WALK = replacement(BASE_WALK, (
    ("out = np.stack([np.array(L[c], np.float64) for c in range(3)], -1)\n    return out, np.array(cls, np.int64)",
     "return staged_output(L, cls)"),
), staged_output=staged_output)


def packed_walk(scene, ctx, origin, direction, seed):
    return PACKED_WALK(scene, ctx, origin, direction, seed)


def dispatch_room(*args, **kwargs):
    return CA.room_opt(*args, **kwargs)


CONT = replacement(BASE_CONT, (
    ("o_np = (o + 1e-4 * w).float().cpu().numpy(); w_np = w.float().cpu().numpy()   # 0.1 mm: float32 OptiX must not re-hit the (convex) source domain at grazing exits",
     "o_np, w_np = staged_rays(o, w)"),
    ("W.walk_pt86(ctx_dj.scene, ctx_dj.obj, o_np, w_np, seed_native + s)",
     "packed_walk(ctx_dj.scene, ctx_dj.obj, o_np, w_np, seed_native + s)"),
    ("torch.as_tensor(L, dtype=DT, device=DEV)", "torch.as_tensor(L, device=DEV).to(DT)"),
), packed_walk=packed_walk, staged_rays=staged_rays, room_opt=dispatch_room)


def packed_continuation(*args, **kwargs):
    return CONT(*args, **kwargs)


@contextmanager
def execution(arm):
    previous = (CA.smooth_chain, CA.camera_half, CA.continuation, CA.S.bin_index)
    try:
        if "B" in arm:
            CA.smooth_chain, CA.camera_half = indexed_chain, indexed_camera
        if "C" in arm:
            CA.continuation = packed_continuation
        if "D" in arm:
            from receiver_compile import compiled_address

            CA.S.bin_index = compiled_address
        yield
    finally:
        CA.smooth_chain, CA.camera_half, CA.continuation, CA.S.bin_index = previous


def annotate(stages):
    from receiver_compile import compiled_address

    stages.add(indexed_chain, "indexed_chain", {})
    stages.add(indexed_camera, "indexed_camera", {})
    stages.add(packed_continuation, "packed_continuation", {})
    stages.add(packed_walk, "packed_native_walk", {})
    stages.add(staged_rays, "packed_handoff_input", {})
    stages.add(staged_output, "packed_handoff_output", {})
    stages.add(compiled_address, "compiled_receiver_address", {})

    def generated(fn, identity, start, boundaries):
        source = fn.__wl134c_source__
        site = f"candidate.py-{identity}"
        markers = {1: (start, source[0])}
        for prefix, group in boundaries:
            line = next(i for i, txt in enumerate(source, 1) if txt.lstrip().startswith(prefix))
            markers[line] = (group, source[line - 1].strip())
        stages.lookup[fn.__code__] = (site, start, 1, markers)
        stages.inventory[site] = {n: {"phase": g, "statement": s} for n, (g, s) in markers.items()}

    generated(CHAIN, "indexed-smooth-chain", "camera_chain", (
        ("live = imp.max", "camera_active_mask"), ("selected = rows(live)", "camera_index_list"),
        ("Pc, D, sid, plen, imp = (x.index_select", "camera_compaction"),
        ("t2, f2 = dom.leave", "camera_interior_flight"), ("ok = torch.isfinite", "camera_valid_mask"),
        ("att = torch.exp", "camera_attenuation"), ("w_rf, _, w_tr", "camera_boundary_response"),
        ("ex.add(P2", "camera_exit_materialization")))
    generated(CAMERA, "indexed-camera-half", "camera_half", (
        ("cls, face, u, v, p, lidx =", "camera_first_hit"), ("selected = rows(cls", "camera_initial_index"),
        ("ex, tr, cl = smooth_chain", "camera_chain"), ("torch.cuda.synchronize()", "camera_chain_barrier"),
        ("P, w, tag, sid, plen, thr = ex.cat()", "camera_exit_materialization"),
        ("Le, Ln, opt, dg = continuation", "camera_continuation"), ("px = pixd[sid]", "camera_receiver_accumulation"),
        ("out = {'emit'", "camera_output_host")))
