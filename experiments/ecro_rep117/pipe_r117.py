"""WL117 common renderer-to-reconstructor execution pipeline (experiment-local; a proposal for Main integration, not adopted).

    renderer  (current-runtime adapter: rtsss_r117.Runtime / rtlr3_r117.Runtime)   owns the transport state, its revision
              (geometry_rev, light_rev), the native frozen frame and the frozen guide / descriptor programs
    Pipeline  owns the optional reconstruction: lazily loaded checkpoints, CUDA-graph reconstructors per (arm, realization,
              resolution), and the guide / descriptor cache

Modes: RAW | U | G | T | D.
  RAW  native frame only: no checkpoint, graph, guide or descriptor is created or read, no extra synchronization; the returned TOTAL
       is the native estimator's E1 + E2 + HIGH.
  U    WL115 U (SCF-9 + material CT-AK) on the native LOW / HIGH; guides only.
  G / T / D   WL116 TCK (WL116A fused operator, GraphX) with edir / edir + R1 / edir + R1D descriptor fields.
Cache contract (dependency-keyed, never by buffer address):
  geometry guides (keys, SCF-9, normal, depth, valid fraction, material)   camera, geometry_rev
  edir field                                                                camera, geometry_rev, light_rev
  R1 / R1D field                                                            camera, geometry_rev, light_rev (transport revision)
  reconstruction graph                                                      arm, realization, resolution (weights fixed)
A camera key is the exact camera record (every value); one entry is kept per descriptor set (the latest), so a stale camera or
state can never be returned. Mode switches keep the native state; release() drops every reconstruction resource.
"""
import time

import torch

import common_r117 as C
import recon_r115 as RU
import recon_r116 as R6
import recon_r116a as RX

XN = {"RAW": None, "U": (), "G": ("edir",), "T": ("edir", "R1"), "D": ("edir", "R1D")}


def cam_key(cam):
    return repr(sorted((k, tuple(v) if isinstance(v, (list, tuple)) else v) for k, v in cam.items()))


class Pipeline:
    def __init__(self, renderer, scene):
        self.r, self.scene = renderer, scene
        self.mode, self.k = "RAW", 0
        self.nets, self.graphs = {}, {}
        self.cache = {}
        self.stats = {"guide_hits": 0, "guide_misses": 0, "graph_builds": 0}

    # ---------------------------------------------------------------- resources
    def _net(self, arm, k):
        sfx = "" if self.scene == "sss" else "_LR3"
        name = f"U{sfx}_r{k}" if arm == "U" else f"{arm}{sfx}_r{k}"
        if name not in self.nets:
            self.nets[name] = RU.load_am(C.C6A.MODELS115 / f"{name}.pt") if arm == "U" else R6.load_t(C.C6A.MODELS116 / f"{name}.pt")
        return name, self.nets[name]

    def _graph(self, arm, k, H, W):
        name, net = self._net(arm, k)
        key = (name, H, W)
        if key not in self.graphs:
            self.graphs[key] = RU.GraphU(net, H=H, W=W) if arm == "U" else RX.GraphX(net, H=H, W=W)
            self.stats["graph_builds"] += 1
        return self.graphs[key]

    def set_renderer(self, renderer):
        """another renderer (e.g. another resolution): the guide cache belongs to the renderer's camera / state and is dropped;
        checkpoints and graphs (keyed by arm, realization, resolution) are kept."""
        self.r = renderer
        self.cache.clear()

    def set_mode(self, mode, k=0):
        assert mode in XN
        self.mode, self.k = mode, k

    def release(self):
        self.graphs.clear()
        self.nets.clear()
        self.cache.clear()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    # ---------------------------------------------------------------- guides with the dependency-keyed cache
    def guides(self, cam, mode):
        xn = XN[mode]
        geo_only = (len(xn) == 0)
        rev = self.r.revision if not geo_only else (self.r.revision[0],)
        key = (cam_key(cam), rev)
        slot = ("U",) if geo_only else xn
        hit = self.cache.get(slot)
        if hit is not None and hit[0] == key:
            self.stats["guide_hits"] += 1
            return hit[1]
        self.stats["guide_misses"] += 1
        g = self.r.guides(cam, xn if mode != "D" else ("edir", "R1"), corrupt=(mode == "D"))
        self.cache[slot] = (key, g)
        return g

    # ---------------------------------------------------------------- one frame
    def render(self, cam, spp, sd):
        """-> (LOW', HIGH') reconstructed, or the native (LOW, HIGH) in RAW mode; TOTAL = LOW + HIGH. Tensors (3, H, W)."""
        comps = self.r.frame(cam, spp, sd)
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        if self.mode == "RAW":
            return low, high
        g = self.guides(cam, self.mode)
        H, W = low.shape[-2:]
        gr = self._graph(self.mode, self.k, H, W)
        if self.mode == "U":
            lo, hi = gr.run(low, high, spp, g)
        else:
            lo, hi = gr.run(low, high, spp, g, g["x"])
        return lo, hi

    def reconstruct(self, comps, spp, cam, mode, k):
        """reconstruction of given native components (paired evaluation: several arms on the same observation)."""
        low, high = comps[0:3] + comps[3:6], comps[6:9]
        if mode == "RAW":
            return low, high
        g = self.guides(cam, mode)
        H, W = low.shape[-2:]
        gr = self._graph(mode, k, H, W)
        out = gr.run(low, high, spp, g) if mode == "U" else gr.run(low, high, spp, g, g["x"])
        return out[0].clone(), out[1].clone()


def timed(fn):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = fn()
    torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0), r
