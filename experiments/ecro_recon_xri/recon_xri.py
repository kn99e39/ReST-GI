"""XRI: experimental frame-reconstruction interface integrated from the Denoising Track (optional; NOT adopted).

This module is the integration glue of record XRI (docs/worklogs/XRI_WORKLOG_DENOISING_TRACK_EXPERIMENTAL_MAIN_INTEGRATION.md).
The qualified reconstruction code is imported unchanged (byte-identical to Denoise_Reconstructor @ 18d94c94, see
integration/manifest_xri.json); this file only adds the activation / residency / loading policy around it. It changes no weight,
operator, descriptor, generator, sampling or threshold, and it never touches the native RAW frame path:
`ReconPipeline.render` is the qualified `pipe_r117.Pipeline.render`, inherited unchanged.

Ownership.  The renderer adapter (ecro_rep117/rtsss_r117.Runtime: SSS CAR1; ecro_rep117/rtlr3_r117.Runtime: LR3 VDEN F_10202,
static) owns the transport state, the native estimator and RNG, the tables, the camera input and the revisions
(geometry_rev, transport/light_rev). The pipeline owns only the optional post-readout reconstruction: lazily loaded checkpoints,
CUDA-graph reconstructors and the dependency-keyed guide / descriptor cache.

Modes.
    ReconPipeline       RAW (default) | U | G | T      ordinary single-mode execution; at most one (mode, realization) resident
    ResearchPipeline    RAW | U | G | T | D            research tooling only (D control, paired reconstruct(), multi-residency)

Contract (see ecro_recon_xri/README.md for the full statement and the known residuals):
  * RAW is the default; it creates no checkpoint, graph, guide or descriptor and returns the native (LOW, HIGH); TOTAL = LOW + HIGH
    is composed by the caller.
  * render(cam, spp, sd): sd is the PCG launch state (Main's native API uses seed * 1000003, see main_launch_state).
  * Non-RAW outputs are the CUDA graph's static buffers: valid until the next render() in that (mode, realization). Clone to keep.
  * Checkpoints load lazily on the first non-RAW frame, through the committed manifest. set_mode() validates the request on the
    CPU (manifest role, sha256 / size of the stored file, transport binding of the renderer); the parameter count is checked
    after loading. RAW reads neither the manifest nor the store.
  * Switching (mode, realization) evicts every other checkpoint, graph and guide slot (ordinary pipeline).
  * release() drops every pipeline resource, the adapter-side guide programs and D tables, flushes the Dr.Jit allocator cache,
    and returns the pipeline to RAW.
  * Supported state changes while a pipeline is attached: the adapters' set_state / set_light (SSS) and update() (LR3), and
    set_renderer(). Main's own lifecycle ops (rt117_lr3 op_*, direct apply_graph), SSS State.set_light and direct assignment of
    the renderer bypass the revisions and are unsupported.
"""
import gc
import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
_REP117 = EXP / "ecro_rep117"
if str(_REP117) not in sys.path:
    sys.path.insert(0, str(_REP117))

import pipe_r117 as PP  # noqa: E402  (qualified pipeline; imports no Mitsuba)
import recon_r115 as RU  # noqa: E402
import recon_r116 as R6  # noqa: E402

torch = PP.torch

MANIFEST = HERE / "checkpoints" / "recon_checkpoints_xri.json"
STORE_ENV = "RESTGI_RECON_STORE"
DEFAULT_STORE = REPO / "results" / "ecro_recon_xri" / "store"
ORDINARY_MODES = ("RAW", "U", "G", "T")
RESEARCH_MODES = ("RAW", "U", "G", "T", "D")
ADAPTERS = {"rtsss_r117": "sss", "rtlr3_r117": "lr3"}


def main_launch_state(seed):
    """Main's native launch-state rule (rt117_rep / rt117_lr3: initstate = seed * 1000003) for callers of render(cam, spp, sd)."""
    return int(seed) * 1000003


def scene_of(renderer):
    """the scene kind of a renderer adapter ('sss' | 'lr3'); any other object is refused."""
    s = ADAPTERS.get(type(renderer).__module__)
    if s is None:
        raise TypeError(f"not an XRI renderer adapter: {type(renderer).__module__}.{type(renderer).__name__}")
    return s


def ckpt_name(scene, arm, k):
    return f"{arm}{'' if scene == 'sss' else '_LR3'}_r{int(k)}"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


_TOKENS = itertools.count(1)


def _token(renderer):
    t = getattr(renderer, "_xri_token", None)
    if t is None:
        t = next(_TOKENS)
        renderer._xri_token = t
    return t


class CheckpointStore:
    """Committed manifest + external store. Nothing is read before the first non-RAW request; each file is verified once per
    process (sha256 and size before loading, parameter count after loading); the renderer's transport checkpoint is checked
    against the manifest binding once per process."""

    def __init__(self, root=None, manifest=None):
        self.root = Path(root or os.environ.get(STORE_ENV) or DEFAULT_STORE)
        self.manifest_path = Path(manifest or MANIFEST)
        self._m = None
        self._verified = {}
        self._bound = {}

    @property
    def m(self):
        if self._m is None:
            self._m = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return self._m

    def entry(self, name):
        for e in self.m["checkpoints"]:
            if e["name"] == name:
                return e
        raise KeyError(f"checkpoint {name} is not in {self.manifest_path.name}")

    def require(self, scene, arm, k, roles):
        e = self.entry(ckpt_name(scene, arm, k))
        if e["scene"] != scene or e["arm"] != arm or e["role"] not in roles:
            raise ValueError(f"{e['name']}: role {e['role']} / scene {e['scene']} not allowed here (allowed roles {roles})")
        return e

    def path(self, name):
        e = self.entry(name)
        p = self.root / e["store_relpath"]
        if name not in self._verified:
            if not p.is_file():
                raise FileNotFoundError(f"{name}: {p} (set {STORE_ENV} to the XRI checkpoint store)")
            if p.stat().st_size != e["size"] or _sha256(p) != e["sha256"]:
                raise ValueError(f"{name}: {p} does not match the manifest (sha256 {e['sha256'][:12]}..., size {e['size']})")
            self._verified[name] = str(p)
        return Path(self._verified[name])

    def check_params(self, name, net):
        n = sum(int(p.numel()) for p in net.parameters())
        if n != self.entry(name)["params"]:
            raise ValueError(f"{name}: {n} parameters, manifest {self.entry(name)['params']}")

    def check_binding(self, scene, renderer):
        """the reconstruction checkpoints are qualified only for their native snapshot (SSS CAR1, LR3 VDEN F_10202)."""
        mod = sys.modules[type(renderer).__module__]
        if scene == "sss":
            arm = getattr(renderer, "arm", None)
            path = mod.CKPT.get(arm) if isinstance(mod.CKPT, dict) else None
            tname = arm
        else:
            path, tname = mod.CKPT, "VDEN_F_10202"
        b = self.m["transport_bindings"][scene]
        if tname != b["qualified"]["name"]:
            raise ValueError(f"{scene}: native snapshot {tname} is not the qualified binding {b['qualified']['name']}")
        key = str(path)
        if key not in self._bound:
            self._bound[key] = _sha256(path)
        if self._bound[key] != b["qualified"]["sha256"]:
            raise ValueError(f"{scene}: native checkpoint {path} does not match the qualified binding sha256")


_STORE = None


def default_store():
    global _STORE
    if _STORE is None:
        _STORE = CheckpointStore()
    return _STORE


def release_runtime_reconstruction(renderer):
    """drop the adapter-side reconstruction state: frozen guide programs and D (deranged) tables, then the Dr.Jit allocator cache.
    Native state, frame programs and the camera inputs stay. Known residuals by design of the qualified adapters (not released):
    LR3 Runtime.perm (D permutation, created in Runtime.__init__) and the SSS context table ALBF (a native frozen-frame input)."""
    scene = scene_of(renderer)
    if scene == "sss":
        st = renderer.state
        if st is not None:
            st._guides.clear()
            st.repD = None
    else:
        renderer._guides.clear()
        renderer.BD = renderer.BdD = None
    sys.modules[type(renderer).__module__].dr.flush_malloc_cache()


class _XRIPipeline(PP.Pipeline):
    MODES = ORDINARY_MODES
    ROLES = ("experimental_mode",)

    def __init__(self, renderer, scene=None, store=None):
        s = scene_of(renderer)
        if scene is not None and scene != s:
            raise ValueError(f"scene {scene!r} does not match the renderer ({s!r})")
        super().__init__(renderer, s)
        self.store = store if store is not None else default_store()
        self._tok = _token(renderer)

    # ---------------------------------------------------------------- checkpoint loading (manifest-verified, lazy)
    def _net(self, arm, k):
        name = ckpt_name(self.scene, arm, k)
        if name not in self.nets:
            self.store.require(self.scene, arm, k, self.ROLES)
            self.store.check_binding(self.scene, self.r)
            p = self.store.path(name)
            net = RU.load_am(p) if arm == "U" else R6.load_t(p)
            self.store.check_params(name, net)
            self.nets[name] = net
        return name, self.nets[name]

    def _validate(self, mode, k):
        """CPU only (no GPU work): the mode exists here, its checkpoint is a manifest entry with an allowed role, the stored file
        matches the manifest and the renderer's native snapshot is the qualified binding. Nothing is read for RAW."""
        if mode not in self.MODES:
            raise ValueError(f"mode {mode!r} is not available here ({self.MODES}); D is a research-only control (ResearchPipeline)")
        if mode != "RAW":
            self.store.require(self.scene, mode, k, self.ROLES)
            self.store.check_binding(self.scene, self.r)
            self.store.path(ckpt_name(self.scene, mode, k))

    def set_mode(self, mode, k=0):
        self._validate(mode, k)
        PP.Pipeline.set_mode(self, mode, k)

    def set_renderer(self, renderer):
        s = scene_of(renderer)
        if s != self.scene:
            raise ValueError(f"renderer scene {s!r} does not match the pipeline ({self.scene!r}); checkpoints are per scene")
        super().set_renderer(renderer)
        self._tok = _token(renderer)

    def guides(self, cam, mode):
        tok = _token(self.r)
        if tok != self._tok:                       # the renderer object was replaced without set_renderer: never reuse its cache
            if scene_of(self.r) != self.scene:
                raise ValueError("renderer scene changed without set_renderer")
            self.cache.clear()
            self._tok = tok
        return super().guides(cam, mode)

    def release(self):
        """drop every reconstruction resource (checkpoints, graphs, guide cache, adapter guide programs and D tables, Dr.Jit
        allocator cache, and the per-stream cuBLAS workspaces torch caches for the graphs' capture streams) and return to RAW.
        Native state is untouched (the native path does not use cuBLAS)."""
        super().release()
        release_runtime_reconstruction(self.r)
        self.mode, self.k = "RAW", 0
        gc.collect()
        torch.cuda.synchronize()
        clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear is not None:
            clear()
        torch.cuda.empty_cache()

    def resident(self):
        return {"nets": sorted(self.nets), "graphs": sorted(self.graphs), "cache_slots": sorted(self.cache)}


class ReconPipeline(_XRIPipeline):
    """Ordinary single-mode pipeline: RAW (default) | U | G | T; at most one (mode, realization) resident."""

    def set_mode(self, mode, k=0):
        self._validate(mode, k)
        if (mode, int(k)) != (self.mode, int(self.k)):
            self._evict(mode, k)
        PP.Pipeline.set_mode(self, mode, k)

    def _evict(self, mode, k):
        keep = None if mode == "RAW" else ckpt_name(self.scene, mode, k)
        slot = None if mode == "RAW" else (("U",) if mode == "U" else PP.XN[mode])
        for key in [key for key in self.graphs if key[0] != keep]:
            del self.graphs[key]
        for nm in [nm for nm in self.nets if nm != keep]:
            del self.nets[nm]
        for s in [s for s in self.cache if s != slot]:
            del self.cache[s]
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def reconstruct(self, comps, spp, cam, mode, k):
        raise NotImplementedError("paired multi-arm reconstruction is research tooling: use ResearchPipeline")


class ResearchPipeline(_XRIPipeline):
    """Research tooling only: adds the D control (deranged R1), paired reconstruct() and multi-residency (no eviction).
    Not an ordinary runtime path; never designate D as a mode."""
    MODES = RESEARCH_MODES
    ROLES = ("experimental_mode", "research_control_only")


def open_renderer(scene, **kw):
    """construct a renderer adapter: open_renderer('sss', arm='CAR1') (then set_state(geometry, light)) or
    open_renderer('lr3', res=(640, 360)). Imports the adapter (which selects Main's Mitsuba 3.9.1 build) on first use."""
    if scene == "sss":
        import rtsss_r117 as S
        return S.Runtime(kw.get("arm", "CAR1"))
    if scene == "lr3":
        import rtlr3_r117 as L
        return L.Runtime(tuple(kw.get("res", (640, 360))))
    raise ValueError(scene)
