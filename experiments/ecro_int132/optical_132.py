"""WL132 work package optical_132: the D01 integrated pipeline (Stage D) -- integrated frame record of IFACE132 for the D01 mixed
scene (room + one WL130 convex dielectric domain), with the witness chain

    external light -> learned opaque H2 -> coupling -> dielectric response -> internal composition -> exterior coupling
                   -> learned H2 receiver -> camera

Stack: legacy profile (external/8dna26/.venv-cu128: Mitsuba 3.5.1 cuda_ad_rgb / Dr.Jit 0.4.6, torch 2.8). D01_LOOP_RECORD=0 and
PYTHONDONTWRITEBYTECODE=1 are set before any tracer import (via d01_132); TF32 off. Library module: importing it starts no GPU work.

Historical modules imported unchanged (read-only): d01_132 (backend, Ctx132, reference_tagged, TAG_NAMES), core132 (Chart, ECROH2,
flight, evaluate, apply_h2, Prov / Ledger), tracer_d01 (Rng, Ctx.locate, render_b), common_d01, optics128 / scene128 / geom121
(domains, room flight, receiver bins, light atoms), compose130.compose_atoms (duck-typed sink), couple130 (RoomState, bounce_atoms
reference), response130 (PhysK / LearnK / Net), camopt130a (smooth_chain / rough_excursion; exact k recovered from the Exits list
order, no copy), walk130a (render_n_split, parity only), eval130a (D1 historical frame loader only), train132 (set_rows).
Copied pieces (named): entry_atoms = couple130.bounce_atoms with room.lookup replaced by a query object (identical arithmetic on the
physical query, checked bitwise by the selftest); room_hit_lights = geom121.room_hit + scene130a.room_hit_ml blocking; CaptureSink.put
map deposit = compose130.Sink.put map arithmetic; the Dr.Jit vertex walk = tracer_d01.Ctx.render_b loop (same RNG consumption) + the
ownership termination at the optical domain (plan 7.3).

R0 event convention (plan 7.1): EMIT = 0 events, LOW = events 1-2, HIGH = events >= 3; every opaque scattering and every dielectric
interface interaction is one event; propagation inside a medium is not an event.

Integrated components (camera lanes; one Dr.Jit camera sampler = tracer_d01 render_b lane layout and seeds; label = R0 events):
  EMIT                      camera -> emitter                                                         0
  E1                        NEE at x1 (shadow rays: every shape occludes -> the domain occludes)       1
  E2                        BSDF sample x1 -> x2 (ends at the domain), NEE at x2                       2
  HIGH_single               thr(x1->x2) * b_single(x2, w_{x2->x1}) from the H2 functional state         3       (opaque = 'h2')
  HIGH_tail                 thr * a.y_global(x2): native Q/P tail, labelled broadcast                  >= 4    (opaque = 'h2')
  HIGH_phys                 physical continuation from x2 with the ownership rule (NEE at x3, x4 ...)  >= 3    (opaque = 'phys')
  OPT1_<src>_<fam>          Lambert rho/pi bridge readout at x1 of the family-resolved receiver maps   fam + 1 (receiver = 'bridge')
  OPT1L_<src>_<fam>         learned readout: H2 response at x1 of the optical deposit                  fam + 1 (receiver = 'h2')
  OPT2_ / OPTn_<src>_<fam>  bridge readout at x2 / x_k (k >= 3)                                         fam + k
  HIGH_dep_<src>_<fam>      H2 response at x2 of the optical deposit (witness B), read toward x1        fam + 2 (receiver = 'h2')
  HIGH_dep2_<src>           witness D: deposit-derived sender state flown once more (relation flight)  >= fam + 3
  CAM_<exit>_<kind>         camera -> domain chain (m interface events: R m = 1, T_k m = k + 2) -> exit -> continuation with
                            event offset m: emit (m), nee1 (m + 1), nee2 (m + 2), neeH (>= m + 3), high_single (m + 3),
                            high_tail (>= m + 4), opt*_<src>_<fam>, high_dep_* (as above + m)
  src: FIX (light -> domain chain), BOUNCE (light -> room y -> domain chain; room outgoing from the selected query, the once-scattered
  state a.u for the H2 query and rho/pi E_dir for the physical one), BOUNCEM (optional: higher-order room outgoing a.(y_single +
  y_tail)), PASS2 (witness D: deposit-derived H2 outgoing state -> entry atoms -> second composition). fam: R, TT, TRT, TRkT (fam
  events 1, 2, 3, >= 4; BOUNCE + 1; PASS2 >= 3).

Ownership (plan 7.3): every path segment meeting the optical domain is owned by optics -- the camera walk, the continuation walks and
the relation rays end at the domain, NEE shadow rays are occluded by it, and every family arriving at an opaque vertex through the
domain is produced by the optical subsystem (FIX, BOUNCE, deposition). Families lost by finite composition / finite passes / the event
cut are omissions, measured against d01_132.reference_tagged (REF_MAP).

Declared tag set per arm (IFACE132 required tags and their arm-specific replacements; every declared tag is pre-created with zeros,
so the tag set of a record does not depend on sampling; Pipeline.declared_tags):
  all arms                  EMIT, E1, E2
  opaque 'h2'               HIGH_single, HIGH_tail                         (IFACE132 required)
  opaque 'phys' (D2P)       HIGH_phys REPLACES HIGH_single + HIGH_tail     (physical continuation; no learned opaque state)
  receiver 'bridge'         OPT1_<src>_<fam> (+ OPT2_, and OPTn_ for opaque 'phys')   (IFACE132 required OPT1_FIX_* / OPT1_BOUNCE_*)
  receiver 'h2'             OPT1L_<src>_<fam> REPLACES OPT1_<src>_<fam> (learned readout instead of the Lambert bridge); HIGH_dep_*;
                            HIGH_dep2_<src> with witness_d
  camera excursion          CAM_<exit>_<kind> for smooth domains. Rough domains: the camera excursion is the adjoint diagnostic
                            (camopt130a.rough_excursion; plan 2.4 DEFER) and is OFF unless Arm.rough_cam = True; when on, its tags go
                            to 'diagnostic_components' (never into 'components' / frame_xri) and meta['rough_cam'] records it.

Measures: exit / entry atoms carry power (W, flux importance transport, no eta^2: WL128 convention). Deposition (witness B): an exit
atom of power Phi hitting carrier patch i at x with incident direction -w deposits e[i, s, bin(-w)] += (h~_s(x) / m~_s) Phi / A_i
(core132.Chart.deposit weights). The atom power is already the power crossing the receiver (the projected-area cosine is contained in
it), so no further cosine is applied; then sum_s m~_s e_s A_i = Phi exactly (flux closure over each patch).
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('D01_LOOP_RECORD', '0')

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _d in (HERE, REPO / 'experiments' / 'ecro_d01', REPO / 'experiments' / 'ecro_opt128', REPO / 'experiments' / 'ecro_mch130',
           REPO / 'experiments' / 'ecro_cam130a'):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import d01_132 as D  # noqa: E402  (D01 backend; imports tracer_d01 with D01_LOOP_RECORD=0, optics128, scene128, core132)
import core132 as CORE  # noqa: E402
import compose130 as K130  # noqa: E402
import couple130 as CP  # noqa: E402
import response130 as RS  # noqa: E402
import camopt130a as CA  # noqa: E402  (imports scene130a / render128; no scene130a.activate() is ever called here)
try:
    import train132 as TR132  # noqa: E402
except Exception:  # pragma: no cover
    TR132 = None

TD, mi, dr = D.TD, D.mi, D.dr
F, U, I32, B_ = mi.Float, mi.UInt32, mi.Int32, mi.Bool
O, S8 = D.O, D.S8
G = S8.G
DT, DEV = O.DT, O.DEV
NB, NC = D.NB, D.NC
NFAM, FAMS = S8.NFAM, S8.FAMS
FAM_EV = {'R': 1, 'TT': 2, 'TRT': 3, 'TRkT': 4}                     # light-side interface events of a FIX family (TRkT: >= 4)
FAM_EXACT = {'R': True, 'TT': True, 'TRT': True, 'TRkT': False}
SRC_EV = {'FIX': (0, True), 'BOUNCE': (1, True), 'BOUNCEM': (2, False), 'PASS2': (2, False)}   # extra events before the chain
EXIT_TAGS = ('R', 'T0', 'T1', 'T2p')
OUT_DEV = REPO / 'results' / 'int132' / 'dev'
LEARNK_CK = {'SMOOTH': REPO / 'results' / 'mch130' / 'stageT' / 'C2_SMOOTH_seed13001.pt',
             'ROUGH': REPO / 'results' / 'mch130' / 'stageT' / 'C2_ROUGH_seed13001.pt'}
LEARNK_MATERIAL = {'SMOOTH': (1.5, 0.0), 'ROUGH': (1.5, 0.1)}       # WL130 Stage T training materials (ior, alpha)
EVAL_CHUNK = 1 << 15
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

CODE_FILES = ('experiments/ecro_int132/optical_132.py', 'experiments/ecro_int132/d01_132.py', 'experiments/ecro_int132/core132.py',
              'experiments/ecro_int132/IFACE132.md', 'experiments/ecro_mch130/compose130.py', 'experiments/ecro_mch130/couple130.py',
              'experiments/ecro_mch130/response130.py', 'experiments/ecro_cam130a/camopt130a.py', 'experiments/ecro_cam130a/walk130a.py',
              'experiments/ecro_cam130a/scene130a.py', 'experiments/ecro_opt128/scene128.py', 'experiments/ecro_opt128/optics128.py',
              'experiments/ecro_rc121/geom121.py', 'experiments/ecro_d01/tracer_d01.py')
COPIED = {'entry_atoms': 'couple130.bounce_atoms (room.lookup -> query object; identical arithmetic)',
          'room_hit_lights': 'geom121.room_hit (one light) / scene130a.room_hit_ml blocking (several lights)',
          'CaptureSink.put maps': 'compose130.Sink.put (family maps + TIR slot)',
          '_walk': 'tracer_d01.Ctx.render_b loop (same RNG consumption) + ownership termination at the optical domain'}


def code_manifest():
    return {r: (CORE.sha256_file(REPO / r) if (REPO / r).exists() else None) for r in CODE_FILES}


def _np(x, dt=np.float64):
    return np.asarray(x, dt)


def _t(x, dt=DT):
    return torch.as_tensor(np.asarray(x), dtype=dt, device=DEV)


_TSTACK = []      # open timer scopes (shared by every Timer: the CUDA / Dr.Jit peak counters are process-global)


def _mem_now():
    """(torch allocated, torch peak since reset, Dr.Jit used, Dr.Jit peak since reset) in MiB (None where unavailable)."""
    ta = tp = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        ta = torch.cuda.memory_allocated() / 2 ** 20; tp = torch.cuda.max_memory_allocated() / 2 ** 20
    du, dp = D.drjit_device_mem()
    return ta, tp, du, dp


def _mem_reset():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    try:
        dr.malloc_clear_statistics()
    except Exception:
        pass


def _mx(a, b):
    return b if a is None else (a if b is None else max(a, b))


class Timer:
    """Per-component wall time and memory (a stage = one named block). Nested scopes are handled with a scope stack: entering a child
    folds the parent's running peak into the parent's accumulator before the peak counters are reset, and leaving it folds the child's
    peak back into the parent, so no scope clobbers another. Per scope and call: base = allocation at entry, peak = maximum allocation
    while the scope was open (children included), incr = peak - base (the component's own increment over the resident set). Rows keep
    the maximum over calls."""

    def __init__(self):
        self.rows = {}

    def __call__(self, name):
        tm = self

        class _Ctx:
            def __enter__(self):
                ta, tp, du, dp = _mem_now()
                if _TSTACK:
                    par = _TSTACK[-1]
                    par['acc_t'] = _mx(par['acc_t'], tp); par['acc_d'] = _mx(par['acc_d'], dp)
                _mem_reset()
                ta, _, du, dp = _mem_now()
                self.fr = {'base_t': ta, 'base_d': du, 'acc_t': ta, 'acc_d': du,
                           'd_reset_ok': du is not None and dp is not None and dp <= du + 0.01}
                _TSTACK.append(self.fr)
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                dt = time.perf_counter() - self.t0
                _, tp, _, dp = _mem_now()
                fr = self.fr
                pk_t = _mx(fr['acc_t'], tp); pk_d = _mx(fr['acc_d'], dp)
                assert _TSTACK and _TSTACK[-1] is fr, 'timer scopes must nest'
                _TSTACK.pop()
                if _TSTACK:
                    par = _TSTACK[-1]
                    par['acc_t'] = _mx(par['acc_t'], pk_t); par['acc_d'] = _mx(par['acc_d'], pk_d)
                _mem_reset()
                r = tm.rows.setdefault(name, {'seconds': 0.0, 'calls': 0, 'torch_peak_mib': 0.0, 'torch_base_mib': 0.0,
                                              'torch_incr_mib': 0.0, 'drjit_peak_mib': 0.0, 'drjit_base_mib': 0.0,
                                              'drjit_incr_mib': 0.0, 'drjit_peak_scope': 'component', 'nested': False})
                r['seconds'] += dt; r['calls'] += 1
                r['nested'] = r['nested'] or bool(_TSTACK)
                if pk_t is not None:
                    r['torch_peak_mib'] = max(r['torch_peak_mib'], pk_t); r['torch_base_mib'] = max(r['torch_base_mib'], fr['base_t'])
                    r['torch_incr_mib'] = max(r['torch_incr_mib'], pk_t - fr['base_t'])
                if pk_d is not None and fr['base_d'] is not None:
                    r['drjit_peak_mib'] = max(r['drjit_peak_mib'], pk_d); r['drjit_base_mib'] = max(r['drjit_base_mib'], fr['base_d'])
                    if fr['d_reset_ok'] and r['drjit_incr_mib'] is not None:
                        r['drjit_incr_mib'] = max(r['drjit_incr_mib'], pk_d - fr['base_d'])
                    else:
                        r['drjit_incr_mib'] = None
                        r['drjit_peak_scope'] = ('process cumulative: dr.malloc_clear_statistics did not reset the whos_str device peak, '
                                                 'so drjit_peak_mib is the process maximum so far, not a component figure')
        return _Ctx()


# ====================================================================================================================== room geometry
class RoomIndex:
    """Carrier patch, chart and patch frame of world room points (torch float64). D01 rect index == geom121 face index (both
    floor, back, left, right, ceiling; asserted)."""

    def __init__(self, be, chart):
        L = be.L
        assert tuple(G.FACE_NAMES) == tuple(r[0] for r in D.C.rects()), 'geom121 face order != D01 rect order'
        R = D.C.rects()
        self.c = _t(np.stack([r[1] for r in R])); self.u = _t(np.stack([r[2] for r in R])); self.v = _t(np.stack([r[3] for r in R]))
        self.hu = _t([r[4] for r in R]); self.hv = _t([r[5] for r in R])
        self.nu = torch.as_tensor([r[6] for r in R], device=DEV); self.nv = torch.as_tensor([r[7] for r in R], device=DEV)
        self.base = torch.as_tensor(L.RBASE, device=DEV)
        self.PT, self.PB, self.PN = _t(L.PT[:NC]), _t(L.PB[:NC]), _t(L.PN[:NC])
        self.area = _t(L.PAREA[:NC]); self.rect = torch.as_tensor(L.PRECT[:NC], device=DEV)
        self.rho = _t(S8.FACE_RGB)                                             # per face == per rect (FACE_MAT = rect materials)
        self.chart = chart

    def locate(self, face, x):
        """face [M] (geom121 face == rect index, >= 0), x [M, 3] -> carrier patch id [M]."""
        r = face.clamp(min=0)
        rel = x - self.c[r]
        a = ((rel * self.u[r]).sum(-1) + self.hu[r]) / (2 * self.hu[r]) * self.nu[r]
        b = ((rel * self.v[r]).sum(-1) + self.hv[r]) / (2 * self.hv[r]) * self.nv[r]
        iu = torch.minimum(torch.clamp(torch.floor(a), min=0).long(), self.nu[r] - 1)
        iv = torch.minimum(torch.clamp(torch.floor(b), min=0).long(), self.nv[r] - 1)
        return self.base[r] + iu + self.nu[r] * iv

    def dir_bin(self, pid, w):
        """Bin, within-bin (tz, tp) of world directions w (pointing away from the surface) in the patch frame (core132.bin_local)."""
        return CORE.bin_local((w * self.PT[pid]).sum(-1), (w * self.PB[pid]).sum(-1), (w * self.PN[pid]).sum(-1))

    def chart_hats(self, pid, p):
        u, v = self.chart.uv(pid, p)
        return self.chart.hats(pid, u, v), u, v


def sphere_t(o, d, lc):
    """Copy of scene130a.sphere_t: first positive hit distance of the emitter sphere at lc (inf otherwise)."""
    q = o - lc
    lo, hi = G._roots(torch.ones_like(o[:, 0]), O.dot(q, d), O.dot(q, q) - S8.R_LIGHT ** 2)
    t = torch.where(lo > 1e-9, lo, torch.where(hi > 1e-9, hi, torch.full_like(lo, math.inf)))
    return torch.where(torch.isfinite(lo), t, torch.full_like(t, math.inf))


def room_hit_lights(o, d, lights):
    """geom121.room_hit with emitter blocking by every light sphere (one light: the unchanged call, bitwise)."""
    if len(lights) == 1:
        return G.room_hit(o, d, O.t3(lights[0]['pos']))
    face, u, v, t = G.room_hit(o, d, None)
    for lt in lights:
        ts = sphere_t(o, d, O.t3(lt['pos']))
        face = torch.where(ts < t, torch.full_like(face, -1), face)
    p = o + torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None] * d
    u, v = G.face_uv(p, face)
    return face, u, v, t


# ====================================================================================================================== H2 state
class H2State:
    """Learned opaque H2 functional state of one configuration (core132 ECROH2 + apply_h2 on the D01 backend's chart, relation and
    functional source). basis = core132.SCALAR gives the native scalar mode (S = A = 1). The model is injected (random init or a
    checkpoint); its material rows are set from the backend (train132.set_rows) unless rows=None."""

    def __init__(self, be, model, basis=CORE.Basis(), lights=None, sigma=None, rows='backend', ledger=None, tag='h2'):
        self.be, self.basis, self.tag = be, basis, tag
        self.ledger = ledger if ledger is not None else CORE.Ledger()
        self.model = model.to(DEV).eval()
        if rows == 'backend':
            r = torch.as_tensor(be.mat_rows(), device=DEV)
            if TR132 is not None:
                TR132.set_rows(self.model, r)
            else:
                (self.model if isinstance(self.model, CORE.M86.ECRO) else self.model.native).mat_states = r
        self.chart = be.chart(basis)
        self.gs = be.geostate(DEV)
        self.rel = be.relation(basis, DEV)
        self.mass = torch.as_tensor(self.chart.mass, dtype=torch.float32, device=DEV)
        self.ckpt = CORE.sha256_state_dict(self.model.state_dict())
        with torch.no_grad():
            self.f = self.model.factors(self.gs)
        rv = be.revision()
        self.p_rel = self.rel.prov
        self.p_model = CORE.Prov('ECROH2.factors', 'functional' if basis.A > 1 or basis.S > 1 else 'scalar', self.ckpt, rv,
                                 note=f'basis {basis}; rows {rows}')
        self.set_source(lights=lights, sigma=sigma)

    def set_source(self, lights=None, sigma=None):
        """sigma [N, S, NB, 3] (numpy / torch) or the backend's functional source of `lights` (default: the configuration's)."""
        if sigma is None:
            _, sigma = self.be.source(lights, self.basis)
            self.p_src = CORE.Prov('d01_132.source', 'functional', None, self.be.revision(),
                                   note=f'lights {D.digest(lights if lights is not None else self.be.cfg["lights"])}')
        else:
            self.p_src = CORE.Prov('injected sigma', 'functional', None, self.be.revision(), note='caller-supplied source state')
        self.sigma = torch.as_tensor(np.asarray(sigma) if not torch.is_tensor(sigma) else sigma, dtype=torch.float32, device=DEV)[None]
        with torch.no_grad():
            out = CORE.apply_h2(self.f, self.gs, self.rel, self.sigma, self.mass, self.basis)
        self.u, self.y_single, self.y_tail = out['u'], out['y_single'], out['y_tail']
        self.p_state = self.ledger.consume('core132.apply_h2', [self.p_model, self.p_rel, self.p_src],
                                           CORE.Prov('core132.apply_h2', 'functional', self.ckpt, self.be.revision(),
                                                     [self.p_model.id(), self.p_rel.id(), self.p_src.id()],
                                                     'u (once-scattered), y_single (single flight), y_tail (broadcast Q/P)'))
        self.y_zero = torch.zeros_like(self.y_tail)
        return self

    # ------------------------------------------------------------------------------------------------ point evaluation
    def eval_latent(self, y, pid, hsp, bn, tz, tp, y_tail=None):
        """Outgoing radiance of latent y [1, N, S, 3, R] (functional) and y_tail (broadcast) at samples -> ([M, 3], [M, 3]) float64."""
        M = pid.shape[0]
        Ls = torch.zeros((M, 3), dtype=DT, device=DEV); Lt = torch.zeros((M, 3), dtype=DT, device=DEV)
        yt = self.y_zero if y_tail is None else y_tail
        for a in range(0, M, EVAL_CHUNK):
            b = min(M, a + EVAL_CHUNK)
            gang = self.basis.angular(tz[a:b].float(), tp[a:b].float())
            with torch.no_grad():
                s_, t_ = CORE.evaluate(self.f, y, yt, pid[a:b], bn[a:b], hsp[a:b].float(), gang)
            Ls[a:b] = s_[0].double(); Lt[a:b] = t_[0].double()
        return Ls, Lt

    def respond(self, e):
        """Receiver response of an incident functional e [N, S, NB, 3] -> latent y [1, N, S, 3, R] (witness B)."""
        with torch.no_grad():
            return CORE.node_activations(self.f, e.float()[None])

    def fly(self, y):
        """Witness D: latent y as a once-scattered sender, one relation flight, receiver response -> latent [1, N, S, 3, R]."""
        with torch.no_grad():
            e = CORE.flight(self.f, self.rel, y, self.basis)
            return CORE.node_activations(self.f, e)

    def tables(self):
        """Native-compatible scalar tables (patch-area x bin means): once (a.u), single, tail [N, NB, 3]."""
        with torch.no_grad():
            Bo, _ = CORE.bin_mean_tables(self.f, self.u, self.y_tail, self.mass)
            Bs, Bt = CORE.bin_mean_tables(self.f, self.y_single, self.y_tail, self.mass)
        return Bo[0].double(), Bs[0].double(), Bt[0].double()


# ====================================================================================================================== queries (witness A)
class H2Query:
    """Witness A: H2 outgoing query L(x, w_out) = sum_s h~_s(x) sum_a g_a(w_out) b[...] (chart.hats, within-bin angular hats).
    parts: 'once' (the once-scattered sender a.u, the support of the physical RoomState), 'multi' (a.(y_single + y_tail): higher room
    orders, broadcast tail included). latent: alternative latent state (witness D: deposit-derived state) instead of u."""
    kind = 'h2'

    def __init__(self, h2, ri, parts=('once',), latent=None, latent_prov=None):
        self.h2, self.ri, self.parts, self.latent = h2, ri, parts, latent
        assert latent is None or latent_prov is not None, 'an alternative latent state needs its provenance record'
        inputs = [h2.p_state.id()] if latent is None else [latent_prov.id(), h2.p_model.id()]
        self.prov = CORE.Prov('optical_132.H2Query', 'functional', h2.ckpt, h2.be.revision(), inputs,
                              f'parts {parts}; latent {"deposit-derived (witness D)" if latent is not None else "u"}')

    def __call__(self, face, uu, vv, x, w_out, ok):
        n = face.shape[0]
        out = {p: torch.zeros((n, 3), dtype=DT, device=DEV) for p in self.parts}
        idx = torch.nonzero(ok).flatten()
        if idx.numel() == 0:
            return out
        pid = self.ri.locate(face[idx], x[idx])
        hsp, _, _ = self.ri.chart_hats(pid, x[idx])
        bn, tz, tp = self.ri.dir_bin(pid, w_out[idx])
        if 'once' in self.parts:
            out['once'][idx] = self.h2.eval_latent(self.h2.u if self.latent is None else self.latent, pid, hsp, bn, tz, tp)[0]
        if 'multi' in self.parts:
            Ls, Lt = self.h2.eval_latent(self.h2.y_single, pid, hsp, bn, tz, tp, self.h2.y_tail)
            out['multi'][idx] = Ls + Lt
        return out


class ScalarQuery:
    """Averaged-state control of witness A: the native scalar tables B[patch, bin(w_out)] (patch-area x bin means)."""
    kind = 'scalar'

    def __init__(self, h2, ri, parts=('once',)):
        self.ri, self.parts = ri, parts
        self.Bo, self.Bs, self.Bt = h2.tables()
        self.prov = CORE.Prov('optical_132.ScalarQuery', 'scalar', h2.ckpt, h2.be.revision(), [h2.p_state.id()], f'parts {parts}')

    def __call__(self, face, uu, vv, x, w_out, ok):
        n = face.shape[0]
        out = {p: torch.zeros((n, 3), dtype=DT, device=DEV) for p in self.parts}
        idx = torch.nonzero(ok).flatten()
        if idx.numel() == 0:
            return out
        pid = self.ri.locate(face[idx], x[idx])
        bn, _, _ = self.ri.dir_bin(pid, w_out[idx])
        if 'once' in self.parts:
            out['once'][idx] = self.Bo[pid, bn]
        if 'multi' in self.parts:
            out['multi'][idx] = self.Bs[pid, bn] + self.Bt[pid, bn]
        return out


class PhysQuery:
    """Physical room query (substitution arm D4 / D2P): couple130.RoomState (rho / pi E_dir per 3.125 cm cell, domain occluding),
    summed over the lights (each light's state ignores occlusion by the other emitter spheres: multi-light limitation)."""
    kind = 'phys'
    parts = ('once',)

    def __init__(self, pl, lights, m_per_cell=64, seed=1302500, rooms=None):
        if rooms is None:
            rooms = []
            for li, lt in enumerate(lights):
                g = torch.Generator(device=DEV); g.manual_seed(seed + li)
                rooms.append(CP.RoomState(pl, lt, m_per_cell, g))
        self.rooms = rooms
        self.prov = CORE.Prov('couple130.RoomState', 'physical', None, {'lights': D.digest(lights)}, note=f'm_per_cell {m_per_cell} seed {seed}')

    def __call__(self, face, uu, vv, x, w_out, ok):
        L = self.rooms[0].lookup(face, uu, vv)
        for r in self.rooms[1:]:
            L = L + r.lookup(face, uu, vv)
        return {'once': L}


def entry_atoms(pl, lights, n, gen, query):
    """Witness A converter: couple130.bounce_atoms with room.lookup replaced by `query` (identical arithmetic and RNG use). Returns
    (Pb, f, d_in, {part: flux [m, 3]}) for the kept atoms (any part > 0)."""
    Pb, f = pl.ports.sample_boundary(n, gen)
    nl = pl.dom.normal(Pb, f)
    u = torch.rand((n, 2), generator=gen, dtype=DT, device=DEV)
    wl = G.cosine_dir(nl, u[:, 0], u[:, 1])
    yw = pl.rigid.to_world_p(Pb); ww = pl.rigid.to_world_d(wl)
    face, uu, vv, t = room_hit_lights(yw, ww, lights)
    ok = face >= 0
    x = yw + torch.where(torch.isfinite(t), t, torch.zeros_like(t))[:, None] * ww
    Lx = query(face, uu, vv, x, -ww, ok)
    fl = {}
    keep = torch.zeros(n, dtype=torch.bool, device=DEV)
    for p, L in Lx.items():
        flux = L * (math.pi * pl.ports.area / n)
        flux = torch.where(ok[:, None], flux, torch.zeros_like(flux))
        fl[p] = flux
        keep |= flux.sum(1) > 0
    return Pb[keep], f[keep], -wl[keep], {p: v[keep] for p, v in fl.items()}


# ====================================================================================================================== exits -> receivers
class CaptureSink:
    """Duck-typed compose130 sink: family receiver maps (compose130.Sink.put arithmetic, WL128 layout [NFAM + 1, NBIN, 3], slot NFAM =
    TIR subset) and the witness-B deposit e[fam] [N * NB, S, 3] (incident irradiance by incident bin at spatial node s, hat weights
    core132.Chart.deposit), plus a flux ledger."""

    def __init__(self, pl, lights, ri, deposit=True):
        self.pl, self.lights, self.ri, self.dep = pl, lights, ri, deposit
        self.maps = torch.zeros((NFAM + 1, S8.NBIN, 3), dtype=DT, device=DEV)
        S = ri.chart.basis.S
        self.e = torch.zeros((NFAM, NC * NB, S, 3), dtype=DT, device=DEV) if deposit else None
        z = lambda: torch.zeros((NFAM, 3), dtype=DT, device=DEV)
        self.put_flux, self.hit_flux, self.dep_flux = z(), z(), z()
        self.n_put = 0; self.n_hit = 0; self.leak = 0
        self.bin_sign = -1.0           # incident bin of the direction toward the source (-w); +1 only for the selftest's flipped control

    def put(self, fam, og, o, w, flux, tir=None, face=None):
        if flux.shape[0] == 0:
            return
        pl = self.pl
        ow = pl.rigid.to_world_p(o); ww = pl.rigid.to_world_d(w)
        fc, u, v, t = room_hit_lights(ow, ww, self.lights)
        idx = S8.bin_index(fc, u, v)
        m = idx >= 0
        self.maps[fam].index_add_(0, idx[m], flux[m])
        if tir is not None:
            mt = m & tir
            self.maps[NFAM].index_add_(0, idx[mt], flux[mt])
        self.put_flux[fam] += flux.sum(0); self.hit_flux[fam] += flux[m].sum(0)
        self.n_put += int(flux.shape[0]); self.n_hit += int(m.sum())
        if not self.dep or not bool(m.any()):
            return
        x = ow[m] + t[m][:, None] * ww[m]
        pid = self.ri.locate(fc[m], x)
        uu, vv = self.ri.chart.uv(pid, x)
        wdep = self.ri.chart.deposit(pid, uu, vv)                                  # [M, S] h~ / m~ (float64)
        bn, _, _ = self.ri.dir_bin(pid, -ww[m] if self.bin_sign < 0 else ww[m])   # incident bin: direction toward the source
        val = flux[m] / self.ri.area[pid][:, None]
        self.e[fam].index_add_(0, pid * NB + bn, wdep[:, :, None] * val[:, None, :])
        mass = torch.as_tensor(self.ri.chart.mass, dtype=DT, device=DEV)[pid]
        self.dep_flux[fam] += ((wdep * mass).sum(1)[:, None] * flux[m]).sum(0)

    def e_fam(self, k):
        """Deposit of family k as an incident functional [N, S, NB, 3]."""
        S = self.e.shape[2]
        return self.e[k].view(NC, NB, S, 3).permute(0, 2, 1, 3).contiguous()

    def closure(self):
        """Flux closure of the deposit: sum_{i, s, bin} m~_s A_i e == flux of the room hits (per family), and the map total."""
        out = {}
        mass = torch.as_tensor(self.ri.chart.mass, dtype=DT, device=DEV)
        for k, fam in enumerate(FAMS):
            hit = self.hit_flux[k]
            row = {'hit_flux': hit.tolist(), 'put_flux': self.put_flux[k].tolist(), 'map_flux': self.maps[k].sum(0).tolist()}
            if self.e is not None:
                ek = self.e_fam(k)                                                  # [N, S, NB, 3]
                dep = torch.einsum('ns,nsbc,n->c', mass, ek, self.ri.area)
                row['deposit_flux'] = dep.tolist()
                row['deposit_vs_hit_rel'] = float((dep - hit).abs().max() / hit.abs().max().clamp(min=1e-300))
            row['map_vs_hit_rel'] = float((self.maps[k].sum(0) - hit).abs().max() / hit.abs().max().clamp(min=1e-300))
            out[fam] = row
        return out


class OpticalSource:
    """One optical source family set (FIX / BOUNCE / BOUNCEM / PASS2): receiver maps, deposits, irradiance per bin, ledgers."""

    def __init__(self, name, sink, ledgers, prov, aux_provs=()):
        self.name, self.sink, self.ledgers, self.prov = name, sink, ledgers, prov
        self.aux_provs = list(aux_provs)                                            # states consumed upstream (witness D chain)
        self.E = sink.maps[:NFAM] / (S8.HB_R ** 2)                                  # [NFAM, NBIN, 3] irradiance (bridge readout)

    def e_dep(self, k):
        return self.sink.e_fam(k)


def make_K(pl, kind, net_seed_ck=None):
    """Boundary response K: 'phys' (PhysK) or 'learn' (frozen WL130 LearnK; material guard ior / alpha == training material)."""
    if kind == 'phys':
        return RS.PhysK(pl.dom), CORE.Prov('response130.PhysK', 'physical', None, {'domain': D.digest(pl.dom.ident())})
    mat = 'ROUGH' if pl.dom.alpha > 0 else 'SMOOTH'
    ior, alpha = LEARNK_MATERIAL[mat]
    if abs(pl.dom.ior - ior) > 1e-12 or abs(pl.dom.alpha - alpha) > 1e-12:
        raise ValueError(f'LearnK material guard: domain ior {pl.dom.ior} alpha {pl.dom.alpha} != training material {ior} / {alpha}')
    ck = Path(net_seed_ck) if net_seed_ck else LEARNK_CK[mat]
    net = RS.Net(mat == 'ROUGH').to(DEV)
    net.load_state_dict(torch.load(ck, map_location=DEV))
    net.eval()
    sha = CORE.sha256_file(ck, normalise_eol=False)
    return RS.LearnK(pl.dom, net), CORE.Prov('response130.LearnK', 'learned', sha, {'domain': D.digest(pl.dom.ident())}, note=str(ck.name))


def compose_source(name, pl, lights, K, atoms_fn, n_atoms, batch, seed, ri, deposit=True, ledger=None, consumed=()):
    """atoms_fn(nb, gen) -> (Pb, f, d_in, flux) for nb boundary samples with flux of an nb-sample estimator; batches are rescaled by
    nb / n_atoms (eval130 convention). Composes with compose130.compose_atoms into a CaptureSink."""
    sink = CaptureSink(pl, lights, ri, deposit)
    g = torch.Generator(device=DEV); g.manual_seed(seed)
    gk = torch.Generator(device=DEV); gk.manual_seed(seed + 977)
    leds = K130.Ledger()
    done = 0
    while done < n_atoms:
        nb = min(batch, n_atoms - done)
        Pb, f, d_in, flux = atoms_fn(nb, g)
        flux = flux * (nb / n_atoms)
        if Pb.shape[0]:
            leds.add(K130.compose_atoms(pl, K, sink, Pb, f, d_in, flux, gk))
        done += nb
    prov = CORE.Prov('compose130.compose_atoms', 'atoms', None, {'lights': D.digest(lights), 'domain': D.digest(pl.ident())},
                     [p.id() for p in consumed], f'source {name}; n_atoms {n_atoms}; seed {seed}')
    if ledger is not None:
        ledger.consume('optical_132.compose_source:' + name, list(consumed), prov)
    return OpticalSource(name, sink, leds.report(), prov)


def build_optics(be, arm, K, ri, query, h2=None, n_atoms=1 << 20, batch=1 << 18, seed=1320700, ledger=None, p_K=None):
    """FIX (per light, superposed into one sink), BOUNCE (the room's outgoing state through `query`), optional BOUNCEM, PASS2."""
    pl, lights = be.pl, be.cfg['lights']
    deposit = arm.receiver == 'h2' and h2 is not None
    out = {}
    consumed = [p_K] if p_K is not None else []
    sink = None; led = {}
    for li, lt in enumerate(lights):
        src = compose_source('FIX', pl, lights, K, lambda nb, g, lt=lt: S8.atoms(pl, lt, nb, g), n_atoms, batch, seed + 11 * li, ri, deposit)
        if sink is None:
            sink = src.sink
        else:
            sink.maps += src.sink.maps
            if deposit:
                sink.e += src.sink.e
            for k_ in ('put_flux', 'hit_flux', 'dep_flux'):
                setattr(sink, k_, getattr(sink, k_) + getattr(src.sink, k_))
        led[f'light{li}'] = src.ledgers
    prov_fix = CORE.Prov('compose130.compose_atoms', 'atoms', None, {'lights': D.digest(lights), 'domain': D.digest(pl.ident())},
                         [p.id() for p in consumed], f'source FIX; n_atoms {n_atoms} per light')
    if ledger is not None:
        ledger.consume('optical_132.build_optics:FIX', consumed, prov_fix)
    out['FIX'] = OpticalSource('FIX', sink, led, prov_fix)
    parts = getattr(query, 'parts', ('once',))
    for part, name in (('once', 'BOUNCE'), ('multi', 'BOUNCEM')):
        if part not in parts:
            continue

        def fn(nb, g, part=part):
            Pb, f, d_in, fl = entry_atoms(pl, lights, nb, g, query)
            return Pb, f, d_in, fl[part]
        out[name] = compose_source(name, pl, lights, K, fn, n_atoms, batch, seed + 101 + (part == 'multi'), ri, deposit, ledger,
                                   consumed + [query.prov])
    if arm.witness_d and h2 is not None and deposit:
        rv = be.revision()
        p_depF = CORE.Prov('optical_132.deposit', 'functional', None, rv, [out['FIX'].prov.id()],
                           'witness B deposit e[patch, s, bin] of source FIX, families summed (Chart.deposit weights) -> PASS2 sender')
        p_yd = CORE.Prov('core132.node_activations', 'functional', h2.ckpt, rv, [p_depF.id(), h2.p_model.id()],
                         'witness D: H2 response of the FIX deposit (sum of families) = the PASS2 sender latent')
        yd = h2.respond(sum(out['FIX'].e_dep(k) for k in range(NFAM)))
        q2 = H2Query(h2, ri, ('once',), latent=yd, latent_prov=p_yd)
        if ledger is not None:
            ledger.consume('optical_132.deposit', [out['FIX'].prov], p_depF)
            ledger.consume('core132.node_activations', [p_depF, h2.p_model], p_yd)
            ledger.consume('optical_132.H2Query', [p_yd, h2.p_model], q2.prov)

        def fn2(nb, g):
            Pb, f, d_in, fl = entry_atoms(pl, lights, nb, g, q2)
            return Pb, f, d_in, fl['once']
        out['PASS2'] = compose_source('PASS2', pl, lights, K, fn2, n_atoms, batch, seed + 211, ri, deposit, ledger,
                                      consumed + [q2.prov, out['FIX'].prov])
        out['PASS2'].aux_provs = [p_depF, p_yd, q2.prov]
    return out


# ====================================================================================================================== arms
@dataclasses.dataclass(frozen=True)
class Arm:
    name: str
    opaque: str = 'h2'          # 'h2' learned opaque state (HIGH at x2) | 'phys' physical continuation (substitution control)
    K: str = 'phys'             # 'phys' PhysK | 'learn' frozen WL130 LearnK
    query: str = 'h2'           # witness A: 'h2' functional query | 'phys' RoomState | 'scalar' bin-table (averaged-state control)
    receiver: str = 'h2'        # 'h2' deposit -> H2 response (learned readout at x1, HIGH_dep at x2) | 'bridge' Lambert rho / pi maps
    parts: tuple = ('once',)    # room outgoing parts entering BOUNCE ('multi' adds BOUNCEM)
    witness_d: bool = False     # second room <-> domain pass (PASS2) and the deposit-derived relation flight (HIGH_dep2)
    opt_depth: int = 64         # bridge readout at camera vertices 1..opt_depth (phys opaque); h2 opaque reads x1 / x2 only
    cam: bool = True            # camera-side excursion for smooth domains (camopt130a.smooth_chain)
    rough_cam: bool = False     # rough domains: run the adjoint diagnostic excursion (plan 2.4 DEFER); its tags are diagnostic only


ARMS = {
    'D2': Arm('D2', 'h2', 'phys', 'h2', 'h2'),                      # integrated framework (learned H2) with PhysK substitution
    'D2P': Arm('D2P', 'phys', 'phys', 'phys', 'bridge'),            # physical substitution everywhere (ownership control)
    'D3': Arm('D3', 'h2', 'learn', 'h2', 'h2', witness_d=True),     # integrated learned H2 + frozen LearnK
    'D4Q': Arm('D4Q', 'h2', 'learn', 'phys', 'h2'),                 # D4: H2 query -> physical outgoing (RoomState)
    'D4R': Arm('D4R', 'h2', 'learn', 'h2', 'bridge'),               # D4: deposition -> physical (Lambert bridge) receiver
    'D3S': Arm('D3S', 'h2', 'learn', 'scalar', 'h2'),               # averaged-state control of witness A (scalar-bin query)
}


def fam_events(src, fam):
    e0, ex0 = SRC_EV[src]
    return e0 + FAM_EV[fam], ex0 and FAM_EXACT[fam]


def ev_label(n, exact):
    return int(n) if exact else f'>={int(n)}'


def ev_class(n):
    return 'EMIT' if n == 0 else ('E1' if n == 1 else ('E2' if n == 2 else 'HIGH'))


# ====================================================================================================================== frame accumulator
class Frame:
    """Component accumulator. declared: {tag: (n_ev, exact, dfam, reach)} pre-created with zeros (the arm's declared tag set); the
    first real contribution to a declared tag must agree with its declared reference family and event label (exact: equal; '>=lo':
    n >= lo). diag_prefixes: tags starting with one of them are diagnostic (kept out of 'components' / frame_xri)."""

    def __init__(self, res, smooth, declared=None, diag_prefixes=()):
        self.res, self.smooth = res, smooth
        self.img, self.events, self.ref = {}, {}, {}
        self.diag = {}
        self.diag_prefixes = tuple(diag_prefixes)
        self.declared = dict(declared or {})
        self.undeclared = set()
        for tag, (n_ev, exact, dfam, reach) in self.declared.items():
            self._create(tag, n_ev, exact, dfam, reach)

    def _create(self, tag, n_ev, exact, dfam, reach):
        self.img[tag] = torch.zeros((self.res * self.res, 3), dtype=DT, device=DEV)
        self.events[tag] = ev_label(n_ev, exact)
        self.ref[tag] = ('EMIT', None, None) if dfam == 'EMIT' else (ev_class(n_ev), dfam, reach)

    def add(self, tag, pix, val, n_ev, exact, dfam, reach=None):
        if tag in self.declared:
            ref = ('EMIT', None, None) if dfam == 'EMIT' else (ev_class(n_ev), dfam, reach)
            assert ref == self.ref[tag], ('declared reference family mismatch', tag, ref, self.ref[tag])
            cur = str(self.events[tag])
            if cur.startswith('>='):
                assert int(n_ev) >= int(cur[2:]), ('declared event lower bound violated', tag, n_ev, cur)
            else:
                assert exact and int(n_ev) == int(cur), ('declared exact event label mismatch', tag, n_ev, exact, cur)
        elif tag not in self.img:
            self.undeclared.add(tag)
            self._create(tag, n_ev, exact, dfam, reach)
        elif not exact or self.events[tag] != ev_label(n_ev, exact):
            cur = self.events[tag]
            lo = min(int(str(cur).lstrip('>=')), int(n_ev))
            self.events[tag] = f'>={lo}'
            assert ev_class(lo) == self.ref[tag][0] or self.ref[tag][0] == 'HIGH' and lo >= 3, (tag, cur, n_ev)
        if pix.numel():
            self.img[tag].index_add_(0, pix, val)

    def count(self, key, v):
        self.diag[key] = self.diag.get(key, 0) + v


def _reach_ls(smooth):
    return 'UNREACH' if smooth else 'REACH'


# ====================================================================================================================== Dr.Jit walk
def _walk(ctx, ray, sampler, depth, on_k):
    """tracer_d01.Ctx.render_b loop (identical RNG consumption and arithmetic for lanes that stay off the domain) + ownership: a lane
    whose ray meets the optical domain ends there (the domain hit is reported). on_k(k, rec) receives numpy arrays per depth."""
    scene = ctx.scene; bctx = mi.BSDFContext()
    thr = mi.Spectrum(1.0); active = B_(True)
    has_obj = B_(bool(ctx.has_obj))
    for k in range(1, depth + 1):
        si = scene.ray_intersect(ray, active)
        em = si.emitter(scene, active)
        valid = active & si.is_valid()
        hit_em = valid & dr.neq(em, None)
        on_dom = valid & ~hit_em & dr.eq(si.shape, ctx.obj) & has_obj
        Le = em.eval(si, hit_em) if k == 1 else None
        arrive = B_(active)
        active &= si.is_valid() & dr.eq(em, None) & (si.wi.z > 1e-6)
        active &= ~on_dom
        bsdf = si.bsdf(ray)
        is_delta = mi.has_flag(bsdf.flags(), mi.BSDFFlags.Delta)
        act = active & ~is_delta
        dsn, emw = scene.sample_emitter_direction(si, sampler.next_2d(), True, act)
        wo = si.to_local(dsn.d)
        act &= wo.z > 1e-6
        fv = bsdf.eval(bctx, si, wo, act)
        v = dr.select(act & (dsn.pdf > 0), thr * fv * emw, 0.0)
        pid, _, _ = ctx.locate(si, -ray.d)
        vals = [active, v[0], v[1], v[2], thr[0], thr[1], thr[2], si.p.x, si.p.y, si.p.z, ray.d.x, ray.d.y, ray.d.z, pid, on_dom, arrive]
        if k == 1:
            vals += [hit_em, Le[0], Le[1], Le[2], ray.o.x, ray.o.y, ray.o.z]
        dr.eval(*vals); dr.sync_thread()
        nl = dr.width(si.p.x)
        a = [np.broadcast_to(np.asarray(x), (nl,)) for x in vals]          # width-1 literals (thr at k = 1) -> lanes
        rec = {'vert': a[0].astype(bool), 'nee': np.stack(a[1:4], 1).astype(np.float64), 'thr': np.stack(a[4:7], 1).astype(np.float64),
               'p': np.stack(a[7:10], 1).astype(np.float64), 'd': np.stack(a[10:13], 1).astype(np.float64), 'pid': a[13].astype(np.int64),
               'dom': a[14].astype(bool), 'arrive': a[15].astype(bool)}
        if k == 1:
            rec.update(em=a[16].astype(bool), Le=np.stack(a[17:20], 1).astype(np.float64), o=np.stack(a[20:23], 1).astype(np.float64))
        on_k(k, rec)
        bs, bw = bsdf.sample(bctx, si, sampler.next_1d(), sampler.next_2d(), active)
        thr = thr * bw
        active &= dr.any(dr.neq(bw, 0.0)) & (bs.wo.z > 1e-6)
        ray = si.spawn_ray(si.to_world(bs.wo))
        sampler.schedule_state(); dr.schedule(ray, thr, active); dr.eval()
        if not dr.any(active):
            break


# ====================================================================================================================== integrated pipeline
class Pipeline:
    """Integrated D01 frame of one configuration and one arm. h2: H2State (required for opaque / query / receiver = 'h2' / 'scalar');
    optics: dict of OpticalSource (built by build_optics when None)."""

    def __init__(self, be, arm, h2=None, optics=None, K=None, n_atoms=1 << 20, optics_seed=1320700, room_query=None, timer=None,
                 ledger=None):
        self.be, self.arm = be, arm
        self.pl, self.lights = be.pl, be.cfg['lights']
        self.smooth = self.pl is None or self.pl.dom.alpha == 0
        self.timer = timer or Timer()
        self.ledger = ledger if ledger is not None else (h2.ledger if h2 is not None else CORE.Ledger())
        self.h2 = h2
        basis = h2.basis if h2 is not None else CORE.Basis()
        self.ri = RoomIndex(be, h2.chart if h2 is not None else be.chart(basis))
        need_h2 = arm.opaque == 'h2' or arm.query in ('h2', 'scalar') or arm.receiver == 'h2'
        if need_h2 and h2 is None:
            raise ValueError(f'arm {arm.name} needs an H2State')
        self.optics = {}
        if self.pl is not None:
            if K is None:
                with self.timer('K_load'):
                    K, self.p_K = make_K(self.pl, arm.K)
            else:
                self.p_K = CORE.Prov('injected K', 'physical' if isinstance(K, RS.PhysK) else 'learned')
            self.K = K
            if optics is None:
                with self.timer('witnessA_query_build'):
                    if arm.query == 'phys':
                        q = room_query or PhysQuery(self.pl, self.lights)
                    elif arm.query == 'scalar':
                        q = ScalarQuery(h2, self.ri, arm.parts)
                    else:
                        q = H2Query(h2, self.ri, arm.parts)
                self.query = q
                with self.timer('optics_compose'):
                    optics = build_optics(be, arm, K, self.ri, q, h2, n_atoms, seed=optics_seed, ledger=self.ledger, p_K=self.p_K)
            self.optics = optics
        self.dep_lat = {}
        self.p_witness = []                                    # witness B / D states consumed by the camera (deposit, response, flight)
        if arm.receiver == 'h2' and h2 is not None:
            rv = be.revision()
            with self.timer('witnessB_response'):
                for sname, src in self.optics.items():
                    p_dep = CORE.Prov('optical_132.deposit', 'functional', None, rv, [src.prov.id()],
                                      f'witness B deposit e[patch, s, bin] of source {sname} by family (Chart.deposit weights)')
                    self.ledger.consume('optical_132.deposit', [src.prov], p_dep)
                    self.p_witness.append(p_dep)
                    p_resp = []
                    for k, fam in enumerate(FAMS):
                        self.dep_lat[(sname, fam)] = h2.respond(src.e_dep(k))
                        pr = CORE.Prov('core132.node_activations', 'functional', h2.ckpt, rv, [p_dep.id(), h2.p_model.id()],
                                       f'witness B: H2 response of the {sname} / {fam} deposit (OPT1L at x1, HIGH_dep at x2)')
                        self.ledger.consume('core132.node_activations', [p_dep, h2.p_model], pr)
                        p_resp.append(pr); self.p_witness.append(pr)
                    if arm.witness_d:
                        yd = sum(self.dep_lat[(sname, fam)] for fam in FAMS)
                        self.dep_lat[(sname, 'D2')] = h2.fly(yd)
                        pf = CORE.Prov('core132.flight', 'functional', h2.ckpt, rv,
                                       [p.id() for p in p_resp] + [h2.p_rel.id(), h2.p_model.id()],
                                       f'witness D: {sname} deposit-derived sender (families summed), one relation flight + response '
                                       '(HIGH_dep2 at x2)')
                        self.ledger.consume('core132.flight', p_resp + [h2.p_rel, h2.p_model], pf)
                        self.p_witness.append(pf)
        self.cam_on = bool(arm.cam and self.pl is not None and (self.smooth or arm.rough_cam))
        self.rough_cam_diag = bool(self.cam_on and not self.smooth)

    # ------------------------------------------------------------------------------------------------ declared tag set
    def _opt_specs(self, spec, m, ex_m, cam, prefix):
        arm, sm = self.arm, self.smooth
        if not self.optics:
            return
        cref = lambda dfam: (_reach_ls(sm) if dfam == 'LS' else 'REACH')
        if arm.receiver == 'bridge':
            ks = (1, 2) if arm.opaque == 'h2' else tuple(k for k in (1, 2, 3) if k <= arm.opt_depth)
            for k in ks:
                lvl = 'OPT1' if k == 1 else ('OPT2' if k == 2 else 'OPTn')
                for sname in self.optics:
                    for fam in FAMS:
                        ne, ex = fam_events(sname, fam)
                        dfam = 'MID' if sname in ('BOUNCE', 'BOUNCEM') else 'LS'
                        reach = 'REACH' if dfam == 'MID' else _reach_ls(sm)
                        name = f'{prefix}{lvl.lower()}_{sname}_{fam}' if cam else f'{lvl}_{sname}_{fam}'
                        spec[name] = (m + k + ne, ex and ex_m and k <= 2, 'CAM' if cam else dfam, cref(dfam) if cam else reach)
        if arm.receiver == 'h2' and self.dep_lat:
            for (sname, fam) in self.dep_lat:
                dfam = 'MID' if sname in ('BOUNCE', 'BOUNCEM') else 'LS'
                reach = 'REACH' if dfam == 'MID' else _reach_ls(sm)
                if fam == 'D2':
                    items = [(f'HIGH_dep2_{sname}', f'high_dep2_{sname}', m + 2 + SRC_EV[sname][0] + 2, False)]
                else:
                    ne, ex = fam_events(sname, fam)
                    items = [(f'OPT1L_{sname}_{fam}', f'opt1L_{sname}_{fam}', m + 1 + ne, ex and ex_m),
                             (f'HIGH_dep_{sname}_{fam}', f'high_dep_{sname}_{fam}', m + 2 + ne, ex and ex_m)]
                for base, cbase, n, exact in items:
                    spec[prefix + cbase if cam else base] = (n, exact, 'CAM' if cam else dfam, cref(dfam) if cam else reach)

    def declared_tags(self):
        """The arm's declared tag set {tag: (n_ev, exact, dfam, reach)} (module docstring table)."""
        arm, sm = self.arm, self.smooth
        spec = {'EMIT': (0, True, 'EMIT', None), 'E1': (1, True, 'opq', 'REACH'), 'E2': (2, True, 'opq', 'REACH')}
        if arm.opaque == 'h2':
            spec['HIGH_single'] = (3, True, 'opq', 'REACH'); spec['HIGH_tail'] = (4, False, 'opq', 'REACH')
        else:
            spec['HIGH_phys'] = (3, False, 'opq', 'REACH')
        if self.pl is None:
            return spec
        self._opt_specs(spec, 0, True, False, '')
        if self.cam_on:
            for tg in EXIT_TAGS:
                mm, ex = {'R': (1, True), 'T0': (2, True), 'T1': (3, True), 'T2p': (4, False)}[tg]
                pre = f'CAM_{tg}_'
                spec[pre + 'emit'] = (mm, ex, 'CAM', 'UNREACH' if sm else 'REACH')
                spec[pre + 'nee1'] = (mm + 1, ex, 'CAM', 'REACH'); spec[pre + 'nee2'] = (mm + 2, ex, 'CAM', 'REACH')
                if arm.opaque == 'h2':
                    spec[pre + 'high_single'] = (mm + 3, ex, 'CAM', 'REACH'); spec[pre + 'high_tail'] = (mm + 4, False, 'CAM', 'REACH')
                else:
                    spec[pre + 'neeH'] = (mm + 3, False, 'CAM', 'REACH')
                self._opt_specs(spec, mm, ex, True, pre)
        return spec

    # ------------------------------------------------------------------------------------------------ per-vertex evaluation
    def _vertex(self, fr, k, rec, sel, pix, w, m, exact_m, prefix, smooth):
        """Contributions at the opaque vertex x_k of lanes `sel` (pixel pix, lane weight w [n, 3], event offset m)."""
        arm, h2 = self.arm, self.h2
        if not bool(sel.any()):
            return
        cam = prefix != ''
        nm = (lambda base, cbase: f'{prefix}{cbase}') if cam else (lambda base, cbase: base)
        dfam_o = 'CAM' if cam else 'opq'
        ps = pix[sel]; ws = w[sel]; ms = m[sel]
        thr = _t(rec['thr'])[sel]
        p = _t(rec['p'])[sel]; d = _t(rec['d'])[sel]
        pid = torch.as_tensor(rec['pid'], device=DEV)[sel]
        assert bool(((pid >= 0) & (pid < NC)).all()), 'opaque vertex outside the carrier'
        m0 = int(ms.min()) if ms.numel() else 0
        # NEE (explicit physical; shadow rays occluded by the domain)
        nee = _t(rec['nee'])[sel]
        if k == 1:
            fr.add(nm('E1', 'nee1'), ps, ws * nee, m0 + 1, exact_m, dfam_o, 'REACH')
        elif k == 2:
            fr.add(nm('E2', 'nee2'), ps, ws * nee, m0 + 2, exact_m, dfam_o, 'REACH')
        else:
            fr.add(nm('HIGH_phys', 'neeH'), ps, ws * nee, m0 + k, False, dfam_o, 'REACH')
        if self.pl is None and arm.opaque == 'phys':
            return
        # bridge readout of the receiver maps (x1 / x2 / x_k) or the learned readout at x1 / H2 deposit response at x2
        face = self.ri.rect[pid]
        if self.optics:
            bridge_k = (arm.receiver == 'bridge' and (k <= 2 if arm.opaque == 'h2' else k <= arm.opt_depth))
            learned_k = arm.receiver == 'h2' and k in (1, 2)
            if bridge_k:
                fu, fv = G.face_uv(p, face)
                idx = S8.bin_index(face, fu, fv)
                ok = idx >= 0
                rho = self.ri.rho[face]
                lvl = 'OPT1' if k == 1 else ('OPT2' if k == 2 else 'OPTn')
                for sname, src in self.optics.items():
                    for kf, fam in enumerate(FAMS):
                        val = torch.zeros_like(thr)
                        val[ok] = thr[ok] * rho[ok] / math.pi * src.E[kf][idx[ok]]
                        ne, ex = fam_events(sname, fam)
                        dfam = 'MID' if sname in ('BOUNCE', 'BOUNCEM') else 'LS'
                        reach = 'REACH' if dfam == 'MID' else _reach_ls(smooth)
                        fr.add(nm(f'{lvl}_{sname}_{fam}', f'{lvl.lower()}_{sname}_{fam}'), ps, ws * val, m0 + k + ne,
                               ex and exact_m and k <= 2, dfam if not cam else 'CAM', reach if not cam else (_reach_ls(smooth) if dfam == 'LS' else 'REACH'))
            if learned_k and self.dep_lat:
                hsp, _, _ = self.ri.chart_hats(pid, p)
                bn, tz, tp = self.ri.dir_bin(pid, -d)
                for (sname, fam), y in self.dep_lat.items():
                    Ls, _ = h2.eval_latent(y, pid, hsp, bn, tz, tp)
                    if fam == 'D2':
                        if k != 2:
                            continue
                        ne, ex = SRC_EV[sname][0] + 1 + 1, False
                        base = f'HIGH_dep2_{sname}'; cbase = f'high_dep2_{sname}'
                    else:
                        ne, ex = fam_events(sname, fam)
                        base = f'OPT1L_{sname}_{fam}' if k == 1 else f'HIGH_dep_{sname}_{fam}'
                        cbase = base.replace('OPT1L', 'opt1L').replace('HIGH_dep', 'high_dep')
                    dfam = 'MID' if sname in ('BOUNCE', 'BOUNCEM') else 'LS'
                    reach = 'REACH' if dfam == 'MID' else _reach_ls(smooth)
                    fr.add(nm(base, cbase), ps, ws * thr * Ls, m0 + k + ne, ex and exact_m, dfam if not cam else 'CAM',
                           reach if not cam else (_reach_ls(smooth) if dfam == 'LS' else 'REACH'))
        # learned opaque HIGH at x2 (single flight functional + broadcast tail)
        if arm.opaque == 'h2' and k == 2:
            hsp, _, _ = self.ri.chart_hats(pid, p)
            bn, tz, tp = self.ri.dir_bin(pid, -d)
            Ls, Lt = h2.eval_latent(h2.y_single, pid, hsp, bn, tz, tp, h2.y_tail)
            fr.add(nm('HIGH_single', 'high_single'), ps, ws * thr * Ls, m0 + 3, exact_m, dfam_o, 'REACH')
            fr.add(nm('HIGH_tail', 'high_tail'), ps, ws * thr * Lt, m0 + 4, False, dfam_o, 'REACH')
            if getattr(self, '_scalar_check', None) is not None:
                self._scalar_check(pid, bn, thr, Ls, Lt)

    # ------------------------------------------------------------------------------------------------ lanes
    def _consume(self, fr, pix, w, m, exact_m, prefix, smooth, first_cb=None):
        def on_k(k, rec):
            if k == 1:
                em = torch.as_tensor(rec['em'], device=DEV)
                if bool(em.any()):
                    Le = _t(rec['Le'])
                    m0 = int(m[em].min())
                    if prefix == '':
                        fr.add('EMIT', pix[em], (w * Le)[em], 0, True, 'EMIT')
                    else:
                        fr.add(f'{prefix}emit', pix[em], (w * Le)[em], m0, exact_m, 'CAM', 'UNREACH' if smooth else 'REACH')
                if first_cb is not None:
                    first_cb(rec)
                elif bool(rec['dom'].any()):
                    fr.count(f'{prefix or "camera_"}domain_reentry_at_k1', int(rec['dom'].sum()))
            elif bool(rec['dom'].any()):
                fr.count(f'{prefix or "camera_"}terminated_at_domain_k{min(k, 3)}', int(rec['dom'].sum()))
            sel = torch.as_tensor(rec['vert'], device=DEV)
            self._vertex(fr, k, rec, sel, pix, w, m, exact_m, prefix, smooth)
        return on_k

    def depth(self):
        return 2 if self.arm.opaque == 'h2' else TD.MAXD

    def render(self, spp, seed, res=None, chunk=16, cam_seed_offset=7919):
        """Integrated frame record (IFACE132): components, events, ref families, frame_xri, provenance, diagnostics."""
        be, arm = self.be, self.arm
        res = res or be.res
        ctx = be.ctx if res == be.res else D.Ctx132(be.cfg, be.cam, res)
        fr = Frame(res, self.smooth, self.declared_tags(), ('CAM_',) if self.rough_cam_diag else ())
        n_pix = res * res
        done = 0; launch = 0
        cam_lanes = []
        while done < spp:
            b = min(chunk, spp - done); n = n_pix * b
            with self.timer('camera_walk'):
                sampler = TD.Rng(seed * 1000003 + launch, n)
                idx = dr.arange(U, n); pixd = idx // b
                px = mi.Point2f(F(pixd % res) + sampler.next_1d(), F(pixd // res) + sampler.next_1d()) / res
                ray, _ = ctx.sensor.sample_ray(0.0, 0.5, px, mi.Point2f(0.5))
                pix = torch.arange(n, device=DEV) // b
                w = torch.full((n, 3), 1.0 / spp, dtype=DT, device=DEV)
                m = torch.zeros(n, dtype=torch.long, device=DEV)
                store = {}

                def first_cb(rec):
                    dom = rec['dom']
                    if dom.any():
                        store['o'] = rec['o'][dom]; store['d'] = rec['d'][dom]; store['pix'] = pix[torch.as_tensor(dom, device=DEV)]

                _walk(ctx, ray, sampler, self.depth(), self._consume(fr, pix, w, m, True, '', self.smooth, first_cb))
                del sampler
            if store and self.cam_on:
                cam_lanes.append(self._camera_excursion(fr, ctx, store, spp, seed, launch, cam_seed_offset))
            done += b; launch += 1
        fr.diag['cam'] = _merge(cam_lanes)
        return self.record(fr, spp, seed, res)

    def _camera_excursion(self, fr, ctx, store, spp, seed, launch, cam_seed_offset):
        """Domain-first camera lanes: object-local excursion (camopt130a smooth_chain / rough_excursion, unchanged) with exact k per
        exit, then the event-offset continuation of every exit with nonzero throughput."""
        pl, K, arm = self.pl, self.K, self.arm
        o = _t(store['o']); d = O.normalize(_t(store['d'])); pixc = store['pix']
        ol = pl.rigid.to_local_p(o); dl = pl.rigid.to_local_d(d)
        hit, _, _ = pl.dom.enter(ol, dl)
        diag = {'domain_first_lanes': int(o.shape[0]), 'torch_enter_miss': int((~hit).sum())}
        ol, dl, pixc = ol[hit], dl[hit], pixc[hit]
        with self.timer('cam_excursion'):
            if self.smooth:
                ex, tr, cl = CA.smooth_chain(pl, {arm.name: K}, ol, dl)
            else:
                gc = torch.Generator(device=DEV); gc.manual_seed(seed * 1009 + launch + 7)
                ex, tr, cl = CA.rough_excursion(pl, K, arm.name, ol, dl, gc)
        kk = torch.cat([torch.full((P.shape[0],), i - 1, dtype=torch.long, device=DEV) for i, P in enumerate(ex.P)]) if ex.P else \
            torch.zeros(0, dtype=torch.long, device=DEV)
        P, wv, tag, sid, plen, thr = ex.cat()
        if P.shape[0] == 0:
            return diag
        T = thr[arm.name]
        keep = T.max(1).values > 0
        P, wv, tag, sid, T, kk = P[keep], wv[keep], tag[keep], sid[keep], T[keep], kk[keep]
        mm = torch.where(kk < 0, torch.ones_like(kk), kk + 2)                     # interface events of the excursion
        assert bool((tag == torch.where(kk < 0, torch.zeros_like(kk), 1 + kk.clamp(max=2))).all()), 'exact k / tag mismatch'
        diag.update(exits=int(P.shape[0]), truncated=tr[arm.name].tolist(), invocations=int(cl[arm.name]),
                    m_hist={int(a): int(b) for a, b in zip(*torch.unique(mm, return_counts=True))})
        ow = pl.rigid.to_world_p(P); ww = pl.rigid.to_world_d(wv)
        oc = (ow + 1e-4 * ww).float().cpu().numpy(); wc = ww.float().cpu().numpy()   # walk_pt86 offset (float32 OptiX re-hit)
        with self.timer('cam_continuation'):
            for ti, tg in enumerate(EXIT_TAGS):
                sel = tag == ti
                if not bool(sel.any()):
                    continue
                s_np = sel.cpu().numpy()
                n = int(sel.sum())
                sampler = TD.Rng(seed * 1000003 + cam_seed_offset * (launch + 1) + 101 * ti, n)
                ray = mi.Ray3f(mi.Point3f(*[F(np.ascontiguousarray(oc[s_np, i])) for i in range(3)]),
                               mi.Vector3f(*[F(np.ascontiguousarray(wc[s_np, i])) for i in range(3)]))
                pix = pixc[sid[sel]]
                w = T[sel] / spp
                m = mm[sel]
                exact = tg != 'T2p'
                _walk(ctx, ray, sampler, self.depth(), self._consume(fr, pix, w, m, exact, f'CAM_{tg}_', self.smooth))
                del sampler
        return diag

    # ------------------------------------------------------------------------------------------------ record
    def record(self, fr, spp, seed, res):
        is_diag = lambda k: bool(fr.diag_prefixes) and k.startswith(fr.diag_prefixes)
        allc = {k: v.view(res, res, 3).cpu().numpy().astype(np.float32) for k, v in fr.img.items()}
        comps = {k: v for k, v in allc.items() if not is_diag(k)}
        dcomps = {k: v for k, v in allc.items() if is_diag(k)}
        events = {k: v for k, v in fr.events.items() if not is_diag(k)}
        mapping = xri_mapping(events)
        fx = np.zeros((9, res, res), np.float32)
        for tag, slot in mapping.items():
            if slot is None:
                continue
            fx[3 * slot:3 * slot + 3] += comps[tag].transpose(2, 0, 1)
        consumed = self.provs()
        p_cam = CORE.Prov('optical_132.camera', 'physical', None, self.be.revision(), [p.id() for p in consumed],
                          f'tracer_d01 render_b lane layout / Rng; spp {spp} seed {seed} res {res}')
        self.ledger.consume('optical_132.camera', consumed, p_cam)
        prov = [p.to_json() for p in consumed + [p_cam]]
        rough_cam = ('off (rough domain: adjoint excursion deferred, plan 2.4)' if (self.pl is not None and not self.smooth
                                                                                 and not self.rough_cam_diag)
                     else ('adjoint diagnostic (camopt130a.rough_excursion): CAM_* tags in diagnostic_components only'
                           if self.rough_cam_diag else 'n/a (smooth domain or no domain)'))
        return {'components': comps, 'events': events, 'ref_family': {k: list(v) for k, v in fr.ref.items() if not is_diag(k)},
                'frame_xri': fx, 'xri_mapping': {k: (None if v is None else ['E1', 'E2', 'HIGH'][v]) for k, v in mapping.items()},
                'diagnostic_components': dcomps, 'diagnostic_events': {k: v for k, v in fr.events.items() if is_diag(k)},
                'diagnostic_ref_family': {k: list(v) for k, v in fr.ref.items() if is_diag(k)},
                'provenance': prov, 'ledger_rows': len(self.ledger.rows), 'diagnostics': fr.diag,
                'meta': {'arm': dataclasses.asdict(self.arm), 'spp': spp, 'seed': seed, 'res': res, 'config': self.be.cfg['name'],
                         'smooth': self.smooth, 'revision': self.be.revision(), 'rough_cam': rough_cam,
                         'declared_tags': len(fr.declared), 'undeclared_tags': sorted(fr.undeclared),
                         'optics_ledgers': {k: v.ledgers for k, v in self.optics.items()}}}

    def provs(self):
        """Every state the camera consumes: H2 model / relation / source / state, K, the witness-A query, the optical sources (and the
        witness-D chain behind PASS2), and the witness-B / witness-D deposit, response and flight states."""
        out = []
        if self.h2 is not None:
            out += [self.h2.p_model, self.h2.p_rel, self.h2.p_src, self.h2.p_state]
        if self.optics:
            out.append(self.p_K)
            if hasattr(self, 'query'):
                out.append(self.query.prov)
            for s_ in self.optics.values():
                out += s_.aux_provs + [s_.prov]
        out += self.p_witness
        seen, uniq = set(), []
        for p in out:
            if p.id() not in seen:
                seen.add(p.id()); uniq.append(p)
        return uniq


def _merge(rows):
    out = {}
    for r in rows:
        for k, v in r.items():
            if isinstance(v, (int, float)):
                out[k] = out.get(k, 0) + v
            elif isinstance(v, dict):
                d = out.setdefault(k, {})
                for a, b in v.items():
                    d[a] = d.get(a, 0) + b
            elif isinstance(v, list):
                out[k] = [x + y for x, y in zip(out.get(k, [0] * len(v)), v)]
    return out


def xri_mapping(events):
    """Declared ownership mapping into the historical XRI frame [E1, E2, HIGH] (plan 8.1): EMIT (0 events) excluded (added after
    reconstruction); event 1 -> E1 slot, event 2 -> E2 slot (optical LOW events included), >= 3 -> HIGH."""
    out = {}
    for tag, ev in events.items():
        lo = int(str(ev).lstrip('>='))
        if str(ev).startswith('>='):
            assert lo >= 3, (tag, ev)
            out[tag] = 2
        else:
            out[tag] = {0: None, 1: 0, 2: 1}.get(lo, 2)
    return out


def ref_bucket(fam):
    """Integrated (event class, domain family, reach) -> d01_132.TAG_NAMES bucket name."""
    ec, dfam, reach = fam
    if ec == 'EMIT':
        return 'EMIT'
    return f'{ec}_opq_{reach}' if dfam == 'opq' else f'{ec}_dom_{dfam}_{reach}'


REF_MAP_DOC = ('integrated tag -> reference bucket: EMIT -> EMIT; E1 / E2 / HIGH_* (opaque) -> {E1,E2,HIGH}_opq_REACH; OPT*/HIGH_dep* '
               'of FIX / PASS2 -> {class}_dom_LS_{UNREACH smooth | REACH rough}; of BOUNCE / BOUNCEM -> {class}_dom_MID_REACH; CAM_* -> '
               '{class}_dom_CAM_{reach} (emit kind and LS-type opt kinds: UNREACH smooth / REACH rough; others REACH); class from the '
               'R0 event count (1 E1, 2 E2, >= 3 HIGH).')


def family_totals(rec, include_diag=False):
    """Image-mean totals per reference bucket and per (class, dfam) group from one record (include_diag: also the diagnostic
    components, e.g. the rough adjoint camera excursion)."""
    by_b, by_g = {}, {}
    items = [(t_, i_, rec['ref_family'][t_]) for t_, i_ in rec['components'].items()]
    if include_diag:
        items += [(t_, i_, rec['diagnostic_ref_family'][t_]) for t_, i_ in rec.get('diagnostic_components', {}).items()]
    for tag, img, fam in items:
        fam = tuple(fam)
        b = ref_bucket(fam)
        v = img.astype(np.float64).mean((0, 1))
        by_b[b] = by_b.get(b, 0) + v
        g = 'EMIT' if fam[0] == 'EMIT' else f'{fam[0]}_{fam[1]}'
        by_g[g] = by_g.get(g, 0) + v
    return by_b, by_g


def ref_totals(ref):
    """reference_tagged [res, res, NTAG, 3] -> image means per bucket and per (class, dfam) group (REACH + UNREACH)."""
    by_b, by_g = {}, {}
    for i, n in enumerate(D.TAG_NAMES):
        if n == 'TOTAL' or n.startswith('EMITVIS_chain'):
            continue
        v = ref[:, :, i].astype(np.float64).mean((0, 1))
        by_b[n] = v
        if n == 'EMIT':
            g = 'EMIT'
        else:
            p = n.split('_')
            g = f'{p[0]}_{p[1]}' if p[1] == 'opq' else f'{p[0]}_{p[2]}'
        by_g[g] = by_g.get(g, 0) + v
    return by_b, by_g


Z_EQUIV = 3.0                 # flag threshold: two-sided tail of a normal z = 3 (p = 2.7e-3), applied as a Student-t quantile
MIN_NONZERO_BATCHES = 3       # fewer nonzero batches on either side -> 'unresolved' (batch-means SE not usable)


def t_crit(dof, z=Z_EQUIV):
    """Student-t quantile with the same two-sided tail probability as a normal z."""
    from scipy import stats as _st
    p = _st.norm.sf(z)
    return float(_st.t.isf(p, dof)) if math.isfinite(dof) and dof > 0 else float(z)


def compare_families(int_batches, ref_batches, key='group'):
    """Per family ratio integrated / reference (channel sum) with batch-means standard errors and a Welch t statistic
    (Welch-Satterthwaite dof; flag at the t quantile with the two-sided tail of normal z = 3). Verdicts: 'double_count_suspect' /
    'omission' (|t| above the quantile), 'consistent', 'both_zero', or 'unresolved' when either side has fewer than
    MIN_NONZERO_BATCHES nonzero batches or a zero combined SE (e.g. a rare-event reference bucket that is exactly 0 in every batch:
    its SE is 0 and a z from the integrated SE alone is not a test)."""
    def stats(rows):
        keys = sorted(set().union(*[r.keys() for r in rows]))
        out = {}
        for k in keys:
            x = np.array([float(np.sum(r.get(k, 0.0))) for r in rows])
            out[k] = (x.mean(), x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float('nan'), int((x != 0).sum()), len(x))
        return out
    I = stats(int_batches); R = stats(ref_batches)
    rows = {}
    for k in sorted(set(I) | set(R)):
        mi_, si_, nzi, ni = I.get(k, (0.0, 0.0, 0, len(int_batches))); mr, sr, nzr, nr = R.get(k, (0.0, 0.0, 0, len(ref_batches)))
        r = {'integrated': mi_, 'integrated_se': si_, 'reference': mr, 'reference_se': sr, 'diff': mi_ - mr,
             'diff_se': math.sqrt(si_ ** 2 + sr ** 2), 'nonzero_batches_integrated': nzi, 'nonzero_batches_reference': nzr,
             'batches_integrated': ni, 'batches_reference': nr}
        if mr > 0:
            r['ratio'] = mi_ / mr
            r['ratio_se'] = math.sqrt((si_ / mr) ** 2 + (mi_ * sr / mr ** 2) ** 2)
        if nzi == 0 and nzr == 0:
            r['verdict'] = 'both_zero'
            rows[k] = r
            continue
        if nzi < MIN_NONZERO_BATCHES or nzr < MIN_NONZERO_BATCHES or not r['diff_se'] > 0:
            r['verdict'] = 'unresolved'
            r['unresolved_reason'] = (f'nonzero batches integrated {nzi} / reference {nzr} (< {MIN_NONZERO_BATCHES}) or zero SE '
                                      f'(reference SE {sr:.3g}); no test')
            rows[k] = r
            continue
        vi, vr = si_ ** 2, sr ** 2
        dof = (vi + vr) ** 2 / ((vi ** 2 / (ni - 1) if ni > 1 and vi > 0 else 0.0) + (vr ** 2 / (nr - 1) if nr > 1 and vr > 0 else 0.0))
        r['t'] = (mi_ - mr) / r['diff_se']
        r['dof'] = dof
        r['t_crit'] = t_crit(dof)
        r['z_excess'] = r['t']                                                     # kept for older readers (it is the Welch t)
        r['verdict'] = ('double_count_suspect' if r['t'] > r['t_crit'] else ('omission' if r['t'] < -r['t_crit'] else 'consistent'))
        rows[k] = r
    return rows


def flags_of(rows):
    """Non-consistent rows of a compare_families table (flags and unresolved rows)."""
    return {k: {q: r.get(q) for q in ('verdict', 'ratio', 'ratio_se', 't', 'dof', 't_crit', 'integrated', 'reference',
                                       'nonzero_batches_integrated', 'nonzero_batches_reference')}
            for k, r in rows.items() if r['verdict'] not in ('consistent', 'both_zero')}


def cam_split_totals(rec, include_diag=False):
    """Integrated CAM groups split into emitter-via-chain ('{class}_CAM_emit': the CAM_*_emit tags) and the rest, plus per-exit
    totals ('{class}_CAM_<exit>', integrated only: no reference counterpart)."""
    out = {}
    items = [(t_, i_, rec['ref_family'][t_]) for t_, i_ in rec['components'].items()]
    if include_diag:
        items += [(t_, i_, rec['diagnostic_ref_family'][t_]) for t_, i_ in rec.get('diagnostic_components', {}).items()]
    for tag, img, fam in items:
        ec, dfam, _ = fam
        if dfam != 'CAM':
            continue
        v = img.astype(np.float64).mean((0, 1))
        key = f"{ec}_CAM_{'emit' if tag.endswith('_emit') else 'rest'}"
        out[key] = out.get(key, 0) + v
        sub = tag.split('_')[1]
        out[f'{ec}_CAM_{sub}'] = out.get(f'{ec}_CAM_{sub}', 0) + v
    return out


def ref_cam_split(ref):
    """Reference CAM groups split by the EMITVIS_chain_{class} buckets (camera -> delta chain -> emitter) and the rest."""
    nm = {n: i for i, n in enumerate(D.TAG_NAMES)}
    rr = {}
    for ec in ('E1', 'E2', 'HIGH'):
        cam = ref[:, :, nm[f'{ec}_dom_CAM_REACH']] + ref[:, :, nm[f'{ec}_dom_CAM_UNREACH']]
        ev = ref[:, :, nm[f'EMITVIS_chain_{ec}']]
        rr[f'{ec}_CAM_emit'] = ev.astype(np.float64).mean((0, 1))
        rr[f'{ec}_CAM_rest'] = (cam - ev).astype(np.float64).mean((0, 1))
    return rr


def _only(rows, suffixes=('emit', 'rest')):
    return [{k: v for k, v in r.items() if k.split('_')[-1] in suffixes} for r in rows]


# ====================================================================================================================== D1 historical frame
def load_d1(scene='A_SPH', view='V0', root=REPO / 'results' / 'cam130a' / 'scenes'):
    """D1 (historical WL130A frame, produced by the historical code itself): eval130a.frames on the stored images npz."""
    import eval130a as E
    z = E.load_view(Path(root) / scene / f'images_{view}.npz')
    return E.frames(z), {'path': str(Path(root) / scene / f'images_{view}.npz'), 'keys': sorted(z.keys())}


# ====================================================================================================================== selftest
def _rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def _js(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch.is_tensor(o):
        return o.detach().cpu().numpy().tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def random_h2(basis, seed=132701):
    """Random-init ECROH2 (the D01 checkpoint does not exist yet): CPU init with a fixed generator, then moved by H2State."""
    torch.manual_seed(seed)
    return CORE.ECROH2(basis)


def means(rec):
    return {k: [float(x) for x in v.astype(np.float64).mean((0, 1))] for k, v in rec['components'].items()}


def check_bin_convention(be, ri, n=1 << 18, seed=1321301):
    """Deposit addressing vs the tracer: (a) RoomIndex patch frames PT / PB / PN vs tracer_d01 Ctx.frame; (b) for Dr.Jit ray hits on
    room rects, RoomIndex.locate + dir_bin(-d) (the CaptureSink.put deposit address: patch, bin of the direction toward the ray origin)
    vs tracer_d01 Ctx.locate(si, -ray.d) (the address the camera readout and the relation use)."""
    ctx = be.ctx
    pidd = U(np.arange(NC, dtype=np.uint32))
    t_, b_, n_ = ctx.frame(pidd)
    fr = [np.stack([np.asarray(v[c], np.float64) for c in range(3)], 1) for v in (t_, b_, n_)]
    out = {'frame_max_abs_diff': {k: float(np.abs(a - getattr(ri, k).cpu().numpy()).max()) for k, a in zip(('PT', 'PB', 'PN'), fr)}}
    corners = []
    for r in D.C.rects():
        c, u, v, hu, hv = (np.asarray(r[i], np.float64) for i in range(1, 6))
        for su in (-1, 1):
            for sv in (-1, 1):
                corners.append(c + su * hu * u + sv * hv * v)
    corners = np.array(corners); lo, hi = corners.min(0), corners.max(0)
    rs = np.random.default_rng(seed)
    o = lo + (0.1 + 0.8 * rs.random((n, 3))) * (hi - lo)
    d = rs.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    o32, d32 = o.astype(np.float32), d.astype(np.float32)
    ray = mi.Ray3f(mi.Point3f(*[F(np.ascontiguousarray(o32[:, i])) for i in range(3)]),
                   mi.Vector3f(*[F(np.ascontiguousarray(d32[:, i])) for i in range(3)]))
    si = ctx.scene.ray_intersect(ray)
    em = si.emitter(ctx.scene)
    ok_tr = si.is_valid() & dr.eq(em, None) & ~(dr.eq(si.shape, ctx.obj) & B_(bool(ctx.has_obj)))
    pid_tr, bn_tr, _ = ctx.locate(si, -ray.d)
    dr.eval(ok_tr, pid_tr, bn_tr, si.t); dr.sync_thread()
    ok_tr = np.asarray(ok_tr).astype(bool); pid_tr = np.asarray(pid_tr).astype(np.int64); bn_tr = np.asarray(bn_tr).astype(np.int64)
    t_tr = np.asarray(si.t, np.float64)
    ot = _t(o32.astype(np.float64)); dt_ = _t(d32.astype(np.float64)); dt_ = dt_ / dt_.norm(dim=1, keepdim=True)
    face, uu, vv, tt = room_hit_lights(ot, dt_, be.cfg['lights'])
    okt = (face >= 0).cpu().numpy()
    x = ot + torch.where(torch.isfinite(tt), tt, torch.zeros_like(tt))[:, None] * dt_
    pid = ri.locate(face, x)
    bn, _, _ = ri.dir_bin(pid, -dt_)
    pid = pid.cpu().numpy(); bn = bn.cpu().numpy(); tt = tt.cpu().numpy()
    both = ok_tr & okt & (pid_tr >= 0) & (np.abs(t_tr - tt) < 1e-4 * np.maximum(1.0, tt))
    nb_ = int(both.sum())
    out.update(n_rays=n, n_compared=nb_, pid_mismatch=int((pid[both] != pid_tr[both]).sum()),
               bin_mismatch=int((bn[both] != bn_tr[both]).sum()),
               bin_mismatch_frac=float((bn[both] != bn_tr[both]).mean()) if nb_ else float('nan'),
               note='float64 torch vs float32 Dr.Jit addresses of the same hits; a mismatch can only come from a direction within float32 '
                    'rounding of a bin edge')
    return out


def check_deposit_semantics(be_none, n=1 << 24, batch=1 << 20, seed=1321311):
    """Semantic check of the witness-B deposit (incident bin, irradiance normalisation) on the NONE fixture: light-emission atoms of the
    configuration's light (point-source approximation of the sphere emitter: isotropic atoms from the centre, atom power
    4 pi^2 R^2 L / n, the same pi L (R / r)^2 cos irradiance) are deposited by CaptureSink.put and compared per (patch, bin) with the
    independent tracer-based d01_132.source s [N, 64, 3] (NEE, bin of the direction toward the light). Emission model 'sphere': atoms
    leave a uniform point of the emitter sphere in a cosine-distributed direction about its outward normal (the exact Lambertian sphere
    emitter of radiance L, power 4 pi^2 R^2 L); 'point' (isotropic from the centre) is kept as the point-source limit. Controls: two
    independent halves of the deposit (deposit noise floor), a second source estimate with another NEE seed (source noise; the source's
    patch points are fixed, so this underestimates its noise) and the flipped-bin deposit (bin of +w instead of -w), which must disagree."""
    import types
    lt = be_none.cfg['lights'][0]
    riN = RoomIndex(be_none, be_none.chart(CORE.SCALAR))
    shim = types.SimpleNamespace(rigid=O.Rigid(None, (0.0, 0.0, 0.0)))
    s_ref, _ = be_none.source([lt], CORE.SCALAR)
    s_ref = torch.as_tensor(s_ref, dtype=DT, device=DEV)                             # [N, NB, 3]
    P = 4 * math.pi ** 2 * S8.R_LIGHT ** 2 * O.t3(lt['L'])[None, :]

    s_ref2, _ = be_none.source([lt], CORE.SCALAR, seed=2)
    s_ref2 = torch.as_tensor(s_ref2, dtype=DT, device=DEV)
    c0 = O.t3(lt['pos'])[None, :]

    def dep(nn, sd, sign=-1.0, model='sphere'):
        sk = CaptureSink(shim, [], riN, True); sk.bin_sign = sign
        g = torch.Generator(device=DEV); g.manual_seed(sd)
        done = 0
        while done < nn:
            b = min(batch, nn - done)
            ns = torch.randn((b, 3), generator=g, dtype=DT, device=DEV); ns = ns / ns.norm(dim=1, keepdim=True)
            if model == 'sphere':
                u = torch.rand((b, 2), generator=g, dtype=DT, device=DEV)
                w = G.cosine_dir(ns, u[:, 0], u[:, 1]); o = c0 + S8.R_LIGHT * ns
            else:
                w = ns; o = c0.expand(b, 3).contiguous()
            sk.put(0, None, o, w, (P / nn).expand(b, 3).contiguous())
            done += b
        return sk.e_fam(0)[:, 0]                                                     # [N, NB, 3] (S = 1)
    L_ = be_none.L
    PO, PE1, PE2 = _t(L_.PO[:NC]), _t(L_.PE1[:NC]), _t(L_.PE2[:NC])

    def gather(per, sd):
        """Independent gather estimate (receiver side): uniform points over every patch, uniform cone sampling of the sphere seen
        from the point (geom121.cone_sample), E += L Omega cos, bin of the direction TOWARD the light (core132.bin_local, verified
        against the tracer by check_bin_convention). The empty NONE room is convex, so nothing occludes the light."""
        g = torch.Generator(device=DEV); g.manual_seed(sd)
        e = torch.zeros((NC * NB, 3), dtype=DT, device=DEV)
        for a in range(0, NC, 64):
            pid = torch.arange(a, min(NC, a + 64), device=DEV).repeat_interleave(per)
            r = torch.rand((pid.shape[0], 4), generator=g, dtype=DT, device=DEV)
            x = PO[pid] + r[:, :1] * PE1[pid] + r[:, 1:2] * PE2[pid]
            w, Om = G.cone_sample(x, c0.expand(pid.shape[0], 3), r[:, 2], r[:, 3])
            cs = (w * riN.PN[pid]).sum(-1)
            val = torch.where(cs[:, None] > 0, (Om * cs)[:, None] * O.t3(lt['L'])[None, :], torch.zeros_like(x))
            bn, _, _ = riN.dir_bin(pid, w)
            e.index_add_(0, pid * NB + bn, val / per)
        return e.view(NC, NB, 3)
    rl1 = lambda a, b: float((a - b).abs().sum() / b.abs().sum())
    gA = gather(8192, seed + 10); gB = gather(8192, seed + 11); gref = 0.5 * (gA + gB)
    out = {'n_atoms': n, 'gather_points_per_patch': 2 * 8192, 'gather_half_vs_half_rel_l1_cells': rl1(gA, gB),
           'source_seed1_vs_seed2_rel_l1_cells': rl1(s_ref2, s_ref), 'tracer_source_vs_gather_rel_l1_cells': rl1(s_ref, gref),
           'tracer_source_vs_gather_patch_rel_l1': rl1(s_ref.sum(1), gref.sum(1))}
    for model in ('sphere', 'point'):
        dA = dep(n // 2, seed, model=model); dB = dep(n // 2, seed + 1, model=model)
        dfull = 0.5 * (dA + dB)
        out[model] = {'deposit_vs_gather_rel_l1_cells': rl1(dfull, gref), 'deposit_vs_tracer_source_rel_l1_cells': rl1(dfull, s_ref),
                      'deposit_half_vs_half_rel_l1_cells': rl1(dA, dB),
                      'deposit_vs_gather_patch_rel_l1': rl1(dfull.sum(1), gref.sum(1)),
                      'total_irradiance_ratio_vs_gather': (dfull.sum() / gref.sum()).item()}
    out['sphere']['flipped_bin_vs_gather_rel_l1_cells'] = rl1(dep(n // 2, seed + 2, sign=+1.0), gref)
    out['expected_noise_rel_l1_full_deposit_vs_gather'] = 0.5 * math.hypot(out['sphere']['deposit_half_vs_half_rel_l1_cells'],
                                                                           out['gather_half_vs_half_rel_l1_cells'])
    out['note'] = ('gather = receiver-side estimate over the whole patch (the deposit reference); s_ref = tracer d01_132.source (64 fixed '
                   'points x 64 NEE samples per patch: its fixed points give a spatial sampling error that seed changes do not show)')
    return out


def check_scalar_high_vs_tracer(be_none, spp=8, seed=1321321, chunk=8):
    """Native scalar mode HIGH vs an independent tracer readout on the NONE fixture: the integrated HIGH_single + HIGH_tail of a scalar
    (S = A = 1) H2 state vs tracer_d01 Ctx.camera(tables=[Bs + Bt]) readout thr * T[pid, bin] at the R1 event-2 vertex x2 (same
    camera sampler, lane layout and RNG consumption)."""
    h2n = H2State(be_none, random_h2(CORE.SCALAR), CORE.SCALAR)
    pp_ = Pipeline(be_none, ARMS['D2'], h2=h2n)
    rec = pp_.render(spp, seed, chunk=chunk)
    _, Bs, Bt = h2n.tables()
    T = (Bs + Bt).float().cpu().numpy().ravel()
    _, rd, miss = be_none.ctx.camera(spp, seed, tables=[{'T': T, 'sub': 1}], chunk=chunk)
    tr = rd[:, :, 0].sum(2)                                                          # classes (non-dielectric + dielectric outer)
    mine = rec['components']['HIGH_single'].astype(np.float64) + rec['components']['HIGH_tail'].astype(np.float64)
    return {'rel_max': _rel(mine, tr), 'abs_max': float(np.abs(mine - tr).max()), 'image_ratio': float(mine.sum() / max(tr.sum(), 1e-300)),
            'pixels_rel_gt_1e-5': int((np.abs(mine - tr) > 1e-5 * np.maximum(np.abs(tr), 1e-12)).any(-1).sum()),
            'tracer_address_miss_frac': float(miss[0]), 'spp': spp,
            'note': 'tracer walk keeps back-face vertices active (render_b does not); float32 Dr.Jit scatter vs float64 torch sums'}


def check_two_light_frames(res, basis, arms=('D2P', 'D2'), spp=4, seed=1321331, n_atoms=1 << 17):
    """Frame-level superposition in the lights: configuration {A, B} vs {A, B0} + {A0, B} (X0 = the same emitter sphere with zero
    radiance, so the scene geometry, emitter selection and every RNG stream are identical). Lights placed so that neither sphere
    occludes the other's paths to the domain (A = FIX_LIGHT, B = (-0.6, 1.6, 0.4); SPH centre (0, 0.45, 0)). SPH only (smooth PhysK is
    deterministic; with a rough K the kept-atom set changes the K RNG stream, so superposition holds in expectation only)."""
    lA = S8.FIX_LIGHT; lB = S8.light([-0.6, 1.6, 0.4], 50.0)
    z = lambda l: S8.light(l['pos'], 0.0)
    cfgs = {'AB': [lA, lB], 'A_B0': [lA, z(lB)], 'A0_B': [z(lA), lB]}
    out = {}
    for an in arms:
        recs = {}
        for k, lights in cfgs.items():
            b = D.D01Backend(D.fixture_config('SPH', lights=lights), res=res)
            hh = H2State(b, random_h2(basis), basis) if ARMS[an].opaque == 'h2' or ARMS[an].receiver == 'h2' else None
            recs[k] = Pipeline(b, ARMS[an], h2=hh, n_atoms=n_atoms).render(spp, seed, chunk=spp)
        tags = sorted(recs['AB']['components'])
        same = all(sorted(r['components']) == tags for r in recs.values())
        rel = {}
        for tg in tags:
            a = recs['A_B0']['components'][tg].astype(np.float64) + recs['A0_B']['components'][tg].astype(np.float64)
            b_ = recs['AB']['components'][tg].astype(np.float64)
            rel[tg] = _rel(b_, a) if np.abs(a).max() > 0 or np.abs(b_).max() > 0 else 0.0
        fx = recs['A_B0']['frame_xri'].astype(np.float64) + recs['A0_B']['frame_xri'].astype(np.float64)
        worst = sorted(rel.items(), key=lambda kv: -kv[1])[:5]
        out[an] = {'n_tags': len(tags), 'same_tag_sets': same, 'max_rel_over_tags': max(rel.values()), 'worst5': worst,
                   'frame_xri_rel_max': _rel(recs['AB']['frame_xri'], fx),
                   'nonzero_tags': int(sum(np.abs(recs['AB']['components'][t_]).max() > 0 for t_ in tags))}
    return out


def selftest(out=OUT_DEV / 'optical_132_selftest.json', res=64, quick=False):
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4.0 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    R = {'stack': D.stack_info(), 'code': code_manifest(), 'copied': COPIED, 'started': time.strftime('%Y-%m-%d %H:%M:%S'),
         'ref_map': REF_MAP_DOC, 'res': res}
    T0 = time.perf_counter()
    basis = CORE.Basis()
    tm = Timer()

    def dump():
        R['timing'] = tm.rows
        R['total_s'] = time.perf_counter() - T0
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(R, indent=1, default=_js), encoding='utf8', newline='\n')

    be = {fx: D.D01Backend(D.fixture_config(fx), res=res) for fx in ('SPH', 'RSPH')}
    lt = S8.FIX_LIGHT

    # ---------------------------------------------------------------- 1. witness A: physical query vs WL130 / WL130A bounce atoms (bitwise)
    t = time.perf_counter()
    wa = {}
    for fx, b in be.items():
        pl = b.pl
        g = torch.Generator(device=DEV); g.manual_seed(1302500)
        room = CP.RoomState(pl, lt, 64, g)
        g1 = torch.Generator(device=DEV); g1.manual_seed(77); g2 = torch.Generator(device=DEV); g2.manual_seed(77)
        A = CP.bounce_atoms(pl, lt, 1 << 18, g1, room)
        B = entry_atoms(pl, [lt], 1 << 18, g2, PhysQuery(pl, [lt], rooms=[room]))
        Bt = (B[0], B[1], B[2], B[3]['once'])
        wa[fx] = {'n_atoms_kept': int(A[0].shape[0]), 'bitwise_equal': [bool(torch.equal(x, y)) for x, y in zip(A, Bt)],
                  'all_bitwise': all(bool(torch.equal(x, y)) for x, y in zip(A, Bt)),
                  'rng_state_equal_after': bool(torch.equal(g1.get_state(), g2.get_state())),
                  'flux_sum': A[3].sum(0).tolist()}
    R['witnessA_physical_bitwise'] = wa; R['witnessA_physical_bitwise']['s'] = time.perf_counter() - t
    dump()

    # ---------------------------------------------------------------- 2. H2 states (random init), scalar mode, witness A functional
    t = time.perf_counter()
    h2 = {}
    with tm('h2_state_build'):
        for fx, b in be.items():
            h2[fx] = H2State(b, random_h2(basis), basis)
    h2s = H2State(be['SPH'], random_h2(CORE.SCALAR), CORE.SCALAR)
    ri = RoomIndex(be['SPH'], h2['SPH'].chart)
    pl = be['SPH'].pl
    g = torch.Generator(device=DEV); g.manual_seed(91)
    wq = {}
    # scalar mode: functional evaluation == scalar table lookup at the same points (native scalar parity of the query / readout)
    riS = RoomIndex(be['SPH'], h2s.chart)
    qf = H2Query(h2s, riS, ('once', 'multi')); qs = ScalarQuery(h2s, riS, ('once', 'multi'))
    g1 = torch.Generator(device=DEV); g1.manual_seed(5); g2 = torch.Generator(device=DEV); g2.manual_seed(5)
    Af = entry_atoms(pl, [lt], 1 << 16, g1, qf); As = entry_atoms(pl, [lt], 1 << 16, g2, qs)
    wq['scalar_mode_functional_vs_table'] = {p: _rel(Af[3][p].cpu(), As[3][p].cpu()) for p in ('once', 'multi')}
    # functional (S = A = 9) query vs its scalar-bin control: the bin / patch mean of the functional query equals the table (MC check
    # with uniform points in the patch and uniform directions in the bin)
    h = h2['SPH']
    Bo, _, _ = h.tables()
    nck = 1 << 16
    gg = torch.Generator(device=DEV); gg.manual_seed(3)
    pid = torch.randint(0, NC, (nck,), generator=gg, device=DEV); bn = torch.randint(0, NB, (nck,), generator=gg, device=DEV)
    rr = torch.rand((nck, 4), generator=gg, dtype=DT, device=DEV)
    L_ = be['SPH'].L
    pp = _t(L_.PO[:NC])[pid] + rr[:, :1] * _t(L_.PE1[:NC])[pid] + rr[:, 1:2] * _t(L_.PE2[:NC])[pid]
    hsp, _, _ = ri.chart_hats(pid, pp)
    gq = (torch.arange(8, dtype=DT, device=DEV) + 0.5) / 8          # 8 x 8 midpoint grid: exact for the 3 x 3 tent hats (kinks at 0.5)
    acc = torch.zeros((nck, 3), dtype=DT, device=DEV)
    for qa in gq:
        for qb in gq:
            acc += h.eval_latent(h.u, pid, hsp, bn, qa.expand(nck), qb.expand(nck))[0] / 64
    # spatial average over the patch would need many points; compare per-sample angular mean against the hat-interpolated scalar
    ys = torch.einsum('ms,lmscr->lmcr', hsp.float(), h.u[:, pid])
    Lsc = (h.f['a'][pid, bn].unsqueeze(0) * ys).sum(-1)[0].double()
    wq['functional_angular_mean_vs_phi_free_eval_rel_l1'] = float((acc - Lsc).abs().sum() / Lsc.abs().sum())
    wq['functional_vs_scalar_table_point_rel_l1'] = float((h.eval_latent(h.u, pid, hsp, bn, rr[:, 2], rr[:, 3])[0] - Bo[pid, bn]).abs().sum()
                                                          / Bo[pid, bn].abs().sum())
    wq['note'] = ('random-init ECROH2: the functional-vs-scalar difference is the within-patch / within-bin structure of an untrained '
                  'state (plumbing only); the angular mean check verifies the phi mass normalisation through the query path.')
    R['witnessA_query'] = wq; R['witnessA_query']['s'] = time.perf_counter() - t
    dump()

    # ---------------------------------------------------------------- 3. deposition flux closure (witness B) + deposit vs maps per patch
    t = time.perf_counter()
    dep = {}
    for fx, b in be.items():
        Kp, _ = make_K(b.pl, 'phys')
        rif = RoomIndex(b, h2[fx].chart)
        with tm('optics_FIX_compose_2^20'):
            src = compose_source('FIX', b.pl, [lt], Kp, lambda nb, g_, pl_=b.pl: S8.atoms(pl_, lt, nb, g_), 1 << 20, 1 << 18, 1320701, rif)
        cl = src.sink.closure()
        mass = torch.as_tensor(rif.chart.mass, dtype=DT, device=DEV)
        Ep = torch.zeros((NC, 3), dtype=DT, device=DEV); Em = torch.zeros((NC, 3), dtype=DT, device=DEV)
        for k in range(NFAM):
            Ep += torch.einsum('ns,nsbc->nc', mass, src.e_dep(k))
        # maps per patch: bin centres -> patch (0.78125 cm bins tile the 25 cm patches exactly)
        for fc in range(5):
            nu, nv = S8.FACE_NB[fc]
            iv, iu = torch.meshgrid(torch.arange(nv, device=DEV), torch.arange(nu, device=DEV), indexing='ij')
            uu = (iu.reshape(-1).to(DT) + 0.5) * S8.HB_R; vv = (iv.reshape(-1).to(DT) + 0.5) * S8.HB_R
            x = G.uv_to_world(fc, uu, vv)
            pidm = rif.locate(torch.full_like(iu.reshape(-1), fc), x)
            sl = slice(S8.FACE_OFF[fc], S8.FACE_OFF[fc] + nu * nv)
            Em.index_add_(0, pidm, src.sink.maps[:NFAM, sl].sum(0))
        Em = Em / rif.area[:, None]
        dep[fx] = {'closure_by_family': cl, 'ledger': src.ledgers,
                   'max_deposit_vs_hit_rel': max(v['deposit_vs_hit_rel'] for v in cl.values()),
                   'patch_irradiance_deposit_vs_maps_rel_max': float((Ep - Em).abs().max() / Em.abs().max()),
                   'n_put': src.sink.n_put, 'n_hit': src.sink.n_hit}
    dep['note'] = ('closure is the algebraic partition identity of core132.Chart.deposit (sum_s m~_s h~_s / m~_s = 1 per atom) and the '
                   'map check uses the same RoomIndex.locate: both are bookkeeping checks; the incident-bin / direction / normalisation '
                   'semantics are checked separately below (bin_convention, deposit_semantics)')
    R['deposition_closure'] = dep; R['deposition_closure']['s'] = time.perf_counter() - t
    dump()
    t = time.perf_counter()
    with tm('check_bin_convention'):
        R['deposit_bin_convention'] = {fx: check_bin_convention(b, RoomIndex(b, h2[fx].chart)) for fx, b in be.items()}
    be_none = D.D01Backend(D.fixture_config('NONE'), res=res)
    with tm('check_deposit_semantics'):
        R['deposit_semantics'] = check_deposit_semantics(be_none, n=(1 << 22) if quick else (1 << 24))
    R['deposit_semantics']['s'] = time.perf_counter() - t
    dump()

    # ---------------------------------------------------------------- 4. native parity of the opaque part (phys mode) vs tracer_d01
    t = time.perf_counter()
    par = {}
    spp_p = 8 if quick else 16
    pn = Pipeline(be_none, ARMS['D2P'], timer=tm)
    rec = pn.render(spp_p, 1320811, chunk=8)
    rb = be_none.ctx.render_b(spp_p, 1320811, chunk=8)
    cmp_ = {}
    for i, tag in enumerate(('E1', 'E2', 'HIGH_phys')):
        mine = rec['components'][tag].astype(np.float64)
        cmp_[tag] = {'rel_max': _rel(mine, rb[..., i, :]), 'abs_max': float(np.abs(mine - rb[..., i, :]).max()),
                     'image_ratio': float(mine.sum() / max(rb[..., i, :].sum(), 1e-300))}
    par['NONE_phys_vs_render_b'] = cmp_
    import walk130a as W
    psph = Pipeline(be['SPH'], ARMS['D2P'], timer=tm, n_atoms=1 << 16)
    rec_s = psph.render(spp_p, 1320812, chunk=8)
    nr, _ = W.render_n_split(be['SPH'].ctx, spp_p, 1320812, chunk=8)
    par['SPH_E1E2_vs_render_n_split_Nroom'] = {tag: {'rel_max': _rel(rec_s['components'][tag], nr[..., i, :]),
                                                     'abs_max': float(np.abs(rec_s['components'][tag] - nr[..., i, :]).max())}
                                              for i, tag in enumerate(('E1', 'E2'))}
    par['SPH_E1E2_vs_render_n_split_Nroom']['scope'] = (
        'E1 / E2 lane arithmetic and RNG consumption only. It cannot detect an error of the plan-7.3 ownership termination: for the '
        'smooth SPH, NEE at a delta domain vertex is 0 in both codes and termination changes only vertices k >= 3, which are not '
        'compared here. Termination is supported indirectly by HIGH_opq in the ownership comparison.')
    par['note'] = ('lane arithmetic and RNG consumption equal render_b; accumulation: torch float64 index_add of float32 lane values vs '
                   'Dr.Jit float32 scatter_add, so equality holds to float32 accumulation rounding (not bitwise).')
    # scalar mode HIGH: functional evaluate == scalar table lookup thr * (Bs + Bt)[pid, bin] at the same x2 samples
    chk = {'n': 0, 'max_rel_single': 0.0, 'max_rel_tail': 0.0}
    Bo_s, Bs_s, Bt_s = h2s.tables()

    def scal(pid_, bn_, thr_, Ls_, Lt_):
        a1 = Bs_s[pid_, bn_]; a2 = Bt_s[pid_, bn_]
        chk['n'] += int(pid_.shape[0])
        chk['max_rel_single'] = max(chk['max_rel_single'], float((Ls_ - a1).abs().max() / a1.abs().max().clamp(min=1e-300)))
        chk['max_rel_tail'] = max(chk['max_rel_tail'], float((Lt_ - a2).abs().max() / a2.abs().max().clamp(min=1e-300)))
    pss = Pipeline(be['SPH'], ARMS['D2'], h2=h2s, timer=tm, n_atoms=1 << 16)
    pss._scalar_check = scal
    rss = pss.render(4, 1320813, chunk=4)
    chk['scope'] = 'internal: CORE.evaluate vs CORE.bin_mean_tables (two core132 code paths), not an independent tracer readout'
    par['scalar_mode_HIGH_evaluate_vs_table'] = chk
    with tm('check_scalar_high_vs_tracer'):
        par['NONE_scalar_HIGH_vs_tracer_camera_tables'] = check_scalar_high_vs_tracer(be_none, spp=spp_p, seed=1320814)
    R['native_parity'] = par; R['native_parity']['s'] = time.perf_counter() - t
    dump()

    # ---------------------------------------------------------------- 5. superposition / linearity in the light
    t = time.perf_counter()
    sup = {}
    bS = be['SPH']
    lA = S8.FIX_LIGHT; lB = S8.light([-0.6, 1.6, 0.4], 50.0)
    _, sgA = bS.source([lA], basis); _, sgB = bS.source([lB], basis)
    hA = H2State(bS, random_h2(basis), basis, sigma=sgA); hB = H2State(bS, random_h2(basis), basis, sigma=sgB)
    hAB = H2State(bS, random_h2(basis), basis, sigma=sgA + sgB)
    Kp, _ = make_K(bS.pl, 'phys')
    recs = {}
    for name, hh in (('A', hA), ('B', hB), ('AB', hAB)):
        pp_ = Pipeline(bS, Arm('LIN', 'h2', 'phys', 'h2', 'h2', cam=False), h2=hh, K=Kp, n_atoms=1 << 18, timer=tm)
        recs[name] = pp_.render(4, 1320821, chunk=4)
    lin = {}
    for tag in ('HIGH_single', 'HIGH_tail') + tuple(k for k in recs['AB']['components'] if k.startswith(('OPT1L_BOUNCE', 'HIGH_dep_BOUNCE'))):
        a = recs['A']['components'][tag].astype(np.float64) + recs['B']['components'][tag].astype(np.float64)
        b_ = recs['AB']['components'][tag].astype(np.float64)
        lin[tag] = _rel(b_, a) if np.abs(a).max() > 0 else 0.0
    sup['h2_sigma_superposition_rel_max'] = lin
    sup['h2_sigma_superposition_note'] = ('same camera samples and the same random-init model (identical seed); sigma_A + sigma_B '
                                          'vs separate states; the BOUNCE optics depend on the H2 query, so they superpose too')
    # optics: per-light FIX maps / deposits with PhysK smooth (deterministic K)
    rif = RoomIndex(bS, h2['SPH'].chart)
    sA = compose_source('FIX', bS.pl, [lA, lB], Kp, lambda nb, g_: S8.atoms(bS.pl, lA, nb, g_), 1 << 18, 1 << 18, 11, rif)
    sB = compose_source('FIX', bS.pl, [lA, lB], Kp, lambda nb, g_: S8.atoms(bS.pl, lB, nb, g_), 1 << 18, 1 << 18, 12, rif)
    l2 = S8.light(lA['pos'], [2 * x for x in lA['L']])
    s2 = compose_source('FIX', bS.pl, [l2, lB], Kp, lambda nb, g_: S8.atoms(bS.pl, l2, nb, g_), 1 << 18, 1 << 18, 11, rif)
    sA2 = compose_source('FIX', bS.pl, [lA, lB], Kp, lambda nb, g_: S8.atoms(bS.pl, lA, nb, g_), 1 << 18, 1 << 18, 11, rif)
    sup['optics_light_scaling_x2'] = {
        'maps_bitwise': bool(torch.equal(s2.sink.maps, 2 * sA.sink.maps)),
        'deposit_bitwise': bool(torch.equal(s2.sink.e, 2 * sA.sink.e)),
        'maps_rel_max': _rel(s2.sink.maps.cpu(), 2 * sA.sink.maps.cpu()),
        'deposit_rel_max': _rel(s2.sink.e.cpu(), 2 * sA.sink.e.cpu()),
        'same_seed_repeat_maps_rel_max': _rel(sA2.sink.maps.cpu(), sA.sink.maps.cpu()),
        'same_seed_repeat_deposit_rel_max': _rel(sA2.sink.e.cpu(), sA.sink.e.cpu()),
        'note': 'CUDA index_add_ uses atomics (order-nondeterministic float64 sums): the same-seed repeat gives the floor'}
    sup['optics_two_light_sum_note'] = 'maps are accumulated per light into one sink in build_optics (superposition by construction)'
    # full frame scaling L -> 2 L (bitwise expected: power-of-two scaling is exact in IEEE arithmetic)
    for fx, arm in (('SPH', 'D2'), ('RSPH', 'D2P')):
        b0 = be[fx]
        cfg2 = dict(b0.cfg); cfg2['lights'] = [S8.light(l['pos'], [2 * x for x in l['L']]) for l in b0.cfg['lights']]
        cfg2['name'] = b0.cfg['name'] + '_x2'
        b2 = D.D01Backend(cfg2, res=res)
        hh1 = H2State(b0, random_h2(basis), basis) if ARMS[arm].opaque == 'h2' else None
        hh2 = H2State(b2, random_h2(basis), basis) if ARMS[arm].opaque == 'h2' else None
        r1 = Pipeline(b0, ARMS[arm], h2=hh1, n_atoms=1 << 17, timer=tm).render(4, 1320822, chunk=4)
        r2 = Pipeline(b2, ARMS[arm], h2=hh2, n_atoms=1 << 17, timer=tm).render(4, 1320822, chunk=4)
        tags = sorted(set(r1['components']) | set(r2['components']))
        nonbit = {k: _rel(r2['components'][k], 2 * r1['components'][k]) for k in tags
                  if k in r1['components'] and k in r2['components'] and not np.array_equal(r2['components'][k], 2 * r1['components'][k])}
        sup[f'frame_scaling_x2_{fx}_{arm}'] = {'n_tags': len(tags), 'bitwise_tags': len(tags) - len(nonbit), 'non_bitwise_rel': nonbit,
                                               'tags_missing': sorted(set(r1['components']) ^ set(r2['components']))}
    with tm('check_two_light_frames'):
        sup['frame_two_light_superposition_SPH'] = check_two_light_frames(res, basis)
    sup['frame_two_light_note'] = ('frame {A, B} vs {A, B0} + {A0, B} (zero-radiance spheres keep the geometry and every RNG stream); '
                                   'lights placed so neither sphere occludes the other on the optical source paths. The multi-light '
                                   'limitation (inter-emitter occlusion ignored on optical source paths: S8.atoms, RoomState per light) '
                                   'is NOT tested by this and stays a blocking caveat for Stage D items with several lights.')
    R['superposition'] = sup; R['superposition']['s'] = time.perf_counter() - t
    dump()

    # ---------------------------------------------------------------- 6. ownership: physical substitution arm vs tagged reference
    t = time.perf_counter()
    own = {}
    nb_ = 3 if quick else 10
    spp_i, spp_r = (8, 32) if quick else (32, 128)
    for fi, (fx, b) in enumerate(be.items()):
        ib, rb_ = [], []
        bucket_rows_i, bucket_rows_r, cam_i, cam_r = [], [], [], []
        rough = b.pl.dom.alpha > 0
        arm = dataclasses.replace(ARMS['D2P'], rough_cam=True) if rough else ARMS['D2P']
        so = 5000 * fi                                                          # independent camera / optics / reference seeds per fixture
        for bi in range(nb_):
            with tm(f'ownership_D2P_frame_{fx}'):
                pp_ = Pipeline(b, arm, n_atoms=1 << 19, optics_seed=1320900 + so + 37 * bi, timer=tm,
                               room_query=PhysQuery(b.pl, b.cfg['lights'], seed=1302600 + so + bi))
                rec = pp_.render(spp_i, 1320910 + so + bi, chunk=16)
            bb, gg_ = family_totals(rec, include_diag=rough)
            ib.append(gg_); bucket_rows_i.append(bb); cam_i.append(cam_split_totals(rec, include_diag=rough))
            with tm(f'reference_tagged_{fx}'):
                ref, _ = b.reference_tagged(spp_r, 1320950 + so + bi, res=res, chunk=16)
            bb, gg_ = ref_totals(ref)
            rb_.append(gg_); bucket_rows_r.append(bb); cam_r.append(ref_cam_split(ref))
        groups = compare_families(ib, rb_); buckets = compare_families(bucket_rows_i, bucket_rows_r)
        cams = compare_families(_only(cam_i), cam_r)
        own[fx] = {'groups': groups, 'buckets': buckets, 'cam_emit_rest_split': cams,
                   'flags': {'groups': flags_of(groups), 'buckets': flags_of(buckets), 'cam_emit_rest_split': flags_of(cams)},
                   'batches': nb_, 'spp_integrated_per_batch': spp_i, 'spp_reference_per_batch': spp_r,
                   'seeds': {'camera': [1320910 + so, 1320910 + so + nb_ - 1], 'reference': [1320950 + so, 1320950 + so + nb_ - 1],
                             'optics': 1320900 + so, 'room_query': 1302600 + so},
                   'cam_groups_source': ('adjoint diagnostic excursion (rough_cam=True; diagnostic_components)' if rough
                                         else 'smooth camera chain (components)'),
                   'cam_emit_note': ('camera -> delta chain -> emitter components (CAM_*_emit vs EMITVIS_chain_*): rare events in the '
                                     'stochastic reference; while a row is unresolved or its reference has few nonzero batches, the '
                                     'CAM emit-via-chain components are UNVALIDATED (the integrated side splits deterministically)'),
                   'diagnostics_last': rec['diagnostics'], 'events': rec['events'], 'ref_family': rec['ref_family'],
                   'diagnostic_ref_family': rec['diagnostic_ref_family'], 'optics_ledgers_last': rec['meta']['optics_ledgers'],
                   'rough_cam': rec['meta']['rough_cam']}
        dump()
    own['opaque_groups_note'] = ('EMIT / *_opq groups of SPH and RSPH come from independent seeds (per-fixture offset 5000); opaque '
                                 'paths never reach the dielectric BSDF, so they are two independent checks of the same opaque code')
    own['test'] = (f'Welch t on batch means, flag at the Student-t quantile with the two-sided tail of normal z = {Z_EQUIV}; '
                   f'unresolved if < {MIN_NONZERO_BATCHES} nonzero batches on either side or zero combined SE')
    R['ownership_D2P'] = own; R['ownership_D2P']['s'] = time.perf_counter() - t
    dump()

    # ---------------------------------------------------------------- 7. integrated arms smoke (D2, D3, D4Q, D4R, D3S) + timing per component
    t = time.perf_counter()
    import xri_132 as XRI                                                       # stdlib + numpy only (shared IFACE132 frame check)
    arms = {}
    for fx in ('SPH', 'RSPH'):
        for an in ('D2', 'D3', 'D4Q', 'D4R', 'D3S'):
            tma = Timer()
            hh = H2State(be[fx], random_h2(basis), basis)
            pp_ = Pipeline(be[fx], ARMS[an], h2=hh, n_atoms=1 << 19, timer=tma)
            rec = pp_.render(16, 1321000, chunk=16)
            led = pp_.ledger.rows
            pids = {p['id'] for p in rec['provenance']}
            consumed_ids = {c['id'] for r in led for c in r['consumed']} | {r['produced']['id'] for r in led}
            cam_row = [r for r in led if r['operator'] == 'optical_132.camera'][-1]
            ifc = XRI.iface_frame_check(rec)
            arms[f'{fx}_{an}'] = {'iface_frame_check_ok': ifc['ok'],
                                  'iface_frame_check': {k: v for k, v in ifc.items() if k != 'derived_mapping'},
                                  'n_tags': len(rec['components']), 'declared_tags': rec['meta']['declared_tags'],
                                  'undeclared_tags': rec['meta']['undeclared_tags'], 'rough_cam': rec['meta']['rough_cam'],
                                  'n_diagnostic_tags': len(rec['diagnostic_components']),
                                  'provenance_covers_ledger': sorted(consumed_ids - pids) == [],
                                  'ledger_ids_missing_from_provenance': sorted(consumed_ids - pids),
                                  'camera_consumes': sorted({c['producer'] for c in cam_row['consumed']}),
                                  'component_means': means(rec), 'events': rec['events'], 'xri_mapping': rec['xri_mapping'],
                                  'frame_xri_shape': list(rec['frame_xri'].shape),
                                  'frame_xri_vs_components_closure_rel': _xri_closure(rec),
                                  'provenance_ids': [p['id'] for p in rec['provenance']],
                                  'provenance_producers': [p['producer'] for p in rec['provenance']],
                                  'ledger_operators': [r['operator'] for r in led], 'diagnostics': rec['diagnostics'],
                                  'optics_ledger_closure': _ledger_closures(rec['meta']['optics_ledgers']),
                                  'timing': tma.rows}
            dump()
    R['arms_smoke'] = arms; R['arms_smoke']['s'] = time.perf_counter() - t

    # ---------------------------------------------------------------- 8. D1 historical frame loader
    t = time.perf_counter()
    try:
        Fh, info = load_d1('A_SPH', 'V0')
        R['D1_loader'] = {'arms': sorted(Fh), 'shape': list(np.shape(Fh['B2'][0])), 'path': info['path'], 's': time.perf_counter() - t}
    except Exception as e:  # pragma: no cover
        R['D1_loader'] = {'error': repr(e)}
    R['finished'] = time.strftime('%Y-%m-%d %H:%M:%S')
    dump()
    print(json.dumps({k: R[k] for k in ('witnessA_physical_bitwise', 'deposition_closure')}, default=_js)[:3000])
    return R


def _ledger_closures(led, pre=''):
    """Flatten {source: ledger | {light: ledger}} to {'source[/light]': closure_rel}."""
    out = {}
    for k, v in led.items():
        if isinstance(v, dict) and 'closure_rel' in v:
            out[pre + k] = v['closure_rel']
        elif isinstance(v, dict):
            out.update(_ledger_closures(v, pre + k + '/'))
    return out


def _xri_closure(rec):
    """frame_xri channel sum vs the sum of the non-EMIT components (the mapping must neither drop nor duplicate a component)."""
    tot = sum(v.astype(np.float64) for k, v in rec['components'].items() if rec['xri_mapping'][k] is not None)
    fx = rec['frame_xri'].astype(np.float64)
    s = fx[0:3] + fx[3:6] + fx[6:9]
    return _rel(s.transpose(1, 2, 0), tot)


def cam_split(out=OUT_DEV / 'optical_132_camsplit.json', res=64, fx='SPH', nb=12, spp_i=32, spp_r=128):
    """Diagnostic (post-selftest attribution of the CAM groups): integrated CAM_* emitter-via-chain tags vs the reference
    EMITVIS_chain_{class} buckets, and the remaining CAM components vs {class}_dom_CAM minus EMITVIS_chain_{class}; D2P arm,
    independent batches (camera seeds 1321100 + b, reference seeds 1321200 + b)."""
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(1.0, 4.0 * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    T0 = time.perf_counter()
    b = D.D01Backend(D.fixture_config(fx), res=res)
    rows_i, rows_r = [], []
    for bi in range(nb):
        pp_ = Pipeline(b, ARMS['D2P'], n_atoms=1 << 19, optics_seed=1321000 + 37 * bi,
                       room_query=PhysQuery(b.pl, b.cfg['lights'], seed=1302700 + bi))
        rec = pp_.render(spp_i, 1321100 + bi, chunk=16)
        rows_i.append(cam_split_totals(rec, include_diag=True))
        ref, _ = b.reference_tagged(spp_r, 1321200 + bi, res=res, chunk=16)
        rows_r.append(ref_cam_split(ref))
    R = {'fixture': fx, 'res': res, 'batches': nb, 'spp_integrated': spp_i, 'spp_reference': spp_r,
         'compare': compare_families(_only(rows_i), rows_r),
         'integrated_by_exit': {k: float(np.mean([np.sum(r.get(k, 0.0)) for r in rows_i])) for k in sorted(set().union(*rows_i))
                                if k.split('_')[2] not in ('emit', 'rest')},
         'note': 'diagnostic attribution only (labelled post hoc after the selftest ownership section); D2P physical arm',
         'code': code_manifest(), 'stack': D.stack_info(), 's': time.perf_counter() - T0}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(R, indent=1, default=_js), encoding='utf8', newline='\n')
    return R


# ====================================================================================================================== CLI
def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true'); ap.add_argument('--quick', action='store_true')
    ap.add_argument('--res', type=int, default=64)
    ap.add_argument('--out', default=str(OUT_DEV / 'optical_132_selftest.json'))
    ap.add_argument('--camsplit', action='store_true', help='CAM-group attribution diagnostic (writes optical_132_camsplit.json)')
    A = ap.parse_args(argv)
    if A.camsplit:
        cam_split(res=A.res)
    elif A.selftest:
        selftest(Path(A.out), A.res, A.quick)
    else:
        ap.print_help()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    os._exit(0)
