"""WL139B Stages B and C: terminal and complete medium-response compositions of the canonical CoFLO production
(diagnostic, not a production path).

Replicates coflo.transport.compose.coflo_response step by step with the Phase D seeds of one sss configuration and
selects the medium operator per application:

  step 1  q        = R(s, 1)            M #1 on the source state s
  step 2  single   = R(C q, 2)          M #2
  step 3  SE       = R(E, 3)            M #3 on the generated incident field E = generator(geometry, s)
  step 4  learned  = R(C SE, 4)         M #4
  step 5  explicit = R(C single, 5)     M #5

R(x, k) = apply_response(x) (surface groups) + M(x) with medium seed = build seed + 7 k, as in compose._respond.

Arms (all share s, E, every coupling seed, every medium seed and the camera records):
  C0          WL139 MediumOperator at every step (re-run of the Phase D production with its seeds)
  B1, B2      the C0 chain; only the last medium application of each read state is replaced (q: #1, single: #2 on the
              C0 coupling, explicit: #5 on the C0 coupling, learned: #4 on the C0 coupling of the C0 SE)
  C1, C2      every medium application replaced, every dependent state recomputed
  medium operators: 0 = WL139 MediumOperator, 1 = WL139A v2 kernel with the per-address product deposit,
  2 = physical medium walks on the same atoms (diagnostic oracle; same sampled ballistic term as 1)

Outputs per half: reads.npz (each state read at x1, at x2, and at x2 on the medium only; camera L1 / L2 / EMIT; ROIs),
fields.npz (medium-boundary address totals and spatial / angular marginals of every state), log.jsonl, done marker.

  python experiments/coflo139b/compose139b.py OUT [view=sss:0] [halves=0,1] [arms=C0,B,C1,C2] [launches=] [packets=]
                                              [spp=] [phys_packets=] [check=0] [b6=0]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments/coflo139"), str(ROOT), str(ROOT / "experiments/ecro_d01b")]
import phase_d as D                                                     # noqa: E402  (sets the Mitsuba variant)
import phase_c as PC                                                    # noqa: E402
import mitsuba as mi                                                    # noqa: E402
import torch                                                            # noqa: E402
from coflo.physical.interop import release_device_memory, rng, to_dr3, to_torch3, to_torch_rgb   # noqa: E402
from coflo.physical.tracing import medium_walk                          # noqa: E402
from coflo.rendering.transport_camera import TransportCamera            # noqa: E402
from coflo.training import medium_training as MT                        # noqa: E402
from coflo.training.global_training import global_incident              # noqa: E402
from coflo.training.targets import probe_states                         # noqa: E402
from coflo.transport.compose import _couple, _source                    # noqa: E402
from coflo.transport.field import FunctionalField                       # noqa: E402
from coflo.transport.medium import ADD_CHUNK, AtomMediumOperator        # noqa: E402
from coflo.transport.operator import apply_response                     # noqa: E402

V2_KERNEL = ROOT / "results/coflo139a/atom_v2/atom_kernel.pt"
CONFIG_INDEX = {"sss:0": 0, "sss:2": 1}                                  # Phase D sss group order (seed offsets)


class PhysicalMediumOperator:
    """Diagnostic oracle: draws the same atoms as the atom operator (same seed), keeps its sampled ballistic term and
    replaces M_scat by physical medium walks; the scattered exits are deposited on the outgoing lattice."""

    def __init__(self, atom_op, packets=None):
        self.a, self.packets = atom_op, packets

    def __call__(self, incident, out, *, adapter, launches, packets, seed):
        a, car = self.a, self.a.car
        NB = car.NB
        packets = int(self.packets or packets)
        local = FunctionalField.__new__(FunctionalField)
        local.carrier, local.lattice = car, incident.lattice
        local.values = incident.values.view(car.NP, NB, incident.lattice.per, 3)[a.patches].reshape(-1, 3)
        gen = torch.Generator(device=car.device).manual_seed(int(seed))
        for l in range(launches):
            patch, bins, q, flux = local.draw(packets, gen)
            if len(patch) == 0:
                break
            patch = a.patches[patch]
            point, nrm, w = car.rays(patch, bins, q)
            a._ballistic(adapter, patch, bins, q, flux, point, w, out, launches)
            g = rng(len(patch), (int(seed) * 31 + l) & 0x7FFFFFFF)
            pe, we, b, sc = medium_walk(adapter, to_dr3(point, mi.Point3f), to_dr3(-w), g, mi.Bool(True))
            pe, we, bt = to_torch3(pe), to_torch3(we), to_torch_rgb(b)
            ok = sc.torch().bool() & torch.isfinite(bt).all(1) & (bt.sum(1) > 0)
            sel = torch.nonzero(ok)[:, 0]
            for c0 in range(0, len(sel), ADD_CHUNK):
                s_ = sel[c0:c0 + ADD_CHUNK]
                surface = torch.full((len(s_),), a.spec, dtype=torch.long, device=car.device)
                pa, ba, qe, _ = car.address(surface, pe[s_], we[s_])
                out.add(pa, ba, qe, flux[s_].to(torch.float64) * bt[s_].to(torch.float64) / launches)
            del patch, bins, q, flux, point, nrm, w, pe, we, bt, b, sc, ok, sel
        del local
        return out


class Counted:
    """Records every application of a medium operator (focused invocation check)."""

    def __init__(self, op, name, calls):
        self.op, self.name, self.calls = op, name, calls

    def __call__(self, incident, out, **kw):
        t0 = time.time()
        self.op(incident, out, **kw)
        torch.cuda.synchronize()
        self.calls.append(dict(op=self.name, seed=kw["seed"], seconds=time.time() - t0))
        print(json.dumps(dict(call=self.name, seed=kw["seed"], seconds=round(time.time() - t0, 2),
                              gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), at=time.strftime("%H:%M:%S"))), flush=True)
        return out


def medium_marginals(field, op):
    """Medium-boundary address totals [A, 3] and spatial [A, s, 3] / angular [A, a, 3] marginals of a state."""
    car, lat = field.carrier, field.lattice
    s, a = lat.sizes[0] * lat.sizes[1], lat.sizes[2] * lat.sizes[3]
    v = field.values.view(car.NP, car.NB, s, a, 3)[op.patches].reshape(-1, s, a, 3).float()
    return dict(total=v.sum((1, 2)).cpu().numpy(), spatial=v.sum(2).cpu().numpy().astype(np.float32),
                angular=v.sum(1).cpu().numpy().astype(np.float32))


def run_half(out, view, h, arms, L, P, spp, phys_packets, check, b6=0):
    seed = D.P["seeds"]["coflo"] + 100000 * h
    ci = CONFIG_INDEX[view]
    comp = D.components("sss")
    ops = comp["operators"]
    cfg = D.Config(view, comp, ops, seed + 11 * ci)
    fx, car, spatial = cfg.fx, cfg.car, cfg.spatial
    bs = seed + 50 + 11 * ci
    spec, to_object = PC.medium_parts(fx, car)
    calls = []
    k2, _ = MT.load(V2_KERNEL)
    atom = AtomMediumOperator(car, spec, k2, to_object, fx.medium["sigma"], address_product=True)
    M = {0: Counted(cfg.medium, "M0_wl139", calls), 1: Counted(atom, "M1_v2_product", calls),
         2: Counted(PhysicalMediumOperator(AtomMediumOperator(car, spec, k2, to_object, fx.medium["sigma"]), phys_packets),
                    "M2_physical", calls)}
    cam = TransportCamera(fx, car, spp, seed + 77 + 1000 * ci)
    base, samples = cam.trace()
    res = fx.resolution
    img = lambda x: x.reshape(res, res, 3).cpu().numpy().astype(np.float32)
    reads, fields, log = {}, {}, []

    def read(arm, name, field):
        reads[f"{arm}|{name}|x1"] = img(cam.read(samples, field, where="x1"))
        reads[f"{arm}|{name}|x2"] = img(cam.read(samples, field))
        reads[f"{arm}|{name}|x2m"] = img(cam.read(samples, field, medium_only=True))
        for k, v in medium_marginals(field, atom).items():
            fields[f"{arm}|{name}|{k}"] = v

    def respond(inc, step, m):
        o = apply_response(inc, ops, spatial)
        M[m](inc, o, adapter=fx, launches=L, packets=P, seed=bs + 7 * step)
        return o

    def couple(x, sd):
        return _couple(fx, car, x, L, P, bs + sd, cfg.medium)

    def terminal(inc, step, name, ms):
        """Each arm's state of this step from one incident field; the surface response is computed once."""
        surf = apply_response(inc, ops, spatial)
        for arm, m in ms:                       # the replaced arms first, on copies; C0 last, in place (one copy less)
            if arm == "C0":
                continue
            o = FunctionalField(car, 5, 11, values=surf.values.clone())
            M[m](inc, o, adapter=fx, launches=L, packets=P, seed=bs + 7 * step)
            read(arm, name, o)
            del o
            release_device_memory()
        M[0](inc, surf, adapter=fx, launches=L, packets=P, seed=bs + 7 * step)
        read("C0", name, surf)
        return surf

    t = {}
    t0 = time.time()
    s = _source(fx, car, P, L, bs, cfg.medium)
    s_host = s.values.cpu()
    for f_, v in medium_marginals(s, atom).items():
        fields[f"source|{f_}"] = v
    E = global_incident(comp["generator"], cfg.geo, s)
    E_host = E.values.cpu()
    for f_, v in medium_marginals(E, atom).items():
        fields[f"E|{f_}"] = v
    del E
    release_device_memory()
    t["source_generator"] = time.time() - t0
    term = ([("B1", 1), ("B2", 2)] if "B" in arms else []) + [("C0", 0)]
    # C0 and the terminal arms
    t0 = time.time()
    q = terminal(s, 1, "q", term)
    del s
    E1 = couple(q, 101)
    del q
    single = terminal(E1, 2, "single", term)
    del E1
    inc5 = couple(single, 202)
    del single
    terminal(inc5, 5, "explicit", term)
    del inc5
    E = FunctionalField(car, 7, 7, values=E_host.to(car.device))
    SE = respond(E, 3, 0)
    del E
    for f_, v in medium_marginals(SE, atom).items():
        fields[f"C0|SE|{f_}"] = v
    inc4 = couple(SE, 303)
    del SE
    terminal(inc4, 4, "learned", term)
    del inc4
    release_device_memory()
    t["C0_B"] = time.time() - t0
    log.append(dict(event="C0_B", seconds=t["C0_B"]))
    # complete recompositions
    chains = [(a, int(a[1])) for a in arms if a in ("C1", "C2")] + ([("C0check", 0)] if check else [])
    for arm, m in chains:
        t0 = time.time()
        s = FunctionalField(car, 7, 7, values=s_host.to(car.device))
        q = respond(s, 1, m)
        del s
        read(arm, "q", q)
        E1 = couple(q, 101)
        del q
        single = respond(E1, 2, m)
        del E1
        read(arm, "single", single)
        inc5 = couple(single, 202)
        del single
        explicit = respond(inc5, 5, m)
        del inc5
        read(arm, "explicit", explicit)
        del explicit
        E = FunctionalField(car, 7, 7, values=E_host.to(car.device))
        SE = respond(E, 3, m)
        del E
        for f_, v in medium_marginals(SE, atom).items():
            fields[f"{arm}|SE|{f_}"] = v
        inc4 = couple(SE, 303)
        del SE
        learned = respond(inc4, 4, m)
        del inc4
        read(arm, "learned", learned)
        del learned
        release_device_memory()
        t[arm] = time.time() - t0
        log.append(dict(event=arm, seconds=t[arm]))
    if b6:                                      # order-D truncation control: physical event-6 state, same camera records
        t0 = time.time()
        phys = {"b6": FunctionalField(car, 5, 11)}
        probe_states(fx, car, phys, 6, P, L, bs + 916)
        reads["phys|b6|x1"] = img(cam.read(samples, phys["b6"], where="x1"))
        del phys
        release_device_memory()
        t["phys_b6"] = time.time() - t0
    for k in ("L1", "L2", "EMIT"):
        reads[f"base|{k}"] = img(base[k])
    surface, medium = D.pixel_rois(fx)
    reads["roi|surface"], reads["roi|medium"] = surface, medium
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"reads_{view.replace(':', '_')}_h{h}.npz", **reads)
    np.savez_compressed(out / f"fields_{view.replace(':', '_')}_h{h}.npz", **fields)
    rec = dict(view=view, half=h, seed=seed, build_seed=bs, camera_seed=seed + 77 + 1000 * ci, launches=L, packets=P,
               phys_packets=phys_packets or P, spp=spp, arms=arms, timing=t, calls=calls,
               peak_gb=torch.cuda.max_memory_allocated() / 1e9, environment=PC.environment(),
               v2_kernel=str(V2_KERNEL), patches=car.NP)
    (out / f"record_{view.replace(':', '_')}_h{h}.json").write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps(dict(half=h, timing=t, peak_gb=rec["peak_gb"], calls=len(calls))), flush=True)
    del cfg, cam, base, samples, M, atom, s_host, E_host
    release_device_memory()


def main(out, view="sss:0", halves="0,1", arms="C0,B,C1,C2", launches=None, packets=None, spp=None,
         phys_packets=None, check=0, b6=0):
    S = D.S
    L, P = int(launches or S["launches"]), int(packets or S["packets"])
    spp = int(spp or S["camera_spp_per_half"])
    arms = arms.split(",")
    for h in [int(x) for x in str(halves).split(",")]:
        if (out / f"record_{view.replace(':', '_')}_h{h}.json").exists():
            print(f"skip half {h}", flush=True)
            continue
        run_half(out, view, h, arms, L, P, spp, int(phys_packets) if phys_packets else None, int(check),
                 int(b6))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[2:])
    main(Path(sys.argv[1]), **kw)
