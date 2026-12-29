"""Image rows of a scene with several Global generators, on the steps and seeds of coflo.transport.compose.coflo_response.

    python tail_run.py state <protocol.json> --half 0|1 --out DIR [--base] [--arm NAME=GENERATOR ...] [--launches N]
    python tail_run.py score <protocol.json> --out DIR --arm NAME [NAME ...]

GENERATOR is a checkpoint (coflo.training.global_training.load), or compiled:K, the compiled responses without learning on K x K
cells per patch (compiled:K:E1 starts from E1). For the seeds of a half of the family arm, state builds the source state s, the
incident Single-flight state E1 when a generator starts from it, the incident Global state E of every generator and the learned
part of the state, S C S E, and reads it through the camera records of that half.

A half also needs the parts that no generator changes: the camera's own estimates, Single-flight b_2, explicit b_3 and the
light-traced states. WL140's halves hold them (<scene>_family_h<half>.npz in the protocol's folder); the images of the camera's own
estimates are then compared with the stored ones, which shows that the records are the same. For another partition of the scene
--base builds them here (<scene>_base_h<half>.npz).

Every state is also kept as its flux per patch (flux_<name> [patches, 3]).

score adds the parts up per generator and evaluates the rows of scene_run.py: state (against the light-traced states) and camera
(against the path-traced reference), n >= 3, and the total image; and, where the fluxes are there, the patch error of
b_3 + ... + b_(D-1): the relative L2 over the patches from two independent halves of both sides, so without their noise.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "experiments/ecro_d01b"))


def patch_flux(field):
    """[patches, 3] flux of a state per patch."""
    field.flush()
    out = torch.zeros(field.carrier.NP, 3, dtype=torch.float64)
    for part in field.parts:
        v = part.values.view(part.count, -1, 3)
        out[slice(None) if part.patches is None else part.patches.cpu()] = torch.cat([x.to(torch.float64).sum(1).cpu() for x in v.split(256)])
    return out.numpy()


def run_state(P, a):
    from relation_train import configuration
    seed = P["seeds"]["coflo"] + 100000 * a.half
    launches = a.launches or P["launches"]
    t0 = clock = time.time()
    timing = {}

    def lap(key):
        nonlocal clock
        torch.cuda.synchronize()
        timing[key] = time.time() - clock
        clock = time.time()
        print(f"{P['scene']} h{a.half} {key} {timing[key]:.1f}s", flush=True)

    training = P["training"]["record_seed"]
    P["training"]["record_seed"] = seed + 2 - 502                       # the spatial weights of this half
    adapter, car, mats, layout, spatial, ops = configuration(P)
    P["training"]["record_seed"] = training
    import drjit as dr
    import mitsuba as mi
    import reference as REF
    from coflo.physical.interop import release_device_memory
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training import global_training as GT
    from coflo.training.targets import probe_states
    from coflo.transport import compose as K
    from coflo.transport.generator import PatchGeometry
    from coflo.transport.relation_generator import CellGeometry, RelationGenerator
    from coflo.transport.relations import form_factors
    import scenes
    lap("setup")
    out, base_seed, packets = Path(a.out), seed + 50, P["packets"]
    width, height = adapter.resolution
    image = lambda x: x.reshape(height, width, 3).cpu().numpy().astype(np.float32)
    cam = TransportCamera(adapter, car, P["camera_spp_per_half"], seed + 77, batch=P.get("camera_batch", 4))
    base, samples = cam.trace()
    own = {k: image(base[k]) for k in ("EMIT", "L1", "L2")}
    lap("camera_trace")
    same, stored = None, ROOT / P["out"] / f"{P['scene']}_family_h{a.half}.npz"
    if stored.exists():
        z = np.load(stored)
        same = {k: float(np.abs(v - z[k]).max() / max(np.abs(z[k]).max(), 1e-30)) for k, v in own.items()}
        print("camera records against the stored half, largest relative difference", same, flush=True)
    elif not a.base and not (out / f"{P['scene']}_base_h{a.half}.npz").exists():
        raise SystemExit("no stored half of this protocol: run state --base")
    # S (k-th response) and C with the seeds of coflo_response
    S = lambda x, k: K._respond(x, ops, spatial, None, adapter, launches, packets, base_seed + 7 * k, layout)
    C = lambda x, k: K._couple(adapter, car, x, launches, packets, base_seed + k, None, layout=layout)
    models = {}
    for arm in a.arm:
        name, what = arm.split("=", 1)
        if what.startswith("compiled:"):
            _, space, *start = what.split(":")
            models[name] = what, RelationGenerator(depth=P["depth"], space=int(space), prior="compiled", start=(start or ["s"])[0]).cuda().eval(), {}
        else:
            models[name] = what, *GT.load(what)
    starts = {name: getattr(m, "start", "s") for name, (_, m, _) in models.items()}
    s = K._source(adapter, car, packets, launches, base_seed, None, layout)
    lap("source")
    begin, parts = {"s": s}, {}
    if a.base or "E1" in starts.values():
        q = S(s, 1)
        E1 = begin["E1"] = C(q, 101)
        del q
        release_device_memory()
        lap("single_flight")
    if a.base:
        single = S(E1, 2)
        parts["part_single"], parts["flux_single"] = image(cam.read(samples, single)), patch_flux(single)
        incident = C(single, 202)
        del single
        explicit = S(incident, 5)
        del incident
        parts["part_explicit"], parts["flux_explicit"] = image(cam.read(samples, explicit)), patch_flux(explicit)
        del explicit
        release_device_memory()
        lap("explicit")
    if a.arm and "s" not in starts.values():
        del s, begin["s"]
    geometry, info = {}, {}
    for name, (what, model, meta) in models.items():
        key = (model.space, model.angle) if isinstance(model, RelationGenerator) else "canonical"
        if key not in geometry:
            if key == "canonical":
                if P.get("mesh"):
                    geometry[key] = scenes.patch_geometry(P, adapter, car, mats, ops, meta["frame"], any(getattr(m, "sight", 0) for _, m, _ in models.values()))
                else:
                    geometry[key] = PatchGeometry(car, *form_factors(adapter, car, P["relation_rays"], seed + 1),
                                                  GT.patch_response_features(car, mats.group_scale, ops, table=mats.features), meta["frame"])
            else:
                geometry[key] = CellGeometry.build(adapter, car, ops, spatial, layout, model.cells(car), rays=P["relation_rays"], seed=seed + 1)
            lap(f"relation_{key}")
        E = GT.global_incident(model, geometry[key], begin[starts[name]])
        flux = E.total().tolist()
        release_device_memory()
        lap(f"{name}_generator")
        SE = S(E, 3)
        del E
        lap(f"{name}_response")
        incident = C(SE, 303)
        del SE
        lap(f"{name}_coupling")
        learned = S(incident, 4)
        del incident
        img, by_patch = image(cam.read(samples, learned)), patch_flux(learned)
        info[name] = dict(generator=what, start=starts[name], incident_flux=flux, learned_flux=learned.total().tolist(), step=meta.get("step"))
        del learned
        release_device_memory()
        lap(f"{name}_read")
        np.savez_compressed(out / f"{P['scene']}_tail_{name}_h{a.half}.npz", part_learned=img, flux_learned=by_patch)
        (out / f"{P['scene']}_tail_{name}_h{a.half}.json").write_text(json.dumps(dict(
            info[name], half=a.half, launches=launches, camera_difference=same, timing=timing, peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            seconds=time.time() - t0), indent=1), encoding="utf8")
    geometry.clear()
    begin.clear()
    if a.base:
        E1 = s = None
        release_device_memory()
        phys = {k: layout.outgoing_field() for k in ("Y2", "b3", "Yh")}
        probe_states(adapter, car, phys, P["depth"], packets, launches, seed + 900)
        for k in list(phys):
            parts[f"flux_{k}"] = patch_flux(phys[k])
            parts[f"phys_{k}"] = image(cam.read(samples, phys.pop(k)))
        parts.update(patch_area=car.patch_area.cpu().numpy(), patch_group=mats.groups.patch_group.cpu().numpy())
        lap("light_traced_states")
        np.savez_compressed(out / f"{P['scene']}_base_h{a.half}.npz", roi_surface=REF.pixel_rois(mi, dr, adapter), **own, **parts)
        (out / f"{P['scene']}_base_h{a.half}.json").write_text(json.dumps(dict(
            scene=P["scene"], half=a.half, seed=seed, launches=launches, patches=car.NP, partition=P.get("mesh"), layout=layout.describe(), timing=timing,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9, seconds=time.time() - t0), indent=1, default=str), encoding="utf8")
    print("OK", json.dumps(info), flush=True)


def run_score(P, a):
    import stats_b as SB
    here = [Path(a.out) / f"{P['scene']}_base_h{h}.npz" for h in range(2)]
    z = [np.load(f if f.exists() else ROOT / P["out"] / f"{P['scene']}_family_h{h}.npz") for h, f in enumerate(here)]
    parts = ROOT / P.get("frozen_parts", P["out"])
    ref, split = np.load(parts / f"{P['scene']}_R0.npz"), parts / f"{P['scene']}_R0_split.npz"
    against, mask = {"R0": ref["R0"]}, z[0]["roi_surface"] & z[1]["roi_surface"] & ref["surface"]
    if split.exists():                              # the light that never meets a shape outside the carrier (reference_split.py)
        against["rest"] = np.load(split)["rest"]
    pair = lambda key: np.stack([z[0][key], z[1][key]])
    low, phys = pair("part_single") + pair("part_explicit"), pair("phys_Y2") + pair("phys_Yh")
    tails = {"without Global": low}
    if "part_learned" in z[0].files:
        tails.update({"WL140 generator": low + pair("part_learned"), "repeated composition": pair("part_single") + pair("part_explicit_orders")})
    for name in a.arm:
        tails[name] = low + np.stack([np.load(Path(a.out) / f"{P['scene']}_tail_{name}_h{h}.npz")["part_learned"] for h in range(2)])
    rows = []

    def row(kind, name, band, x, r, reference=None):
        st = SB.debiased(x[0], r[0], x[1], r[1], mask)
        energy = float(SB.lum(x.mean(0))[mask].sum() / max(SB.lum(r.mean(0))[mask].sum(), 1e-30))
        rows.append(dict(kind=kind, arm=name, band=band, against=reference, eps=float(st["eps"]), se=st.get("se"), n_eff=st.get("n_eff"), energy=energy,
                         verdict=SB.three_state(st["eps"], st.get("se"), P["tolerance"], st.get("n_eff"), se_max=P["se_max"])))

    for name, r in against.items():
        row("control", "light-traced states", "n3p", phys, r[:, 2], name)
    row("state", "Single-flight", "b2", pair("part_single"), pair("phys_Y2"))
    row("state", "explicit", "b3", pair("part_explicit"), pair("phys_b3"))
    for name, x in tails.items():
        row("state", name, "n3p", x, phys)
        for which, r in against.items():
            row("camera", name, "n3p", x, r[:, 2], which)
            row("camera", name, "total", pair("L1") + pair("L2") + x, r.sum(1), which)
    rest = pair("phys_Yh") - pair("phys_b3")         # b_4 + ... + b_(D-1), what the generator's part stands for: same packets, so b_3 drops out
    for name, x in tails.items():
        row("state", name, "tail", x - low, rest)
    if "flux_Yh" in z[0].files:
        y3, y, explicit = pair("flux_b3"), pair("flux_Yh"), pair("flux_explicit")
        for name in ["without Global", *a.arm]:
            x = 0. * explicit if name == "without Global" else np.stack([np.load(Path(a.out) / f"{P['scene']}_tail_{name}_h{h}.npz")["flux_learned"] for h in range(2)])
            for band, u, r in (("b3..b(D-1)", explicit + x, y), ("b4..b(D-1)", x, y - y3)):
                eps = float(np.sqrt(max(((u[0] - r[0]) * (u[1] - r[1])).sum(), 0.) / (r[0] * r[1]).sum()))
                rows.append(dict(kind="patch", arm=name, band=band, against=None, eps=eps, se=None, n_eff=None, energy=float(u.sum() / r.sum()), verdict=""))
    (Path(a.out) / f"{P['scene']}_tail_scores.json").write_text(json.dumps(dict(scene=P["scene"], rows=rows), indent=1), encoding="utf8")
    for r in rows:
        print(f"{r['kind']:8s} {r['arm']:28s} {r['against'] or '':5s} {r['band']:6s} eps {r['eps']:.4f} se {r['se'] if r['se'] is None else round(r['se'], 4)} energy {r['energy']:.4f} {r['verdict']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("state", "score"))
    ap.add_argument("protocol")
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arm", nargs="*", default=[])
    ap.add_argument("--base", action="store_true", help="also build the parts that no generator changes")
    ap.add_argument("--launches", type=int, default=None)
    a = ap.parse_args()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    import scenes
    P = scenes.protocol(HERE / a.protocol)
    (run_state if a.command == "state" else run_score)(P, a)


if __name__ == "__main__":
    main()
