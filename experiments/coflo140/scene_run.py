"""WL140 target-scene run: the camera-independent states of a mesh scene on its state layout, read by the scene's
camera, with the physical controls of the same configuration.

    python scene_run.py state <protocol.json> --half 0|1      one half: states, camera bands, physical probes
    python scene_run.py score <protocol.json>                 rows against the physical states and against R0

Per half the run builds (seed = protocol seed + 100000 x half):
  layout      per-patch lattices from the declared rule (decided once per scene and arm, reused by both halves)
  operators   one per (group, angular nodes) of the layout: learned family compilers where the BSDF lies in a family,
              the scene's own BSDF elsewhere (labelled oracle); arm 'oracle' uses the scene's BSDF for every group
  state       SceneState: single (b_2) and, with a generator, explicit (b_3) and learned (Global tail)
  camera      EMIT, L1, L2 and the x2 records; every state is read through these records
  orders      explicit repeated composition b_3 .. b_(D-1) from the same Single-flight state (S C repeated)
  physical    light-traced Y2 = b_2, b_3 and Yh = b_3 + .. + b_(D-1) on the same layout, read through the same records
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


def gb():
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2 ** 30


def host_peak_gb():
    """Largest resident host memory of this process so far (GB); None where the platform does not report it."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    except Exception:
        return None


class GpuWatch:
    """Largest device memory of this process as the driver reports it (torch and Dr.Jit together), sampled once a
    second; take() returns the peak since the last call (GB), None where the driver does not list the process."""

    def __init__(self, period=1.0):
        import os
        import subprocess
        import threading
        self.peak, self.last, self.seen, self._stop = 0., 0., False, threading.Event()
        self.others = 0                             # most other compute processes seen on the device at one time
        pid = str(os.getpid())

        def loop():
            while not self._stop.wait(period):
                try:
                    text = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                          capture_output=True, text=True, timeout=10).stdout
                    lines = [line for line in text.splitlines() if "," in line]
                    self.others = max(self.others, sum(1 for line in lines if line.split(",")[0].strip() != pid))
                    for line in lines:
                        owner, used = [x.strip() for x in line.split(",")[:2]]
                        if owner == pid:
                            self.last = float(used) / 1024
                            self.peak, self.seen = max(self.peak, self.last), True
                except Exception:
                    pass

        threading.Thread(target=loop, daemon=True).start()

    def take(self):
        value, self.peak = max(self.peak, self.last), 0.      # a stage shorter than the sampling period: the last reading
        return value if self.seen else None


def run_state(P, half, out):
    import mitsuba as mi
    mi.set_variant("cuda_ad_rgb")
    import materials as M
    import reference as REF
    import scenes
    import drjit as dr
    from coflo.geometry.surfaces import SurfaceCarrier
    from coflo.physical.interop import release_device_memory
    from coflo.physical.mesh_scene import MeshSceneAdapter
    from coflo.rendering.transport_camera import TransportCamera
    from coflo.training import global_training as GT
    from coflo.training.targets import probe_states
    from coflo.transport.compose import explicit_orders
    from coflo.transport.generator import PatchGeometry
    from coflo.transport.operator import LayoutSpatial
    from coflo.transport.relation_generator import CellGeometry, RelationGenerator
    from coflo.transport.relations import form_factors
    from coflo.transport.scene_state import SceneState, module_hash, tensor_hash

    name, arm, depth = P["scene"], P["arm"], P["depth"]
    tag = f"{name}_{arm}"
    f_out = out / f"{tag}_h{half}.npz"
    if f_out.exists():
        print(f"skip {f_out.name}: exists", flush=True)
        return
    seed = P["seeds"]["coflo"] + 100000 * half
    timing, memory, process = {}, {}, {}
    clock, watch = [time.time()], GpuWatch()

    def lap(key):
        torch.cuda.synchronize()
        now = time.time()
        timing[key] = now - clock[0]
        memory[key] = gb()
        process[key] = watch.take()
        clock[0] = now
        torch.cuda.reset_peak_memory_stats()
        print(f"{tag} h{half} {key} {timing[key]:.1f}s peak {memory[key]:.2f} GB", flush=True)

    torch.cuda.reset_peak_memory_stats()
    scene = scenes.load(name, mi)
    adapter = MeshSceneAdapter(scene, P["patch_size"], back=P["back"], sizes=P.get("sizes"), budget=P.get("surface_budget"), mesh=scenes.partition(P))
    car = SurfaceCarrier(adapter.specs, device="cuda")
    width, height = adapter.resolution
    lap("scene_carrier")
    mats = M.SceneMaterials(adapter, car, P["layout_rule"], arm=arm, compilers=M.load_compilers() if arm == "family" else None)
    layout = mats.layout(P["patch_size"], out / f"{tag}_layout.pt")
    layout.storage = P.get("storage")       # 'host': states in host memory, composed window by window
    lap("layout")
    spatial = LayoutSpatial(layout, mats.group_scale, per_node=P["spatial_per_node"], seed=seed + 2)
    lap("spatial_weights")
    ops = mats.operators(layout, spatial, P["layout_rule"]["per_node"], P["seeds"]["operators"], host=P.get("storage") == "host")
    lap("operators")
    generator, geometry, meta = None, None, None
    if P.get("generator"):
        generator, meta = GT.load(ROOT / P["generator"])
        if isinstance(generator, RelationGenerator):
            geometry = CellGeometry.build(adapter, car, ops, spatial, layout, generator.cells(car), rays=P["relation_rays"], seed=seed + 1)
        else:
            F, opened = form_factors(adapter, car, P["relation_rays"], seed + 1)
            geometry = PatchGeometry(car, F, opened, GT.patch_response_features(car, mats.group_scale, ops, table=mats.features),
                                     meta["frame"])
            del F
        lap("generator_geometry")
    identity = dict(scene=name, path=scenes.SCENES[name]["path"], patch_size=P["patch_size"], back=P["back"], sizes=P.get("sizes"),
                    patches=car.NP)
    parameters = dict(operators=tensor_hash(ops))
    if generator is not None:
        parameters["generator"] = module_hash(generator)
    state = SceneState.build(adapter, car, ops, spatial, launches=P["launches"], packets=P["packets"], seed=seed + 50,
                             configuration=identity, parameters=parameters, generator=generator, geometry=geometry,
                             layout=layout)
    timing.update({f"state_{k}": v for k, v in state.timing.items()})
    lap("state_build")
    del geometry
    release_device_memory()
    image = lambda x: x.reshape(height, width, 3).cpu().numpy().astype(np.float32)
    cam = TransportCamera(adapter, car, P["camera_spp_per_half"], seed + 77, batch=P.get("camera_batch", 4))
    base, samples = cam.trace()
    lap("camera_trace")
    imgs = {k: image(base[k]) for k in ("EMIT", "L1", "L2")}
    names = ["single"] + [n for n in ("explicit", "learned") if n in state.fields]
    reads = state.read(cam, samples, names)
    for k, v in reads.items():
        imgs[f"part_{k}"] = image(v)
    lap("camera_read")
    timing["frame"] = timing["camera_trace"] + timing["camera_read"]
    store = None
    if P.get("store_roundtrip") and half == 0:
        # the kept states written to a file, read back as a SceneState and read by the same camera records
        path = out / f"{tag}_state_h{half}.pt"
        t = time.time()
        torch.save(state.to_dict(), path)
        t_save, size = time.time() - t, path.stat().st_size
        del state
        t = time.time()
        state = SceneState.from_dict(torch.load(path, map_location="cpu", weights_only=False), car, layout)
        t_load = time.time() - t
        again = state.read(cam, samples, names)
        store = dict(bytes=size, save_seconds=t_save, load_seconds=t_load, matches=state.matches(identity, parameters, car),
                     reading_max_abs_difference={k: float((again[k] - reads[k]).abs().max()) for k in names},
                     reading_max_abs={k: float(reads[k].abs().max()) for k in names})
        path.unlink()
        del again
        lap("state_store")
    del reads
    if P.get("explicit_orders", True) and depth > 3:
        acc = None
        for k, b in explicit_orders(adapter, car, ops, spatial, state.field("single"), 2, depth - 1,
                                    launches=P.get("explicit_launches", P["launches"]),
                                    packets=P["packets"], seed=seed + 60, layout=layout):
            r = cam.read(samples, b)
            if k == 3:
                imgs["part_order3"] = image(r)
            acc = r if acc is None else acc + r
            del b
            release_device_memory()
        imgs["part_explicit_orders"] = image(acc)
        lap("explicit_orders")
    state_bytes = state.nbytes()
    del state
    release_device_memory()
    phys = {"Y2": layout.outgoing_field(), "b3": layout.outgoing_field()}
    if depth > 3:
        phys["Yh"] = layout.outgoing_field()
    probe_states(adapter, car, phys, depth, P["packets"], P["launches"], seed + 900)
    for k in list(phys):
        imgs[f"phys_{k}"] = image(cam.read(samples, phys[k]))
    del phys
    release_device_memory()
    lap("physical_probes")
    surface = REF.pixel_rois(mi, dr, adapter)
    np.savez_compressed(f_out, roi_surface=surface, **imgs)
    record = dict(scene=name, arm=arm, half=half, seed=seed, depth=depth, patches=car.NP, resolution=[width, height],
                  identity=identity, parameters=parameters, groups=mats.describe(), layout=layout.describe(),
                  operator_count=len(ops), operator_bytes=sum(K.numel() * 4 for K in ops.values()),
                  spatial_bytes=sum(W.numel() * 4 for _, _, W, _, _ in spatial.blocks), state_bytes=state_bytes,
                  state_names=names, texture_lookups_off_surface=mats.groups.missed, timing=timing, peak_torch_gb=memory,
                  storage=P.get("storage") or "device", host_peak_gb=host_peak_gb(), surface_sizes=adapter.sizes,
                  peak_process_gpu_gb=process, state_store=store, generator=P.get("generator"),
                  gpu_other_processes_max=watch.others,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, mitsuba=mi.__version__)
    (out / f"{tag}_h{half}.json").write_text(json.dumps(record, indent=1, default=str), encoding="utf8")
    print(json.dumps(dict(tag=tag, half=half, timing=timing, state_gb=state_bytes / 1e9)), flush=True)


def run_score(P, out):
    import stats_b as SB
    name, arm = P["scene"], P["arm"]
    tag = f"{name}_{arm}"
    z = [np.load(out / f"{tag}_h{h}.npz") for h in range(2)]
    ref = np.load(out / f"{name}_R0.npz")
    R0 = ref["R0"]                                           # [2, 3, H, W, 3]
    mask = z[0]["roi_surface"] & z[1]["roi_surface"] & ref["surface"]
    pair = lambda key: np.stack([z[0][key], z[1][key]])
    has = lambda key: key in z[0].files
    rows = []

    def row(kind, arm_name, against, band, a, r):
        st = SB.debiased(a[0], r[0], a[1], r[1], mask)
        se = st.get("se", float("nan"))
        energy = float(SB.lum(a.mean(0))[mask].sum() / max(SB.lum(r.mean(0))[mask].sum(), 1e-30))
        rows.append(dict(kind=kind, arm=arm_name, against=against, band=band, eps=float(st["eps"]), se=None if se is None else float(se),
                         n_eff=st.get("n_eff"), energy=energy,
                         verdict=SB.three_state(st["eps"], se, P["tolerance"], st.get("n_eff"), se_max=P["se_max"])))

    single = pair("part_single")
    # state space: CoFLO states against physical light-traced states through the same camera records
    row("state", "single", "phys_Y2", "b2", single, pair("phys_Y2"))
    n3 = {}
    if has("part_order3"):
        row("state", "order3", "phys_b3", "b3", pair("part_order3"), pair("phys_b3"))
    if has("part_explicit_orders") and has("phys_Yh"):
        row("state", "explicit_orders", "phys_Yh", "b3..b(D-1)", pair("part_explicit_orders"), pair("phys_Yh"))
        n3["orders"] = single + pair("part_explicit_orders")
    if has("part_learned"):
        n3["noG"] = single + pair("part_explicit")
        n3["prod"] = single + pair("part_explicit") + pair("part_learned")
        row("state", "explicit", "phys_b3", "b3", pair("part_explicit"), pair("phys_b3"))
    phys_n3 = pair("phys_Y2") + (pair("phys_Yh") if has("phys_Yh") else 0)
    for k, v in n3.items():
        row("state", k, "phys_Y2+Yh", "n3p", v, phys_n3)
    # camera bands against the independent path-traced reference
    row("camera", "L1", "R0", "n1", pair("L1"), R0[:, 0])
    row("camera", "L2", "R0", "n2", pair("L2"), R0[:, 1])
    row("control", "phys", "R0", "n3p", phys_n3, R0[:, 2])
    for k, v in n3.items():
        row("camera", k, "R0", "n3p", v, R0[:, 2])
        row("camera", k, "R0", "total", pair("L1") + pair("L2") + v, R0.sum(1))
    find = lambda kind, arm_name, band: next((r for r in rows if (r["kind"], r["arm"], r["band"]) == (kind, arm_name, band)), None)
    control = find("control", "phys", "n3p")
    if control["verdict"] != "ADEQUATE":
        for r in rows:
            if r["kind"] == "camera" and r["band"] == "n3p":
                r["label"] = "CONTROL_LIMITED"
    scene_label = {}
    for k in n3:                              # L4: per tail, from its state row n >= 3 and its camera rows n >= 3 and total
        three = [find("state", k, "n3p"), find("camera", k, "n3p"), find("camera", k, "total")]
        verdicts = [r["verdict"] for r in three]
        if all(v == "ADEQUATE" for v in verdicts):
            label = "REPRESENTED"
        elif "INADEQUATE" not in verdicts and all(v in ("ADEQUATE", "PRECISION_LIMITED") for v in verdicts):
            label = "PRECISION_LIMITED"
        else:
            label = "NOT_REPRESENTED"
        scene_label[k] = dict(label=label, failing=[f"{r['kind']} {r['band']}: {r['verdict']}" for r in three if r["verdict"] != "ADEQUATE"])
    records = [json.loads((out / f"{tag}_h{h}.json").read_text(encoding="utf8")) for h in range(2)]
    stages = ("state_build", "state_store", "camera_trace", "camera_read")
    peaks = [rec.get("peak_process_gpu_gb", {}).get(k) for rec in records for k in stages]
    peaks = [v for v in peaks if v is not None]
    learned = sum(g.get("patches", 0) for g in records[0]["groups"] if not g["operator"].startswith("oracle"))
    findings = dict(L3_control=control["verdict"], L4_scene=scene_label,
                    L5_fits_16gb=None if not peaks else dict(peak_process_gpu_gb=max(peaks), label="FITS_16GB" if max(peaks) < 16 else "ABOVE_16GB"),
                    L6_learned_scope=dict(patches_on_learned_family_operators=learned, patches=records[0]["patches"],
                                          share=learned / max(records[0]["patches"], 1)))
    result = dict(protocol=P.get("name"), scene=name, arm=arm, roi_pixels=int(mask.sum()), pixels=int(mask.size), rows=rows,
                  findings=findings)
    (out / f"{tag}_scores.json").write_text(json.dumps(result, indent=1), encoding="utf8")
    for r in rows:
        print(f"{r['kind']:8s} {r['arm']:16s} vs {r['against']:11s} {r['band']:10s} eps {r['eps']:.4f} se {r['se']:.4f} "
              f"n_eff {r['n_eff']:.0f} energy {r['energy']:.4f} {r['verdict']} {r.get('label', '')}")
    print(json.dumps(findings))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("state", "score"))
    ap.add_argument("protocol")
    ap.add_argument("--half", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--arm", default=None, help="operator arm of a protocol that names several: family or oracle")
    ap.add_argument("--generator", default=None, help="Global generator of this arm (path under the repository root)")
    a = ap.parse_args()
    P = json.loads(Path(a.protocol).read_text(encoding="utf8"))
    if isinstance(P["layout_rule"], str):
        P["layout_rule"] = json.loads((HERE / P["layout_rule"]).read_text(encoding="utf8"))["layout_rule"]
    if a.arm:
        P["arm"] = a.arm
    if a.generator:
        P["generator"] = a.generator
    out = Path(a.out) if a.out else ROOT / P["out"]
    out.mkdir(parents=True, exist_ok=True)
    if a.command == "state":
        run_state(P, a.half, out)
    else:
        run_score(P, out)


if __name__ == "__main__":
    main()
