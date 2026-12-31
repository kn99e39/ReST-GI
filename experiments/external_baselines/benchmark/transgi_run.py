"""transgi_run.py: the TransGI baseline (C:/Projects/TransGI_Reproduction, its batch 71: transgi/baseline.py, model t015_leaky_seed0) on the benchmark's camera and motions of the Dining Room, in its real-time path (transgi.fast).

    <venv transgi_fast> transgi_run.py C:/Projects/Baseline_Benchmark plan.jsonl [kind ..] [--seed=<n>]          the open entries with program "transgi", in one process

A frame: the edit of the scene, its probes and its indirect light at ``gi`` camera samples a pixel (light of two scatterings and more), and emission and direct light path traced by the same process with ``spp`` samples (Mitsuba, replayed kernels): one program, all of it timed, as in its batch 68.
Camera samples of both parts follow the scene's tent filter; those of the direct light either as Mitsuba's film does it (``direct``: film) or drawn by it (drawn; protocol, amendment 3). For the row "put together" (its batches 69 and 71) the indirect part is also kept and timed by itself (spp 0). Dr.Jit's AtomicReduceLocal is off (reference.py). Same files as DiningBench writes: frame_<n>.f32 (RGBA), frames.csv, meta.json."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
import drjit as dr
import mitsuba as mi
mi.set_variant("cuda_ad_rgb")
if hasattr(dr.JitFlag, "AtomicReduceLocal"): dr.set_flag(dr.JitFlag.AtomicReduceLocal, "--atomic" in sys.argv)
ROOT = Path(sys.argv[1]); CODE = ROOT / "bin/transgi"; HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(CODE), str(CODE / "scripts/b66"), str(HERE)]; os.chdir(CODE)
import motion66 as M
from arms66 import ARMS
from transgi import baseline, config, scene as S
from transgi.render import Renderer
from transgi.session import Session
from bench import card, others
assert ARMS["OLES"] == baseline.PROBES, "the arm is not the baseline"
torch.cuda.set_per_process_memory_fraction(.6); C = json.loads((ROOT / "conditions.json").read_text()); W, F = C["warm"], C["frames"]
box_uv = Renderer.camera_uv


def tent_uv(sn, spp_sub, seed):                                           # scripts/b68/psnr68.py
    u, v, pix, (w, h) = box_uv(sn, spp_sub, seed); o = []
    for x, n, i in ((u, w, pix % w), (v, h, pix // w)): r = (x * n - i).clamp(0, 1); o.append((i + .5 + torch.where(r < .5, torch.sqrt(2 * r) - 1, 1 - torch.sqrt((2 - 2 * r).clamp(min=0)))) / n)
    return o[0], o[1], pix, (w, h)


def sync(): dr.sync_thread(); torch.cuda.synchronize()


def main():
    plan = [json.loads(l) for l in open(sys.argv[2], encoding="utf8") if l.strip()]; kinds = [x for x in sys.argv[3:] if not x.startswith("--")]; seed = [int(x[7:]) for x in sys.argv if x.startswith("--seed=")]; plan = [e for e in plan if e["program"] == "transgi" and (not kinds or e["kind"] in kinds) and (not seed or e["seed"] in seed)]
    plan = [e for e in plan if not (ROOT / "runs" / e["id"] / "meta.json").exists()]
    if not plan: print("nothing to do"); return
    w, h = plan[0]["size"]; cfg = config.load("configs/b10/dining_room_t015.yaml"); cfg["name"] = "dining_room"; cfg["scene"]["film_filter"] = "tent"; cfg["objects"] = M.GROUPS
    sess = Session(cfg, res=[w, h], ckpt=os.path.join(S.data_root(), "runs/dining_room_b10t/train/t015_leaky_seed0/checkpoint.pt"), probe_overrides=ARMS["OLES"]); Renderer.camera_uv = staticmethod(tent_uv); sensor = sess.sensor
    from transgi.fast import FastFrame
    ff = FastFrame(sess, direct=False); own = np.array(sensor.world_transform().matrix, dtype=np.float64).reshape(4, 4); params = mi.traverse(sensor); key = next(k for k in params.keys() if k.endswith("to_world"))
    direct = mi.load_dict(dict(type="path", max_depth=2, rr_depth=100)); replay = {}; last = None

    def film(spp): return lambda scene, sensor, integ, sampler, sd: mi.render(scene, sensor=sensor, integrator=integ, spp=spp, seed=sd)          # Mitsuba's film: every sample is spread over the pixels under the tent; neighbours share noise

    def drawn(spp):                                                       # the place of a sample is drawn by the tent and it counts for its pixel alone, as in DiningBench: a denoiser takes noise that neighbours share for a part of the image
        def f(scene, sensor, integ, sampler, sd):
            sampler.seed(sd, w * h * spp); pix = dr.arange(mi.UInt32, w * h * spp) // spp; u = sampler.next_2d(); tent = lambda x: dr.select(x < .5, dr.sqrt(2 * x) - 1, 1 - dr.sqrt(dr.maximum(2 - 2 * x, 0)))
            ray, weight = sensor.sample_ray_differential(0., sampler.next_1d(), mi.Point2f((mi.Float(pix % w) + .5 + tent(u.x)) / w, (mi.Float(pix // w) + .5 + tent(u.y)) / h), mi.Point2f(.5))
            L, _, _ = integ.sample(scene, sampler, ray); L = L * weight / spp; out = [dr.zeros(mi.Float, w * h) for _ in range(3)]          # (summed in the kernel that traces, as the film does it)
            for c in range(3): dr.scatter_add(out[c], L[c], pix)
            return mi.Color3f(*out)
        return f

    samplers = {}

    def di(spp, seed, way):
        if (spp, way) not in replay: replay[spp, way] = dr.freeze(dict(film=film, drawn=drawn)[way](spp)); samplers[spp, way] = mi.load_dict(dict(type="independent"))
        x = replay[spp, way](ff.scene, sensor, direct, samplers[spp, way], dr.opaque(mi.UInt32, seed)); return x.torch() if way == "film" else torch.stack([x[c].torch() for c in range(3)], 1).view(h, w, 3)

    for i, e in enumerate(plan):
        out = ROOT / "runs" / e["id"]; out.mkdir(parents=True, exist_ok=True); poses = np.loadtxt(ROOT / "poses" / e["poses"]); before, beside = card(), [x for x in others() if not x.startswith(f"{os.getpid()},")]
        if beside: raise SystemExit(f"another program computes on the card: {beside}")
        if last != e["camera"]: params[key] = mi.Transform4f(np.array(C["scenes"]["dining"]["camera_motion"][e["camera"]]) @ own); params.update(); last = e["camera"]
        save = {int(x) for x in e["save"].split(",")} if e["save"] else set(); ms, base, t0 = [], e["seed"] * 1_000_003, time.time()
        for n, x in enumerate(poses):
            pose = {o: (np.eye(3), t) for o, t in M.offsets(x).items()}; sync(); t = time.perf_counter(); ff.move(pose); gi = ff.frame(sensor, base + n, spp_sub=e["gi"]); y = gi + di(e["spp"], base + n + 500_009, e.get("direct", "film")) if e["spp"] else gi
            sync(); ms.append(1e3 * (time.perf_counter() - t))
            if n in save:
                for name, z in (("frame", y), *([("indirect", gi)] if e["spp"] else [])): np.concatenate([z.float().cpu().numpy().reshape(h, w, 3), np.ones((h, w, 1), np.float32)], 2).astype(np.float32).tofile(out / f"{name}_{n:05d}.f32")
        (out / "frames.csv").write_text("frame,wall_ms\n" + "".join(f"{n},{x:.4f}\n" for n, x in enumerate(ms))); beside = [x for x in others() if not x.startswith(f"{os.getpid()},")]
        (out / "meta.json").write_text(json.dumps(dict(entry=e, command=sys.argv, exit=0, seconds=round(time.time() - t0, 2), before=before, after=card(), alone=not beside, beside=beside, mitsuba=mi.__version__, drjit=dr.__version__, vram_mib=round(torch.cuda.max_memory_reserved() / 2 ** 20)), indent=1))
        print(f"{time.strftime('%T')} {i + 1}/{len(plan)} {e['id']}: {np.median(ms[-F:]):.2f} ms" + ("" if not beside else f", NOT ALONE: {beside}"), flush=True)


if __name__ == "__main__": main(); sys.stdout.flush(); os._exit(0)
