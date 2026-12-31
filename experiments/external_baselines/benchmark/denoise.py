"""denoise.py: the OptiX AI denoiser (HDR, one frame at a time, guided by albedo and shading normals) on the images of the benchmark's runs.

    python denoise.py C:/Projects/Baseline_Benchmark <scene> <own|c1> <dev|m1|m2> <kind ..>      runs/<kind>/<scene>_<camera>_<motion>/*/frame_<warm + k>.f32 -> denoised.npy [frames, H, W, 3] in the same folder, and frames of it in denoised.json
    python denoise.py C:/Projects/Baseline_Benchmark time                                         denoise_time.json: ms of one call at the size of every scene, on this card, by itself

The guides are those of reference.py (Mitsuba at the same poses, 1,024 samples): references/<..>/frame_<k>.npz, or guides_<k>.npz where only the film needs them. Dr.Jit's AtomicReduceLocal is off (reference.py). Finished folders are kept."""
import json, os, sys, time
from pathlib import Path
import mitsuba as mi
import numpy as np
mi.set_variant("cuda_ad_rgb")
import drjit as dr
dr.set_flag(dr.JitFlag.AtomicReduceLocal, False)

root = Path(sys.argv[1]); C = json.loads((root / "conditions.json").read_text())


def sensor(name, cam):
    s = C["scenes"][name]; own = np.array(mi.load_file(s["xml"], resx=s["size"][0], resy=s["size"][1]).sensors()[0].world_transform().matrix, dtype=np.float64).reshape(4, 4)
    return mi.ScalarTransform4f(np.linalg.inv(np.array(s["camera_motion"][cam]) @ own))          # (the look-at of the ships and of the Dining Room carries no scale: checked below)


def guides(name, cam, motion, k):
    d = root / "references" / f"{name}_{cam}_{motion}"; f = d / f"frame_{k:02d}.npz"; z = np.load(f if f.exists() else d / f"guides_{k:02d}.npz"); return mi.TensorXf(z["albedo"]), mi.TensorXf(z["normal"])


if sys.argv[2] == "time":
    out = {}
    for name, s in C["scenes"].items():
        w, h = s["size"]; den = mi.OptixDenoiser((w, h), albedo=True, normals=True, temporal=False); A, N = guides(name, "own", "dev", 0); x = mi.TensorXf(np.load(root / "references" / f"{name}_own_dev" / "frame_00.npz")["halves"][0]); dr.eval(A, N, x); ms = []
        S = sensor(name, "own")
        for _ in range(240): dr.sync_thread(); t = time.perf_counter(); y = den(x, albedo=A, normals=N, to_sensor=S); dr.eval(y); dr.sync_thread(); ms.append(1e3 * (time.perf_counter() - t))
        out[name] = dict(median=float(np.median(ms[40:])), p95=float(np.percentile(ms[40:], 95)), least=min(ms), size=[w, h]); print(name, out[name], flush=True)
    (root / "denoise_time.json").write_text(json.dumps(out, indent=1))
else:
    name, cam, motion = sys.argv[2:5]; w, h = C["scenes"][name]["size"]; S = sensor(name, cam); M = np.array(S.matrix, dtype=np.float64).reshape(4, 4)[:3, :3]; assert abs(M @ M.T - np.eye(3)).max() < 1e-5, "the camera has a scale"
    den = mi.OptixDenoiser((w, h), albedo=True, normals=True, temporal=False); cache = {}; n, t0 = 0, time.time()
    for kind in sys.argv[5:]:
        for d in sorted((root / "runs" / kind / f"{name}_{cam}_{motion}").glob("*")):
            f = sorted(d.glob("frame_*.f32"))
            if not f or (d / "denoised.json").exists() or d.name.startswith("ours") and "_raw_" not in d.name: continue          # (ours has its Reconstructor)
            ks = [int(p.stem[6:]) - C["warm"] for p in f]; ys = []
            for p, k in zip(f, ks):
                if k not in cache: cache[k] = guides(name, cam, motion, k); dr.eval(cache[k])
                x = np.nan_to_num(np.fromfile(p, np.float32).reshape(h, w, 4)[..., :3], posinf=0., neginf=0.); ys.append(np.asarray(den(mi.TensorXf(x), albedo=cache[k][0], normals=cache[k][1], to_sensor=S)).astype(np.float32))
            np.save(d / "denoised.npy", np.stack(ys)); (d / "denoised.json").write_text(json.dumps(ks)); n += 1
    print(f"{name} {cam} {motion}: {n} runs denoised, {time.time() - t0:.0f} s", flush=True)
sys.stdout.flush(); os._exit(0)
