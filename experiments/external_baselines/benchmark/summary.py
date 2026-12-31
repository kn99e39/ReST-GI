"""summary.py: scores of every run of the benchmark, on many cores, no GPU.

    python summary.py C:/Projects/Baseline_Benchmark [processes]

scores.json   {run id: {raw | denoised: {measure: mean over the scored frames}}}, kept and only added to
stay.json     error that stays without noise, from products of independent trajectories (seeds 1 to 8): {scene_camera_motion/method_samples: {raw | denoised: {E, E_64, E_open, E_64_open, seeds}}}. E, E_64: of images cut at the reference's 99.9th percentile, so that noise that is cut leaves something even of path tracing; _open: nothing is cut
flicker.json  rms of x_t - (x_(t-1) + x_(t+1)) / 2 on the shown image (sRGB, white 1), over the pixels whose guides (albedo, normal) change by less than .02 over the three frames
times.json    {scene/method_samples: {median, p95, frames, spread of the five medians, clocks}}"""
import json, re, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from score import blocks, read, score
sys.path.insert(0, "C:/Projects/ReST-GI/experiments/coflo158")
from measures import shown
ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("C:/Projects/Baseline_Benchmark"); C = json.loads((ROOT / "conditions.json").read_text()); W = C["warm"]


def halves(cond, k): return np.load(ROOT / "references" / cond / f"frame_{k:02d}.npz")["halves"]
def meta(d): return json.loads((d / "meta.json").read_text())


def images(d, what):
    """{k: image}, raw or denoised"""
    w, h = meta(d)["entry"]["size"]
    if what == "raw": return {int(f.stem[6:]) - W: read(f, w, h) for f in sorted(d.glob("frame_*.f32"))}
    return dict(zip(json.loads((d / "denoised.json").read_text()), np.load(d / "denoised.npy").astype(np.float64))) if (d / "denoised.json").exists() else {}


def one(d):
    out = {}
    for what in ("raw", "denoised"):
        x = images(d, what)
        if x: s = [score(v, halves(d.parent.name, k)) for k, v in x.items()]; out[what] = {q: float(np.mean([e[q] for e in s])) for q in s[0]}; out[what]["frames"] = {k: e["E"] for k, e in zip(x, s)}
    return d.relative_to(ROOT / "runs").as_posix(), out


def stay(group):
    name, ds = group; out = {}
    for what in ("raw", "denoised"):
        X = [images(d, what) for d in ds]; X = [x for x in X if x]
        if len(X) < 2: continue
        e = {"E": [], "E_64": [], "E_open": [], "E_64_open": []}; n = len(X)
        for k in X[0]:
            a, b = (z.astype(np.float64) for z in halves(ds[0].parent.name, k)); c = np.percentile((a + b) / 2, 99.9); x = np.stack([np.nan_to_num(q[k], posinf=0., neginf=0.) for q in X]); cut, fine, coarse = (lambda z: np.minimum(z, c)), (lambda z: z), (lambda z: blocks(z, 64))
            for q, f in (("E", cut), ("E_64", lambda z: coarse(cut(z))), ("E_open", fine), ("E_64_open", coarse)):
                y, A, B = np.stack([f(z) for z in x]), f(a), f(b); s = y.sum(0); e[q].append(((s - n * A) * (s - n * B) - ((y - A) * (y - B)).sum(0)).sum() / (n * (n - 1)) / (A * B).sum())
        out[what] = {q: float(np.mean(v)) for q, v in e.items()} | dict(seeds=n)
    return name, out


def flicker(d):
    cond = d.parent.name; out = {}; g = {}
    for k in range(C["frames"]): z = np.load(ROOT / "references" / cond / (f"frame_{k:02d}.npz" if (ROOT / "references" / cond / f"frame_{k:02d}.npz").exists() else f"guides_{k:02d}.npz")); g[k] = np.concatenate([z["albedo"], z["normal"]], 2)
    for what in ("raw", "denoised"):
        x = {k: shown(v) for k, v in images(d, what).items()}; v = []
        if not x: continue
        for k in range(1, C["frames"] - 1): m = (np.abs(g[k - 1] - g[k]).max(2) < .02) & (np.abs(g[k + 1] - g[k]).max(2) < .02); v.append((((x[k] - (x[k - 1] + x[k + 1]) / 2)[m]) ** 2).mean()); still = m.mean()
        out[what] = dict(rms=float(np.sqrt(np.mean(v))), still=float(still))
    return d.relative_to(ROOT / "runs").as_posix(), out


def main():
    f = ROOT / "scores.json"; old = json.loads(f.read_text()) if f.exists() else {}; ok = lambda d: (d / "meta.json").exists() and meta(d)["exit"] == 0 and meta(d)["alone"]
    runs = [d for kind in ("choose", "quality") for d in sorted((ROOT / "runs" / kind).glob("*/*")) if ok(d) and set(old.get(d.relative_to(ROOT / "runs").as_posix(), {})) != {"raw", "denoised"}]
    groups = {}
    for d in sorted((ROOT / "runs/quality").glob("*/*")):
        if ok(d): groups.setdefault(f"{d.parent.name}/{re.sub('_s[0-9]+$', '', d.name)}", []).append(d)
    with ProcessPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 8) as pool:
        for i, (name, r) in enumerate(pool.map(one, runs, chunksize=2)): old[name] = r
        f.write_text(json.dumps(old, indent=1)); print(len(runs), "runs scored", flush=True)
        (ROOT / "stay.json").write_text(json.dumps(dict(pool.map(stay, [g for g in groups.items() if len(g[1]) > 1])), indent=1)); print("stay done", flush=True)
        (ROOT / "flicker.json").write_text(json.dumps(dict(pool.map(flicker, [d for d in sorted((ROOT / "runs/film").glob("*/*")) if ok(d)])), indent=1)); print("flicker done", flush=True)
    times = {}
    for d in sorted((ROOT / "runs/time").glob("*/*")):
        if ok(d): times.setdefault(f"{d.parent.name}/{re.sub('_s[0-9]+$', '', d.name)}", []).append((np.genfromtxt(d / "frames.csv", delimiter=",", names=True)["wall_ms"][-C["frames"]:], meta(d)))
    out = {}
    for name, v in times.items(): x = np.concatenate([a for a, _ in v]); m = [float(np.median(a)) for a, _ in v]; out[name] = dict(median=float(np.median(x)), p95=float(np.percentile(x, 95)), runs=len(v), least=min(m), most=max(m), clock=[q["after"]["clocks.sm"] for _, q in v], degrees=[q["after"]["temperature.gpu"] for _, q in v])
    (ROOT / "times.json").write_text(json.dumps(out, indent=1)); print("times done", flush=True)


if __name__ == "__main__": main()
