"""table.py: worklog 162: the three Spaceship scenes in motion, 640 x 360: ours (against.py), NRC and path tracing with 64 samples and OptiX's denoiser (C:/Projects/NRC_Scenes), by time, PSNR, mean error and SSIM, means of frames 0, 16 and 32
against 32,768 path-traced samples. NRC: the better by PSNR of the two settings that were run with 64 samples, scene by scene (said so in the table)"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo158")]
from measures import measures                                           # noqa: E402
O, R = Path("C:/Projects/ReST-GI/results/coflo162/three"), Path("C:/Projects/NRC_Scenes/Scenes/runs"); FRAMES, OUT = (0, 16, 32), {}
NAMES = dict(original=("Spaceship", "spaceship", "baseline.json"), pillars=("SpaceshipPillars", "pillars", "baseline_pillars.json"), floor=("SpaceshipPillarsFloor", "pillarsfloor", "baseline_pillars.json"))
mean = lambda q: {c: float(np.mean([v[c] for v in q])) for c in q[0]}; im = lambda x: np.asarray(x, np.float64).reshape(360, 640, 3)


def reference(scene):
    low = NAMES[scene][1]
    if scene == "original": z = np.load(R / "reference_spaceship.npz"); return {k: im(z[f"frame_{k}"]) for k in FRAMES}
    return {k: im(np.load(R / f"reference_{low}_{k}.npz")[f"frame_{k}"]) for k in FRAMES}


if __name__ == "__main__":
    for scene, (name, low, file) in NAMES.items():
        y, d, rows = reference(scene), np.load(R / f"denoised_{name}.npz"), OUT.setdefault(scene, {}); base = json.loads((R / file).read_text())[name]; ms = {(r["mode"], r["spp"]): r["ms"] + base["denoiser_ms"] for r in base["rows"]}
        for tag, what in (("ref", "path tracing"), ("nrc", "NRC, chosen settings"), ("nrcB", "NRC, 4 iterations")):
            for n in (16, 64):
                if f"{tag}{n}|0" in d.files: rows[f"{what}, {n} + OptiX"] = dict(ms=ms.get((tag, n)), **mean([measures(im(d[f"{tag}{n}|{k}"]), y[k]) for k in FRAMES]))
        for g, what in (("gen", "ours, generator"), ("plain", "ours, no generator")):
            if not (O / f"against_{scene}_{g}.npz").exists(): continue
            z, j = np.load(O / f"against_{scene}_{g}.npz"), json.loads((O / f"against_{scene}_{g}.json").read_text())
            for r in j["rows"]: rows[f"{what}, {r['spp']} + Reconstructor"] = dict(ms=r["ms"], **mean([measures(im(z[f"{r['spp']}_{k}"]), y[k]) for k in FRAMES]))
        print("==", scene)
        for n, m in rows.items(): print(f"{n:42s} {m['ms'] or float('nan'):6.1f} ms  {m['psnr']:.2f} dB  {m['error']:.5f}  {m['ssim']:.4f}")
    (O / "table.json").write_text(json.dumps(OUT, indent=1))
