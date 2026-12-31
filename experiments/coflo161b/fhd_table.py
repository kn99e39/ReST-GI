"""fhd_table.py: the Spaceship in motion at 1920 x 1080: NRC and path tracing (fhd.sh) and ours (ReST-GI, results/coflo162/fhd) by time and the three measures, frames 0, 16 and 32 against 8,192 path-traced samples"""
import json, re, sys
import numpy as np
sys.path[:0] = ["C:/Projects/ReST-GI/experiments/coflo158"]
from measures import measures
R = "runs/"; W, H = 1920, 1080; y = {k: np.load(f"{R}fhd_reference_{k}.npz")[f"frame_{k}"].astype(np.float64) for k in (0, 16, 32)}; d = {**np.load(R + "fhd_denoised.npz"), **np.load(R + "fhd_denoised_8.npz")}; dn = float(re.search(r"denoiser ([\d.]+) ms", open(R + "fhd_denoised.log").read())[1]); out = {}
mean = lambda q: {c: float(np.mean([v[c] for v in q])) for c in q[0]}
for tag, name in (("ref", "path tracing"), ("nrcB", "NRC")):
    for n in (1, 4, 8, 16):
        out[f"{name} {n} + OptiX"] = dict(ms=dn + float(np.median(np.loadtxt(f"{R}fhd_{tag}_{n}/frames.csv", delimiter=",", skiprows=1)[96:], 0)[1]), **mean([measures(d[f"{tag}{n}|{k}"].astype(np.float64), y[k]) for k in y]))
for g, name in (("gen", "ours, generator"), ("nogen", "ours, no generator")):
    try: z, j = np.load(f"C:/Projects/ReST-GI/results/coflo162/fhd/ours_{g}.npz"), json.load(open(f"C:/Projects/ReST-GI/results/coflo162/fhd/ours_{g}.json"))
    except FileNotFoundError: continue
    for r in j["rows"]: out[f"{name} {r['spp']} + Reconstructor"] = dict(ms=r["ms"], **mean([measures(z[f"{r['spp']}_{k}"].astype(np.float64), y[k]) for k in y]))
print("denoiser %.2f ms" % dn)
for n, m in out.items(): print(f"{n:38s} {m.get('ms', float('nan')):6.1f} ms  {m['psnr']:.2f} dB  {m['error']:.5f}  {m['ssim']:.4f}")
json.dump(dict(denoiser_ms=dn, rows=out), open(R + "fhd_table.json", "w"), indent=1)
