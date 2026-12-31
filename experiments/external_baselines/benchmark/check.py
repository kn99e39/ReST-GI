"""check.py: do the fixed copies give the earlier numbers? (development motion, frames 0, 16, 32: PSNR and median frame time beside those of 2026-12-28 and 29)"""
import json, sys, numpy as np
sys.path.insert(0, "."); from score import read, measures
R = "C:/Projects/Baseline_Benchmark/runs/check/"; refs = dict(dining=np.load("C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz"), ship=np.load("C:/Projects/NRC_Scenes/Scenes/runs/reference_spaceship.npz"))
was = {("dining", "nrc"): (31.07, 20.79), ("dining", "pt"): (28.54, 31.10), ("ship", "nrc"): (30.09, 16.7), ("ship", "pt"): (32.44, 18.9)}
for (s, m), (db, ms) in was.items():
    d = f"{R}{s}_own_dev/{m}_64_s1/"; w, h = (512, 512) if s == "dining" else (640, 360); Y = refs[s]; e = [measures(read(f"{d}frame_{192 + k:05d}.f32", w, h), Y[f"frame_{i}" if s == "dining" else f"frame_{k}"]) for i, k in enumerate((0, 16, 32))]
    t = np.genfromtxt(d + "frames.csv", delimiter=",", names=True)["wall_ms"][-48:]; meta = json.load(open(d + "meta.json")); print(f"{s:7s} {m:4s} PSNR {np.mean([x['psnr'] for x in e]):.2f} (was {db}), {np.median(t):.2f} ms (was {ms}); alone {meta['alone']}, clock {meta['before']['clocks.sm']} -> {meta['after']['clocks.sm']} MHz, {meta['after']['temperature.gpu']} C")
