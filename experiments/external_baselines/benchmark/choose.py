"""choose.py: the setting of NRC for every scene: the least E (score.py) of the raw image at 64 samples on the development motion, mean of the 12 frames and two seeds. Needs references/<scene>_own_dev. Writes settings.json and settings_table.json; also what 16 events lose against 64 (kind ``events``)."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from score import read, score
ROOT = Path(__import__("os").environ.get("BENCH_ROOT", "C:/Projects/Baseline_Benchmark")); C = json.loads((ROOT / "conditions.json").read_text())


def scene(s):
    S = C["scenes"][s]; w, h = S["size"]; ref = {k: np.load(ROOT / "references" / f"{s}_own_dev" / f"frame_{k:02d}.npz")["halves"] for k in C["scored"]}; rows, lines = {}, []
    for d in sorted((ROOT / "runs/choose" / f"{s}_own_dev").glob("nrc-*_64_s1")):
        two = [d.with_name(d.name[:-1] + q) for q in "12"]; e = [[score(read(x / f"frame_{C['warm'] + k:05d}.f32", w, h), ref[k]) for k in ref] for x in two]; ms = np.median(np.concatenate([np.genfromtxt(x / "frames.csv", delimiter=",", names=True)["wall_ms"][-C["frames"]:] for x in two]))
        rows[d.name[4:-6]] = dict(ms=float(ms), E_of_seeds=[float(np.mean([y["E"] for y in x])) for x in e], **{q: float(np.mean([y[q] for x in e for y in x])) for q in e[0][0]})
    best = min(rows, key=lambda t: rows[t]["E"])
    for t, r in sorted(rows.items(), key=lambda x: x[1]["E"]): lines.append(f"{s:8s} {t:5s} E {r['E']:.5f} (seeds {r['E_of_seeds'][0]:.5f}, {r['E_of_seeds'][1]:.5f})  E_64 {r['E_64']:.6f}  PSNR {r['psnr']:.2f}  light {r['light']:.4f}  {r['ms']:.2f} ms" + ("   <- taken" if t == best else ""))
    for n in (16, 64) if S["family"] == "ship" else (): r = score(read(ROOT / "runs/events" / f"{s}_own_dev" / f"pt-events{n}_64_s1" / "frame_00000.f32", w, h), ref[0]); lines.append(f"{s:8s} path tracing with {n} events, 2,048 samples, frame 0: light {r['light']:.4f} of the reference, E_64 {r['E_64']:.7f}")
    return s, best, rows, lines


if __name__ == "__main__":
    todo = [s for s in C["scenes"] if len(list((ROOT / "references" / f"{s}_own_dev").glob("frame_*.npz"))) == len(C["scored"])]
    with ProcessPoolExecutor(4) as pool: out = list(pool.map(scene, todo))
    for _, _, _, lines in out: print("\n".join(lines))
    if len(todo) == len(C["scenes"]): (ROOT / "settings.json").write_text(json.dumps({s: b for s, b, _, _ in out}, indent=1)); (ROOT / "settings_table.json").write_text(json.dumps({s: r for s, _, r, _ in out}, indent=1)); print("settings.json written")
    else: print("only", todo, ": nothing is written")
