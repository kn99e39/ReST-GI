"""choose_restir.py: the setting of ReSTIR PT Enhanced for every scene, by the rule of the protocol (2.2): the least E of the raw image on the development motion among all runs (4, 8 and 16 samples) that take no longer than NRC at 64 samples with its chosen setting. Writes settings_restir.json and settings_restir_table.json."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from score import read, score
ROOT = Path(__import__("os").environ.get("BENCH_ROOT", "C:/Projects/Baseline_Benchmark")); C = json.loads((ROOT / "conditions.json").read_text())


def one(d):
    s = d.parent.name.split("_")[0]; w, h = C["scenes"][s]["size"]; r = [score(read(d / f"frame_{C['warm'] + k:05d}.f32", w, h), np.load(ROOT / "references" / f"{s}_own_dev" / f"frame_{k:02d}.npz")["halves"]) for k in C["scored"]]
    _, tag, n, _ = d.name.replace("-", "_").split("_"); t = ROOT / "runs/choose_restir_time" / d.parent.name / d.name; assert json.loads((t / "meta.json").read_text())["alone"]; ms = np.genfromtxt(t / "frames.csv", delimiter=",", names=True)["wall_ms"][-C["frames"]:]; return s, tag, int(n), dict(ms=float(np.median(ms)), **{q: float(np.mean([x[q] for x in r])) for q in r[0]})


if __name__ == "__main__":
    nrc, best = json.loads((ROOT / "settings_table.json").read_text()), json.loads((ROOT / "settings.json").read_text()); taken = {}
    with ProcessPoolExecutor(8) as pool: rows = list(pool.map(one, [d for d in sorted((ROOT / "runs/choose_restir").glob("*/*")) if json.loads((d / "meta.json").read_text())["exit"] == 0]))
    for s in C["scenes"]:
        limit = nrc[s][best[s]]["ms"]; mine = sorted((r["E"], t, n, r) for q, t, n, r in rows if q == s); ok = [x for x in mine if x[3]["ms"] <= limit]; taken[s] = ok[0][1]; print(f"{s}: NRC at 64 samples takes {limit:.2f} ms")
        for E, t, n, r in mine: print(f"   {t:8s} {n} samples  E {E:.4f}  E_8 {r['E_8']:.4f}  E_64 {r['E_64']:.5f}  PSNR {r['psnr']:.2f}  light {r['light']:.3f}  {r['ms']:.2f} ms" + ("   <- taken" if (t, n) == ok[0][1:3] else ""))
    (ROOT / "settings_restir.json").write_text(json.dumps(taken, indent=1)); (ROOT / "settings_restir_table.json").write_text(json.dumps([dict(scene=s, setting=t, samples=n, **r) for s, t, n, r in rows], indent=1))
