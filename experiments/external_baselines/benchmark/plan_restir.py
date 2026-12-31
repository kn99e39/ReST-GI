"""plan_restir.py: the runs of ReSTIR PT Enhanced (Falcor 9), as plan.py makes those of the other methods.

    python plan_restir.py C:/Projects/Baseline_Benchmark choose        eight settings on the development motion at 1, 4 and 8 samples
    python plan_restir.py C:/Projects/Baseline_Benchmark main          needs settings_restir.json (choose_restir.py)"""
import json, sys
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.argv[1:] = [str(ROOT), ""] if len(sys.argv) < 3 else sys.argv[1:]
from plan import ALL, C, SCORED, entry
SPP = (1, 2, 4, 8, 16)
opt = lambda pattern="Tent", **o: dict(pattern=pattern, options=dict(reSTIRPathTracingOptions=dict(temporalUpdateForDynamicScene=True) | o))
TRIED = dict(base=opt(), script=opt(temporalUpdateForDynamicScene=False), center=opt("Center"), it3=opt(spatialIterations=3), n5=opt(spatialNeighborCount=5), dup=opt(enableDupMapMCapDownweighting=True), h8=opt(maxHistoryLength=8), center3=opt("Center", spatialIterations=3))


def restir(kind, scene, cond, spp, seed, setting, save, tag=""): return entry(kind, scene, cond, "restir", spp, seed, [], save, tag) | dict(program="falcor", falcor=TRIED[setting], setting=setting)


if __name__ == "__main__":
    scenes, dev, sealed, out = list(C["scenes"]), ("own", "dev"), (("c1", "m1"), ("c1", "m2")), []
    if sys.argv[2] == "choose": out = [restir("choose_restir", s, dev, n, 1, t, SCORED, "-" + t) for s in scenes for n in (1, 4, 8) for t in TRIED]
    else:
        best = json.loads((ROOT / "settings_restir.json").read_text())
        for seed in (1, 2, 3): out += [restir("quality", s, cond, n, seed, best[s], SCORED) for s in scenes for cond in (*sealed, *([dev] if seed == 1 else [])) for n in SPP]
        for seed in range(4, 9): out += [restir("quality", s, cond, n, seed, best[s], SCORED) for s in scenes for cond in sealed for n in (1, 4)]
        out += [restir("film", s, sealed[0], n, 1, best[s], ALL) for s in scenes for n in (1, 4)]
        out += [restir("time", s, sealed[0], n, 100 + r, best[s], "") for r in range(5) for s in scenes for n in SPP[::1 if r % 2 == 0 else -1]]
        out += [entry("time", s, sealed[0], "pt", n, 200 + r, [], "", "-again") for r in range(5) for s in scenes for n in (16, 64)]; out.sort(key=lambda e: (e["kind"] == "time", e["seed"] % 100 if e["kind"] == "time" else 0))
    p = ROOT / f"plan_restir_{sys.argv[2]}.jsonl"; p.write_text("".join(json.dumps(e) + "\n" for e in out), newline="\n"); print(p, len(out), {k: sum(e["kind"] == k for e in out) for k in dict.fromkeys(e["kind"] for e in out)})
