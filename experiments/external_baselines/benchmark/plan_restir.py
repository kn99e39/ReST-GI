"""plan_restir.py: the runs of ReSTIR PT Enhanced (Falcor 9), as plan.py makes those of the other methods.

    python plan_restir.py C:/Projects/Baseline_Benchmark choose        ten settings on the development motion at 4, 8 and 16 samples
    python plan_restir.py C:/Projects/Baseline_Benchmark main          needs settings_restir.json (choose_restir.py)"""
import json, sys
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.argv[1:] = [str(ROOT), ""] if len(sys.argv) < 3 else sys.argv[1:]
from plan import ALL, C, SCORED, SHADE, drawn, entry
SPP = (1, 2, 4, 8, 16)
opt = lambda pattern="Tent", **o: dict(pattern=pattern, options=dict(reSTIRPathTracingOptions=dict(temporalUpdateForDynamicScene=True) | o))
TRIED = dict(base=opt(), script=opt(temporalUpdateForDynamicScene=False), center=opt("Center"), it3=opt(spatialIterations=3), n5=opt(spatialNeighborCount=5), dup=opt(enableDupMapMCapDownweighting=True), h8=opt(maxHistoryLength=8), center3=opt("Center", spatialIterations=3), sub=opt(), sub3=opt(spatialIterations=3))          # sub: n samples are n frames of Falcor at the pose, averaged (amendment 3)


def restir(kind, scene, cond, spp, seed, setting, save, tag=""): return entry(kind, scene, cond, "restir", spp, seed, [], save, tag) | dict(program="falcor", falcor=TRIED[setting], setting=setting, sub=setting.startswith("sub"))


if __name__ == "__main__":
    scenes, dev, sealed, out = list(C["scenes"]), ("own", "dev"), (("c1", "m1"), ("c1", "m2")), []
    if sys.argv[2] == "choose": out = [restir(kind, s, dev, n, 1, t, SCORED if kind == "choose_restir" else "", "-" + t) for kind in ("choose_restir", "choose_restir_time") for s in scenes for n in (4, 8, 16) for t in TRIED]          # images, then the same without images, alone
    else:
        best = json.loads((ROOT / "settings_restir.json").read_text())
        arms = [(s, best[s], "restir") for s in scenes] + [(s, "sub3", "restir3") for s in scenes if best[s] != "sub3"]          # the setting of the rule, and that of most scenes where the rule takes another (amendment 3)
        def run(kind, s, cond, n, seed, setting, save, name): return restir(kind, s, cond, n, seed, setting, save, name[6:]) | dict(method=name)
        for seed in (1, 2, 3): out += [run("quality", s, cond, n, seed, b, SCORED, m) for s, b, m in arms for cond in (*sealed, *([dev] if seed == 1 else [])) for n in SPP]
        for seed in range(4, 9): out += [run("quality", s, cond, n, seed, b, SCORED, m) for s, b, m in arms for cond in sealed for n in (1, 4)]
        out += [run("film", s, sealed[0], n, 1, b, ALL, m) for s, b, m in arms for n in (1, 4)]
        out += [run("time", s, sealed[0], n, 100 + r, b, "", m) for r in range(5) for s, b, m in arms[::1 if r % 2 == 0 else -1] for n in SPP[::1 if r % 2 == 0 else -1]]
        if "dining" in scenes:                                                                 # TransGI again with its direct light drawn by the filter (amendment 3)
            for seed in range(1, 9): out += [drawn("quality", "dining", cond, n, seed, SCORED) for cond in (*sealed, *([dev] if seed == 1 else [])) for n in (SHADE if seed < 4 else (16, 64))]
            out += [drawn("film", "dining", sealed[0], 150, 1, ALL)] + [drawn("time", "dining", sealed[0], n, 100 + r, "") for r in range(5) for n in SHADE[::1 if r % 2 == 0 else -1]]
        out += [entry("time", s, sealed[0], "pt", n, 200 + r, [], "", "-again") for r in range(5) for s in scenes for n in (16, 64)]; out.sort(key=lambda e: (e["kind"] == "time", e["seed"] % 100 if e["kind"] == "time" else 0))
    p = ROOT / f"plan_restir_{sys.argv[2]}.jsonl"; p.write_text("".join(json.dumps(e) + "\n" for e in out), newline="\n"); print(p, len(out), {k: sum(e["kind"] == k for e in out) for k in dict.fromkeys(e["kind"] for e in out)})
