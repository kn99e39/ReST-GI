"""plan.py: the runs of the baseline benchmark, as lists that bench.py reads.

    python plan.py C:/Projects/Baseline_Benchmark choose        the settings of NRC that are tried, on the development motion with the scene's own camera
    python plan.py C:/Projects/Baseline_Benchmark main          everything else; needs settings.json (choose.py)

Kinds: ``check`` earlier numbers again; ``choose``; ``quality`` images at the scored frames; ``film`` every frame of a motion; ``time`` no images, the arms in turns, five times over."""
import json, sys
from pathlib import Path

ROOT = Path(sys.argv[1]); C = json.loads((ROOT / "conditions.json").read_text()); W, F = C["warm"], C["frames"]; SCORED = ",".join(str(W + k) for k in C["scored"]); ALL = ",".join(str(W + k) for k in range(F))
SPP = (1, 2, 4, 8, 16, 32, 64, 128); DEPTH = dict(dining=8, ship=17, pillars=17, floor=17, lr3=16)          # (events that scatter + 1: Mitsuba's max_depth 8 in the Dining Room; 16 events in the ships, whose reference has 64)
TRIED = dict(base=(4, .01, 1, .01), it1=(1, .01, 1, .01), t03=(4, .03, 1, .01), t10=(4, .1, 1, .01), r01=(4, .01, .1, .01), r10=(4, .01, 10, .01), f002=(4, .01, 1, .002), f05=(4, .01, 1, .05))           # iterations, threshold, radiance, feature: those of 2026-12-29
nrc = lambda s: ["--iterations", str(s[0]), "--threshold", str(s[1]), "--radiance", str(s[2]), "--feature", str(s[3])]
DDGI = dict(ddgiA=[], ddgiB=["--gamma", "1", "--darker", "1e9", "--brighter", "1e9", "--exposure", "1000"])          # A: NVIDIA's settings. B: linear storage, no thresholds (they lose light in this scene; TransGI reproduction, batch 69)

DIRECT = ["--parts", "2"]          # emission and direct light alone, by the DDGI program: for the row that puts TransGI's indirect light together with it (its reproduction, batches 69 and 71)
SHADE = (1, 4, 16, 64, 150)          # direct samples of the probe methods: DDGI, TransGI


def entry(kind, scene, cond, method, spp, seed, args, save, tag=""):
    cam, motion = cond; s = C["scenes"][scene]; ref = method == "pt"; passes = 2 if ref and spp > 64 else 1
    return dict(id=f"{kind}/{scene}_{cam}_{motion}/{method}{tag}_{spp}_s{seed}", kind=kind, scene=scene, camera=cam, motion=motion, media=s["media"], poses=f"{s['family']}_{motion}.txt", size=s["size"], depth=DEPTH[scene], method=method, spp=spp // passes, samples=spp, seed=seed,
                gi=1, program="transgi" if method == "transgi" else "ddgi" if method.startswith("ddgi") or method == "direct" else "nrc_dining" if scene == "dining" else "nrc", mode="ref" if ref else "nrc" if method == "nrc" else "ddgi", args=args + (["--passes", str(passes)] if ref else []), save=save)


def drawn(kind, scene, cond, spp, seed, save): return entry(kind, scene, cond, "transgi", spp, seed, [], save, "D") | dict(direct="drawn", method="transgiD")          # (amendment 3)


def main():
    scenes, dev, sealed = list(C["scenes"]), ("own", "dev"), (("c1", "m1"), ("c1", "m2")); out = []
    if sys.argv[2] == "choose":
        if "dining" in scenes: out += [entry("check", "dining", dev, "nrc", 64, 1, nrc(TRIED["base"]), SCORED), entry("check", "dining", dev, "pt", 64, 1, [], SCORED), entry("check", "ship", dev, "nrc", 64, 1, nrc(TRIED["base"]), SCORED), entry("check", "ship", dev, "pt", 64, 1, [], SCORED)]
        if "dining" in scenes: out += [entry("check", "dining", dev, m, n, 1, a, SCORED) for m, a, n in [(d, a, 150) for d, a in DDGI.items()] + [("direct", DIRECT, 146), ("transgi", [], 64), ("transgi", [], 0)]]
        out += [entry("choose", s, dev, "nrc", 64, seed, nrc(v), SCORED, "-" + t) for seed in (1, 2) for s in scenes for t, v in TRIED.items() if s != "dining" or t not in ("f002", "f05")]          # (the Dining Room's program has the feature size fixed at .01)
        one = ROOT / "poses" / "ship_one.txt"
        if "ship" in scenes: one.write_text((ROOT / "poses" / "ship_dev.txt").read_text().splitlines()[W] + "\n", newline="\n")
        out += [dict(entry("events", s, dev, "pt", 64, 1, [], "0", f"-events{d - 1}"), depth=d, poses=one.name, args=["--passes", "32"]) for s in scenes if C["scenes"][s]["family"] == "ship" for d in (17, 65)]
        for f in dict.fromkeys(v["family"] for v in C["scenes"].values()): (ROOT / "poses" / f"{f}_one16.txt").write_text((ROOT / "poses" / f"{f}_dev.txt").read_text().splitlines()[W + 16] + "\n", newline="\n")
        out += [dict(entry("camera", s, ("c1", "dev"), "pt", 64, 1, [], "0"), poses=f"{C['scenes'][s]['family']}_one16.txt", args=["--passes", "32"]) for s in scenes]          # the drawn camera, on the development motion: does the program see what Mitsuba sees?
    else:
        best = json.loads((ROOT / "settings.json").read_text()); arms = lambda s: [("pt", [], SPP), ("nrc", nrc(TRIED[best[s]]), SPP)] + ([(d, a, SHADE) for d, a in DDGI.items()] + [("transgi", [], SHADE), ("direct", DIRECT, SHADE)] if s == "dining" else [])
        for seed in (1, 2, 3):
            for s in scenes:
                for cond in (*sealed, *([dev] if seed == 1 else [])): out += [entry("quality", s, cond, m, n, seed, a, SCORED) for m, a, spp in arms(s) for n in spp]
        for seed in range(4, 9): out += [entry("quality", s, cond, m, n, seed, a, SCORED) for s in scenes for cond in sealed for m, a, spp in arms(s) for n in (16, 64) if n in spp]
        out += [entry("film", s, sealed[0], m, n, 1, a, ALL) for s in scenes for m, a, spp in arms(s) for n in ((16, 64) if m in ("pt", "nrc") else (150,))]
        timed = lambda s: [(m, a, (0, *spp) if m == "transgi" else spp) for m, a, spp in arms(s)]          # (TransGI with 0 direct samples: its indirect light by itself)
        out += [entry("time", s, sealed[0], m, n, 100 + r, a, "") for r in range(5) for s in scenes for m, a, spp in timed(s)[::1 if r % 2 == 0 else -1] for n in spp[::1 if r % 2 == 0 else -1]]
    p = ROOT / f"plan_{sys.argv[2]}.jsonl"; p.write_text("".join(json.dumps(e) + "\n" for e in out), newline="\n"); print(p, len(out), {k: sum(e["kind"] == k for e in out) for k in dict.fromkeys(e["kind"] for e in out)})


if __name__ == "__main__": main()
