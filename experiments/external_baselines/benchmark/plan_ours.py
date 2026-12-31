"""plan_ours.py C:/Projects/Baseline_Benchmark [scene ..]: the runs of this project's renderer on the sealed conditions -> plan_ours.jsonl.

Methods: ours (with the learned generator) and ours_plain (without), each through the scene's own Reconstructor and as the image is; 1, 4, 8 and 16 samples, fixed before any of these runs. All four rows are shown; none is chosen by a sealed result. Seeds as for the others: 1 to 3, at 4 and 16 samples 1 to 8."""
import json, sys
from pathlib import Path
ROOT = Path(sys.argv[1])
if len(sys.argv) < 3: sys.argv.append("")
from plan import ALL, C, SCORED, entry          # noqa: E402
SPP = (1, 4, 8, 16); SCENES = sys.argv[2:] if sys.argv[2] else list(C["scenes"]); NETS = (1, 0) if SCENES != ["lr3"] or (ROOT / "reconstructor.pt").exists() else (0,); SEALED = (("c1", "m1"), ("c1", "m2")); out = []          # (the living room has no Reconstructor yet)


def ours(kind, s, cond, n, seed, gen, net, save): name = ("ours" if gen else "ours_plain") + ("" if net else "_raw"); return entry(kind, s, cond, "restir", n, seed, [], save) | dict(id=f"{kind}/{s}_{cond[0]}_{cond[1]}/{name}_{n}_s{seed}", method=name, program="ours", generator=bool(gen), reconstructor=bool(net))


for s in SCENES:
    for gen in (1, 0):
        for net in NETS:
            for seed in range(1, 9): out += [ours("quality", s, cond, n, seed, gen, net, SCORED) for cond in (*SEALED, *([("own", "dev")] if seed == 1 else [])) for n in (SPP if seed < 4 else (4, 16))]
            out += [ours("film", s, SEALED[0], n, 1, gen, net, ALL) for n in (4, 16)]
        out += [ours("time", s, SEALED[0], n, 100 + r, gen, net, "") for r in range(5) for net in NETS[::1 if r % 2 == 0 else -1] for n in SPP[::1 if r % 2 == 0 else -1]]
p = ROOT / "plan_ours.jsonl"; p.write_text("".join(json.dumps(e) + "\n" for e in out), newline="\n"); print(p, len(out), {k: sum(e["kind"] == k for e in out) for k in ("quality", "film", "time")})
