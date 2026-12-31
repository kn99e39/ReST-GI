"""plan_dnr.py C:/Projects/Baseline_Benchmark: the runs of DNR's released model in the Dining Room -> plan_dnr.jsonl. dnr: Mitsuba's film; dnrD: samples drawn by the filter, for the denoiser (protocol, amendments 3 and 6)."""
import json, sys
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.argv.append("")
from plan import ALL, SCORED, entry          # noqa: E402
SEALED = (("c1", "m1"), ("c1", "m2")); SPP = (1, 2, 4, 8)


def dnr(kind, cond, n, seed, save, drawn): m = "dnrD" if drawn else "dnr"; return entry(kind, "dining", cond, "restir", n, seed, [], save) | dict(id=f"{kind}/dining_{cond[0]}_{cond[1]}/{m}_{n}_s{seed}", method=m, program="dnr", walls=.01, direct="drawn" if drawn else "film")


out = [dnr("quality", c, n, seed, SCORED, d) for seed in (1, 2, 3) for c in (*SEALED, *([("own", "dev")] if seed == 1 else [])) for d in (1, 0) for n in SPP] + [dnr("film", SEALED[0], 1, 1, ALL, 1)] + [dnr("time", SEALED[0], n, 100 + r, "", d) for r in range(5) for d in (1, 0)[::1 if r % 2 == 0 else -1] for n in SPP[::1 if r % 2 == 0 else -1]]
p = ROOT / "plan_dnr.jsonl"; p.write_text("".join(json.dumps(e) + "\n" for e in out), newline="\n"); print(p, len(out))
