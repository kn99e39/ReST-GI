"""plan_nelt.py C:/Projects/Baseline_Benchmark/lr3m: the runs of NeLT in the living room -> plan_nelt.jsonl (protocol, amendment 7). samples: of its geometry buffer, always 16."""
import json, os, sys
from pathlib import Path
ROOT = Path(sys.argv[1]); os.environ["BENCH_ROOT"] = str(ROOT); sys.argv.append("")
from plan import ALL, SCORED, entry          # noqa: E402
SEALED = (("c1", "m1"), ("c1", "m2")); nelt = lambda kind, cond, seed, save: entry(kind, "lr3", cond, "restir", 16, seed, [], save) | dict(id=f"{kind}/lr3_{cond[0]}_{cond[1]}/nelt_16_s{seed}", method="nelt", program="nelt", mode="nelt")
out = [nelt("quality", c, s, SCORED) for s in (1, 2, 3) for c in (*SEALED, *([("own", "dev")] if s == 1 else []))] + [nelt("film", SEALED[0], 1, ALL)] + [nelt("time", SEALED[0], 100 + r, "") for r in range(5)]
p = ROOT / "plan_nelt.jsonl"; p.write_text("".join(json.dumps(e) + "\n" for e in out), newline="\n"); print(p, len(out), out[0]["id"], out[0]["poses"], out[0]["size"])
