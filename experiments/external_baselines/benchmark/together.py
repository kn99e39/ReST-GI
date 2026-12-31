"""together.py C:/Projects/Baseline_Benchmark: the row "TransGI + D3D12 direct light, put together" as runs of their own: runs/<quality|film>/<cond>/together_<n>_s<k> = indirect light of transgi_<n>_s<k> + image of direct_<n>_s<k> (emission and direct light alone, the DDGI program). No program makes this image in one go. Finished ones are kept."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1]); made = 0
for kind in ("quality", "film"):
    for a in sorted((ROOT / "runs" / kind).glob("dining_*/transgi_*")):
        b, out = a.with_name(a.name.replace("transgi", "direct")), a.with_name(a.name.replace("transgi", "together"))
        if (out / "meta.json").exists() or not all((d / "meta.json").exists() for d in (a, b)): continue
        x, y = (json.loads((d / "meta.json").read_text()) for d in (a, b))
        if x["exit"] or y["exit"] or not (x["alone"] and y["alone"]): continue
        out.mkdir(exist_ok=True)
        for f in sorted(a.glob("indirect_*.f32")): z = np.fromfile(f, np.float32).reshape(-1, 4) + np.fromfile(b / f.name.replace("indirect", "frame"), np.float32).reshape(-1, 4); z[:, 3] = 1; z.tofile(out / f.name.replace("indirect", "frame"))
        (out / "meta.json").write_text(json.dumps(dict(entry=dict(x["entry"], id=x["entry"]["id"].replace("transgi", "together"), method="together"), made_of=[x["entry"]["id"], y["entry"]["id"]], exit=0, alone=True), indent=1)); made += 1
print(made, "put together", flush=True)
