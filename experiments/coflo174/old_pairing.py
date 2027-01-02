"""old_pairing.py: worklog 174: the tables made before the pairing of the segments was changed (results/coflo174/superseded/table_*_old_pairing.json: the 64 segments were not among the 256) against the final
ones: gain, noise and verdict of every arm and region, side by side, and how many verdicts differ. No device is used."""
import json
from pathlib import Path
O = Path("C:/Projects/ReST-GI/results/coflo174"); cells = other = 0
for s in ("lr3_rest", "pillars_0"):
    a, b = json.loads((O / f"superseded/table_{s}_old_pairing.json").read_text()), json.loads((O / f"table_{s}.json").read_text())
    for k in a["gain"]:
        for q, x in a["gain"][k].items():
            y = b["gain"].get(k, {}).get(q)
            if y is None: continue
            cells += 1; other += x["nearer"] != y["nearer"]
            print(f"{s:10s} {k:9s} {q:7s} before {x['gain']:+.4f} (noise {x['noise']:.4f}) {'nearer' if x['nearer'] else 'not nearer':10s} | final {y['gain']:+.4f} (noise {y['noise']:.4f}) {'nearer' if y['nearer'] else 'not nearer':10s}"
                  + ("" if x["nearer"] == y["nearer"] else "   <<< another verdict"))
print(f"{cells} cells compared, {other} with another verdict")
