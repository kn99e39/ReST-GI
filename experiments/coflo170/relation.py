"""relation.py [GB]: worklog 170, no GPU: do the floats held and the largest memory follow one relation? Reads results/coflo170/{dining_mem,pillars_mem,lr3}.json (arms.py: the launches in which an arm leaves nothing
of its renderer behind; dining.json and pillars.json, whose arms did, are read where a clean launch is missing, and always for the list of the same forms at several places), writes relation.json and prints it.

  one line      peak = c + b x floats over all arms of all scenes (the stated rule: every arm within 1.0 GB)
  a c a scene   the same slope b, a constant for every scene
  own           a line for every scene
and the same for the peak less what earlier arms of the process had left allocated (``base_gb``), and for reserved memory. GB (default 12): the budget that the common slope gives BMW27 for that much, from the record
that price 4e-5 needs 14.2 GB there (worklog 164, section 4.3) and the floats that bmw.json has for 4e-5."""
import json, sys
from pathlib import Path
import numpy as np
O = Path("C:/Projects/ReST-GI/results/coflo170"); want = float(sys.argv[1]) if len(sys.argv) > 1 else 12.
read = lambda stem, s: [dict(r, scene=s, launch=stem) for r in json.loads((O / f"{stem}.json").read_text()) if r.get("fits")] if (O / f"{stem}.json").exists() else []
rows = [r for s in ("dining", "lr3", "pillars") for r in (read(f"{s}_mem", s) or read(s, s))]; early = [r for s in ("dining", "pillars") for r in read(s, s) if (O / f"{s}_mem.json").exists()]
for r in rows: r.setdefault("first", r["base_gb"] <= min(q["base_gb"] for q in rows if q["scene"] == r["scene"]) + .05)      # (the first arm of a process: nothing left by earlier arms)
for r in early: r.setdefault("first", r["base_gb"] <= min(q["base_gb"] for q in early if q["scene"] == r["scene"]) + .05)
scenes = sorted({r["scene"] for r in rows}); x = np.array([r["held"] for r in rows], float) / 1e6; out = dict(arms=len(rows), scenes=scenes, launches=sorted({r["launch"] for r in rows}), unit="GB and millions of floats")


def fit(y, name, on=None):
    global x, rows
    every = x, rows
    if on is not None: x, rows = x[on], [r for r, o in zip(rows, on) if o]; y = np.asarray(y, float)[on]
    try: _fit(y, name)
    finally: x, rows = every


def _fit(y, name):
    y = np.asarray(y, float); which = np.array([scenes.index(r["scene"]) for r in rows]); one = np.stack([np.ones_like(x), x], 1); each = np.concatenate([np.eye(len(scenes))[which], x[:, None]], 1)
    a, b = np.linalg.lstsq(one, y, rcond=None)[0], np.linalg.lstsq(each, y, rcond=None)[0]
    res = dict(one_line=dict(c=a[0], gb_per_million=a[1], bytes_per_float=a[1] * 2 ** 30 / 1e6, worst=float(np.abs(one @ a - y).max()), rms=float(np.sqrt(((one @ a - y) ** 2).mean())),
                             worst_arm=f"{rows[int(np.abs(one @ a - y).argmax())]['scene']} {rows[int(np.abs(one @ a - y).argmax())]['arm']}"),
               c_a_scene=dict(c={s: b[i] for i, s in enumerate(scenes)}, gb_per_million=b[-1], bytes_per_float=b[-1] * 2 ** 30 / 1e6, worst=float(np.abs(each @ b - y).max()), rms=float(np.sqrt(((each @ b - y) ** 2).mean()))), own={})
    for i, s in enumerate(scenes):
        on = which == i
        if on.sum() > 2 and np.ptp(x[on]) > 0:
            q = np.linalg.lstsq(one[on], y[on], rcond=None)[0]; res["own"][s] = dict(c=q[0], gb_per_million=q[1], bytes_per_float=q[1] * 2 ** 30 / 1e6, worst=float(np.abs(one[on] @ q - y[on]).max()), arms=int(on.sum()), floats=[float(x[on].min()), float(x[on].max())], gb=[float(y[on].min()), float(y[on].max())])
    out[name] = res
    print(f"\n{name}:\n  one line: {a[0]:.2f} GB + {a[1] * 2 ** 30 / 1e6:.1f} bytes a float; worst arm {res['one_line']['worst']:.2f} GB off ({res['one_line']['worst_arm']}), rms {res['one_line']['rms']:.2f}")
    print("  a constant a scene: " + ", ".join(f"{s} {b[i]:.2f} GB" for i, s in enumerate(scenes)) + f"; {b[-1] * 2 ** 30 / 1e6:.1f} bytes a float; worst {res['c_a_scene']['worst']:.2f} GB, rms {res['c_a_scene']['rms']:.2f}")
    for s, q in res["own"].items(): print(f"  {s} alone: {q['c']:.2f} GB + {q['bytes_per_float']:.1f} bytes a float; worst {q['worst']:.2f} GB; {q['arms']} arms, {q['floats'][0]:.1f} to {q['floats'][1]:.1f} M floats, {q['gb'][0]:.2f} to {q['gb'][1]:.2f} GB")


fit([r["gb"] for r in rows], "torch, largest allocation (the stated quantity)")
fit([r["gb"] - r["base_gb"] for r in rows], "torch, largest allocation less what earlier arms left")
fit([r["gb"] - r["base_gb"] for r in rows], "torch, largest allocation less what earlier arms left, without the first arm of a process", np.array([not r["first"] for r in rows]))
fit([r["reserved"] for r in rows], "torch, largest reserved")
fit([r["card_peak"] - r["card_first"] for r in rows], "the card, in use after a frame at most, less what it held before the process")
same = {}
for r in [*rows, *early]:                                                           # the same forms at several places of a process: what the place alone does
    key = (r["scene"], r["held"], tuple(map(tuple, r["parts"])), r["settings"].get("seed", 0)); same.setdefault(key, []).append(r)
out["same_forms"] = [dict(scene=k[0], held=k[1], arms=[(r["launch"] + ": " + r["arm"], "first of its process" if r["first"] else "later", round(r["gb"], 3), round(r["base_gb"], 3), round(r["reserved"], 3)) for r in v], spread=float(np.ptp([r["gb"] for r in v])), spread_less_base=float(np.ptp([r["gb"] - r["base_gb"] for r in v])))
                     for k, v in same.items() if len(v) > 1]
print("\nthe same forms measured more than once in a process (arm, place in the process, peak GB, left by earlier arms, reserved):")
for e in out["same_forms"]: print(f"  {e['scene']} {e['held'] / 1e6:.2f} M: {e['arms']}; peak differs by {e['spread']:.2f} GB, less what was left {e['spread_less_base']:.2f}")
if (O / "bmw.json").exists():
    B = {r["arm"]: r for r in json.loads((O / "bmw.json").read_text())}
    if "price=4e-5" in B:
        slope = out["torch, largest allocation (the stated quantity)"]["c_a_scene"]["gb_per_million"]; n = B["price=4e-5"]["held"] / 1e6 - (14.2 - want) / slope
        out["bmw27"] = dict(record="price 4e-5 needs 14.2 GB (worklog 164, section 4.3)", floats_at_4e_5=B["price=4e-5"]["held"], slope_gb_per_million=slope, wanted_gb=want, budget=int(n * 1e6))
        print(f"\nBMW27: 4e-5 holds {B['price=4e-5']['held'] / 1e6:.1f} M floats and needs 14.2 GB by the record; at {slope * 2 ** 30 / 1e6:.1f} bytes a float {want:g} GB are {n:.1f} M floats: budget={int(n * 1e6)}")
(O / "relation.json").write_text(json.dumps(out, indent=1)); print("\nwritten", O / "relation.json")
