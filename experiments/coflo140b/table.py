"""table.py RESULT.json ..: the numbers of moved.py as tables for a worklog (errors in %, noise-free relative L2 of the flux per patch)."""

import json
import sys

pc = lambda v: "-" if v is None else f"{100 * v:.1f}"
for path in sys.argv[1:]:
    d = json.load(open(path, encoding="utf8"))
    print(f"\n{path}: {d['scene']}, {d['renderer']['patches']} patches, small {d['small']}")
    for g, x in d["generators"].items():
        t = x["tests"]
        print(f"\n**{g}** (inputs {x['inputs']}), at rest {pc(t['rest']['error']['all'])}\n")
        print("| move | patches of the object / around | traced light changes: object / around | object: as at rest / new / kept / octaves held | around: as at rest / new | all: new | c, a made again on the object |")
        print("| --- | --- | --- | --- | --- | --- | --- |")
        for n, r in t.items():
            if n == "rest":
                continue
            e, c = r["error"], r["traced_changes"]
            held = e.get("octaves held", {}).get("object")
            print(f"| {n} | {r['patches']['object']} / {r['patches']['around']} | {pc(c['object'])} / {pc(c['around'])} | {pc(e['as at rest']['object'])} / {pc(e['new']['object'])} / {pc(e['kept']['object'])} / {pc(held)} | "
                  f"{pc(e['as at rest']['around'])} / {pc(e['new']['around'])} | {pc(e['new']['all'])} | {100 * r['renewed']['object'] / r['patches']['object']:.0f} % |")
