"""Compare the WL140 requalification runs (protocol_requal.json): Phase D rows and finding labels of the base, new and
repeated-base runs and the frozen WL139 scores, and the I5 arrays of the base and new runs.

    python requal_compare.py <requal root with base/ new/ base2/> <frozen scores.json> <out json> [<new run, default new>]

The report keeps the key "new" for the run under test; "new_run" names its folder.
"""

import json
import sys
from pathlib import Path

import numpy as np


def key(r):
    return tuple(str(r.get(k)) for k in ("kind", "group", "view", "pose", "arm", "against", "roi", "band", "sequence", "edit", "name"))


def rows(path):
    d = json.loads(Path(path).read_text(encoding="utf8"))
    out = {}
    for r in d["rows"]:
        k, n = key(r), 0
        while (k, n) in out:
            n += 1
        out[(k, n)] = r
    return out, d["findings"]


def labels(findings):
    """Flat {finding/key: label} of the categorical entries (D8 holds shares, not labels)."""
    flat = {}

    def walk(prefix, x):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(f"{prefix}/{k}", v)
        elif isinstance(x, str):
            flat[prefix] = x

    for name, value in findings.items():
        walk(name, value)
    return flat


def arrays(path):
    import torch
    out = {}

    def flat(prefix, x):
        if isinstance(x, dict):
            for k, v in x.items():
                flat(f"{prefix}/{k}", v)
        elif isinstance(x, torch.Tensor):
            out[prefix] = x.cpu().numpy()
        elif isinstance(x, np.ndarray):
            out[prefix] = x

    for f in sorted(Path(path).rglob("*")):
        rel = f.relative_to(path).as_posix()
        if f.suffix == ".pt":
            flat(rel, torch.load(f, map_location="cpu", weights_only=False))
        elif f.suffix == ".npz":
            z = np.load(f)
            for k in z.files:
                out[f"{rel}/{k}"] = z[k]
    return out


def main():
    root, frozen, dest = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    folder = dict(base="base", base2="base2", new=sys.argv[4] if len(sys.argv) > 4 else "new")
    report = dict(new_run=folder["new"])
    runs = {n: rows(root / f / "phase_d/scores.json") for n, f in folder.items() if (root / f / "phase_d/scores.json").exists()}
    runs["frozen"] = rows(frozen)
    report["rows"] = {n: len(r[0]) for n, r in runs.items()}

    def differences(a, b):
        ra, rb = runs[a][0], runs[b][0]
        common = [k for k in ra if k in rb and (ra[k].get("n_eff") or 0) >= 20 and (rb[k].get("n_eff") or 0) >= 20]
        d = np.array([abs(ra[k]["eps"] - rb[k]["eps"]) for k in common]) if common else np.zeros(0)
        worst = common[int(d.argmax())] if len(d) else None
        return dict(rows=len(common), max=float(d.max()) if len(d) else None, median=float(np.median(d)) if len(d) else None,
                    p90=float(np.quantile(d, .9)) if len(d) else None, worst_row=None if worst is None else dict(
                        key=list(worst[0]), a=ra[worst]["eps"], b=rb[worst]["eps"], se_a=ra[worst].get("se"), se_b=rb[worst].get("se")),
                    verdict_changes=[dict(key=list(k[0]), a=ra[k]["verdict"], b=rb[k]["verdict"], eps_a=ra[k]["eps"], eps_b=rb[k]["eps"])
                                     for k in ra if k in rb and ra[k]["verdict"] != rb[k]["verdict"]])

    pairs = [("new", "base"), ("base2", "base"), ("new", "frozen"), ("base", "frozen"), ("base2", "frozen")]
    report["eps_differences"] = {f"{a}_vs_{b}": differences(a, b) for a, b in pairs if a in runs and b in runs}
    lab = {n: labels(r[1]) for n, r in runs.items()}
    report["finding_labels"] = {n: len(v) for n, v in lab.items()}
    report["label_changes"] = {f"{a}_vs_{b}": {k: [lab[a].get(k), lab[b].get(k)] for k in sorted(set(lab[a]) | set(lab[b]))
                                              if lab[a].get(k) != lab[b].get(k)}
                               for a, b in pairs if a in lab and b in lab}
    if "new" in runs and "base" in runs and "base2" in runs:
        floor = report["eps_differences"]["base2_vs_base"]["max"]
        bound = max(2 * floor, 1e-4)
        got = report["eps_differences"]["new_vs_base"]["max"]
        report["Q2_numbers"] = dict(bound=bound, repeat_floor=floor, new_vs_base=got, within=bool(got <= bound))
        frozen_changes = report["label_changes"]["new_vs_frozen"]
        machine = report["label_changes"]["base_vs_frozen"]
        unexplained = {k: v for k, v in frozen_changes.items() if k not in machine or lab["new"].get(k) != lab["base"].get(k)}
        report["Q1_verdicts"] = dict(labels_new_differs_from_frozen=len(frozen_changes), of_which_base_differs_too=len(frozen_changes) - len(unexplained),
                                     unexplained=unexplained, reproduced=not unexplained)
    # I5: arrays of the new and base runs, and each run's own comparison with Stage 1
    i5 = {}
    for n in ("base", "new"):
        c = root / folder[n] / "i5/comparison.json"
        if c.exists():
            i5[f"{n}_vs_stage1"] = json.loads(c.read_text(encoding="utf8"))
    if (root / "base/i5").exists() and (root / folder["new"] / "i5").exists():
        a, b = arrays(root / "base/i5"), arrays(root / folder["new"] / "i5")
        same = {k: bool(k in b and a[k].shape == b[k].shape and np.array_equal(a[k], b[k], equal_nan=True)) for k in a}
        i5["new_vs_base"] = dict(arrays=len(a), equal=int(sum(same.values())), missing=[k for k in a if k not in b],
                                 different=[k for k, v in same.items() if not v][:20])
    report["i5"] = i5
    dest.write_text(json.dumps(report, indent=1), encoding="utf8")
    print(json.dumps({k: report[k] for k in report if k not in ("label_changes",)}, indent=1)[:6000])


if __name__ == "__main__":
    main()
