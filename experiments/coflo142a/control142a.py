"""WL142A E0: stored units of WL142. The path-traced references, the canonical control states (KP, KC: same compiled
response as this batch) and the record states of WL142 (RP, RC: evaluated sender rays) are copied from
results/coflo142/primary/units into <out>/units with their hashes.

    python control142a.py --source results/coflo142/primary --out results/coflo142a/primary
"""
import argparse, hashlib, json, shutil
from pathlib import Path

UNITS = [f"state_{arm}_{pose}_{seed}" for arm in ("KP", "KC") for pose in ("rest", "edit") for seed in (141001, 141002)] + \
        [f"state_{arm}_{pose}_{seed}" for arm in ("RP", "RC") for pose in ("rest", "edit") for seed in (142001, 142002)] + \
        [f"reference_{kind}_{pose}_{seed}" for kind in ("primitive", "mesh") for pose in ("rest", "edit") for seed in (141200, 141201)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    units = out / "units"
    units.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name in UNITS:
        src = Path(args.source) / "units" / f"{name}.npz"
        shutil.copyfile(src, units / f"{name}.npz")
        rows[name] = hashlib.sha256(src.read_bytes()).hexdigest()
    rev = Path(args.source) / "revision.txt"
    (out / "control.json").write_text(json.dumps(dict(source=str(args.source).replace("\\", "/"),
                                                     revision=rev.read_text().split()[0] if rev.exists() else None, units=rows), indent=1))
    print("copied", len(rows), "units")


if __name__ == "__main__":
    main()
