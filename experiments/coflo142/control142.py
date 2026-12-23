"""WL142 E0: the stored units of WL141. The path-traced references and the canonical states of the fixture
(results/coflo141/primary/transport) are copied into <out>/units with their hashes.

    python control142.py --source results/coflo141/primary/transport --out results/coflo142/primary
"""
import argparse, hashlib, json, shutil
from pathlib import Path

UNITS = [f"state_{arm}_{pose}_{seed}" for arm in ("P0", "C") for pose in ("rest", "edit") for seed in (141001, 141002)] + \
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
        src = Path(args.source) / f"{name}.npz"
        shutil.copyfile(src, units / f"{name}.npz")
        rows[name] = hashlib.sha256(src.read_bytes()).hexdigest()
    rev = Path(args.source).parent / "revision.txt"
    (out / "control.json").write_text(json.dumps(dict(source=str(args.source).replace("\\", "/"), revision=rev.read_text().strip() if rev.exists() else None,
                                                     units=rows), indent=1))
    print("copied", len(rows), "units")


if __name__ == "__main__":
    main()
