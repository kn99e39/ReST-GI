"""XRI identity checks (protocol ../protocol/xri_validation.json, run 'identity'; CPU only, stdlib only).

  trees     every deployed file under <tree>/experiments equals the git blob list of its commit (git blob sha1 of the bytes as
            deployed; extra files reported); run after deployment and again after all GPU runs
  store     every checkpoint and input of the committed manifest (store/ and inputs/ under the XRI store root): size and sha256
  evidence  sha256 of the WL117 Main-host evidence manifests (they must be unchanged by this validation)
python v_identity_xri.py --tree NAME TREE_ROOT BLOBS.json [--tree ...] --artifacts ROOT --manifest JSON --evidence FILE [...] --out OUT.json
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def blob_sha1(p):
    b = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def tree_check(root, blobs):
    root = Path(root)
    exp = json.loads(Path(blobs).read_text(encoding="utf-8"))
    mism, miss = [], []
    for rel, b in exp["blobs"].items():
        p = root / rel
        if not p.is_file():
            miss.append(rel)
        elif blob_sha1(p) != b:
            mism.append(rel)
    have = {str(p.relative_to(root)).replace("\\", "/") for p in (root / "experiments").rglob("*") if p.is_file()}
    extra = sorted(have - set(exp["blobs"]))
    return {"commit": exp["commit"], "n_expected": len(exp["blobs"]), "n_mismatch": len(mism), "n_missing": len(miss),
            "n_extra": len(extra), "mismatch": mism[:50], "missing": miss[:50], "extra": extra[:50], "ok": not mism and not miss and not extra}


def store_check(art, manifest):
    m = json.loads(Path(manifest).read_text(encoding="utf-8"))
    rows, ok = {}, True
    for e in m["checkpoints"]:
        p = Path(art) / "store" / e["store_relpath"]
        good = p.is_file() and p.stat().st_size == e["size"] and sha256(p) == e["sha256"]
        rows["store/" + e["store_relpath"]] = good
        ok = ok and good
    for e in m["inputs"]:
        p = Path(art) / "inputs" / e["store_relpath"]
        good = p.is_file() and p.stat().st_size == e["size"] and sha256(p) == e["sha256"]
        rows["inputs/" + e["store_relpath"]] = good
        ok = ok and good
    return {"n": len(rows), "n_ok": sum(rows.values()), "failed": [k for k, v in rows.items() if not v], "ok": ok}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", nargs=3, action="append", default=[], metavar=("NAME", "ROOT", "BLOBS"))
    ap.add_argument("--artifacts")
    ap.add_argument("--manifest")
    ap.add_argument("--evidence", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"trees": {}, "evidence": {}}
    for name, root, blobs in a.tree:
        out["trees"][name] = tree_check(root, blobs)
        out["trees"][name]["root"] = root
        rd = Path(root) / "results"
        out["trees"][name]["results_links"] = {p.name: (os.readlink(p) if hasattr(os, "readlink") else None) for p in rd.iterdir()} if rd.is_dir() else {}
    if a.artifacts:
        out["store"] = store_check(a.artifacts, a.manifest)
    for f in a.evidence:
        out["evidence"][f] = sha256(f) if Path(f).is_file() else None
    out["ok"] = all(t["ok"] for t in out["trees"].values()) and out.get("store", {"ok": True})["ok"]
    o = Path(a.out)
    if o.exists():
        raise SystemExit(f"refusing to overwrite {o}")
    o.parent.mkdir(parents=True, exist_ok=True)
    o.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("IDENTITY_DONE", out["ok"], {k: (v["ok"], v["n_mismatch"], v["n_missing"], v["n_extra"]) for k, v in out["trees"].items()},
          out.get("store", {}).get("n_ok"), flush=True)
