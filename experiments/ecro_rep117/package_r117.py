"""WL117 package helper (Main): sha256 of every evidence file under OUT -> OUT/evidence_sha256.json; reviewer-facing JSON copied into
OUT/package/ (flattened names). Pre-freeze development outputs (smoke, smoke_eval, *_smoke*, devfeas) are hashed separately and labeled.

python package_r117.py
"""
import json
import shutil

import common_r117 as C

DIRS = ("auth", "native", "native_main", "tests", "lr3", "refs", "eval_replay", "eval_fresh", "timing", "analysis", "vis")
DEV = ("smoke", "smoke_eval", "devfeas")


def main():
    ev, dev = {}, {}
    for d in DIRS + DEV:
        for p in sorted((C.OUT / d).rglob("*")) if (C.OUT / d).exists() else []:
            if p.is_file() and ".tmp" not in p.name:
                rel = str(p.relative_to(C.OUT)).replace("\\", "/")
                (dev if (d in DEV or "_smoke" in p.name) else ev)[rel] = C.file_sha(p)
    for p in sorted(C.OUT.glob("refs_check_*.json")):
        ev[p.name] = C.file_sha(p)
    out = {"evidence": ev, "n_evidence": len(ev), "pre_freeze_development": dev, "protocol_sha256": C.file_sha(C.PROTOCOL)}
    (C.OUT / "evidence_sha256.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    pk = C.OUT / "package"
    pk.mkdir(exist_ok=True)
    rels = ["analysis/analysis.json", "analysis/verdict.json", "timing/timing_sss.json", "timing/timing_lr3.json", "auth/auth.json",
            "native_main/main_test117_lr3.json", "native_main/main_bench117_rep.json", "tests/test_sss.json", "tests/test_lr3.json",
            "refs_check_sss.json", "refs_check_lr3.json", "evidence_sha256.json"]
    rels += [str(p.relative_to(C.OUT)).replace("\\", "/") for p in sorted((C.OUT / "timing").glob("timing_*_attempt*.json")) if "_smoke" not in p.name]
    for rel in dict.fromkeys(rels):
        if (C.OUT / rel).exists():
            shutil.copy2(C.OUT / rel, pk / rel.replace("/", "__"))
    print("PACKAGED", len(ev), "dev", len(dev), flush=True)


if __name__ == "__main__":
    main()
