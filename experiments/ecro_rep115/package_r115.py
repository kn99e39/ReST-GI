"""WL115 package helper (Main): sha256 of every evidence file under OUT -> OUT/evidence_sha256.json; reviewer-facing JSON
copied into OUT/package/ (training logs, Stage A / C records, analysis, timing, view files, LR3 table / data manifests).

python package_r115.py
"""
import shutil

import common_r115 as C

DIRS = ("views", "data", "lr3", "models", "eval", "stageA", "stageC", "timing", "analysis")


def main():
    man = {}
    for d in DIRS:
        for p in sorted((C.OUT / d).rglob("*")):
            if p.is_file() and ".tmp" not in p.name:
                man[str(p.relative_to(C.OUT)).replace("\\", "/")] = C.sha(p)
    C.write(C.OUT / "evidence_sha256.json", {"files": man, "n": len(man)})
    pk = C.OUT / "package"
    pk.mkdir(exist_ok=True)
    rels = ["analysis/analysis.json", "analysis/verdict.json", "timing/timing.json", "timing/timing_lr3.json",
            "stageA/audit_usage.json", "stageA/synthetic_cases.json", "stageC/synthetic_contract.json", "stageC/contract_sss.json",
            "stageC/contract_lr3.json", "stageC/train_contract_check.json", "stageC/cost_gate.json", "data/data115_manifest.json",
            "lr3/table_manifest.json", "lr3/data_manifest.json", "evidence_sha256.json"]
    rels += [str(p.relative_to(C.OUT)).replace("\\", "/") for p in sorted((C.OUT / "analysis").glob("*.json"))]
    for rel in dict.fromkeys(rels):
        if (C.OUT / rel).exists():
            shutil.copy2(C.OUT / rel, pk / rel.replace("/", "__"))
    for p in sorted(C.MODELS.glob("*_log.json")):
        shutil.copy2(p, pk / ("training__" + p.name))
    print("PACKAGED", len(man), flush=True)


if __name__ == "__main__":
    main()
