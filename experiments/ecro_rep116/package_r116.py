"""WL116 package helper (Main): sha256 of every evidence file under OUT -> OUT/evidence_sha256.json; reviewer-facing JSON copied
into OUT/package/ (Stage B / D / E records, analysis, timing, view files, data manifests, training logs).

python package_r116.py
"""
import shutil

import common_r116 as C

DIRS = ("views", "data", "lr3", "refs", "models", "models_dev", "eval", "eval_pre_escalation", "eval_dev_c1", "eval_dev2", "stageB", "stageD", "stageE",
        "timing", "analysis", "vis")


def main():
    man = {}
    for d in DIRS:
        for p in sorted((C.OUT / d).rglob("*")):
            if p.is_file() and ".tmp" not in p.name:
                man[str(p.relative_to(C.OUT)).replace("\\", "/")] = C.sha(p)
    C.write(C.OUT / "evidence_sha256.json", {"files": man, "n": len(man)})
    pk = C.OUT / "package"
    pk.mkdir(exist_ok=True)
    rels = ["analysis/analysis.json", "analysis/verdict.json", "analysis/analysis_pre_escalation.json",
            "analysis/verdict_pre_escalation.json", "timing/timing_sss.json", "timing/timing_lr3.json",
            "stageB/stageB_sss_summary.json", "stageB/stageB_lr3_summary.json", "stageD/contract_sss.json", "stageD/contract_lr3.json",
            "stageD/train_contract_check.json", "stageE/devan_sss_eval_dev_c1.json", "stageE/devan_sss_eval_dev2.json",
            "data/x_manifest_sss.json", "data/x_manifest_lr3.json", "views/sss116.json", "views/lr3_116.json", "evidence_sha256.json"]
    for rel in dict.fromkeys(rels):
        if (C.OUT / rel).exists():
            shutil.copy2(C.OUT / rel, pk / rel.replace("/", "__"))
    for d in ("models", "models_dev"):
        for p in sorted((C.OUT / d).glob("*_log.json")):
            shutil.copy2(p, pk / (f"training__{d}__" + p.name))
    print("PACKAGED", len(man), flush=True)


if __name__ == "__main__":
    main()
