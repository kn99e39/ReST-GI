"""WL114 package helper (Main): sha256 of every evidence file under OUT (data, refs, models, eval, stageA, stageB, timing,
analysis, inputs_phys) -> OUT/evidence_sha256.json; copies the reviewer-facing JSON into OUT/package/.

python package_r114.py
"""
import shutil

import common_r114 as C

DIRS = ("views", "data", "refs", "models", "eval", "stageA", "stageB", "timing", "analysis", "inputs_phys")


def main():
    man = {}
    for d in DIRS:
        for p in sorted((C.OUT / d).rglob("*")):
            if p.is_file() and ".tmp" not in p.name:
                man[str(p.relative_to(C.OUT)).replace("\\", "/")] = C.sha(p)
    C.write(C.OUT / "evidence_sha256.json", {"files": man, "n": len(man)})
    pk = C.OUT / "package"
    pk.mkdir(exist_ok=True)
    for rel in ("analysis/analysis.json", "analysis/verdict.json", "analysis/analysis_pre_escalation.json",
                "analysis/verdict_pre_escalation.json", "analysis/repr_vs_recon.json", "timing/timing.json",
                "stageA/summary.json", "stageB/digest.json", "inputs_phys/phys_manifest.json", "data/data_manifest.json",
                "evidence_sha256.json"):
        if (C.OUT / rel).exists():
            shutil.copy2(C.OUT / rel, pk / rel.replace("/", "__"))
    for p in sorted((C.OUT / "stageA").glob("*.json")):
        shutil.copy2(p, pk / ("stageA__" + p.name))
    for p in sorted(C.MODELS.glob("*_log.json")):
        d = C.read(p)
        C.write(pk / ("training__" + p.name), d)
    print("PACKAGED", len(man))


if __name__ == "__main__":
    main()
