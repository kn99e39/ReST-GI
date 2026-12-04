"""WL117 Amendment QC package helper (Main): sha256 of every file under OUT/amend_qc and OUT/amend_qc_dev (labeled development) ->
OUT/amend_qc/evidence_sha256_qc.json; reviewer-facing JSON copied into OUT/amend_qc/package/ (flattened names).
python package_qc.py
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common_r117 as C  # noqa: E402


def main():
    q, qd = C.OUT / "amend_qc", C.OUT / "amend_qc_dev"
    ev = {str(p.relative_to(q)).replace("\\", "/"): C.file_sha(p) for p in sorted(q.rglob("*")) if p.is_file() and "package" not in p.parts
          and p.name != "evidence_sha256_qc.json"}
    dev = {str(p.relative_to(qd)).replace("\\", "/"): C.file_sha(p) for p in sorted(qd.rglob("*")) if p.is_file()} if qd.exists() else {}
    (q / "evidence_sha256_qc.json").write_text(json.dumps({"evidence": ev, "n": len(ev), "development_not_evidence": dev,
                                                           "protocol_sha256": C.file_sha(C.HERE / "protocol" / "rep117_amendment_qc.json")}, indent=1), encoding="utf-8")
    pk = q / "package"
    pk.mkdir(exist_ok=True)
    rels = ["analysis_qc.json", "verdict_qc.json", "rawqc_lr3.json", "upint_qc.json", "A/main_test117_lr3.json", "B/main_test117_lr3.json",
            "A/main_bench117_rep.json", "B/main_bench117_rep.json", "evidence_sha256_qc.json", "trees/d00221f2_experiments.json",
            "trees/deployed_ecro_rt117.json"] + [f"up_{r}_{s}.json" for r in ("A1", "A2", "B1", "B2") for s in ("lr3", "sss")]
    for rel in rels:
        if (q / rel).exists():
            shutil.copy2(q / rel, pk / ("amendQC__" + rel.replace("/", "__")))
    if (qd / "rawqc_lr3_dev.json").exists():
        shutil.copy2(qd / "rawqc_lr3_dev.json", pk / "amendQC__dev__rawqc_lr3_dev.json")
    print("PACKAGED_QC", len(ev), "dev", len(dev), flush=True)


if __name__ == "__main__":
    main()
