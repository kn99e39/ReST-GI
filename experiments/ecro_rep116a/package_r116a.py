"""WL116A package helper (Main): sha256 of every evidence file under OUT -> OUT/evidence_sha256.json; reviewer-facing JSON copied
into OUT/package/ (Stage A-D records, final timing, analysis). The nsys exports (.nsys-rep / .sqlite, ~1.2 GB) stay on Main
(C:\\Projects\\rep116a\\nsys) and are hashed here; their parsed attributions are in stageA / stageB.

python package_r116a.py
"""
import shutil
from pathlib import Path

import common_r116a as C

DIRS = ("stageA", "stageB", "stageB_dev", "stageC", "stageD", "timing", "analysis", "vis", "wl116_replay")
NSYS = Path(r"C:\Projects\rep116a\nsys")


def main():
    man = {}
    for d in DIRS:
        for p in sorted((C.OUT / d).rglob("*")):
            if p.is_file() and ".tmp" not in p.name:
                man[str(p.relative_to(C.OUT)).replace("\\", "/")] = C.file_sha(p)
    nsys = {p.name: C.file_sha(p) for p in sorted(NSYS.glob("A_*")) + sorted(NSYS.glob("B_*")) if p.is_file()} if NSYS.exists() else {}
    C.write(C.OUT / "evidence_sha256.json", {"files": man, "n": len(man), "nsys_exports_on_main": nsys})
    pk = C.OUT / "package"
    pk.mkdir(exist_ok=True)
    rels = ["analysis/analysis.json", "analysis/verdict.json", "timing/timing_sss.json", "timing/timing_lr3.json",
            "stageA/auth_sss_1.json", "stageA/auth_sss_2.json", "stageA/auth_sss_3.json", "stageA/auth_lr3.json",
            "stageA/stages_sss.json", "stageA/stages_lr3.json", "stageA/stages_sss_stageB.json", "stageA/stages_lr3_stageB.json",
            "wl116_replay/timing/timing_sss.json", "wl116_replay/timing/timing_lr3.json",
            "stageB/equiv_synthetic.json", "stageB/replay_sss.json", "stageB/replay_lr3.json",
            "stageB_dev/devkern_sss_512x512.json", "stageB_dev/devkern_lr3_640x360.json", "stageB_dev/devkern_lr3_1280x720.json",
            "stageC/acq_equiv_sss_CAR1.json", "stageC/acq_equiv_sss_CAR2.json", "stageC/acq_equiv_lr3.json",
            "stageD/probe_sss.json", "stageD/probe_lr3.json", "stageD/probe_sss_diag.json", "stageD/probe_lr3_diag.json",
            "evidence_sha256.json"]
    rels += [str(p.relative_to(C.OUT)).replace("\\", "/") for d in ("stageA", "stageB") for p in sorted((C.OUT / d).glob("nsys_*.json"))]
    for rel in dict.fromkeys(rels):
        if (C.OUT / rel).exists():
            shutil.copy2(C.OUT / rel, pk / rel.replace("/", "__"))
    print("PACKAGED", len(man), "nsys", len(nsys), flush=True)


if __name__ == "__main__":
    main()
