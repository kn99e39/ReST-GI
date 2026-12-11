"""Package and verify the smooth opaque BMW27 review."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

from pypdf import PdfReader

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"evaluation/118K"
CAMERAS=("cam00","cam02","cam03")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def build(flat,raw,out):
    scene=load(raw/"smooth_scene_validation.json")
    audit=load(raw/"control_integrity.json")
    status=(raw/"status").read_text().strip()
    assert "COMPLETE phase=all" in status and scene["passed"] and audit["passed"]
    assert sha(raw/"scene_bmw27_noglass_smooth.xml")==scene["smooth_xml_sha256"]
    original=load(BASE/"manifest.json")["files_sha256"]
    flat_asset_checks={}
    for kind in ("noglass_manifest.json","scene_bmw27_noglass.xml","visual_scales.json",
                 "owner_scene_validation.json","qualification.json"):
        flat_asset_checks[kind]=sha(BASE/kind)
        assert flat_asset_checks[kind]==original[kind]
    for k in ("scene_bmw27_noglass_smooth.xml","smooth_scene_validation.json","control_integrity.json",
              "flat_vs_smooth.json","gpu.csv"):
        shutil.copyfile(raw/k,out/k)
    shutil.copyfile(BASE/"noglass_manifest.json",out/"inherited_noglass_manifest.json")
    data=load(raw/"flat_vs_smooth.json")
    tables=load(raw/"smooth_opaque/table_provenance.json")
    native=load(raw/"smooth_opaque/readout_identity.json")
    assert max(v for row in native.values() for v in row.values())<1e-6
    assert len(tables)==4 and all(t["spp"]==512 and t["seed"]==1973000000+r for r,t in enumerate(tables))
    ref_seconds={}
    declarations={}
    for tag in CAMERAS:
        p=raw/"smooth_opaque"/tag
        there=out/tag
        there.mkdir(exist_ok=True)
        shutil.copyfile(p/"metrics.json",there/"smooth_metrics.json")
        m=load(p/"metrics.json")
        assert len(m["readout_paths"])==len(m["reference_replica_paths"])==4
        assert all(r["spp"]==128 for r in m["readout_paths"])
        assert m["ladder"][-1]["spp_per_replica"]<=1024
        assert all(row["accounting_rel_l1"]<1e-6 for bank in m["reference_replica_paths"] for row in bank)
        assert sha(p/"maps.npz")==m["hashes"]["maps.npz"]
        base_rel=f"opaque/{tag}/metrics.json"
        assert sha(BASE/base_rel)==original[base_rel]
        baseline=load(BASE/base_rel)
        assert baseline["hashes"]==audit["baseline_archived_hashes"][tag]
        assert sha(flat/tag/"maps.npz")==baseline["hashes"]["maps.npz"]
        assert data[tag]["flat_primary_reproduced"]
        for label,pairs in data[tag]["regions"].items():
            for size, pair in pairs.items():
                metric=m["regions"][label][size]
                for k in ("relative_l1","signed_bias","reference_se","table_se","readout_se","qualified","supported_residual"):
                    assert pair["smooth"][k]==metric[k],(tag,label,size,k)
                if label=="full":
                    for k in ("relative_l1","signed_bias","reference_se","table_se","readout_se"):
                        assert abs(pair["flat"][k]-baseline["regions"][label][size][k])<1e-12
        ref_seconds[tag]=sum(row["seconds"] for b in m["reference_replica_paths"] for row in b)
        declarations[tag]={size:pair["delta"]["status"] for size,pair in data[tag]["regions"]["full"].items()}
    for name in ("table_provenance.json","readout_identity.json"):
        shutil.copyfile(raw/"smooth_opaque"/name,out/name)
    archive=(raw/"server_environment.txt").read_text().splitlines()
    with (raw/"gpu.csv").open(newline="") as f:
        gpu=list(csv.reader(f))
    pages=PdfReader(out/"index.pdf").pages
    record=dict(
        inherited_wl118k="aa949640",frozen_control="2479479a",layout_audit="dea43264",
        execution_status_utc=status,environment=archive,
        peak_gpu_mib_system_wide=max(int(r[1]) for r in gpu if len(r)==4),
        scene_validation_started_in="~/rest_mis118ks",table_seconds=[t["seconds"] for t in tables],
        reference_seconds=ref_seconds,baseline_files_sha256=flat_asset_checks,full_frame_comparison=declarations,
        raw_smooth_path="LabServer69:~/rest_mis118ks/results/smooth_opaque",
        baseline_raw_path="LabServer69:~/rest_mis118k/results/opaque",
        seed_and_precision_policy="experiments/ecro_mis118ks/protocol.json",
        commands=["bash ~/rest_mis118ks/repo/experiments/ecro_mis118ks/chain69.sh all",
                  "$PY -B ~/rest_mis118ks/repo/experiments/ecro_mis118ks/audit118ks.py ~/rest_mis118ks/results",
                  "py -3.14 experiments/ecro_mis118ks/review118ks.py <flat_maps> <raw_smooth> evaluation/118KS --browser <Edge>",
                  "py -3.14 experiments/ecro_mis118ks/package118ks.py <flat_maps> <raw_smooth> evaluation/118KS"],
        render_exposure="All scales and crop bounds are from evaluation/118K/visual_scales.json opaque records.",
        pdf_pages=len(pages))
    save(out/"resource_and_provenance.json",record)
    files={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*"))
           if p.is_file() and p.name not in (".gitattributes","manifest.json")}
    save(out/"manifest.json",dict(files_sha256=files,verified_camera_sets=len(CAMERAS),pdf_pages=len(pages)))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("flat_maps",type=Path)
    ap.add_argument("raw_smooth",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    build(a.flat_maps,a.raw_smooth,a.out)
