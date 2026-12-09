"""Verify and package the completed WL118K analysis and its reproduction ledger."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8",newline="\n")


def energy_matched(path):
    """Descriptive spatial error after removing the mean RGB flux scale."""
    with np.load(path,allow_pickle=False) as bundle:
        reference = bundle["ref_high"].astype(np.float64)
        oracle = bundle["oracle_high"].astype(np.float64)
    reference_sum = float(reference.sum())
    factor = reference_sum/float(oracle.sum())
    error = factor*oracle-reference
    results = {}
    for scale in (1,4,16):
        blocks = np.add.reduceat(np.add.reduceat(error,np.arange(0,len(error),scale),axis=0),
                                 np.arange(0,error.shape[1],scale),axis=1)
        results[scale] = float(np.abs(blocks).sum()/reference_sum)
    return dict(oracle_energy_scale=factor,linear_rgb_relative_l1=results,
                role="Descriptive. Does not replace the unscaled comparison or its frozen decision.")


def package(raw,out):
    names = ("owner.json","qualification.json","owner_scene_validation.json")
    for name in names:
        shutil.copyfile(raw/name,out/name)
    scene=read(raw/"owner_scene_validation.json")
    opaque=raw/"opaque"
    for name,expected in (("noglass_manifest.json",scene["owner_manifest_sha256"]),
                          ("scene_bmw27_noglass.xml",scene["opaque_xml_sha256"])):
        assert sha(opaque/name)==expected
        shutil.copyfile(opaque/name,out/name)
    assert read(raw/"qualification.json")["passed"] and scene["passed"]
    fresh = read(raw/"owner_replay_qualification.json")
    initial = read(raw/"qualification.json")
    assert fresh["passed"]
    for k in ("diffuse","glossy","event_boundary","solid_angle_pdf"):
        assert fresh["tests"][k]==initial["tests"][k], k
    shutil.copyfile(raw/"owner_replay_qualification.json",out/"owner_replay_qualification.json")
    status=(raw/"status").read_text().strip()
    assert "COMPLETE_EVIDENCE" in status and (raw/"status_region_audit").stat().st_size
    with (raw/"gpu.csv").open(newline="") as in_file:
        gpu=list(csv.reader(in_file))
    shutil.copyfile(raw/"gpu.csv",out/"gpu.csv")
    storage=read(raw/"storage_and_environment.json")
    metrics={}
    spatial={}
    for variant in ("original","opaque"):
        target=out/variant
        target.mkdir(exist_ok=True)
        for file in ("table_provenance.json","readout_identity.json","reference_halves.json"):
            shutil.copyfile(raw/variant/file,target/file)
        metrics[variant]={}
        spatial[variant]={}
        for tag in ("cam00","cam02","cam03"):
            src=raw/variant/tag
            dest=target/tag
            dest.mkdir(exist_ok=True)
            data=read(src/"metrics.json")
            assert sha(src/"maps.npz")==data["hashes"]["maps.npz"]
            replay=read(src/"exploratory_regions.json")
            assert replay["primary_metrics_reproduced"]
            shared=("full","native_back_clamp","fender_parent_16682","fender_slot_1067650")
            for key in shared:
                if key not in data["regions"]:
                    continue
                for scale,row in data["regions"][key].items():
                    recomputed=replay["regions"][key][scale]
                    assert row["qualified"]==recomputed["qualified"]
                    if "relative_l1" in row:
                        assert row["supported_residual"]==recomputed["supported_residual"]
                        for metric in ("relative_l1","signed_bias","reference_se","table_se","readout_se"):
                            assert abs(row[metric]-recomputed[metric])<1e-12,(variant,tag,key,scale,metric)
            for file in ("metrics.json","exploratory_regions.json"):
                shutil.copyfile(src/file,dest/file)
            metrics[variant][tag]=data
            spatial[variant][tag]=energy_matched(src/"maps.npz")
    assert max(v for variant in ("original","opaque") for d in read(raw/variant/"readout_identity.json").values()
               for v in d.values())<1e-6
    decision={tag:{scale:row["supported_residual"] for scale,row in d["regions"]["full"].items()}
              for tag,d in metrics["opaque"].items()}
    save(out/"energy_matched_diagnostic.json",spatial)
    lineage = {
        "qualification_and_protocol":"1d6bc23a","primary_frozen_execution":"0eb4ac71",
        "locked_table_prebuild":"d84f0337","owner_asset_amendment":"6edb7683","exact_region_replay":"b22231d7",
        "reference_half_replay":"4a2f0c68","fresh_owner_only_qualification":"f1c28a91",
    }
    time = {a:{tag:sum(x["seconds"] for b in d["reference_replica_paths"] for x in b)
               for tag,d in cases.items()} for a,cases in metrics.items()}
    resource = {
        "lineage":lineage,"server":"LabServer69","workspace":"~/rest_mis118k",
        "device":"NVIDIA RTX 3090","driver":"550.54.15","system":"CentOS 8",
        "mitsuba":read(raw/"qualification.json")["mitsuba"],"drjit":read(raw/"qualification.json")["drjit"],
        "execution_and_storage":storage,
        "peaked_gpu_mib_system_wide":max(int(row[1]) for row in gpu if len(row)==4),
        "reference_generation_wall_seconds_by_view":time,
        "opaque_table_wall_seconds":[r["seconds"] for r in read(raw/"opaque/table_provenance.json")],
        "execution_status_utc":status,"regional_replay_completion_utc":(raw/"status_region_audit").read_text().strip(),
        "fresh_owner_replay_completion_utc":(raw/"status_owner_repro").read_text().strip(),
        "opaque_supported_residual_by_scale":decision,
        "camera_raw_metadata":"Each metrics.json lists every immutable NPZ digest, seed, generation time and budget.",
        "geometry_scene_source":scene["opaque_path"],
        "commands":[
            "Run LabServer69 chain69.sh qualify. It validates the owner assets first and uses the historical trace source for contract checks and the owner oracle audit.",
            "For an independently isolated rebuild, use chain69.sh evidence. Optional concurrent prebuild: evidence118k.py ~/rest_mis118k/results opaque --table-only.",
            "Run region_audit118k.py ~/rest_mis118k/results separately for original and opaque.",
            "Copy the camera maps, region arrays, manifest metadata and owner checks into the local ignored raw workspace.",
            "Run review118k.py <raw> evaluation/118K --browser <Chromium executable>, then package118k.py <raw> evaluation/118K.",
        ],
    }
    save(out/"resource_and_provenance.json",resource)
    files = {p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*"))
             if p.is_file() and p.name not in (".gitattributes","manifest.json")}
    save(out/"manifest.json",dict(files_sha256=files,verified_camera_sets=6,opaque_residual=decision))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    package(a.raw,a.out)
