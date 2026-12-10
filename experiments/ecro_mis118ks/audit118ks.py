"""Verify native geometry and archived input bytes for the smooth control."""

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecro_mis118k"))
from camera118k import HIGH, NativeDomain, T, sums, trace
from qualify118k import CAMERAS, HOME, digest, load, save_json


def native_layout(flat, smooth):
    flat_arrays = {key: value for key, value in vars(flat.ctx.G).items() if isinstance(value, np.ndarray)}
    smooth_arrays = {key: value for key, value in vars(smooth.ctx.G).items() if isinstance(value, np.ndarray)}
    assert flat_arrays.keys() == smooth_arrays.keys()
    required = {"KEYS", "KFRONT", "KBACK", "FACE_CLS", "PT", "PB", "PN", "P_TOFF", "P_TCNT",
                "T_V0", "T_E1", "T_E2", "T_CDF"}
    assert required <= flat_arrays.keys()
    for key in flat_arrays:
        np.testing.assert_array_equal(flat_arrays[key], smooth_arrays[key], err_msg=key)
    for key in ("N","NOBJ","cell"):
        assert getattr(flat.ctx.G,key)==getattr(smooth.ctx.G,key)
    return sorted(flat_arrays)


def camera_contract(lr, cameras):
    resolution = (80, 45)
    count = resolution[0]*resolution[1]
    checks = {}
    for index in CAMERAS:
        sensor = T.L3.sensor(cameras[index], resolution)
        rng = T.rng_for(count*4, 1977000000+index, 0)
        ray, pix = lr.gen_rays(sensor,resolution,4,rng)
        fields = sums(trace(NativeDomain(lr.ctx),ray,rng),pix,resolution)
        scatter = fields["e1"]+fields["e2"]+sum(fields[key] for key in HIGH)
        terms = fields["direct_nee"]+fields["direct_bsdf"]
        err = float(np.abs(scatter-terms).sum()/scatter.sum())
        assert np.isfinite(scatter).all() and scatter.sum()>0 and (scatter>=0).all() and err<1e-6
        checks[index] = {"rel_l1_strategy_closure":err,"high_rgb_sum":float(sum(fields[key] for key in HIGH).sum())}
    return checks


def run(out):
    scene=load(out/"smooth_scene_validation.json")
    flat_path,smooth_path,camera_path=(Path(scene[key]) for key in ("flat_path","smooth_path","camera_path"))
    for path,key in ((flat_path,"flat_xml_sha256"),(smooth_path,"smooth_xml_sha256"),(camera_path,"cameras_sha256")):
        assert digest(path)==scene[key],path
    previous=HOME/"rest_mis118k/results"
    proof=load(previous/"owner_scene_validation.json")
    assert proof["passed"]
    for name,expected in proof["retained_mesh_sha256"].items():
        assert digest(flat_path.parent/name)==digest(smooth_path.parent/name)==expected,name
    original_tracer=HOME/"rest_mis118k/repo/experiments/ecro_mis118k/camera118k.py"
    latest_tracer=Path(__file__).resolve().parents[1]/"ecro_mis118k/camera118k.py"
    assert original_tracer.read_bytes().splitlines()==latest_tracer.read_bytes().splitlines()
    probe=HOME/"rest_mis118j/mis118j.py"
    assert digest(probe)==load(previous/"owner.json")["wl118j_program_sha256"]
    assert load(previous/"qualification.json")["passed"]
    flat=T.L3.LR3(str(flat_path))
    smooth=T.L3.LR3(str(smooth_path))
    matched=native_layout(flat,smooth)
    base_hashes={}
    for index in CAMERAS:
        stem=f"cam{index:02d}"
        old=previous/"opaque"/stem
        index_data=load(old/"metrics.json")["hashes"]
        for name,expected in index_data.items():
            assert digest(old/name)==expected,(stem,name)
        base_hashes[stem]=index_data
    checks=camera_contract(smooth,list(load(camera_path)["cameras"].values()))
    save_json(out/"control_integrity.json",dict(
        passed=True,native_arrays_equal=matched,original_camera_code_sha256=digest(original_tracer),
        probe_code_sha256=digest(probe),baseline_archived_hashes=base_hashes,
        camera_strategy_checks=checks,declared_smooth_sha256=scene["smooth_xml_sha256"]))


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    run(ap.parse_args().out)
