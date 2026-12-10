"""Construct and authenticate the smooth opaque BMW27 control scene (WL118K-S)."""

import argparse
import hashlib
import shutil
import sys
import xml.etree.ElementTree as ET
from io import BytesIO
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ecro_mis118k"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "datasets/bmw27"))
from camera118k import HOME, T, mi
from qualify118k import digest, load, save_json
from make_bmw27_noglass import is_dielectric

SCENES = HOME / "bmw27_scenes"
ORIGINAL = SCENES / "scene_v2_original/scene_bmw118b.xml"
FLAT = SCENES / "scene_v2_noglass/scene_bmw27_noglass.xml"
OWNER_SMOOTH = HOME / "rest_stab118c/bmw/scene_v2/scene_bmw118b_smooth.xml"
OUT = SCENES / "scene_v2_noglass_smooth"
XML_NAME = "scene_bmw27_noglass_smooth.xml"
TRUE = 'name="face_normals" value="true"'
FALSE = 'name="face_normals" value="false"'
WL118K = HOME / "rest_mis118k/results/owner_scene_validation.json"


def noglass_bytes(path):
    tree = ET.parse(path)
    root = tree.getroot()
    for sh in list(root.findall("shape")):
        b = sh.find("bsdf")
        if b is not None and is_dielectric(b):
            root.remove(sh)
    buf = BytesIO()
    tree.write(buf)
    return buf.getvalue()


def mesh_arrays(shape):
    p = mi.traverse(shape)
    pos = np.asarray(p["vertex_positions"], np.float64).reshape(-1, 3)
    faces = np.asarray(p["faces"], np.int64).reshape(-1, 3)
    nrm = np.asarray(p["vertex_normals"], np.float64).reshape(-1, 3) if shape.has_vertex_normals() else None
    return pos, faces, nrm


def deviation(pos, faces, nrm):
    """Angle (deg) between each face's geometric normal and its three corner shading normals, area weighted."""
    a, b, c = (pos[faces[:, i]] for i in range(3))
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    fn = cr / np.maximum(2 * area, 1e-30)[:, None]
    cos = np.einsum("fk,fck->fc", fn, nrm[faces])
    ang = np.degrees(np.arccos(np.clip(np.abs(cos), -1, 1))).mean(1)
    w = area / max(area.sum(), 1e-30)
    return dict(area_mean_deg=float((w * ang).sum()), p95_deg=float(np.quantile(ang, .95)),
                max_deg=float(ang.max()), faces=int(len(faces)))


def ctx_arrays(lr):
    out = {}
    for k, v in vars(lr.ctx).items():
        if isinstance(v, np.ndarray):
            out[k] = hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    base = load(WL118K)
    assert base["passed"]
    assert digest(ORIGINAL) == base["original_xml_sha256"] and digest(FLAT) == base["opaque_xml_sha256"]
    orig, flat = ORIGINAL.read_text(), FLAT.read_text()
    owner = OWNER_SMOOTH.read_text()
    owner_rule = owner == orig.replace(TRUE, FALSE)
    assert owner_rule and orig.count(TRUE) == 142, "owner smooth asset is not the recorded substitution"
    smooth = flat.replace(TRUE, FALSE)
    assert flat.count(TRUE) == 134 and TRUE not in smooth
    cross = noglass_bytes(OWNER_SMOOTH) == smooth.encode()
    assert cross, "smooth+noglass differs by construction order"
    (OUT / "meshes").mkdir(parents=True, exist_ok=True)
    dst = OUT / XML_NAME
    if dst.exists():
        assert dst.read_text() == smooth
    else:
        dst.write_text(smooth)
    meshes = {}
    for src in sorted((FLAT.parent / "meshes").glob("*.ply")):
        tgt = OUT / "meshes" / src.name
        if not tgt.exists():
            shutil.copy2(src, tgt)
        assert digest(tgt) == digest(src)
        meshes[src.name] = digest(src)
    lf, ls = T.L3.LR3(str(FLAT)), T.L3.LR3(str(dst))
    assert lf.shape_ids == ls.shape_ids == base["retained_shape_order"]
    per_shape, changed = {}, []
    tri = 0
    for sf, ss in zip(lf.scene.shapes(), ls.scene.shapes()):
        pf, ff, nf = mesh_arrays(sf)
        ps, fs, ns = mesh_arrays(ss)
        np.testing.assert_array_equal(pf, ps)
        np.testing.assert_array_equal(ff, fs)
        tri += len(fs)
        assert nf is None and ns is not None, sf.id()
        per_shape[sf.id()] = deviation(ps, fs, ns)
        if per_shape[sf.id()]["area_mean_deg"] > 1e-3:
            changed.append(sf.id())
    flat_ctx, smooth_ctx = ctx_arrays(lf), ctx_arrays(ls)
    report = dict(
        passed=True,
        owner_smooth_path=str(OWNER_SMOOTH), owner_smooth_sha256=digest(OWNER_SMOOTH),
        owner_smooth_is_recorded_substitution_of_original=owner_rule, original_face_normals_true=142,
        smooth_path=str(dst), smooth_xml_sha256=digest(dst), flat_path=str(FLAT), flat_xml_sha256=digest(FLAT),
        noglass_rule_on_owner_smooth_identical=cross, substituted_shapes=134,
        camera_path=base["camera_path"], cameras_sha256=digest(Path(base["camera_path"])),
        mesh_sha256=meshes, meshes_identical_to_flat=True, shape_count=len(ls.shape_ids), triangles=tri,
        flat_patches=int(lf.N), smooth_patches=int(ls.N), patch_count_equal=int(lf.N) == int(ls.N),
        ctx_array_digests_equal={k: flat_ctx.get(k) == v for k, v in smooth_ctx.items()},
        positions_and_faces_identical=True, flat_has_vertex_normals=False, smooth_has_vertex_normals=True,
        shapes_with_shading_change=changed, shading_deviation=per_shape,
        ambiguity="Vertex normals average over every shared vertex, including hard creases; Blender sharp-edge/auto-smooth settings are not reproduced by the owner procedure.")
    save_json(a.out / "smooth_scene_validation.json", report)
    print("SMOOTH SCENE", lf.N, ls.N, len(changed), flush=True)


if __name__ == "__main__":
    main()
