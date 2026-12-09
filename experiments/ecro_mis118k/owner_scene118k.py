"""Validate the owner-prepared BMW27 scenes without modifying either directory."""

import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from camera118k import HOME, T
from qualify118k import CAMS, XML, digest, load, save_json

OWNER_ROOT = HOME/"bmw27_scenes"
OWNER_XML = OWNER_ROOT/"scene_v2_original/scene_bmw118b.xml"
OWNER_CAMS = OWNER_ROOT/"scene_v2_original/export_bmw118b.json"
OPAQUE_XML = OWNER_ROOT/"scene_v2_noglass/scene_bmw27_noglass.xml"
MANIFEST = OPAQUE_XML.with_name("noglass_manifest.json")
ALLOWED = {"dielectric","roughdielectric","thindielectric"}


def canonical(node):
    return node.tag,sorted(node.attrib.items()),(node.text or "").strip(),tuple(canonical(x) for x in node)


def audit(out):
    original_hash, camera_hash = digest(OWNER_XML), digest(OWNER_CAMS)
    assert original_hash==digest(XML) and camera_hash==digest(CAMS)
    owner = load(MANIFEST)
    assert owner["source_dir"]=="scene_v2_original"
    assert owner["source_xml_sha256"]==original_hash and owner["out_xml_sha256"]==digest(OPAQUE_XML)
    original = ET.parse(OWNER_XML).getroot()
    opaque = ET.parse(OPAQUE_XML).getroot()
    assert original.tag==opaque.tag and original.attrib==opaque.attrib
    assert not any(node.get("id") for node in original.findall("bsdf"))
    removed = []
    ambiguous = []
    keep = []
    meshes = {}
    for node in original:
        if node.tag!="shape":
            keep.append(node)
            continue
        name = node.attrib["id"]
        types = [b.attrib["type"] for b in node.iter("bsdf")]
        assert types and not node.findall("ref")
        mesh = node.find("string[@name='filename']").attrib["value"]
        sha = digest(OWNER_XML.parent/mesh)
        assert sha==digest(XML.parent/mesh), mesh
        record = dict(shape=name,bsdf=types,mesh=mesh,sha256=sha,
                      bsdf_xml=[ET.tostring(b,encoding="unicode") for b in node.findall("bsdf")])
        if ALLOWED.intersection(types):
            assert not list(node.iter("emitter")), name
            record["reason"]="Authored BSDF has transmission. Owner removed this complete material-assigned mesh."
            removed.append(record)
        else:
            assert not ({"null","mask"} & set(types)), (name,types)
            assert sha==digest(OPAQUE_XML.parent/mesh), mesh
            meshes[mesh]=sha
            keep.append(node)
            if re.search(r"glass|light|window|emit",name,re.I):
                record["reason"]="Opaque authored BSDF. Surface and any emitter are preserved."
                ambiguous.append(record)
    assert [row["shape"] for row in removed]==owner["removed_shapes"]
    assert [canonical(node) for node in keep]==[canonical(node) for node in opaque], "Owner retained element mismatch"
    shapes_a=[node.attrib["id"] for node in original.findall("shape")]
    shapes_b=[node.attrib["id"] for node in opaque.findall("shape")]
    assert len(shapes_a)==owner["n_shapes_source"]==142 and len(shapes_b)==owner["n_shapes_out"]==134
    if (OPAQUE_XML.parent/OWNER_CAMS.name).exists():
        assert digest(OPAQUE_XML.parent/OWNER_CAMS.name)==camera_hash
    original_scene=T.L3.LR3(str(OWNER_XML))
    opaque_scene=T.L3.LR3(str(OPAQUE_XML))
    assert original_scene.shape_ids==shapes_a and opaque_scene.shape_ids==shapes_b
    old_qualification=load(out/"scene_manifest.json")
    assert original_scene.N==old_qualification["original_patches"]==20911
    assert opaque_scene.N==old_qualification["opaque_patches"]==19882
    fender = original_scene.shape_ids[int(original_scene.ctx.G.POBJ[16682])]
    assert fender in shapes_b
    save_json(out/"owner_scene_validation.json",dict(
        passed=True,original_path=str(OWNER_XML),opaque_path=str(OPAQUE_XML),camera_path=str(OWNER_CAMS),
        original_xml_sha256=original_hash,opaque_xml_sha256=digest(OPAQUE_XML),
        cameras_sha256=camera_hash,owner_manifest_sha256=digest(MANIFEST),owner_manifest=owner,
        owner_builder_sha256=digest(OWNER_ROOT/"make_bmw27_noglass.py"),
        original_shape_count=len(shapes_a),opaque_shape_count=len(shapes_b),
        original_patches=original_scene.N,opaque_patches=opaque_scene.N,
        original_triangles=sum(len(m[3]) for m in original_scene.ctx.meshes),
        opaque_triangles=sum(len(m[3]) for m in opaque_scene.ctx.meshes),
        retained_shape_order=shapes_b,retained_mesh_sha256=meshes,removed=removed,retained_ambiguous=ambiguous,
        checked=dict(original_export_and_all_meshes_byte_identical_to_legacy=True,
                     all_retained_XML_elements_equal_in_sequence=True,all_retained_meshes_byte_identical=True,
                     cameras_shared=True,emitter_unchanged=True),
        fender=dict(original_parent=16682,original_slot=1067650,event2_shape=fender,
                    opaque_shape_id=shapes_b.index(fender)),
        exposure_checks_sha256={p.name:digest(p) for p in sorted(OWNER_ROOT.glob("*check16spp.png"))}))
    print("PASS OWNER BMW27 SCENES",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    audit(args.out)
