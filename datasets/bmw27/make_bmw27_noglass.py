"""Make the glass-removed BMW27 scene variant from the WL118B scene_v2 export.

Rule (same as TransGI_Reproduction transgi/scene.py `remove_dielectrics`): every shape whose
BSDF is, or wraps, a dielectric / roughdielectric / thindielectric is removed. Nothing else changes.
The source export is left untouched; the output is self-contained (meshes copied).

    python datasets/bmw27/make_bmw27_noglass.py SRC_DIR OUT_DIR
    e.g. SRC_DIR = results/ecro_bmw118b/scene_v2, OUT_DIR = results/bmw27_scenes/scene_v2_noglass
"""
import hashlib, json, os, shutil, sys
import xml.etree.ElementTree as ET

DIELECTRICS = {"dielectric", "roughdielectric", "thindielectric"}
XML = "scene_bmw118b.xml"


def is_dielectric(el):
    return el.get("type") in DIELECTRICS or any(is_dielectric(c) for c in el.findall("bsdf"))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main(src, out):
    tree = ET.parse(os.path.join(src, XML))
    root = tree.getroot()
    if any(b.get("id") for b in root.findall("bsdf")):
        raise SystemExit("top-level BSDF references present; rule not implemented for refs")
    removed, kept = [], []
    for sh in list(root.findall("shape")):
        b = sh.find("bsdf")
        if b is not None and is_dielectric(b):
            removed.append(sh.get("id"))
            root.remove(sh)
        else:
            kept.append(sh)
    os.makedirs(os.path.join(out, "meshes"), exist_ok=True)
    for sh in kept:
        fn = sh.find("string[@name='filename']")
        if fn is not None:
            shutil.copy2(os.path.join(src, fn.get("value")), os.path.join(out, fn.get("value")))
    tree.write(os.path.join(out, "scene_bmw27_noglass.xml"))
    man = {
        "source_dir": src.replace("\\", "/"),
        "source_xml_sha256": sha(os.path.join(src, XML)),
        "rule": "remove every shape whose BSDF is or wraps dielectric/roughdielectric/thindielectric (TransGI remove_dielectrics)",
        "removed_shapes": removed,
        "n_shapes_source": len(removed) + len(kept),
        "n_shapes_out": len(kept),
        "out_xml_sha256": sha(os.path.join(out, "scene_bmw27_noglass.xml")),
    }
    json.dump(man, open(os.path.join(out, "noglass_manifest.json"), "w"), indent=1)
    print(json.dumps(man, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
