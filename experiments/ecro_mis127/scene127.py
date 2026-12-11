"""Build one immutable, explicitly accounted area-light fixture per scene."""

import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from area127 import G, T, mi

HOME = Path.home()
PATHS = {
    "bmw": HOME/"bmw27_scenes/scene_v2_noglass_smooth/scene_bmw27_noglass_smooth.xml",
    "lr3": HOME/"TransGI-Reproduction-data/scenes/living-room-3/scene_transgi.xml",
}
HASHES = {
    "bmw": "dc28384d33aaaf467cb130343f636a37a37457688a202f9bd866323ee237b994",
    "lr3": "62583fb9faa68c87109ab4bcfbe84e67b2ed48cb9dc898c1cfadc1f4a4c0969d",
}
PANEL_IDS = tuple(f"wl127_panel{i:02d}" for i in range(20))
SIDE = .2
RADIANCE = 30/SIDE**2


def digest(p):
    with p.open("rb") as f:
        h=hashlib.sha256()
        while block:=f.read(2**20):
            h.update(block)
    return h.hexdigest()


def save(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def mesh(path,points):
    header=("ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\n"
            "property float z\nelement face 2\nproperty list uchar int vertex_indices\nend_header\n")
    data="".join(" ".join(f"{x:.10g}" for x in v)+"\n" for v in points)
    path.write_text(header+data+"3 0 1 2\n3 0 2 3\n")


def panels(lr, scene):
    seed=127202600+(scene=="lr3")
    rng=np.random.default_rng(seed)
    low,high=np.array(lr.scene.bbox().min),np.array(lr.scene.bbox().max)
    center=low*.5+high*.5
    old=[m[2].mean(0) for m in lr.ctx.meshes if m[5]]
    # Same fixed-volume clearance physics as the historic point sampler.
    final=[]
    for _ in range(128):
        candidates=rng.uniform(low,high,(256,3))
        candidates=candidates[G.free_space(lr.ctx,candidates)]
        for p in candidates:
            if any(np.linalg.norm(p-x)<.6 for x in old+[r["center"] for r in final]):
                continue
            normal=center-p
            normal/=np.linalg.norm(normal)
            tangent=np.cross([0.,1.,0.] if abs(normal[1])<.9 else [1.,0.,0.],normal)
            tangent/=np.linalg.norm(tangent)
            bitangent=np.cross(normal,tangent)
            corners=p+SIDE*.5*np.array([-tangent-bitangent,tangent-bitangent,tangent+bitangent,-tangent+bitangent])
            if not G.free_space(lr.ctx,corners).all():
                continue
            final.append(dict(id=PANEL_IDS[len(final)],center=p.tolist(),normal=normal.tolist(),corners=corners.tolist()))
            if len(final)==len(PANEL_IDS):
                return final
    raise RuntimeError("Frozen fixed-panel placement fails its clearance budget")


def prepare(root,scene):
    root.mkdir(parents=True,exist_ok=True)
    xml=root/"scene.xml"
    provenance=root/"scene.json"
    base=PATHS[scene]
    assert digest(base)==HASHES[scene]
    if provenance.exists():
        identity=json.loads(provenance.read_text())
        assert digest(xml)==identity["derived_xml"]
        assert all(digest(Path(p))==value for p,value in identity["assets_sha256"].items())
        return identity
    original=T.L3.LR3(str(base))
    node=ET.parse(base)
    assets={}
    for entry in node.getroot().iter("string"):
        if entry.get("name")=="filename":
            asset=(base.parent/entry.attrib["value"]).resolve()
            assets[str(asset)]=digest(asset)
            entry.set("value",str(asset))
    setup=panels(original,scene)
    for panel in setup:
        ply=root/f"{panel['id']}.ply"
        mesh(ply,panel["corners"])
        assets[str(ply.resolve())]=digest(ply)
        shape=ET.SubElement(node.getroot(),"shape",type="ply",id=panel["id"])
        ET.SubElement(shape,"string",name="filename",value=ply.name)
        ET.SubElement(shape,"boolean",name="face_normals",value="true")
        bs=ET.SubElement(shape,"bsdf",type="diffuse")
        ET.SubElement(bs,"rgb",name="reflectance",value="0, 0, 0")
        em=ET.SubElement(shape,"emitter",type="area")
        ET.SubElement(em,"rgb",name="radiance",value=f"{RADIANCE:.10g}, {RADIANCE:.10g}, {RADIANCE:.10g}")
    node.write(xml,encoding="utf-8")
    derived=T.L3.LR3(str(xml))
    assert derived.shape_ids[:len(original.shape_ids)]==original.shape_ids
    assert tuple(derived.shape_ids[-20:])==PANEL_IDS
    for old,new in zip(original.ctx.meshes,derived.ctx.meshes):
        np.testing.assert_array_equal(old[2],new[2])
        np.testing.assert_array_equal(old[3],new[3])
    probe=derived.ctx.G
    historic=original.ctx.G
    for attr in ("PC","PN","PT","PB","PMAT","POBJ","PAREA"):
        np.testing.assert_array_equal(getattr(historic,attr),getattr(probe,attr)[:original.N],err_msg=attr)
    save(provenance,dict(scene=scene,base=str(base),base_xml=digest(base),derived_xml=digest(xml),
                         assets_sha256=assets,original_patches=original.N,derived_patches=derived.N,
                         original_shapes=len(original.shape_ids),derived_shapes=len(derived.shape_ids),
                         side=SIDE,radiance=RADIANCE,panels=setup))
    return json.loads(provenance.read_text())


def lights(lr):
    result={x.id():mi.EmitterPtr(x.emitter()) for x in lr.scene.shapes() if x.id() in PANEL_IDS}
    assert tuple(result)==PANEL_IDS
    return list(result.values())


def activate_scene_light(lr,index,scale=1.):
    """Set emission for native renderer controls. Geometry, transforms and BSDFs stay resident."""
    params=mi.traverse(lr.scene)
    keys=[k for k in params.keys() if k.endswith("emitter.radiance.value")]
    assert len(keys)>=20 and sum(k.startswith(PANEL_IDS[index]+".") for k in keys)==1
    for key in keys:
        value=RADIANCE*scale if key.startswith(PANEL_IDS[index]+".") else 0.
        params[key]=mi.Color3f(value)
    params.update()
