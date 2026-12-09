"""Freeze and audit the opaque scene and qualify the camera estimator before rendering."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import numpy as np

from camera118k import HOME, NativeDomain, T, dr, mi, rgb_values, sums, trace

SOURCE = HOME / "rest_stab118c/bmw/scene_v2"
XML = SOURCE / "scene_bmw118b.xml"
CAMS = SOURCE / "export_bmw118b.json"
OWNER = HOME / "bmw_mis_full_oracle"
MANUAL = HOME / "bmw_manual_render_20261210_000456"
ARCHIVE = HOME / "rest_high118e/stageC/bmw"
CAMERAS = (0, 2, 3)
SCATTER = ("e1", "e2", "h", "c7_12", "c13_24", "c25_48", "c49_96")
TRANSMIT = {"thindielectric", "dielectric", "roughdielectric", "null", "mask"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else T.digest(path)


def load(path):
    return json.loads(path.read_text())


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def opaque_scene(out):
    tree = ET.parse(XML)
    root = tree.getroot()
    removal = []
    retained = []
    assets = {}
    for shape in root.findall("shape"):
        kinds = [s.attrib["type"] for s in shape.iter("bsdf")]
        assert kinds and not shape.findall("ref"), shape.attrib
        mesh = shape.find("string[@name='filename']")
        part = dict(shape=shape.attrib["id"], bsdf=kinds,
                    bsdf_xml=[ET.tostring(b, encoding="unicode") for b in shape.findall("bsdf")],
                    mesh=mesh.attrib["value"])
        if TRANSMIT.intersection(kinds):
            assert not list(shape.iter("emitter")), part
            root.remove(shape)
            part["reason"] = "Authored BSDF has a transmissive lobe. Remove the complete material-assigned mesh."
            removal.append(part)
        elif re.search(r"glass|light|window|emit", part["shape"], re.I):
            part["reason"] = "Authored BSDF is opaque. Preserve geometry and any emitter."
            retained.append(part)
        asset = SOURCE / mesh.attrib["value"]
        assets[mesh.attrib["value"]] = digest(asset)
    assert len(removal) == 8 and all(s["shape"] for s in removal)
    remaining = [node.attrib["id"] for node in root.findall("shape")]
    original = ET.parse(XML).getroot()
    dropped = {x["shape"] for x in removal}
    original_kept = [node for node in original if node.get("id") not in dropped]
    assert [ET.tostring(n) for n in original_kept] == [ET.tostring(n) for n in root]
    scene_dir = out / "opaque"
    scene_dir.mkdir(exist_ok=True)
    mesh_link = scene_dir / "meshes"
    if not mesh_link.exists():
        mesh_link.symlink_to(SOURCE / "meshes", target_is_directory=True)
    assert mesh_link.resolve() == (SOURCE / "meshes").resolve()
    opaque = scene_dir / "scene_bmw118k_opaque.xml"
    tree.write(opaque, encoding="utf-8", xml_declaration=True)
    manifest = dict(original_xml_sha256=digest(XML), opaque_xml_sha256=digest(opaque),
                    cameras_sha256=digest(CAMS), removed=removal, retained_ambiguous=retained,
                    original_shape_count=len(original.findall("shape")), opaque_shape_count=len(remaining),
                    original_bsdf_counts=dict(Counter(b.get("type") for b in original.iter("bsdf"))),
                    retained_shape_order=remaining, original_asset_sha256=assets,
                    original_emitters=[e.attrib for e in original.iter("emitter")])
    return opaque, manifest


def owner_evidence(lr):
    expected = load(ARCHIVE / "meta.json")
    assert digest(XML) == expected["xml_sha256"] and digest(CAMS) == expected["cameras_sha256"]
    assert lr.N == 20911 and T.P.NB == 64
    tables = []
    for i in range(4):
        x, prior = OWNER / f"table_{i}.npz", ARCHIVE / f"table_{i}.npz"
        with np.load(x) as z, np.load(prior) as h:
            counts = z["counts"]
            assert counts.shape == (lr.N, 64) and np.array_equal(counts, h["counts"])
            assert int(z["seed"]) == int(h["seed"]) == 1668000000 + i and int(z["spp"]) == int(h["spp"]) == 512
            assert z["native"].shape == (lr.N, 64, 3)
            assert np.array_equal(z["native"], z["f2"] + z["fhF"])
            assert np.isfinite(z["native"]).all() and (z["native"] >= 0).all()
            tables.append(dict(seed=int(z["seed"]), accepted=int(counts.sum()), empty_slots=int((counts == 0).sum()),
                               proposals=int(counts.size * 512), table_sha256=digest(x),
                               archived_nee_sha256=digest(prior)))
    frames = {}
    for i in CAMERAS:
        tag = f"cam{i:02d}"
        owner, manual = OWNER / tag, MANUAL / tag
        with np.load(owner / "raw.npz") as z, np.load(manual / "raw.npz") as old:
            for x, y in (("ref_high_half0", "ref_high"), ("nee_high", "oracle_high")):
                np.testing.assert_array_equal(z[x], old[y])
            ref = z["ref_high"]
            assert ref.shape == (360, 640, 3)
            def rel(x, y):
                return float(np.abs(x-y).sum() / np.abs(y).sum())
            values = dict(nee_rel_l1=rel(z["nee_high"], ref), mis_rel_l1=rel(z["mis_high"], ref),
                          ref_half_rel_l1=rel(z["ref_high_half0"], z["ref_high_half1"]),
                          mis_table_half_rel_l1=rel(z["mis_half0"], z["mis_half1"]),
                          nee_bias=float(z["nee_high"].sum()/ref.sum()-1),
                          mis_bias=float(z["mis_high"].sum()/ref.sum()-1))
            rec = load(owner / "metrics.json")
            for k, v in values.items():
                assert np.isclose(v, rec[k], atol=3e-7, rtol=1e-6)
            frames[tag] = dict(metrics=rec, owner_raw_sha256=digest(owner/"raw.npz"),
                               manual_raw_sha256=digest(manual/"raw.npz"), camera=expected["cameras"][i])
    return dict(cameras=frames, tables=tables, shape_ids=lr.shape_ids, patches=lr.N, bins=64,
                proposal_depth=95, camera_depth=96, proposal_launch=4, reference_launch=16,
                owner_mis_program_sha256=digest(HOME/"bmw_mis_full_oracle.py"),
                wl118j_program_sha256=digest(HOME/"rest_mis118j/mis118j.py"),
                flat_slot="patch * 64 + bin", table_camera_prefix="1024 spp shared, seed 187200+camera",
                second_nee_ref="4096 spp, seed 118100000+camera",
                first_ref="retained manual frame; launch script/seed not authenticated by raw NPZ")


class FixtureDomain:
    def __init__(self, material, blocker=False, cavity=False):
        s = mi.ScalarTransform4f
        scene = {
            "type": "scene",
            "plane": {"type": "rectangle", "to_world": s.scale([4, 4, 1]), "bsdf": material},
            "light": {"type": "rectangle", "to_world": s.translate([0, 0, 2]) @ s.rotate([1, 0, 0], 180) @ s.scale([.65, .65, 1]),
                      "bsdf": {"type": "diffuse", "reflectance": 0.0}, "emitter": {"type": "area", "radiance": 3.0}},
        }
        if blocker:
            scene["blocker"] = {"type": "rectangle", "to_world": s.translate([0, 0, 1.4]),
                                "bsdf": {"type": "diffuse", "reflectance": 0.0}}
        if cavity:
            white = {"type": "diffuse", "reflectance": 0.6}
            for side in (-1, 1):
                scene[f"x{side}"] = {"type": "rectangle", "bsdf": white,
                                      "to_world": s.translate([side*1.5, 0, 1.5]) @ s.rotate([0, 1, 0], -side*90) @ s.scale(1.5)}
                scene[f"y{side}"] = {"type": "rectangle", "bsdf": white,
                                      "to_world": s.translate([0, side*1.5, 1.5]) @ s.rotate([1, 0, 0], side*90) @ s.scale(1.5)}
            scene["ceiling"] = {"type": "rectangle", "bsdf": white,
                                "to_world": s.translate([0, 0, 3]) @ s.rotate([1, 0, 0], 180) @ s.scale(1.5)}
        self.scene = mi.load_dict(scene)
        self.bctx = mi.BSDFContext()

    def orient(self, si, ray):
        return si, si.is_valid()


def fixture_samples(ctx, strategy, seed, depth=1, upward=False, n=262144):
    ray = mi.Ray3f(mi.Point3f(0, 0, .8), mi.Vector3f(0, 0, 1 if upward else -1))
    dr.make_opaque(ray)
    vector = dr.repeat(ray, n)
    return rgb_values(trace(ctx, vector, T.rng_for(n, seed, 0), depth, strategy))


def check_fixtures(lr, cams):
    diffuse = {"type": "diffuse", "reflectance": .6}
    x, w = np.polynomial.legendre.leggauss(48)
    xy = (.65*x)**2
    analytic = 3*.6/np.pi * np.sum((.65*w[:, None])*(.65*w[None, :])*4/(xy[:, None] + xy[None, :] + 4)**2)
    checks = {}
    for i, (name, material) in enumerate((("diffuse", diffuse), ("glossy",
            {"type":"roughconductor","material":"none","distribution":"ggx","alpha":.015,"specular_reflectance":.7}))):
        ctx = FixtureDomain(material)
        data = {a: fixture_samples(ctx, a, 1960010000 + i*100 + j) for j,a in enumerate(("balance","nee","bsdf"))}
        means = {a: float(v["e1"][:, 0].mean()) for a,v in data.items()}
        sigma = {a: float(v["e1"][:, 0].std(ddof=1)/np.sqrt(len(v["e1"]))) for a,v in data.items()}
        for a in ("nee","bsdf"):
            assert abs(means[a]-means["balance"]) <= 5*np.hypot(sigma[a],sigma["balance"]), (name, means,sigma)
        if i == 0:
            assert abs(means["balance"]-analytic) <= 5*sigma["balance"], (means,analytic)
        k = data["balance"]
        assert k["direct_bsdf"].sum() > 0 and k["direct_nee"].sum() > 0
        np.testing.assert_allclose(k["e1"],k["direct_bsdf"]+k["direct_nee"],atol=1e-7,rtol=1e-6)
        checks[name] = dict(mean=means, standard_error=sigma, analytic=float(analytic) if i==0 else None,
                            bsdf_share=float(k["direct_bsdf"].sum()/k["e1"].sum()))
    ctx = FixtureDomain(diffuse)
    direct = fixture_samples(ctx, "balance", 1960010900, upward=True, n=128)
    block = fixture_samples(FixtureDomain(diffuse, blocker=True), "balance", 1960010901, n=8192)
    assert np.all(direct["e0"] == 3) and not direct["e1"].any() and not block["e1"].any()
    ctx = FixtureDomain(diffuse,cavity=True)
    d2 = fixture_samples(ctx, "balance", 1960010999, depth=2)
    d3 = fixture_samples(ctx, "balance", 1960010999, depth=3)
    for k in ("e0","e1","e2"):
        np.testing.assert_array_equal(d2[k], d3[k])
    assert d3["e2"].sum() > 0 and d3["h"].sum() > 0
    checks["event_boundary"] = dict(e0=3.0, occlusion_zero=True, e2_positive=True, e3_positive=True,
                                    identical_e0_e1_e2_when_admitting_event3=True)
    # Area-to-solid-angle PDF and complementary strategy weights on visible draws.
    n = 4096
    fixed = mi.Ray3f(mi.Point3f(0, 0, .8), mi.Vector3f(0,0,-1))
    si = ctx.scene.ray_intersect(dr.repeat(fixed,n))
    rng = T.rng_for(n,1960011000,0)
    ds,_ = ctx.scene.sample_emitter_direction(si,mi.Point2f(rng.next_float32(),rng.next_float32()),True)
    p = np.asarray(ds.pdf)
    back = np.asarray(ctx.scene.pdf_emitter_direction(si,ds))
    # The single emitter is a rectangle with area (2*.65)^2.
    projected = np.asarray(ds.dist)**2 / (1.3**2 * np.abs(np.asarray(ds.d.z)))
    np.testing.assert_allclose(p,back,rtol=1e-5)
    np.testing.assert_allclose(p,projected,rtol=1e-5)
    checks["solid_angle_pdf"] = dict(n=n, reciprocal_max_rel=float((np.abs(p-back)/p).max()),
                                    jacobian_max_rel=float((np.abs(p-projected)/p).max()))
    res = (80, 45)
    legacy = {}
    for i in CAMERAS:
        cam = cams[i]
        n = res[0]*res[1]
        seed = 1960012000+i
        sensor = T.L3.sensor(cam, res)
        rng = T.rng_for(n*4,seed,0)
        ray,pix = lr.gen_rays(sensor,res,4,rng)
        old,_ = T.fast.trace_deep_sym(lr.ctx,ray,rng,lr.L,"cam",96,pix,n)
        rng = T.rng_for(n*4,seed,0)
        ray,pix = lr.gen_rays(sensor,res,4,rng)
        new = sums(trace(NativeDomain(lr.ctx), ray, rng, strategy="nee"),pix,res)
        errors = {}
        for k in SCATTER:
            ref = np.stack([old[f"{k}{c}"] for c in range(3)],-1).reshape(*new[k].shape)
            err = float(np.abs(ref-new[k]).sum()/max(ref.sum(),1e-30))
            assert err < 1e-6, (i,k,err)
            errors[k] = err
        legacy[i] = errors
    checks["bmw_legacy_nee_identity"] = legacy
    return checks


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    out = args.out
    out.mkdir(parents=True,exist_ok=True)
    start = time.perf_counter()
    variant, record = opaque_scene(out)
    original = T.L3.LR3(str(XML))
    save_json(out/"owner.json",owner_evidence(original))
    cams = [v for v in load(CAMS)["cameras"].values()]
    tests = check_fixtures(original,cams)
    opaque = T.L3.LR3(str(variant))
    assert opaque.shape_ids == record["retained_shape_order"]
    record.update(original_patches=original.N,opaque_patches=opaque.N,bins=T.P.NB,
                  original_triangles=int(sum(len(m[3]) for m in original.ctx.meshes)),
                  opaque_triangles=int(sum(len(m[3]) for m in opaque.ctx.meshes)))
    save_json(out/"scene_manifest.json",record)
    save_json(out/"qualification.json",dict(passed=True,seconds=time.perf_counter()-start,tests=tests,
                                           mitsuba=mi.__version__,drjit=dr.__version__,variant=mi.variant()))
    print("PASS CAMERA MIS",flush=True)


if __name__ == "__main__":
    main()
