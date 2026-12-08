"""Authenticate historical inputs and package undenoised WL118E comparisons."""

import argparse
import hashlib
import html
import json
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze118e import CROPS, ROOT


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def copy_text(source, destination):
    destination.write_text(source.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")


def authenticate():
    baseline = "7a352139771480791fb00828ecf3ee8c59f34237"
    audit = {"baseline": baseline, "reviewer_manifests": {}, "historical_commits": {}, "native_inputs": {}}
    for label in ("118B", "118C", "118D"):
        folder = ROOT / "evaluation" / label
        manifest = json.loads((folder / "manifest.json").read_text())
        files = manifest["files"]
        issues = [name for name, digest in files.items() if not (folder / name).is_file() or sha(folder / name) != digest]
        audit["reviewer_manifests"][label] = dict(listed=len(files), issues=issues, manifest_sha256=sha(folder / "manifest.json"))
    for commit in ("5e5147ef", "d3eb7cd1", "3883fd1b", "c0e467eb"):
        resolved = subprocess.check_output(["git", "rev-parse", commit], cwd=ROOT, text=True).strip()
        rc = subprocess.call(["git", "merge-base", "--is-ancestor", resolved, baseline], cwd=ROOT)
        audit["historical_commits"][commit] = dict(full=resolved, ancestor_of_baseline=rc == 0)
    for exp in ("ecro_bmw118b", "ecro_stab118c", "ecro_learn118d"):
        path = f"experiments/{exp}"
        changed = subprocess.check_output(["git", "diff", "--name-only", baseline, "--", path], text=True, cwd=ROOT)
        audit[exp] = dict(differences=changed.splitlines())
    for scene, path in (("bmw", "ecro_bmw118b/primary/data"), ("lr3", "ecro_lr3_114a/primary/data")):
        base = ROOT / "results" / path
        geom = np.load(base / "geometry.npz")
        val = np.load(base / "val" / "g000.npz")
        mat = json.loads((base / "geometry.json").read_text())
        audit["native_inputs"][scene] = dict(
            geometry_npz_sha256=sha(base / "geometry.npz"), geometry_json_sha256=sha(base / "geometry.json"),
            val_g000_sha256=sha(base / "val" / "g000.npz"), patch_count=len(geom["pc"]),
            stored_source_sha256=hashlib.sha256(np.ascontiguousarray(val["s"]).tobytes()).hexdigest(),
            stored_light_positions=json.loads(str(val["lights"])), stored_objects_spec_count=len(mat["objects_spec"]))
    xml = ROOT / "results/ecro_bmw118b/scene_v2/scene_bmw118b.xml"
    materials = {}
    for shape in ET.parse(xml).findall("shape"):
        sid = shape.get("id")
        bsdf = shape.find("bsdf")
        if bsdf is None:
            continue
        if bsdf.get("type") == "twosided":
            bsdf = bsdf.find("bsdf")
        fields = {p.get("name"): p.get("value") for p in bsdf if p.get("name") and p.get("value")}
        materials[sid] = dict(type=bsdf.get("type"), **fields)
    audit["bmw_exported_materials"] = materials
    return audit


def font(size):
    for path in (Path("C:/Windows/Fonts/segoeui.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")):
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def display(array, white):
    v = np.clip(array / max(white, 1e-12), 0, 1)
    rgb = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.round(rgb * 255).astype(np.uint8))


def panel(path, title, names, columns, white, info, scale, is_crop=False, error_white=None):
    gutter, inset, line, top, bottom = 10, 18, 27, 93, 39
    h, w = columns[0][1][0].shape[:2]
    h, w = h * scale, w * scale
    left = 137 if is_crop else 115
    width = left + inset + (w + gutter) * len(columns)
    height = top + (h + gutter) * len(names) + bottom + (28 if error_white else 0)
    image = Image.new("RGB", (width, height), "#f3f5f5")
    draw = ImageDraw.Draw(image)
    draw.text((inset, 14), title, fill="#10232a", font=font(23))
    draw.text((inset, 48), info, fill="#35474d", font=font(12))
    for col, (label, pixels) in enumerate(columns):
        x = left + col * (w + gutter)
        draw.text((x, top - line), label, fill="#10232a", font=font(15))
        for row, array in enumerate(pixels):
            y = top + row * (h + gutter)
            if label.endswith("absolute error"):
                v = np.arcsinh(1000 * np.clip(array / error_white, 0, 1)) / np.arcsinh(1000)
                frame = Image.fromarray(np.round(v * 255).astype(np.uint8))
            else:
                frame = display(array, white)
            image.paste(frame.resize((w, h), Image.Resampling.NEAREST), (x, y))
    for row, label in enumerate(names):
        draw.text((inset, top + row * (h + gutter) + 6), label, fill="#10232a", font=font(13))
    caption = f"Undenoised radiance. Linear display white {white:.4g} with an sRGB transfer."
    draw.text((inset, top + (h + gutter) * len(names) + 3), caption, fill="#35474d", font=font(12))
    if error_white:
        bar_x = width - 288
        values = np.linspace(0, 255, 210).astype(np.uint8)
        bar = np.broadcast_to(values[None, :, None], (8, 210, 3))
        image.paste(Image.fromarray(bar), (bar_x, height - 31))
        draw.text((bar_x - 5, height - 20), "0", fill="#35474d", font=font(11))
        draw.text((bar_x + 45, height - 20), "Absolute RGB error, asinh display", fill="#35474d", font=font(11))
        draw.text((bar_x + 213, height - 20), f"{error_white:.4g}", fill="#35474d", font=font(11))
    image.save(path, optimize=True)


def figures(raw, out, scene, spp, title, stat, error_white):
    with np.load(raw) as f:
        reference, continuous, native = (f[k] for k in ("ref_high", "high", "native"))
        reference_gi = f["ref_e2"] + reference
        shared_low = f["e1"] + f["e2"]
        reference_total = f["ref_e1"] + reference_gi
        gi = (reference_gi, f["e2"] + native, f["e2"] + continuous)
    names = stat["meta"]["cameras"]
    info = f"160 × 90, {4 * spp:,} camera samples per pixel, events 1–96 with matched NEE semantics."
    high = [("Physical reference", reference), ("Native oracle", native), ("Continuous query", continuous),
            ("Native absolute error", np.abs(native - reference))]
    exposure = float(np.quantile(reference, .985))
    panel(out / f"{scene}_high.png", f"{title} HIGH  |  Events 3–96", names, high, exposure, info, 2,
          error_white=error_white)
    panel(out / f"{scene}_gi.png", f"{title} GI  |  Events 2–96", names,
          list(zip(("Physical reference", "Native oracle", "Continuous query"), gi)),
          float(np.quantile(gi[0], .985)), info, 2)
    panel(out / f"{scene}_total.png", f"{title} total transport  |  Events 1–96", names,
          [("Physical reference", reference_total), ("Native oracle", shared_low + native),
           ("Continuous query", shared_low + continuous)], float(np.quantile(reference_total, .985)), info, 2)
    if scene == "bmw":
        cropped = []
        names = [c[2].replace("_", " ").title() for c in CROPS]
        for label, images in high:
            cropped.append((label, [images[i, r0 // 4:r1 // 4, c0 // 4:c1 // 4] for i, (r0, r1, c0, c1), _ in CROPS]))
        exp = float(np.quantile(np.asarray(cropped[0][1]), .99))
        panel(out / "bmw_high_regions.png", "BMW27 HIGH  |  WL118D regions", names, cropped,
              exp, "Retained WL118D crop locations mapped to the 160 × 90 diagnostic images.", 6, True, error_white)


FIGURE_NOTES = {
    "bmw_high.png": ("BMW27 HIGH across six views", "Events 3–96. Independent physical reference and continuous-query estimates, with the native oracle and its absolute RGB error."),
    "bmw_high_regions.png": ("BMW27 HIGH in the reported error regions", "The six regions follow WL118D’s image coordinates. The fixed error scale also applies to the full-frame HIGH figures."),
    "bmw_gi.png": ("BMW27 global illumination", "Events 2–96. Explicit event 2 is included alongside the tabulated or continuously estimated HIGH response."),
    "bmw_total.png": ("BMW27 total transport", "Events 1–96. All values come from the raw render buffers. The native combined image can visually understate the HIGH discrepancy."),
    "lr3_high.png": ("Living Room 3 HIGH across six views", "Events 3–96 on the recorded LD development views from WL115. The historic final views are excluded."),
    "lr3_gi.png": ("Living Room 3 global illumination", "Events 2–96. The same event accounting is used on both physical workloads."),
    "lr3_total.png": ("Living Room 3 total transport", "Events 1–96 in the focused validation regime. This is a static diagnostic of the native interface."),
    "bmw_candidate_high.png": ("BMW27 static spatial-projection candidate", "The candidate and native oracle share table probes and camera prefixes. Physical reference paths are independent. Both new views use the frozen yaw offsets."),
    "bmw_candidate_regions.png": ("BMW27 candidate in the reported HIGH regions", "The candidate uses the same rectangular regions as the Stage A report. The headlight region in view 4 is the frozen quantitative crop."),
    "lr3_candidate_high.png": ("Living Room 3 static spatial-projection candidate", "Matched oracle comparison on six LD development views. The historical final views remain sealed."),
}


def candidate_figures(raw, out, scene, name, error_white):
    ref, native, candidate = (raw[k] for k in ("ref_high", "native", "candidate"))
    names = ([f"View {i}" for i in range(6)] + ["View 4, -8°", "View 4, +8°"]
             if scene == "bmw" else [f"LD{i:02d}" for i in range(len(ref))])
    columns = [("Physical reference", ref), ("Native oracle", native), ("Spatial candidate", candidate),
               ("Native absolute error", np.abs(native - ref)), ("Candidate absolute error", np.abs(candidate - ref))]
    panel(out / f"{scene}_candidate_high.png", f"{name} HIGH  |  Spatial-projection candidate",
          names, columns, float(np.quantile(ref, .985)),
          "160 × 90, four independent replicas at 512 camera spp and 512 table spp per replica.",
          2, error_white=error_white)
    if scene == "bmw":
        crops = [(label, [a[i, r0 // 4:r1 // 4, c0 // 4:c1 // 4] for i, (r0, r1, c0, c1), _ in CROPS])
                 for label, a in columns]
        names = [region.replace("_", " ").title() for _, _, region in CROPS]
        panel(out / "bmw_candidate_regions.png", "BMW27 HIGH  |  Spatial-projection candidate crops",
              names, crops, float(np.quantile(crops[0][1], .99)),
              "Retained WL118D crop locations mapped to the 160 × 90 static images.",
              6, is_crop=True, error_white=error_white)


def write_index(folder, selected, static_gate):
    css = """
    * { box-sizing:border-box; }
    body { margin:0 auto; padding:2rem; width:min(100%, 1100px); color:#10232a; background:white;
           font:15px/1.55 "Segoe UI",sans-serif; }
    h1,h2 { line-height:1.14; margin:0 0 1rem; }
    h1 { font-size:34px; }
    h2 { font-size:23px; }
    p { margin:.45rem 0 1rem; }
    a { color:#116676; }
    table { border-collapse:collapse; width:100%; margin:1rem 0; }
    th,td { border-bottom:1px solid #ccd7db; text-align:left; padding:.6rem; }
    th { background:#eaf1f3; }
    figure { margin:2rem 0; }
    figure img { width:100%; object-fit:contain; display:block; }
    figcaption { margin-top:.7rem; color:#324b55; }
    @page { size:A4 portrait; margin:14mm; }
    @media print {
       body { width:100%; padding:0; print-color-adjust:exact; }
       figure { break-before:page; break-inside:avoid; margin:0; }
       figure img { max-height:220mm; }
       figcaption { break-inside:avoid; font-size:11px; }
    }
    """
    body = ["<h1>WL118E | HIGH representation and readout</h1>",
            "<p>BMW27 stress test and Living Room 3 control. All comparisons use raw renders and the inherited depth-96, next-event-estimation workload.</p>",
            "<h2>Independent physical boundary estimates</h2>",
            "<table><thead><tr><th>Scene</th><th>Samples per replica</th><th>Continuous HIGH bias (95% interval)</th><th>Native HIGH systematic RMSE</th></tr></thead><tbody>"]
    for scene, name in (("bmw", "BMW27"), ("lr3", "Living Room 3")):
        if scene not in selected:
            continue
        stats, spp = selected[scene]
        camera = stats["camera"]
        continuous = camera["continuous"]
        lo, hi = continuous["bias_interval_t95"]
        body.append(f"<tr><td>{name}</td><td>{spp}</td><td>{continuous['bias']:+.1%} [{lo:+.1%}, {hi:+.1%}]</td>"
                    f"<td>{camera['native']['nc_sys_rel_rmse']:.3f}</td></tr>")
    body.append("</tbody></table>")
    if static_gate:
        gate_label = "Pass" if static_gate["static_pass"] else "Fail"
        body.extend(["<h2>Static spatial-projection candidate</h2>",
                     f"<p><strong>Static gate {gate_label}</strong> · <a href='stage_c_static_gate.json'>Frozen decision and per-view results</a></p>",
                     "<table><thead><tr><th>HIGH systematic RMSE</th><th>Native</th><th>Candidate</th></tr></thead><tbody>"])
        cases = (("BMW27 pooled", static_gate["bmw"]), ("BMW27 headlight crop", static_gate["bmw"]["headlight"]),
                 ("BMW27 new views", static_gate["bmw"]["new_views"]), ("Living Room 3 pooled", static_gate["lr3"]))
        for label, case in cases:
            body.append(f"<tr><td>{label}</td><td>{case['native']['nc_sys_rel_rmse']:.3f}</td>"
                        f"<td>{case['candidate']['nc_sys_rel_rmse']:.3f}</td></tr>")
        body.append("</tbody></table>")
        noise = static_gate["bmw"]["native"]["removed_noise_share"]
        if not static_gate["gates"]["bmw_native_residual_established"]:
            body.append(f"<p>BMW27 pooled native noise share was {noise:.1%}. The qualification ceiling was 25%.</p>")
    body.extend(["<h2>Reading the figures</h2>",
                 "<p>HIGH covers camera events 3–96. GI includes event 2. Total includes events 1 and 2. The continuous-query arm traces a diagnostic suffix from the actual second hit. All native-error panels use the same absolute radiance scale and asinh display.</p>",
                 "<p><a href='authentication.json'>Input authentication</a> · <a href='stage_a_128spp.json'>Stage A summaries</a> · <a href='manifest.json'>SHA-256 manifest</a></p>"])
    for file, (title, description) in FIGURE_NOTES.items():
        if (folder / file).is_file() and (static_gate or "_candidate_" not in file):
            body.append(f"<figure><h2>{html.escape(title)}</h2><img src='{file}' alt='{html.escape(title)}'>"
                        f"<figcaption>{html.escape(description)}</figcaption></figure>")
    doc = ("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
           f"<title>WL118E reviewer package</title><style>{css}</style><body>{''.join(body)}</body></html>")
    (folder / "index.html").write_text(doc, encoding="utf-8", newline="\n")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("analysis", type=Path)
    args.add_argument("out", type=Path)
    args.add_argument("--extension", type=Path)
    args.add_argument("--candidate", type=Path)
    cfg = args.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    audit = authenticate()
    (cfg.out / "authentication.json").write_text(json.dumps(audit, indent=2), newline="\n")
    summary = json.loads((cfg.analysis / "summary.json").read_text())
    copy_text(cfg.analysis / "summary.json", cfg.out / "stage_a_128spp.json")
    ext = json.loads((cfg.extension / "summary.json").read_text()) if cfg.extension else {}
    if ext:
        copy_text(cfg.extension / "summary.json", cfg.out / "stage_a_512spp.json")
    provenance = {}
    selected = {}
    cases = []
    error_white = 0.0
    for scene, name in (("bmw", "BMW27"), ("lr3", "Living Room 3")):
        use_ext = scene in ext and "camera" in ext[scene]
        stats = ext if use_ext else summary
        src = cfg.extension if use_ext else cfg.analysis
        spp = stats["spp_per_camera_replica"]
        data = src / f"{scene}_raw_{spp}.npz"
        if not data.is_file() or scene not in stats:
            continue
        with np.load(data) as buffers:
            error_white = max(error_white, float(np.abs(buffers["native"] - buffers["ref_high"]).max()))
            raw_file = cfg.out / f"{scene}_raw_transport_buffers.npz"
            channels = ("e1", "e2", "high", "native", "ref_e1", "ref_e2", "ref_high")
            np.savez_compressed(raw_file, **{k: buffers[k] for k in channels})
        cases.append((data, scene, spp, name, stats[scene]))
        selected[scene] = (stats[scene], spp)
        provenance[scene] = dict(raw_npz=str(data), sha256=sha(data), spp_per_replica=spp,
                                 scene_xml_sha256=stats[scene]["meta"]["xml_sha256"])
    static_gate = None
    candidate_cases = []
    if cfg.candidate:
        decision = cfg.candidate / "static_gate.json"
        static_gate = json.loads(decision.read_text())
        copy_text(decision, cfg.out / "stage_c_static_gate.json")
        for name in ("contract_tests.json", "server_evidence.json"):
            source = cfg.candidate / name
            if source.is_file():
                copy_text(source, cfg.out / f"stage_c_{name}")
        for scene, name in (("bmw", "BMW27"), ("lr3", "Living Room 3")):
            src = cfg.candidate / scene / "raw_average.npz"
            with np.load(src) as buffers:
                raw = {k: buffers[k] for k in buffers.files}
            for key in ("native", "candidate"):
                error_white = max(error_white, float(np.abs(raw[key] - raw["ref_high"]).max()))
            shutil.copyfile(src, cfg.out / f"{scene}_candidate_raw_buffers.npz")
            candidate_cases.append((raw, scene, name))
            provenance[f"stage_c_{scene}"] = dict(
                raw_npz=f"LabServer69:rest_high118e/stageC/{scene}/raw_average.npz",
                sha256=sha(src), scene_xml_sha256=static_gate[scene]["meta"]["xml_sha256"])
    for scene in ("bmw", "lr3"):
        src = cfg.analysis.parent / scene / "crossed_states.json"
        if src.is_file():
            copy_text(src, cfg.out / f"{scene}_crossed_states.json")
    for data, scene, spp, name, info in cases:
        figures(data, cfg.out, scene, spp, name, info, error_white)
    for raw, scene, name in candidate_cases:
        candidate_figures(raw, cfg.out, scene, name, error_white)
    write_index(cfg.out, selected, static_gate)
    for protocol in (ROOT / "experiments/ecro_high118e/protocol").glob("*.json"):
        copy_text(protocol, cfg.out / protocol.name)
    manifest = dict(worklog="docs/worklogs/118E_WORKLOG_HIGH_REPRESENTATION_READOUT_FIDELITY.md",
                    shared_high_error_max=error_white, error_display="asinh(1000*x/M) / asinh(1000)",
                    sources=provenance, files={p.name: sha(p) for p in sorted(cfg.out.iterdir())
                                              if p.is_file() and p.name != "manifest.json"})
    (cfg.out / "manifest.json").write_text(json.dumps(manifest, indent=2), newline="\n")


if __name__ == "__main__":
    main()
