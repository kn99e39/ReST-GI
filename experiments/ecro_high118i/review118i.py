"""Build the visual WL118I review from retained physical traces and print it to PDF."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for batch in ("118f", "118g"):
    sys.path.insert(0, str(ROOT / f"experiments/ecro_high{batch}"))

from analyze118g import digest
from diagnose118g import pack
from review118f import print_pdf
from visual118g import MUTED, history, label, overlay, plate, roi


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def panels(data, out):
    identities = read(ROOT / "results/ecro_high118g/raw69/bmw/identity.json")
    hist, poses, provenance = history("bmw", identities["previous"])
    full = hist["ref_e1"] + hist["ref_e2"] + hist["ref_high"]
    provenance["witness_sha256"] = digest(out / "basis_witnesses.npz")
    provenance["panels"] = {}
    for s, light in enumerate(("Native light rig", "Point source")):
        prefix = f"s{s}_Qexact_"
        fields = ("ref", "8x8", "S", "A", "J", "Jfit")
        mean = {key: data[prefix + key].mean(0) for key in fields}
        errors = {key: mean[key] - mean["ref"] for key in fields[1:]}
        active = (data["region"] == 0) & np.isin(data["view"], (3, 4))
        white = float(max(np.quantile(mean["ref"][active].max(1), .99), 1e-20))
        error_white = float(max(np.quantile(np.concatenate([
            np.abs(value[active].sum(1)) for value in errors.values()]), .98), 1e-20))
        image, draw = plate(443, f"{light} · HIGH at the live exit direction",
                            "Independent BMW27 principal reflector reads at −8° and +8° yaw. One exposure for all columns.")
        residual, rdraw = plate(443, f"{light} · signed error at the same pixels",
                                "Blue underpredicts physical HIGH. Orange overpredicts it. All error columns share one scale.")
        names = ("Physical HIGH", "8 × 8 constant", "Spatial only", "Angular only", "Joint projection", "Joint positive fit")
        for j, name in enumerate(names):
            label(draw, (20 + 203*j, 84), name, 19, bold=True)
            label(rdraw, (20 + 203*j, 84), name if j else "Physical context", 19, bold=True)
        crops = {}
        for i, view in enumerate((3, 4)):
            use = active & (data["view"] == view)
            pixels = data["pixel"][use]
            crop = roi(pixels)
            crops[view] = dict(crop_xyxy=crop, context_frame=poses[view], states=int(use.sum()),
                               pixels=int(len(np.unique(pixels))))
            y = 116 + 151*i
            background = full[poses[view]]
            for j, key in enumerate(fields):
                origin = (20 + 203*j, y)
                image.paste(overlay(background, mean[key][use], pixels, crop, (188, 106), white), origin)
                signed = key != "ref"
                values = errors[key] if signed else mean[key]
                residual.paste(overlay(background, values[use], pixels, crop, (188, 106),
                                       error_white if signed else white, signed), origin)
            caption = f"Yaw {(-8, 8)[i]:+}°   ·   {use.sum()} states across {len(np.unique(pixels))} pixels"
            for d in (draw, rdraw):
                label(d, (20, y + 110), caption, 18, MUTED)
        for d in (draw, rdraw):
            label(d, (20, 420), "Outlined pixels carry measured responses. The muted WL118E physical frame locates the reflector.", 17, MUTED)
        image.save(out / f"source{s}_response.png", optimize=True)
        residual.save(out / f"source{s}_signed_error.png", optimize=True)
        provenance["panels"][s] = dict(rgb_white=white, signed_white=error_white, crops=crops)
    return provenance


STYLE = """
@page {size:A4; margin:12mm 14mm 11mm}
* { box-sizing:border-box }
body {font:15px/1.45 'Segoe UI',sans-serif; color:#172b39; margin:auto; max-width:960px; padding:24px}
h1 {font-size:30px; line-height:1.1; margin:4px 0 9px; letter-spacing:-.6px}
h2 {font-size:20px; line-height:1.2; margin:13px 0 7px}
p {margin:0 0 9px}
.meta {font-size:12px; color:#3c586c; letter-spacing:.035em}
.lead {border-left:4px solid #39748a; padding:8px 12px; background:#edf4f7; margin:12px 0}
.small, figcaption {font-size:12px; color:#345366}
figure {margin:10px 0 12px; break-inside:avoid}
figure img {display:block; width:100%; height:auto}
figcaption {margin-top:5px}
table {width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; margin:7px 0 10px}
th,td {text-align:right; padding:4px 5px; border-bottom:1px solid #d8e3e8}
th:first-child, td:first-child {text-align:left}
thead {background:#edf4f7}
a {color:#155575}
.past img {max-height:92mm; object-fit:contain; object-position:left}
@media print {body {padding:0; max-width:none; -webkit-print-color-adjust:exact; print-color-adjust:exact}
 section + section { break-before:page }}
"""


def table(analysis, source):
    rows = []
    cases = analysis["sources"][str(source)]
    for mode in ("Qbin", "Qexact"):
        cohort = cases["stages"][mode]["principal"]
        arms = ("8x8", "4x4x4", "C", "S", "A", "J", "Jfit")
        values = "".join(f"<td>{cohort[a]['rms']:.3f}</td>" if a in cohort else "<td>—</td>" for a in arms)
        rows.append(f"<tr><td>{mode}</td>{values}<td>{cases['relative_improvement'][mode]:+.1%}</td></tr>")
    return ("<table><thead><tr><th>Readout</th><th>8 × 8</th><th>4³</th><th>Parent</th><th>Spatial</th>"
            "<th>Angular</th><th>Joint</th><th>Joint fit</th><th>Joint gain</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def html(out, result, stage_a):
    verdict = "Stage B qualified for physical qualification" if result["gate"]["stage_c"] else "Stage B stopped before physical qualification"
    paragraphs = []
    for source, title in enumerate(("Native lights", "Point source")):
        cases = result["sources"][str(source)]
        m = cases["stages"]["Qexact"]["principal"]
        err = cases["stages"]["Qbin"]["other"]
        paragraphs.append(f"""<section>
<p class="meta">WL118I · Independent BMW27 principal reflector</p>
<h1>{title}</h1>
{table(result, source)}
<p class="small">Population-weighted RGB relative RMS from independent replica products. Joint gain is relative to the best
retained constant arm for each readout. Other-headlight Qbin RMS was {err['J']['rms']:.3f} for joint and {err['8x8']['rms']:.3f} for 8 × 8.</p>
<figure><img src="source{source}_response.png" alt="Six aligned physical and reconstructed HIGH crops">
<figcaption>Qexact uses the actual outgoing direction. Qbin integrates over the original bin at the same surface point.
The comparison covers sparse queries at the two retained poses. It does not qualify a full frame.</figcaption></figure>
<figure><img src="source{source}_signed_error.png" alt="Signed RGB intensity error at the same sampled pixels">
<figcaption>Native camera throughput is included once. The projected joint arm has {m['J']['bias']:+.1%} signed RGB flux bias
and the same basis fitted by positive least squares has {m['Jfit']['bias']:+.1%}. The fit is a source-specific oracle diagnostic.</figcaption></figure>
</section>""")
    d = stage_a["depth_split"]
    checks = {
        "precision": "estimator precision",
        "improvement": "principal-reflector improvement",
        "other_nonregression": "other-headlight fidelity",
        "cost": "persistent state cost",
    }
    failed = [label for key, label in checks.items() if not result["gate"][key]]
    gate = f"Failed checks were {' and '.join(failed)}." if failed else "All declared Stage B checks passed."
    spatial = [result["sources"][str(s)]["stages"]["Qexact"]["principal"] for s in range(2)]
    text = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL118I local HIGH response reconstruction</title>
<style>{STYLE}</style></head><body><main>
<section><p class="meta">ReST-GI · ECRO research · LabServer69</p>
<h1>Local HIGH response reconstruction</h1>
<p class="lead"><strong>{verdict}.</strong> {gate} The physical requirement was at least 25% lower principal-reflector RMS
under both lights and both readouts, with other-headlight non-regression and comparable persistent state.</p>
<h2>Keeping surface detail and separating collisions</h2>
<p>Splitting depth while preserving the 8 × 8 tangential grid separated {d['separated']} of {d['collision_count']}
collision pairs, covering {d['separated_energy_fraction']:.2%} of the collision-cohort point-source energy. The additional
division increases the full RGB table bound to {d['all_cell_rgb_bytes_upper_bound']:,} bytes. Development-only constant fits
covered less than the frozen 70% of the principal-reflector energy on evaluation queries.</p>
<h2>One local basis inside each native parent and angle bin</h2>
<p>Eight surface nodes carry normalized Gaussian weights based on position and geometric normal. Four bilinear hats cover the
native equal-solid-angle bin. Their products give 32 nonnegative weights that sum to one. A coefficient is the physical RGB
average with the same weight over surface area and solid angle. Geometry defines the weights. The native bin edges remain.</p>
<p>All 768 independent query states were addressed. One joint float32 RGB table and its spatial metadata take
{result['persistent_bytes']:,} bytes over the 33 surveyed parents, {result['ratio_vs_8x8']:.2%} of the retained 8 × 8 allocation.
The four independent physical replicas and positive least-squares control share the same probe measure.</p>
<h2>What changed in the reflector</h2>
<p>At the live direction, spatial weights reduced parent RMS from {spatial[0]['C']['rms']:.3f} to {spatial[0]['S']['rms']:.3f}
under native lights and from {spatial[1]['C']['rms']:.3f} to {spatial[1]['S']['rms']:.3f} under the point source. Angular hats
contributed little on this support. A positive fit on the same basis recovered more energy, leaving RMS
{spatial[0]['Jfit']['rms']:.3f} and {spatial[1]['Jfit']['rms']:.3f}. The brighter structures remained underpredicted.</p>
<h2>Reading the visual comparisons</h2>
<p>Each row follows the same sampled pixels through the reference, retained constant oracle, spatial-only and angular-only
controls, and the two joint constructions. Compare the location of bright structure, then follow the signed residual at that location.
Context images at the end show the historical separation between LOW reflection and HIGH response.</p>
<p class="small">Evidence files <a href="stage_a.json">Stage A</a> · <a href="basis_analysis.json">Stage B</a> ·
<a href="contract.json">physical contracts</a> · <a href="resource_and_provenance.json">reproducibility</a>.</p></section>
{''.join(paragraphs)}
<section><p class="meta">WL93E and WL118E/H · Retained physical renders</p>
<h1>Reflection ownership in the existing renderer</h1>
<figure class="past"><img src="historical_bmw_high.png" alt="Historical BMW27 HIGH image and oracle error">
<figcaption>BMW27 at yaw +8°. HIGH carries 12.49% of physical crop energy and includes internal reflection structure.
Reference and oracle HIGH share one exposure. The right column uses a separate common error exposure.</figcaption></figure>
<figure class="past"><img src="historical_planar_components.png" alt="Physical and historical learned planar reflection separated by event order">
<figcaption>In WL93E's GGX α=.01 checker ROI, qualified E2 reflection carries 71.91% of physical energy.
G010 HIGH remained precision-limited. The historical learned row uses S1.</figcaption></figure>
<p class="small">These archived physical renders provide scene and ownership context. A WL118I full-frame HIGH-owned fixture,
LR3 qualification, rigid-edit reuse, generator integration, and learning require separate evidence.</p>
</section></main></body></html>"""
    (out / "index.html").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--browser", type=Path, required=True)
    args = cli.parse_args()
    out = args.out.resolve()
    old = ROOT / "evaluation/118H"
    sources = {"bmw_high": "bmw_historical_high.png", "planar_components": "planar_historical_components.png"}
    manifest = read(old / "manifest.json")["files_sha256"]
    for dest, source in sources.items():
        assert digest(old / source) == manifest[source]
        shutil.copyfile(old / source, out / f"historical_{dest}.png")
    visual = panels(pack(out / "basis_witnesses.npz"), out)
    visual["historical_wl118h_sha256"] = {name: manifest[name] for name in sources.values()}
    write(out / "visual_review.json", visual)
    html(out, read(out / "basis_analysis.json"), read(out / "stage_a.json"))
    print_pdf(out, args.browser)
