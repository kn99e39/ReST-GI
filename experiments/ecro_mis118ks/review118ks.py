"""Render aligned flat and smooth opaque BMW27 frame pages."""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"experiments/ecro_mis118k"))
from review118k import arrays, draw_grid, print_pdf, read, rgb, signed

CAMERAS = ("cam00", "cam02", "cam03")
REGIONS = {
    "painted_car_shell": "Painted shell",
    "body": "Legacy Cube mask",
    "wheel_rims": "Wheel rims",
    "tyres": "Tyres",
    "floor": "Floor",
    "rear_diffuser_exhaust": "Rear diffuser / exhaust",
    "opaque_headlight_reflectors": "Opaque headlight reflectors",
    "fender_parent_16682": "Cam02 fender parent",
    "fender_slot_1067650": "Cam02 fender slot",
}
STATUS = {
    "material_reduction": "Material reduction",
    "supported_change": "Supported change",
    "no_resolvable_change": "No resolvable change",
    "not_comparable": "Precision unresolved",
    "unresolved": "Unresolved change",
}
STYLE = """
@page {size:A4; margin:12mm 13mm}
*{box-sizing:border-box}
body{font:15px/1.42 'Segoe UI',sans-serif;color:#172b39;max-width:960px;margin:auto;padding:23px}
h1{font-size:29px;letter-spacing:-.5px;line-height:1.1;margin:4px 0 8px}
h2{font-size:18px;line-height:1.2;margin:12px 0 5px}
p{margin:0 0 8px}
.eyebrow{font-size:12px;color:#496377;letter-spacing:.04em}
.lead{border-left:4px solid #39748a;padding:8px 12px;background:#edf4f7;margin:11px 0}
figure{margin:9px 0;break-inside:avoid}
img{display:block;width:100%;height:auto}
figcaption,.small{font-size:12px;color:#345366;margin:4px 0}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums;margin:7px 0 10px}
td,th{padding:4px;text-align:right;border-bottom:1px solid #d8e3e8}
td:first-child,th:first-child{text-align:left}thead{background:#edf4f7}
a{color:#155575}
@media print{body{padding:0;max-width:none;-webkit-print-color-adjust:exact;print-color-adjust:exact}
section+section{break-before:page}}
"""


def plates(out, tag, flat, smooth, scale):
    total, high, error = (scale[key] for key in ("total_white","high_white","signed_sum_limit"))
    cards = []
    for label, quantity, tone in (("TOTAL","total",total),("HIGH","high",high)):
        for name,images in (("Flat",flat),("Smooth",smooth)):
            cards.extend(((f"{name} physical {label}",rgb(images[f"ref_{quantity}"],tone)),
                          (f"{name} native {label}",rgb(images[f"oracle_{quantity}"],tone))))
    for name,images in (("Flat",flat),("Smooth",smooth)):
        residual=images["signed_high"]
        cards.extend(((f"{name} signed error",signed(residual,error)),
                      (f"{name} absolute error",rgb(abs(residual),error/3))))
    draw_grid(out/f"{tag}_frames.png","Aligned physical and native renders",
              "TOTAL is E1 + E2 + HIGH. Blue marks underprediction and orange marks overprediction.",
              cards,columns=4,tile=(288,162))
    noise=scale["uncertainty_white"]
    cards=[(f"{name} {label} SE",rgb(images[key],noise))
           for name,images in (("Flat",flat),("Smooth",smooth))
           for label,key in (("reference","ref_se"),("table","table_se"),("readout","readout_se"))]
    draw_grid(out/f"{tag}_uncertainty.png","Independent uncertainty maps",
              "The six panels share the WL118K opaque standard-error exposure.",
              cards,columns=3,tile=(386,145))
    x0,y0,x1,y1=scale["crop_xyxy"]
    crop=np.s_[y0:y1,x0:x1]
    cards=[]
    for name,images in (("Flat",flat),("Smooth",smooth)):
        white=scale["crop_high_white"]
        cards.extend(((f"{name} physical HIGH",rgb(images["ref_high"][crop],white)),
                      (f"{name} native HIGH",rgb(images["oracle_high"][crop],white)),
                      (f"{name} signed error",signed(images["signed_high"][crop],scale["crop_signed_limit"]))))
    region=REGIONS.get(scale["detail_region"],scale["detail_region"].replace("_"," "))
    draw_grid(out/f"{tag}_detail.png",f"HIGH detail · {region}",
              "Crop coordinates and exposures come from the WL118K opaque report.",
              cards,tile=(386,136))


def verdict(pair):
    return STATUS[pair["delta"]["status"]]


def residual(values):
    if not values["qualified"]:
        return "unqualified"
    return "supported" if values["supported_residual"] else "unresolved"


def delta_row(name, pair):
    flat,smooth=pair["flat"],pair["smooth"]
    return (f"<tr><td>{name}</td><td>{flat['relative_l1']:.4f}</td><td>{smooth['relative_l1']:.4f}</td>"
            f"<td>{smooth['relative_l1']-flat['relative_l1']:+.4f}</td>"
            f"<td>{100*(smooth['signed_bias']-flat['signed_bias']):+.1f} pp</td><td>{verdict(pair)}</td></tr>")


def full_table(rows):
    header="<tr><th>Scale</th><th>Flat L1</th><th>Smooth L1</th><th>Δ L1</th><th>Δ bias</th><th>Comparison rule</th></tr>"
    return "<table><thead>"+header+"</thead><tbody>"+"".join(delta_row(f"{k}×{k}",v) for k,v in rows.items())+"</tbody></table>"


def region_table(rows):
    header="<tr><th>First-hit region · 16×16</th><th>Flat L1</th><th>Smooth L1</th><th>Δ L1</th><th>Δ bias</th><th>Comparison rule</th></tr>"
    cells=[delta_row(name,rows[key]["16"]) for key,name in REGIONS.items() if "16" in rows.get(key,{})]
    return "<table><thead>"+header+"</thead><tbody>"+"".join(cells)+"</tbody></table>"


def conclusion(data):
    pairs = [item["regions"]["full"][scale] for item in data.values() for scale in ("4","16")]
    drops = sum(x["delta"]["status"]=="material_reduction" for x in pairs)
    remaining = sum(x["smooth"]["supported_residual"] for x in pairs)
    return f"{drops} of six full-frame 4×4 and 16×16 comparisons meet the frozen material-reduction rule. {remaining} of six smooth results retain a supported HIGH residual."


def build(flat_raw, raw, out):
    data=read(raw/"flat_vs_smooth.json")
    scene=read(raw/"smooth_scene_validation.json")
    exposure=read(ROOT/"evaluation/118K/visual_scales.json")
    sheet=[]
    for tag in CAMERAS:
        f=arrays(flat_raw/tag/"maps.npz")
        s=arrays(raw/"smooth_opaque"/tag/"maps.npz")
        plates(out,tag,f,s,exposure[f"opaque_{tag}"])
        rows=data[tag]["regions"]
        pair=rows["full"]["16"]
        newer=pair["smooth"]
        prior=pair["flat"]
        terms=("reference_se","table_se","readout_se")
        errs=lambda row: " / ".join(f"{row[k]:.2%}" for k in terms)
        name=f"Camera {tag[-2:]}"
        qualification=" · ".join(
            f"{size}×{size} {residual(r['flat'])} → {residual(r['smooth'])}"
            for size,r in rows["full"].items()
        )
        note = ""
        if tag == "cam02":
            note = ('<p class="small">The legacy mask covers 1,221 pixels on eight Cube shapes. Its apparent L1 reduction '
                    'falls below the frozen support threshold. The painted shell has its own first-hit mask.</p>')
        sheet.append(f"""<section><p class="eyebrow">WL118K-S · Opaque BMW27</p><h1>{name}</h1>
{full_table(rows['full'])}
<p class="small">At 16×16, reference / table / readout SE is {errs(prior)} flat and {errs(newer)} smooth.
HIGH residual status (flat → smooth) · {qualification}.</p>
<figure><img src="{tag}_frames.png" alt="Flat and smooth BMW27 matched TOTAL, HIGH, and error frames"></figure>
<p class="small">L1 and bias use linear HDR. Pixel values come from the two independent physical reference and native readout experiments.
<a href="flat_vs_smooth.json">Full scales and residual status</a></p></section>
<section><p class="eyebrow">WL118K-S · Opaque BMW27 · {name}</p><h1>Surface regions and uncertainty</h1>
{region_table(rows)}
{note}
<figure><img src="{tag}_uncertainty.png" alt="Paired reference, table and camera readout standard-error maps"></figure>
<figure><img src="{tag}_detail.png" alt="Fixed region crop with flat and smooth physical HIGH, native HIGH, and signed error"></figure>
</section>""")
    counts=scene["substituted_shapes"],len(scene["shapes_with_shading_change"]),scene["triangles"],scene["flat_patches"]
    first=f"""<section><p class="eyebrow">ReST-GI · ECRO · LabServer69</p>
<h1>Does smooth shading reduce BMW27 HIGH error?</h1>
<p class="lead">{conclusion(data)}</p>
<h2>Scene control</h2>
<p>The owner’s smooth XML toggles face normals off, so Mitsuba interpolates vertex normals computed from the same triangles.
The opaque control composes that substitution with the same eight-shape dielectric removal used in WL118K.
The change applies to {counts[0]} shapes, with measured normal deviation on {counts[1]}. Both scenes have
{counts[2]:,} triangles and {counts[3]:,} native patches. The scene, cameras, meshes and layout checks are recorded below.</p>
<h2>Physical comparison</h2>
<p>Both scenes use the qualified camera Balance MIS, native HIGH ownership and identical sampling policy.
Relative L1, signed bias and the three uncertainty terms use matched first-hit masks and camera settings.
Residual qualification is evaluated separately from detection of a flat-to-smooth change.</p>
<p>A material reduction requires at least 25% lower relative L1, a change greater than twice the sum of
the six uncertainty components, and a consistent direction in the independent halves.
The report uses the original WL118K opaque exposure and crop settings.</p>
<h2>Read the image comparisons</h2>
<p>Each camera page compares like components in the same view. Its second page shows the first-hit material regions,
uncertainty maps, and a consistent crop. Cam02 uses the historical fender footprint for its crop.</p>
<p class="small"><a href="smooth_scene_validation.json">Scene validation</a> ·
<a href="control_integrity.json">Native layout and physical checks</a> ·
<a href="flat_vs_smooth.json">Paired metrics</a> ·
<a href="resource_and_provenance.json">Reproduction and budgets</a></p></section>"""
    doc=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL118K-S smooth BMW27 control</title>
<style>{STYLE}</style></head><body>{first}{''.join(sheet)}</body></html>"""
    (out/"index.html").write_text(doc,encoding="utf-8",newline="\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("flat_maps",type=Path)
    ap.add_argument("raw",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--browser",type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    build(a.flat_maps,a.raw,a.out)
    print_pdf(a.out.resolve(),a.browser)
