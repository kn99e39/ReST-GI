"""Build the image-led WL118K review from the actual on-server render buffers."""

import argparse
import html
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
for suffix in ("118f","118g"):
    sys.path.insert(0,str(ROOT/f"experiments/ecro_high{suffix}"))

from review118f import print_pdf
from visual118g import MUTED, display, label, plate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def arrays(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def rgb(x, exposure):
    return display(x,exposure,12)


def signed(x,limit):
    residual = x.sum(-1)
    magnitude = np.arcsinh(8*np.minimum(abs(residual)/limit,1.))/np.arcsinh(8)
    color = np.where((residual>0)[...,None],[255,115,48],[53,160,249])
    return ((1-magnitude[...,None])*[23,37,48]+magnitude[...,None]*color).astype(np.uint8)


def draw_grid(path, title, subtitle, cards, columns=3, tile=(386,218)):
    ww,hh = tile
    rows = (len(cards)+columns-1)//columns
    img,d = plate(83 + rows*(hh+38),title,subtitle)
    dx = (img.width-40)//columns
    for k,(name,pixels) in enumerate(cards):
        x=20+(k%columns)*dx
        y=82+(k//columns)*(hh+38)
        label(d,(x,y),name,22,bold=True)
        im=Image.fromarray(pixels)
        im.thumbnail((ww,hh), Image.Resampling.LANCZOS)
        img.paste(im,(x,y+29))
    img.save(path,optimize=True)


def exposure(im, percentile):
    return float(max(np.quantile(im,percentile),1e-20))


def camera_plates(root,out,scene,tag,tot,hi):
    src = root/scene/tag/"maps.npz"
    fields=arrays(src)
    err=fields["signed_high"]
    error_scale=exposure(abs(err.sum(-1)),.995)
    noise_scale=exposure(np.maximum.reduce([fields[k] for k in ("ref_se","table_se","readout_se")]),.995)
    t=f"{scene}_{tag}"
    draw_grid(out/f"{t}_match.png","Physical and native frames · shared linear HDR display scaling",
              "TOTAL is E1 + E2 + HIGH. Blue marks HIGH underprediction. Orange marks overprediction.",
              [("Physical TOTAL",rgb(fields["ref_total"],tot)),("Native TOTAL",rgb(fields["oracle_total"],tot)),
               ("Signed HIGH residual",signed(err,error_scale)),
               ("Physical HIGH",rgb(fields["ref_high"],hi)),("Native HIGH",rgb(fields["oracle_high"],hi)),
               ("Absolute HIGH residual",rgb(abs(err),error_scale/3))])
    draw_grid(out/f"{t}_uncertainty.png","Independent uncertainty and physical LOW",
              "Uncertainty is an estimated standard error of the mean. The three top maps share one exposure.",
              [("Physical reference SE",rgb(fields["ref_se"],noise_scale)),
               ("Native table SE",rgb(fields["table_se"],noise_scale)),
               ("Native camera readout SE",rgb(fields["readout_se"],noise_scale)),
               ("Physical E1",rgb(fields["ref_first"],tot)),
               ("Physical E2",rgb(fields["ref_second"],tot)),
               ("Native event 3",rgb(fields["oracle_event3"],hi))])
    masks=arrays(root/scene/f"exploratory_masks_{tag}.npz")
    preferred=("fender_parent_16682","wheel_rims","rear_diffuser_exhaust","painted_car_shell","floor")
    region=next((name for name in preferred if name in masks and masks[name].any()),"full")
    y,x=np.nonzero(masks[region])
    bounds=(max(0,int(x.min())-12),max(0,int(y.min())-12),
            min(err.shape[1],int(x.max())+13),min(err.shape[0],int(y.max())+13))
    x0,y0,x1,y1=bounds
    cut=np.s_[y0:y1,x0:x1]
    region_white=exposure(fields["ref_high"][cut],.995)
    region_error=exposure(abs(err[cut].sum(-1)),.995)
    def zoom(im):
        return np.asarray(Image.fromarray(im).resize((im.shape[1]*3,im.shape[0]*3),Image.Resampling.NEAREST))
    draw_grid(out/f"{t}_detail.png",f"HIGH detail · {region.replace('_',' ')}",
              "Crop from the same buffers. Physical and native HIGH share a local exposure.",
              [("Physical HIGH",zoom(rgb(fields["ref_high"][cut],region_white))),
               ("Native HIGH",zoom(rgb(fields["oracle_high"][cut],region_white))),
               ("Signed HIGH residual",zoom(signed(err[cut],region_error)))])
    return dict(total_white=tot,high_white=hi,signed_sum_limit=error_scale,uncertainty_white=noise_scale,
                detail_region=region,crop_xyxy=bounds,crop_high_white=region_white,crop_signed_limit=region_error)


STYLE="""
@page {size:A4; margin:12mm 13mm}
*{box-sizing:border-box}
body{font:15px/1.45 'Segoe UI',sans-serif;color:#172b39;max-width:970px;margin:auto;padding:24px}
h1{font-size:30px;letter-spacing:-.5px;line-height:1.12;margin:4px 0 8px}
h2{font-size:19px;margin:15px 0 6px}
p{margin:0 0 8px}
.eyebrow{font-size:12px;color:#496377;letter-spacing:.04em}
.lead{border-left:4px solid #39748a;padding:8px 12px;background:#edf4f7;margin:13px 0}
figure{margin:10px 0;break-inside:avoid}
img{display:block;width:100%;height:auto}
figcaption,.small{font-size:12px;color:#345366;margin:4px 0}
table{width:100%;border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums;margin:6px 0}
td,th{padding:4px;text-align:right;border-bottom:1px solid #d8e3e8}
td:first-child,th:first-child{text-align:left}thead{background:#edf4f7}
a{color:#155575}
@media print{body{padding:0;max-width:none;-webkit-print-color-adjust:exact;print-color-adjust:exact}
section+section{break-before:page}}
"""


def table(record):
    rows=[]
    for key,r in record["regions"].items():
        if key not in ("full","painted_car_shell","wheel_rims","tyres","floor","rear_diffuser_exhaust","fender_parent_16682"):
            continue
        for scale in ("1","4","16") if key in ("full","fender_parent_16682") else ("16",):
            v=r[scale]
            if "relative_l1" not in v:
                continue
            verdict="Residual supported" if v["supported_residual"] else ("Qualified precision" if v["qualified"] else "Unresolved precision")
            rows.append(
                f"<tr><td>{html.escape(key.replace('_',' '))}</td><td>{scale}×{scale}</td>"
                f"<td>{v['relative_l1']:.3f}</td><td>{v['signed_bias']:+.1%}</td>"
                f"<td>{v['reference_se']:.1%}</td><td>{v['table_se']:.1%}</td>"
                f"<td>{v['readout_se']:.1%}</td><td>{verdict}</td></tr>")
    return ("<table><thead><tr><th>Region</th><th>Scale</th><th>Rel L1</th><th>Bias</th>"
            "<th>Ref SE</th><th>Table SE</th><th>Readout SE</th><th>Precision / residual</th></tr></thead><tbody>"
            +"".join(rows)+"</tbody></table>")


def build(root,out):
    owner=read(root/"owner.json")
    qual=read(root/"qualification.json")
    scene=read(root/"owner_scene_validation.json")
    summary=[]
    pages=[]
    scales={}
    cases=(("original","Original BMW27"),("opaque","Opaque-only BMW27"))
    for tag in ("cam00","cam02","cam03"):
        ready=[arrays(root/variant/tag/"maps.npz") for variant,_ in cases]
        tot=max(exposure(item["ref_total"],.995) for item in ready)
        hi=max(exposure(item["ref_high"],.995) for item in ready)
        for variant,title in cases:
            metrics=read(root/variant/tag/"metrics.json")
            audited=read(root/variant/tag/"exploratory_regions.json")
            assert audited["primary_metrics_reproduced"]
            metrics["regions"].update({k:v for k,v in audited["regions"].items() if k not in metrics["regions"]})
            scales[f"{variant}_{tag}"]=camera_plates(root,out,variant,tag,tot,hi)
            summary.append((variant,tag,metrics))
            label_=tag.replace("cam","Cam ")
            spe=metrics["ladder"][-1]["spp_per_replica"]
            figure=f"{variant}_{tag}"
            if variant=="original":
                context="The original scene retains transmissive parts. Results describe the historical restricted integral."
            else:
                context="The opaque-only scene uses the same camera, emitter, native partition rule and directional bins."
            pages.append(f"""<section><p class="eyebrow">WL118K · {title}</p><h1>{label_}</h1>
<p>{context} The physical reference uses four independent {spe:,}-spp streams.</p>
<figure><img src="{figure}_match.png" alt="Reference and native TOTAL and HIGH with error maps"></figure>
<figure><img src="{figure}_uncertainty.png" alt="Reference, table and readout uncertainty and event components"></figure>
<p class="small">Absolute and signed errors share scale within this panel. Regions and scales use linear HDR values.</p>
</section><section><p class="eyebrow">WL118K · {title} · {label_}</p><h1>Fidelity and uncertainty by region</h1>
{table(metrics)}
<figure><img src="{figure}_detail.png" alt="Matched local physical HIGH, native HIGH and signed residual"></figure>
<p class="small">SE denotes a spatial L1 norm of the standard-error map divided by reference RGB energy. The decision also
uses crossed independent residual products, half-stream energy balance and interaction variance. Exploratory material
masks use explicit shape IDs and camera rays. The primary metrics reproduce from every saved raw replica.</p>
<p class="small"><a href="{variant}/{tag}/metrics.json">Frozen metrics and raw hashes</a> ·
<a href="{variant}/{tag}/exploratory_regions.json">Exact shape masks and exploratory measurements</a></p>
</section>""")
    info=qual["tests"]
    old=owner["cameras"]["cam02"]["metrics"]
    supported=[f"Cam {tag[-2:]} at {scale}×{scale}" for v,tag,m in summary if v=="opaque"
               for scale,row in m["regions"]["full"].items() if row.get("supported_residual")]
    final=("A repeatable native HIGH residual clears the declared uncertainty rule on "+", ".join(supported)+"."
           if supported else "The full opaque views did not clear the declared residual criterion.")
    top=f"""<section><p class="eyebrow">ReST-GI · ECRO · LabServer69</p>
<h1>Camera Balance MIS and opaque BMW27 fidelity</h1>
<p class="lead">{final} The report preserves the different transport problems in the original and opaque scenes.</p>
<h2>Camera estimator qualification</h2>
<p>The diffuse reference was {info['diffuse']['mean']['balance']:.6f} with Balance MIS and
{info['diffuse']['analytic']:.6f} by independent solid-angle quadrature. The narrow glossy test compared Balance
MIS with independently sampled NEE and BSDF-only estimators. Directly visible emission, blocked emitters, reciprocal
PDF measures, strategy accounting and event assignment passed.</p>
<h2>Independent uncertainty</h2>
<p>Four physical camera streams estimate reference uncertainty. Four native table replicas crossed with four independent
camera streams distinguish table estimation and camera readout. Aggregated 4×4 and 16×16 regions preserve signed
differences before taking absolute error. The architecture assessment uses the opaque-scene contract.</p>
<h2>Opaque-only comparison</h2>
<p>{len(scene['removed'])} material-assigned meshes with transmissive BSDFs were removed. The experiment retains the opaque
reflectors, car, tyres, rims, floor and emitter. Shapes {scene['original_shape_count']}→{scene['opaque_shape_count']},
native patches {scene['original_patches']:,}→{scene['opaque_patches']:,}. No remaining material was retuned.</p>
<h2>Historical Cam 02</h2>
<p>Against the old NEE reference, the owner-operated run changed HIGH relative L1
from {old['nee_rel_l1']:.3f} to {old['mis_rel_l1']:.3f}. The old reference halves differed by
{old['ref_half_rel_l1']:.3f}; the MIS table halves differed by {old['mis_table_half_rel_l1']:.3f}.
The two halves shared camera readout draws.</p>
<figure><img src="owner_cam02.png" alt="Owner historical physical HIGH and old and MIS native HIGH at Cam02"></figure></section>
<section><p class="eyebrow">LabServer69 · Owner-prepared assets</p><h1>Opaque-scene visual sanity check</h1>
<figure><img src="owner_scene_pair.png" alt="Owner renders of original BMW27 and the opaque-only variant"></figure>
<p>The owner assets preserve all retained XML elements and every retained mesh byte. The headlight covers and windows
are absent in the opaque scene. The emitter, opaque reflectors, wheel assemblies, paint and floor retain their original
assignments and geometry. The render streams for the fidelity study both use the authenticated export cameras.</p>
<p class="small">Owner 16-spp sanity renders provide geometry context. The six independent fidelity comparisons below use
the separately rendered matched 640×360 data and their own stated HDR exposures.</p>
<p class="small"><a href="owner_scene_validation.json">Scene and asset audit</a> ·
<a href="qualification.json">Camera estimator checks</a> ·
<a href="resource_and_provenance.json">Timing, seeds and reproduction</a></p></section>"""
    old_images=[("NEE physical reference","01_reference_high.png"),("NEE native HIGH","02_nee_high.png"),("Balance MIS native HIGH","03_mis_high.png")]
    draw_grid(out/"owner_cam02.png","Owner-operated original BMW27 · Cam 02",
              "Archived panel. Both native estimates are shown against the same retained NEE reference.",
              [(name,np.asarray(Image.open(root/"owner_visual"/p).convert("RGB"))) for name,p in old_images])
    owner_scenes=(
        ("Original owner asset","scene_v2_original_check16spp.png"),
        ("Opaque-only owner asset","scene_v2_noglass_check16spp.png"),
    )
    draw_grid(out/"owner_scene_pair.png","Original and opaque variant",
              "Owner scene sanity images. Use the matched fidelity pages for radiometric comparisons.",
              [(name,np.asarray(Image.open(root/"owner_visual"/p).convert("RGB"))) for name,p in owner_scenes],
              columns=2,tile=(585,360))
    document=f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL118K visual evaluation</title>
<style>{STYLE}</style></head><body>{top}{''.join(pages)}</body></html>"""
    (out/"index.html").write_text(document,encoding="utf-8",newline="\n")
    (out/"visual_scales.json").write_text(json.dumps(scales,indent=2)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--browser",type=Path,required=True)
    a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    build(a.raw.resolve(),a.out.resolve())
    print_pdf(a.out.resolve(),a.browser)
