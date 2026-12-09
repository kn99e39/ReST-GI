"""Visual-first WL118H review, printed directly from its HTML."""

import argparse
import csv
import html
import json
import shutil
import sys
from pathlib import Path

from analyze118h import HERE, T
from visual118h import figures

sys.path.insert(0,str(HERE.parent/"ecro_high118f"))
from review118f import print_pdf, write_json


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def tab(head,rows):
    txt = lambda col:[html.escape(str(x)) for x in col]
    a = "".join(f"<th>{x}</th>" for x in txt(head))
    b = "".join("<tr>"+"".join(f"<td>{x}</td>" for x in txt(row))+"</tr>" for row in rows)
    return f"<table><thead><tr>{a}</tr></thead><tbody>{b}</tbody></table>"


def figure(name, caption):
    return (f'<figure><a href="{name}"><img src="{name}" alt="{html.escape(caption)}"></a>'
            f'<figcaption>{html.escape(caption)}</figcaption></figure>')


def write_html(out, p, n, visual, pdf):
    def stat(mask, key):
        return [f"{p['strata'][mask][x][key]['rms']:.3f}" for x in ("parent","projected","volume")]
    precision = lambda q: (f"{q['rms']:.3f}", f"{q['bias']:.2%}", f"{q['prediction_noise']:.2%}")
    metric = tab(("BMW27 point light","Parent","8×8","4×4×4"),[
        ("Principal vs bin",*stat("principal","Qbin")),("Principal vs live",*stat("principal","Qexact")),
        ("Separated pairs vs bin",*stat("separated","Qbin")),
        ("No observed collision vs bin",*stat("no_collision","Qbin")),
        ("Other headlight vs bin",*stat("other_headlight","Qbin"))])
    native = tab(("Native light 8×8 estimate","Qbin RMS","Bias","RMS estimator noise"),[
        ("Archived WL118G, precision limited",*precision(n["archived"]["Qbin"])),
        ("New address bank half A",*precision(n["half0_qbin"])),
        ("New address bank half B",*precision(n["half1_qbin"])),
        ("Combined with all original samples",*precision(n["combined"]["Qbin"]))])
    pdf_url = '<p class="screen"><a href="index.pdf">Download the PDF</a></p>' if pdf else ""
    links = "\n".join(f'<li><a href="{s}">{s}</a></li>' for s in ("decision.json","point_analysis.json","native_analysis.json",
        "point_witnesses.npz","native_witnesses.npz","native_path_audit.json","visual_review.json","contract.json",
        "resource_and_provenance.json","authentication.json","manifest.json"))
    frames = {s:figure(s,c) for s,c in [
        ("bmw_point_projections.png","Direct surface-area projections sampled on the same frozen diagnostic cohort. "
         "The muted historical frame locates the queries. Only the marked pixels carry WL118H measurements."),
        ("bmw_collision_and_residual.png","Collision-separated samples are marked at the same actual camera pixels. "
         "A material bin error persists where many layer pairs separate. The tables include all four independent views."),
        ("native_peak_path.png","The concentrated response is physically plausible under the native Beckmann BSDF. "
         "The original proposal remains in the mixture. The new proposals did not reach its extreme value."),
        ("bmw_historical_components.png","Density and structure are visible in the actual historical headlight crop. "
         "LOW is shown separately from HIGH. The display comes from the WL118E raw frames."),
        ("bmw_historical_high.png","The HIGH-only exposure makes the missing reflected structure and its spatial extent "
         "visible in the historical native and 2×2 oracles. Both residuals use the same display scale."),
        ("planar_historical_components.png","WL93E retained textured checker. The .01 GGX physical E2 has clearly defined "
         "edges. The later-event images lack independent HIGH qualification. Frozen ECRO is the S1 historical arm.")
    ]}
    bmw = visual["historical_bmw"]["rgb_shares"]["physical"]
    planar = visual["historical_planar"]["regions"]
    sheet = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>WL118H · Surface disambiguation and HIGH fidelity</title>
<style>
body{{max-width:1110px;margin:38px auto;padding:0 20px;font:16px/1.45 system-ui,sans-serif;color:#172b39;background:#fafbfc}}
h1,h2{{line-height:1.2}} a{{color:#125681}} figure{{margin:12px 0 20px}} img{{display:block;width:100%;height:auto}}
figcaption{{color:#435f70;margin-top:4px}} table{{border-collapse:collapse;width:100%}} th,td{{text-align:left;padding:7px;border-bottom:1px solid #d4dce1}}
th{{background:#e7eff2}}
@page{{size:A4;margin:11mm 14mm;@bottom-right{{content:counter(page) " / " counter(pages);font:9pt system-ui,sans-serif;color:#435f70}}}}
@media print{{html{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}body{{margin:0;padding:0;max-width:none;background:white;font-size:10pt;line-height:1.35}}
h1{{font-size:21pt;margin:0 0 8pt}}h2{{font-size:14pt;margin:10pt 0 6pt;break-after:avoid}}p{{margin:0 0 7pt}}
.page{{break-before:page}}.page h2:first-child{{margin-top:0}}.screen{{display:none}}
figure{{margin:6pt 0 10pt;break-inside:avoid}}figcaption{{font-size:9pt}}th,td{{padding:4pt}}table{{font-size:8.5pt}}
ul{{columns:2;padding-left:17pt}}}}
</style>
<h1>WL118H · Surface disambiguation and HIGH fidelity</h1>{pdf_url}
<p>The 4×4×4 layout separated 282 of 301 known reflector pairs at 84.8% of the 8×8 state cost on the surveyed parents.
Qualified point-source Qbin RMS improved by only 1.7%, below the frozen 25% stop criterion.</p>
{frames["bmw_point_projections.png"]}
{frames["bmw_collision_and_residual.png"]}
{metric}
<section class="page">
<h2>Native-light precision at the variance-dominant address</h2>
{frames["native_peak_path.png"]}
{native}
<p>Adding 131,072 proposals to native parent 19251, bin 53 qualified the unchanged 8×8 estimate under the frozen
15% limit. No other address was resampled. The qualified native bin residual of 0.703 remains large.
This precision result concerns the 8×8 control.</p>
<h2>Independent angular limitation</h2>
<p>On the same point-source principal-reflector positions, exact bin averaging differs from exact live directions
by 0.346 relative RMS. This is distinct from the spatial residual. Candidate, full-frame qualification, rigid edit
and learning stages were ineligible after the point-source mechanism result.</p>
</section>
<section class="page">
<h2>Historical BMW27 component ownership</h2>
{frames["bmw_historical_components.png"]}
<p>Physical RGB energy share in this crop is {bmw[0]:.1%} E1, {bmw[1]:.1%} E2 and {bmw[2]:.1%} HIGH.
The physical HIGH column contains concentrated headlight structure even though E1 supplies most of the crop's RGB energy.</p>
{frames["bmw_historical_high.png"]}
</section>
<section class="page">
<h2>Historical planar checker reflection</h2>
{frames["planar_historical_components.png"]}
<p>On the archived reflection ROI, G010 E2 carries {planar["G010"]["rgb_shares"][1]:.1%} of physical RGB energy.
Its physical checker contrast is {planar["G010"]["physical_E2_checker_contrast"]:.3f}, versus
{planar["S1"]["physical_E2_checker_contrast"]:.3f} for the original S1 reference. This comparison uses the uniform
reference for each material. E2's structural qualification and HIGH's independent precision are separate.</p>
<h2>Evidence</h2><ul>{links}</ul>
<p><a href="../../docs/worklogs/118H_WORKLOG_SURFACE_ADDRESS_DISAMBIGUATION.md">Worklog and verdicts</a> ·
<a href="../118G/index.html">Historical WL118G review</a></p>
</section></html>
"""
    (out/"index.html").write_text(sheet,encoding="utf-8",newline="\n")


def provenance(raw):
    logs = {f.name:[int(r[1]) for r in csv.reader(f.open(newline=""))] for f in (raw/"logs").glob("gpu_*.csv")}
    return dict(host="LabServer69", model="RTX 3090 24 GiB", driver="550.54.15", protocol="20a57872",
                point="cd2e5d58", native="d1e1c45b", chain="6b3da65b", contract="ddf50d4d",
                raw_remote="LabServer69:~/rest_high118h", status_chain=(raw/"status_chain").read_text().strip(),
                raw_sha256={p.relative_to(raw).as_posix():T.digest(p) for p in sorted(raw.rglob("*"))
                            if p.is_file() and p.suffix in {".npz",".log",".json",".csv"}},
                gpu_5s={k:dict(samples=len(v),peak_used_mib=max(v)) for k,v in logs.items() if v})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("raw",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--pdf-browser",type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    p,n = (read(a.raw/f"{stage}_analysis.json") for stage in ("point","native"))
    assert p["primary_qualified"] and not p["mechanism_gate"] and n["native_precision_gate"]
    write_json(a.out/"decision.json",dict(disposition="STOP_STAGE_A_INSUFFICIENT_POINT_GAIN",
        stage_point="QUALIFIED_NEGATIVE",native_precision="QUALIFIED_ARCHIVED_8x8_CONTROL",
        stages=dict(A1="COMPLETE",A2="COMPLETE",A3="COMPLETE",B="NOT_RUN",C="NOT_RUN",D="NOT_RUN")))
    for n_ in ("point_analysis.json","native_analysis.json","point_witnesses.npz","native_witnesses.npz","contract.json"):
        shutil.copyfile(a.raw/n_,a.out/n_)
    shutil.copyfile(a.raw/"native/audit.json",a.out/"native_path_audit.json")
    shutil.copyfile(a.raw.parent/"authentication.json",a.out/"authentication.json")
    visual = figures(a.raw,a.out)
    write_json(a.out/"visual_review.json",visual)
    write_json(a.out/"resource_and_provenance.json",provenance(a.raw))
    write_html(a.out,p,n,visual,a.pdf_browser is not None or (a.out/"index.pdf").exists())
    if a.pdf_browser is not None:
        print_pdf(a.out,a.pdf_browser.resolve())
    write_json(a.out/"manifest.json",dict(
        files_sha256={f.name:T.digest(f) for f in sorted(a.out.glob("*"))
                      if f.is_file() and f.name not in {".gitattributes","manifest.json"}},
        protocol_sha256=T.digest(HERE/"protocol/stage_a.json")))
