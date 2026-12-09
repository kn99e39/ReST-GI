"""Render the WL118G reviewer HTML and optional PDF from experiment checkpoints."""

import argparse
import csv
import html
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from analyze118g import PREV, ROOT, digest
from diagnose118g import pack
from geometry118g import REGIONS
from visual118g import render_visuals

sys.path.insert(0, str(ROOT / "experiments/ecro_high118f"))
from review118f import print_pdf, write_json


def num(x, style=".3f"):
    return "—" if x is None else format(x, style)


def tab(headers, rows):
    header = "".join(f"<th>{html.escape(c)}</th>" for c in headers)
    body = "\n".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="table"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def figure(name, text):
    return (f'<figure><a href="{name}"><img src="{name}" alt="{html.escape(text)}"></a>'
            f'<figcaption>{html.escape(text)}</figcaption></figure>')


def summarize(report):
    source_names = ("Native", "Point")
    rows = []
    collision = []
    matched = []
    compare = []
    for scene in REGIONS:
        for source, light in report[scene]["sources"].items():
            source_name = source_names[int(source)]
            for region in REGIONS[scene]:
                v = light["cases"][f"evaluation/{region}"]
                c = v["collision"]
                status = all(v["bin"][k].get("precision") for k in ("R", "DA", "D"))
                rows.append((scene.upper(), region.replace("_", " "), source_name, f"{v['coverage']:.1%}",
                    *(num(v["bin"][k].get("rms")) for k in ("R", "DA", "D")),
                    num(v["live"]["D"].get("rms")), "Qualified" if status else "Limited"))
                if scene == "bmw":
                    endpoint_noise = c["contrast"]["endpoint_noise"]
                    highest_noise = max(endpoint_noise) if all(x is not None for x in endpoint_noise) else None
                    collision.append((region.replace("_", " "), source_name, f"{c['n']} / {v['support_states']}",
                        num(c["energy_share"], ".1%"), num(c["squared_residual_share"], ".1%"),
                        num(c["contrast"]["rms"]), num(highest_noise, ".1%"), c["disconnected"]))
                if scene == "bmw" and region == "principal":
                    m = v["matched_components"]
                    h = v["historical_overlap"]
                    matched.append((source_name, num(m["normalization"]["rms"]), num(m["reverse_hit"]["rms"]),
                                    num(h["historical_8x8"].get("rms")), num(h["R"].get("rms")), num(h["D"].get("rms")),
                                    num(v["bin_vs_live"].get("rms"))))
                comp = report.get("A3", {}).get(scene, {}).get("sources", {}).get(source, {}).get(region)
                if comp:
                    e = comp["measures"]
                    compare.append((scene.upper(), region.replace("_", " "), source_name, num(comp["coverage"], ".1%"),
                                    num(e["AABB_8x8"]["bin"].get("rms")), num(e["AABB_4x4x4"]["bin"].get("rms")),
                                    num(e["AABB_4x4x4"]["live"].get("rms")), num(e["AABB_4x4x4"]["bin"].get("bias"), ".1%")))
    return rows, collision, matched, compare


def write_html(out, report, decision, render_pdf):
    rows, collisions, matched, compare = summarize(report)
    a3 = tab(("Scene", "Region", "Source", "Coverage", "8×8 bin", "4³ bin", "4³ live", "4³ bin bias"), compare) if compare else "<p>A3 was ineligible under the frozen address-attribution gate.</p>"
    evidence = ["analysis.json", "analysis_tier0.json", "decision.json", "resource_and_provenance.json", "contract.json",
                "grouping.json", "paired_witnesses.npz", "visual_review.json", "authentication.json"]
    if (out / "address_replay.json").is_file():
        evidence.append("address_replay.json")
    evidence.append("manifest.json")
    links = "".join(f'<li><a href="{n}">{n}</a></li>' for n in evidence)
    pdf_link = '<p class="screen"><a href="index.pdf">Download the PDF version</a></p>' if render_pdf else ""
    context = figure("bmw_render_context.png",
        "Historical WL118E camera renders locate the selected headlight crops and show the original HIGH deficit. "
        "The left column includes LOW for scene orientation. The other columns display only HIGH events 3–96.")
    point = figure("bmw_projection_point.png",
        "WL118G point light. The physical bin-mean samples still contain bright regions that both projections suppress. "
        "The concentration and sign of the remaining error are visible in the right column.")
    native = figure("bmw_projection_native.png",
        "WL118G native light. The same camera poses and sample pixels support a visual comparison. Absolute projection "
        "estimates remain precision-limited under this light.")
    controls = figure("lr3_sharp_controls.png",
        "The LR3 sofa and floor samples provide a diffuse comparison. On the sharp panel, compare the live-direction "
        "and bin-mean columns before comparing the bin mean with the projection. LR3 and sharp use separate exposures.")
    mesh = figure("bmw_surface_collisions.png",
        "Selected point-source witnesses at identical projected coordinates and native angular bins. The left image "
        "locates the camera pixel in WL118E, the center shows a section of the original reflector mesh, and the right "
        "shows the two measured HIGH suffix responses with shared swatch exposure within each pair. The two examples are "
        "illustrative. The table below covers the evaluation population.")
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WL118G · Surface addressing and projection</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;margin:44px auto;padding:0 20px;max-width:1120px;color:#18242e;background:#fafbfc}}
h1,h2{{line-height:1.2}} a{{color:#125681}} .table{{overflow:auto}} table{{border-collapse:collapse;width:100%}}
th,td{{text-align:left;padding:8px;border-bottom:1px solid #d4dbe1}} th{{background:#eaf1f4}} h3{{margin-bottom:5px}}
figure{{margin:15px 0 24px}} figure img{{display:block;width:100%;height:auto}}
figcaption{{color:#405563;margin-top:6px}}
@page{{size:A4;margin:12mm 14mm;@bottom-right{{content:counter(page) " / " counter(pages);font:9pt system-ui,sans-serif;color:#405563}}}}
@media print{{html{{print-color-adjust:exact;-webkit-print-color-adjust:exact}} body{{margin:0;padding:0;max-width:none;background:white;font-size:10pt;line-height:1.4}}
h1{{font-size:21pt;margin:0 0 9pt}} h2{{font-size:14pt;margin:10pt 0 6pt;break-after:avoid}}
p{{margin:0 0 7pt}} .screen{{display:none}} .table{{overflow:visible}} table{{font-size:8.5pt}}
th,td{{padding:4pt}} tr{{break-inside:avoid}} .page{{break-before:page}} ul{{columns:2}}
figure{{margin:6pt 0 10pt;break-inside:avoid}} figcaption{{font-size:9pt;margin-top:3pt}}
.page > h2:first-child{{margin-top:0}}
}}
</style>
<h1>WL118G · Surface addressing and projection</h1>{pdf_link}
<p>{html.escape(decision["review_summary"])}</p>
<h2>Where the HIGH response is lost</h2>
{context}
{point}
<p>Outlined squares are enlarged markers for the actual sampled camera pixels. Values from multiple sampled paths at
a pixel are averaged. The muted background is a historical render for orientation. The experiment measured HIGH only
inside the marked samples.</p>
<section class="page">
<h2>Native lighting and physical controls</h2>
{native}
{controls}
<p>Blue indicates less RGB energy than the bin mean and orange indicates more. Color scales are shared across arms
within each light or control. Unmarked sharp-panel pixels use a neutral background.</p>
</section>
<section class="page">
<h2>Verified 2D surface collisions</h2>
{mesh}
<p>Each witness has the same projected coordinates, native parent and angular bin at two different physical points.
The paired response estimate qualifies when both endpoint noise estimates are at most 15%.</p>
{tab(("Region", "Source", "Pairs", "Energy share", "D residual share", "Pair RMS", "Max. noise", "Locally disconnected"), collisions)}
<h2>Matched maximum coefficient budget</h2>
{a3}
<h2>Evidence</h2><ul>{links}</ul>
<p><a href="../../docs/worklogs/118G_WORKLOG_SURFACE_AWARE_HIGH_AND_PROJECTION.md">Worklog and verdicts</a> ·
<a href="../118F/index.html">Historical WL118F review</a></p>
</section>
<section class="page">
<h2>Independent evaluation</h2>
<p>All projections below use the same native angular bins. R is the accepted reverse-probe mean, DA is the direct response on the same accepted draws, and D is direct on the full area × solid-angle measure. The R, DA and D columns use the exact-position bin mean as target. The live column uses the actual camera direction as target.</p>
{tab(("Scene", "Region", "Source", "Coverage", "R", "DA", "D", "D live", "Bin precision"), rows)}
<p>RMS uses independent replica cross-products. A displayed zero can be a negative squared estimate within sampling noise. The signed estimates are retained in the analysis JSON.</p>
<h2>Principal-reflector projection components</h2>
<p>All values are relative RMS. DA − D isolates acceptance and normalization. R − DA isolates the reverse interaction. The next three columns use the historical WL118F support cohort. The matched native R and D estimates remain precision-limited. The final column compares the exact-position bin mean with the live direction over the full new support.</p>
{tab(("Source", "DA − D", "R − DA", "WL118F 8×8", "R matched", "D matched", "Bin vs live"), matched)}
</section></html>
"""
    (out / "index.html").write_text(page, encoding="utf-8", newline="\n")


def export_witnesses(raw, out, tiers, three_d):
    evidence = {}
    for scene in REGIONS:
        tier = tiers[scene]
        base = raw / scene
        keys = pack(base / "query_index.npz")["index"]
        geometry = pack(base / "geometry.npz")
        original = pack(PREV / scene / "queries.npz")
        for k in ("pixel", "view", "slot", "position", "region", "throughput", "population_weight"):
            evidence[f"{scene}_{k}"] = original[k][keys]
        for k in ("row", "depth", "normal_angle", "disconnected", "alt_prim", "component_count", "obs_prim",
                  "obs_obj", "obs_uv"):
            evidence[f"{scene}_{k}"] = geometry[k]
        for light in range(2):
            tag = f"{scene}_source{light}"
            samples = [pack(base / f"tier{tier}_source{light}_replica{j}.npz") for j in range(4)]
            ref = [pack(PREV / scene / f"tier1_source{light}_replica{j}.npz")["ref"][:, keys] for j in range(4)]
            evidence[f"{tag}_refs_before_throughput"] = np.stack(ref).astype(np.float32)
            for k in ("value", "metrics", "endpoints", "pair_stats"):
                evidence[f"{tag}_{k}"] = np.stack([s[k] for s in samples]).astype(np.float32)
            evidence[f"{tag}_pairs"] = samples[0]["pairs"]
            vpath = raw / f"{scene}_3d"
            if three_d and vpath.is_dir():
                evidence[f"{scene}_3d_row"] = pack(vpath / "geometry.npz")["row"]
                evidence[f"{tag}_3d_values"] = np.stack([
                    pack(vpath / f"tier{tier}_source{light}_replica{j}.npz")["value"][0] for j in range(4)]).astype(np.float32)
    np.savez_compressed(out / "paired_witnesses.npz", **evidence)


def provenance(raw, out):
    with (raw / "logs/gpu.csv").open(newline="") as stream:
        gpu = list(csv.reader(stream))
    traces = [p for p in raw.rglob("*") if p.is_file() and p.suffix in {".log", ".npz", ".json"}]
    statements = {p.name: p.read_text().strip() for p in raw.glob("status*") if p.is_file()}
    write_json(out / "resource_and_provenance.json", dict(
        freeze="8a8921c3", execution="be464eef", a0_execution_fixes=["86e7c79f", "85ab42f8", "73c9dc07"],
        replica_scheduling=["19202ade", "0fda9e59"], failed_materialization_check="450322df",
        equivalent_pcg_stream_grouping="50fa8d0a", outlying_address_replay="933f5e2e",
        host="LabServer69", gpu="NVIDIA GeForce RTX 3090", peak_gpu_sampled_mib=max(int(x[1]) for x in gpu),
        gpu_samples=len(gpu), sampling_interval_s=5, statements=statements,
        raw_root="LabServer69:~/rest_high118g/results", local_root="results/ecro_high118g/raw69",
        input_hashes={s: json.loads((raw / s / "identity.json").read_text()) for s in REGIONS},
        raw_sha256={p.relative_to(raw).as_posix(): digest(p) for p in sorted(traces)}))
    shutil.copyfile(raw / "logs/gpu.csv", out / "gpu_samples.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tier", type=int, choices=(0, 1), default=0)
    parser.add_argument("--pdf-browser", type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    names = ["contract", "authentication", "decision", "grouping"]
    if (a.raw / "address_replay.json").is_file():
        names.append("address_replay")
    for name in names:
        write_json(a.out / f"{name}.json", json.loads((a.raw / f"{name}.json").read_text(encoding="utf-8")))
    report = json.loads((a.raw / f"tier{a.tier}_analysis.json").read_text(encoding="utf-8"))
    decision = json.loads((a.raw / "decision.json").read_text(encoding="utf-8"))
    write_json(a.out / "analysis.json", report)
    write_json(a.out / "analysis_tier0.json", json.loads((a.raw / "tier0_analysis.json").read_text(encoding="utf-8")))
    export_witnesses(a.raw, a.out, report["tier_by_scene"], "A3" in report)
    provenance(a.raw, a.out)
    write_json(a.out / "visual_review.json", render_visuals(a.raw, a.out, a.out / "paired_witnesses.npz"))
    write_html(a.out, report, decision, a.pdf_browser is not None or (a.out / "index.pdf").is_file())
    if a.pdf_browser is not None:
        print_pdf(a.out, a.pdf_browser.resolve())
    write_json(a.out / "manifest.json", dict(
        files_sha256={p.name: digest(p) for p in sorted(a.out.iterdir()) if p.is_file() and p.name not in {".gitattributes", "manifest.json"}},
        protocol_sha256=digest(Path(__file__).parent / "protocol/stage_a.json")))
