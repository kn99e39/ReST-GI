"""Build the WL118F reviewer bundle from verified LabServer69 checkpoints."""

import argparse
import csv
import hashlib
import html
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from analyze118f import load_case


RETAINED = ("authentication.json", "contract.json", "retained_analysis.json", "tier0_analysis.json",
            "tier1_analysis.json")
SCENES = ("bmw", "lr3", "sharp")
ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def load_buffers(raw):
    buffers = {}
    for scene in SCENES:
        for source in range(2):
            meta, q, support, reference, level, _, _, _ = load_case(raw / scene, 1, source)
            for k, v in q.items():
                buffers[f"{scene}_{k}"] = v
            tag = f"{scene}_source{source}"
            buffers[f"{tag}_conditional"] = reference.astype(np.float32)
            buffers[f"{tag}_projection"] = np.stack(list(level.values()), axis=1).astype(np.float32)
            buffers[f"{scene}_supported"] = support
            buffers[f"{scene}_identities"] = np.array(json.dumps(meta))
    return buffers


def witness_image(buffers, scene, region, source, out):
    meta = json.loads(str(buffers[f"{scene}_identities"]))
    view_ids = [v for v, (split, _, _) in enumerate(meta["views"]) if split == "evaluation"]
    name = "BMW27 principal reflector" if scene == "bmw" else "Sharp panel analogue"
    title = f"{name}  /  {'Native source' if source == 0 else 'Diagnostic point source'}"
    ref = buffers[f"{scene}_source{source}_conditional"].mean(0)
    proj = buffers[f"{scene}_source{source}_projection"].mean(0)
    full_region = buffers[f"{scene}_region"] == meta["regions"].index(region)
    visible = full_region & np.isin(buffers[f"{scene}_view"], view_ids) & buffers[f"{scene}_supported"]
    scale = max(np.percentile(ref[0, visible].max(axis=-1), 98), 1e-15)
    labels = ("Live direction", "Native-bin mean", "1 x 1", "2 x 2", "8 x 8")
    images = (ref[0], ref[1], proj[0], proj[1], proj[3])
    w, h, margin = 240, 135, 16
    canvas = Image.new("RGB", (margin * 2 + len(images) * (w + 6), 117 + len(view_ids) * (h + 27)), "#121820")
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 12), title, font=ImageFont.load_default(size=25), fill="#f5f5f5")
    draw.text((margin, 46), "Sampled event-2 queries  |  HIGH events 3-96  |  Tier 1, four independent replicas",
              font=ImageFont.load_default(size=16), fill="#b6c5cb")
    for j, label in enumerate(labels):
        draw.text((margin + j * (w + 6), 78), label, font=ImageFont.load_default(size=16), fill="#f5f5f5")
    for i, view in enumerate(view_ids):
        chosen = visible & (buffers[f"{scene}_view"] == view)
        pixels = buffers[f"{scene}_pixel"][chosen].astype(np.int64)
        y, x = np.divmod(pixels, 160)
        crop_w = max(64, int(np.ceil(max(np.ptp(x) + 12, (np.ptp(y) + 12) * 16 / 9) / 16)) * 16)
        crop_w = min(crop_w, 160)
        crop_h = crop_w * 9 // 16
        x0 = int(np.clip((x.min() + x.max() - crop_w) // 2, 0, 160 - crop_w))
        y0 = int(np.clip((y.min() + y.max() - crop_h) // 2, 0, 90 - crop_h))
        row = 103 + i * (h + 27)
        for j, data in enumerate(images):
            total = np.zeros((160 * 90, 3))
            np.add.at(total, pixels, data[chosen])
            n = np.bincount(pixels, minlength=len(total))
            hit = n > 0
            rgb = np.full_like(total, [30., 38., 49.])
            value = total[hit] / n[hit, None]
            value = np.arcsinh(20 * value / scale) / np.arcsinh(20)
            rgb[hit] = 255 * np.clip(value, 0, 1)
            tile = Image.fromarray(rgb.reshape(90, 160, 3).astype(np.uint8))
            tile = tile.crop((x0, y0, x0 + crop_w, y0 + crop_h))
            canvas.paste(tile.resize((w, h), Image.Resampling.NEAREST), (margin + j * (w + 6), row))
        label = meta["views"][view][1]
        draw.text((margin, row + h + 2), f"Yaw {label:+} deg  |  {chosen.sum()} states on {len(np.unique(pixels))} sampled pixels",
                  font=ImageFont.load_default(size=15), fill="#aebbc4")
    canvas.save(out)


def metric_rows(report):
    for scene in SCENES:
        for source, result in report[scene].items():
            for name, v in result["stages"]["evaluation"].items():
                level = v["levels"]["8"]["exact"]
                cover = v["energy_coverage"] or 0
                status = "Qualified" if cover >= .70 and level.get("precision") else "Limited"
                yield (scene.upper(), source, name.replace("_", " "), f"{cover:.1%}",
                       f"{v['covered_states']} / {v['total_states']}", display(v["levels"]["1"]["exact"], "rms"),
                       display(level, "rms"), display(level, "bias"), status)


def display(record, key):
    value = record.get(key)
    return "—" if value is None else f"{value:.1%}" if key == "bias" else f"{value:.3f}"


def index(out, report, include_pdf):
    rows = "\n".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                     for row in metric_rows(report))
    figures = "\n".join(f'<figure><img src="{name}.png" alt="{label}"><figcaption>{label}</figcaption></figure>'
                        for name, label in (("bmw_native", "BMW27 principal reflector under the native emitters"),
                                            ("bmw_point", "The same BMW27 states under the diagnostic point source"),
                                            ("sharp_native", "Sharp-panel analogue under its original point light")))
    files = "\n".join(f'<li><a href="{f}">{f}</a></li>' for f in (*RETAINED, "decision.json", "resource_and_provenance.json",
                                                                "witness_buffers.npz", "manifest.json"))
    pdf_link = '<p class="pdf-link"><a href="index.pdf">Download the PDF version</a></p>' if include_pdf else ""
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WL118F · ECRO HIGH spatial adequacy</title>
<style>
body{{font:16px/1.5 system-ui,sans-serif;margin:44px auto;padding:0 20px;max-width:1220px;color:#18242e;background:#fafbfc}}
h1,h2{{line-height:1.2}} a{{color:#125681}} table{{border-collapse:collapse;width:100%}} th,td{{text-align:left;padding:8px;border-bottom:1px solid #d4dbe1}}
th{{background:#eaf1f4}} figure{{margin:24px 0}} img{{width:100%;height:auto}} figcaption{{color:#405563}} .metrics{{overflow:auto}}
@page{{size:A4;margin:11mm 14mm 14mm;
  @bottom-right{{content:counter(page) " / " counter(pages);font:9pt system-ui,sans-serif;color:#405563}}
}}
@media print{{
  html{{print-color-adjust:exact;-webkit-print-color-adjust:exact}}
  body{{margin:0;padding:0;max-width:none;background:white;font-size:10pt;line-height:1.36}}
  h1{{font-size:22pt;margin:0 0 9pt}}
  h2{{font-size:15pt;margin:12pt 0 6pt;break-after:avoid}}
  p{{margin:0 0 7pt}}
  .pdf-link{{display:none}}
  .metrics{{overflow:visible}}
  table{{font-size:8.5pt}} th,td{{padding:3pt 4pt}} tr{{break-inside:avoid}}
  td:nth-child(n+5){{white-space:nowrap}}
  .rendered{{break-before:page}}
  .rendered > h2{{margin-top:0}}
  figure{{margin:8pt 0;break-inside:avoid}}
  figure:last-of-type{{break-before:page}}
  img{{display:block}}
  figcaption{{font-size:9pt;margin-top:4pt}}
  .evidence ul{{columns:2;padding-left:16pt}}
}}
</style>
<h1>WL118F · Spatial transport adequacy</h1>
{pdf_link}
<p>Stage A2 stopped the batch. On the BMW27 principal-reflector native-source held-out states,
the finest spatial diagnostic has 0.744 systematic relative RMS and −32.4% signed RGB energy bias.
The frozen maxima are 0.25 and 15%. Both estimates qualify at 79.5% energy coverage.
At the same physical position with direction averaged inside the native bin, the finest table still has 0.711 RMS.</p>
<h2>Independent evaluation witnesses</h2>
<div class="metrics"><table><thead><tr><th>Scene</th><th>Source</th><th>Region</th><th>Energy coverage</th>
<th>Supported states</th><th>1×1 RMS</th><th>8×8 RMS</th><th>8×8 bias</th><th>8×8 scope</th></tr></thead>
<tbody>{rows}</tbody></table></div>
<p>The table scores use supported states. Source 0 is native and source 1 is the diagnostic point emitter.
Qualification requires at least 70% energy coverage and both RMS noise estimates at most 15%.
The signed cross-products, including negative estimates clamped for the display of RMS, are in the JSON.</p>
<section class="rendered"><h2>Rendered HIGH query contributions</h2>
<p>These sparse rasters use actual sampled camera paths and show the same supported event-2 queries in each column.
Blank dark areas have no displayed sample. Where several sampled paths share a pixel, the raster averages their
RGB contributions. Each figure uses a shared asinh display scale for its columns. Use the raw buffers for metrics.
Full-frame curvature-candidate renders remain in the authenticated historical review.</p>
{figures}
<p><a href="../118E/bmw_candidate_regions.png">Historical WL118E rendered BMW27 crops</a> ·
<a href="../118E/lr3_candidate_high.png">Historical WL118E rendered LR3 HIGH</a></p></section>
<section class="evidence"><h2>Evidence</h2>
<ul>{files}</ul>
<p><a href="../../docs/worklogs/118F_WORKLOG_SPATIAL_TRANSPORT_ADEQUACY_AND_ALLOCATION.md">Worklog and verdicts</a></p></section>
</html>
"""
    (out / "index.html").write_text(page, encoding="utf-8", newline="\n")


def print_pdf(out, browser):
    with tempfile.TemporaryDirectory(prefix="wl118f-pdf-") as profile:
        draft = Path(profile) / "index.pdf"
        subprocess.run([str(browser), "--headless", "--disable-gpu", "--disable-background-networking",
                        "--no-pdf-header-footer", f"--user-data-dir={Path(profile) / 'browser'}",
                        f"--print-to-pdf={draft}", (out / "index.html").resolve().as_uri()],
                       check=True, timeout=60)
        shutil.copyfile(draft, out / "index.pdf")


def provenance(raw, out):
    with (raw / "logs/gpu.csv").open(newline="") as f:
        gpu = list(csv.reader(f))
    raw_files = sorted([p for scene in SCENES for p in (raw / scene).glob("*") if p.is_file()]
                       + list((raw / "retained_d").glob("*.npz"))
                       + list((raw / "retained_bmw").glob("*.npz"))
                       + list((raw / "retained_lr3").glob("*.npz")))
    for name in ("status", "status_tier0_original"):
        shutil.copyfile(raw / name, out / (name + ".txt"))
    shutil.copyfile(raw / "logs/gpu.csv", out / "gpu_samples.csv")
    write_json(out / "retained_d_input_pairs.json", json.loads((raw / "retained_d/aggregation.json").read_text()))
    write_json(out / "resource_and_provenance.json", dict(
        branch="ecro_lr3_adapter", protocol="6cf0145d", initial_execution="2f074e74",
        sharp_execution_amendment="942fd14a", analysis_and_contract="9437be28",
        launchers=dict(tier0=4122808, tier0_sharp_mesh=4123601, tier1=4123962),
        remote_root="LabServer69:~/rest_high118f", workspace_checkpoints="results/ecro_high118f/raw69",
        driver="550.54.15", device="NVIDIA GeForce RTX 3090",
        gpu=dict(peak_used_mib=max(int(r[1]) for r in gpu), physical_mib=int(gpu[0][2]),
                 peak_sampled_utilization=max(int(r[3]) for r in gpu), interval_s=5, samples=len(gpu)),
        scene_meta={s: json.loads((raw / s / "meta.json").read_text()) for s in SCENES},
        inherited_assets="../../evaluation/118E/authentication.json",
        raw_sha256={p.relative_to(raw).as_posix(): digest(p) for p in raw_files}))


def decision(out, report):
    primary = report["bmw"]["0"]["stages"]["evaluation"]["principal"]
    coarse = primary["levels"]["1"]["exact"]
    finest = primary["levels"]["8"]["exact"]
    checks = dict(energy_coverage_at_least_70_percent=report["gate"]["coverage"],
                  reference_and_table_noise_at_most_15_percent=report["gate"]["precision"],
                  rms_at_most_025=finest["rms"] <= .25,
                  absolute_bias_at_most_15_percent=abs(finest["bias"]) <= .15,
                  rms_reduction_at_least_25_percent=finest["rms"] <= .75 * coarse["rms"])
    assert not report["gate"]["adequacy"] and not all(checks.values())
    write_json(out / "decision.json", dict(
        disposition="STOP_STAGE_A2", tier=1, primary_checks=checks,
        stages=dict(A1="COMPLETE", A2="COMPLETE_FAILED_ADEQUACY", A3="NOT_RUN",
                    B="NOT_RUN", C="NOT_RUN", D="NOT_RUN"),
        candidate_frozen=False, candidate_adopted=False))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--pdf-browser", type=Path, help="Chromium or Edge executable for printing index.pdf")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in RETAINED:
        write_json(args.out / name, json.loads((args.raw / name).read_text()))
    buffers = load_buffers(args.raw)
    np.savez_compressed(args.out / "witness_buffers.npz", **buffers)
    for scene, region, source in (("bmw", "principal", 0), ("bmw", "principal", 1), ("sharp", "panel", 0)):
        witness_image(buffers, scene, region, source, args.out / f"{scene}_{'point' if source else 'native'}.png")
    provenance(args.raw, args.out)
    report = json.loads((args.raw / "tier1_analysis.json").read_text())
    decision(args.out, report)
    index(args.out, report, include_pdf=args.pdf_browser is not None or (args.out / "index.pdf").is_file())
    if args.pdf_browser is not None:
        print_pdf(args.out, args.pdf_browser.resolve())
    write_json(args.out / "manifest.json", dict(
        files_sha256={p.name: digest(p) for p in sorted(args.out.iterdir())
                      if p.is_file() and p.name not in {".gitattributes", "manifest.json"}},
        frozen_protocol_sha256=digest(EXPERIMENT / "protocol/stage_a.json"),
        parent_manifest_sha256=digest(ROOT / "evaluation/118E/manifest.json")))


if __name__ == "__main__":
    main()
