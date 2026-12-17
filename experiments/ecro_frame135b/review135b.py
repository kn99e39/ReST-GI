"""Review artifact, synchronized timing tables and paired optical images."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_gpu135"))
from package import hash_file, read, wall, mid, spread, tone, delta, table, sheet, figure, LUMA, plt, np
sys.path.insert(0, str(HERE.parent / "ecro_diag134a"))
from analyze import read_trace, is_wait, union

ARMS = ("S", "F", "E", "FE")
COLOR = {"S": "#38566f", "F": "#50a49a", "E": "#b07635", "FE": "#176c5e"}
WORKLOG = "../../docs/worklogs/135B_WORKLOG_GPU_RESIDENT_CONTINUATION_AND_FRAME_COMPOSITION.md"


def data_from(raw):
    data = {k: read(raw / k / "measurements.json") for k in ("primary", "held")}
    assert all(v["complete"] for v in data.values())
    for k in ("motion", "d3", "jit", "check_f", "check_e", "trace_audit", "trace_combined"):
        data[k] = read(raw / f"{k}.json")
    data["isolated"] = read(raw / "primary" / "isolated.json")
    data["history"] = {k: read(raw / "history" / f"{k}.json") for k in ("S128", "L132")}
    data["traces"] = {k: read(raw / f"trace_{k}.attribution.json")["cases"] for k in ("audit", "combined")}
    data["failures"] = [(mode, case, scope, arm, key) for mode in ("primary", "held")
                        for case, row in data[mode]["cases"].items() for scope, kind in row["outputs"].items()
                        for arm, fields in kind["compare"].items() for key, value in fields.items() if not value["pass"]]
    log = [json.loads(line) for line in (raw / "campaign.jsonl").read_text(encoding="utf-8").splitlines()]
    data["profile_flags"] = sorted({(e["step"], *p) for e in log for p in e.get("foreign_compute", [])})
    data["raw_artifacts"] = {p.relative_to(raw).as_posix(): {"sha256": hash_file(p), "bytes": p.stat().st_size}
                             for p in sorted(raw.rglob("*")) if p.is_file()}
    return data


def figures(raw, data, out):
    fig, ax = plt.subplots(figsize=(10.7, 3.0), layout="constrained")
    primary = data["primary"]["cases"]
    x = np.arange(len(primary))
    for i, arm in enumerate(ARMS):
        samples = [r["outputs"]["full"]["samples"][arm] for r in primary.values()]
        y = [mid(s) for s in samples]
        limits = [[m - min(wall(s)) for s, m in zip(samples, y)], [max(wall(s)) - m for s, m in zip(samples, y)]]
        ax.bar(x + (i - 1.5)*.18, y, .17, color=COLOR[arm], label=arm, yerr=limits, capsize=2)
    ax.set(xticks=x, xticklabels=["Uniform 1", "Uniform 4", "Historical mixed"], ylabel="Complete validation frame (ms)")
    ax.legend(frameon=False, ncol=4)
    fig.savefig(out / "timing.png", dpi=160)
    plt.close(fig)

    trials, _, api, kernels, copies, *_ = read_trace(raw / "trace_combined.sqlite")
    fig, ax = plt.subplots(figsize=(12.0, 2.4), layout="constrained")
    rows, edge = [], 0
    for i, arm in enumerate(("S", "FE")):
        lo, hi, _, _ = next(t for t in trials if t[2] == f"trial/uniform_1/full/{arm}/plain")
        edge = max(edge, (hi-lo)/1e6)
        for j, (label, source, color) in enumerate((("GPU kernels", kernels, "#147b69"), ("GPU copies", copies, "#a77138"),
                                                  ("CPU CUDA waits", (a for a in api if is_wait(a[4])), "#425b7c"))):
            y = 7-i*4-j
            intervals = union((max(lo, a[0]), min(hi, a[1])) for a in source if a[0] < hi and a[1] > lo)
            ax.broken_barh([((a-lo)/1e6, (b-a)/1e6) for a, b in intervals], (y-.3, .6), facecolor=color)
            rows.append((y, f"{arm} {label}"))
    ax.set(xlim=(0, edge*1.01), ylim=(.4, 7.6), yticks=[y for y, _ in rows], yticklabels=[x for _, x in rows],
           xlabel="Time since start of uniform-1 complete validation frame (ms)")
    ax.tick_params(labelsize=8)
    ax.grid(axis="x", alpha=.2)
    fig.savefig(out / "timeline.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(3, 5, figsize=(13.7, 7.3), layout="constrained")
    for i, (folder, fixture) in enumerate((("primary", "B_SPH"), ("held", "A_PRISM"), ("held", "E2_MOV"))):
        with np.load(raw/folder/f"{fixture}_V0_S.npz") as a, np.load(raw/folder/f"{fixture}_V0_FE.npz") as b:
            white = float(np.percentile(a["RAW"] @ LUMA, 98))
            for j, image in enumerate((a["HIGH"], b["HIGH"], a["RAW"], b["RAW"])):
                axes[i, j].imshow(tone(image, white))
            delta(axes[i, 4], fig, a["HIGH"], b["HIGH"])
        for ax, label in zip(axes[i], ("S HIGH", "FE HIGH", "S RAW", "FE RAW", "HIGH residual")):
            ax.set_title(f"{fixture} · {label}", fontsize=8)
            ax.set_axis_off()
    fig.savefig(out / "frames.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(11.4, 4.55), layout="constrained", gridspec_kw={"height_ratios": (.5, 1)})
    for i, name in enumerate(("S128", "L132")):
        with np.load(raw / "history" / f"{name}.npz") as f:
            roi = f["roi"]
            y, x = np.nonzero(roi)
            crop = np.s_[max(y.min()-5, 0):y.max()+6, max(x.min()-5, 0):x.max()+6]
            white = float(np.percentile((f["R0"] @ LUMA)[roi], 99))
            for j, key in enumerate(("R0", "O_CAM0", "FE")):
                axes[i, j].imshow(tone(f[key][crop], white))
                axes[i, j].contour(roi[crop], levels=[.5], colors="white", linewidths=.4)
            delta(axes[i, 3], fig, f["O_CAM0"][crop], f["FE"][crop])
        for ax, title in zip(axes[i], ("reference", "retained", "routed", "paired residual")):
            ax.set_title(f"{name} · {title}", fontsize=8)
            ax.set_axis_off()
    fig.savefig(out / "witnesses.png", dpi=160)
    plt.close(fig)


def render(data, out):
    style = """*{box-sizing:border-box}body{font:15px/1.39 system-ui,Segoe UI,sans-serif;color:#183646;max-width:1220px;margin:22px auto;padding:0 24px}
    h1{font-size:32px;line-height:1.09;margin:6px 0 11px}h2{font-size:22px;margin:5px 0 8px}h3{font-size:15px;margin:10px 0 3px}p{margin:7px 0 10px}a{color:#126d61}
    .cover{border-top:3px solid #15796d}section{border-top:1px solid #c8dadd;padding:9px 0 17px}
    .flow{display:grid;grid-template-columns:repeat(4,1fr);gap:7px;margin:6px 0 12px}.flow div{background:#edf5f4;border-top:2px solid #208376;padding:8px 9px}
    table{border-collapse:collapse;width:100%;font-size:12px;margin:6px 0}td,th{text-align:left;vertical-align:top;padding:4px 7px;border-bottom:1px solid #d6e3e4}th{background:#ebf5f3}
    figure{margin:4px 0}img{display:block;width:100%;height:auto;object-fit:contain;object-position:left center}figcaption,small{font-size:12px;color:#43616e}
    @page{size:A4 landscape;margin:10mm 13mm 11mm;@bottom-left{content:'WL135B · Reviewer package';font:8pt system-ui;color:#496573}
    @bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#496573}}
    @media print{html{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{margin:0;padding:0;max-width:none;font-size:10pt}
    section{break-before:page;padding:6px 0 0}.cover{break-before:auto}figure,tr{break-inside:avoid}img{max-height:152mm}}"""
    cases = data["primary"]["cases"]
    low = cases["B_SPH/V0/uniform_1"]["outputs"]["full"]["samples"]
    html = [f"<!doctype html><html lang='en'><meta charset='utf-8'><title>WL135B | GPU-resident continuation and frame composition</title><style>{style}</style><body>",
            "<section class='cover'><small>ReST-GI / CoFLO · WL135B</small><h1>GPU-resident continuation and frame composition</h1>",
            f"<p>B_SPH at uniform 1 spp, 512 × 512, full validation outputs. S measured {mid(low['S']):.1f} ms at the median and FE {mid(low['FE']):.1f} ms.</p>",
            "<h3>Retained S</h3><div class='flow'><div><b>Torch</b><br>Compiled exit tape, response tiles, throughput replay and receiver hits.</div><div><b>Staged OptiX</b><br>Owned FP32 rays via host. Python advances Dr.Jit one step at a time.</div><div><b>Host arrays</b><br>Original exterior radiance returns to Torch, then complete tags and receiver inputs read back.</div><div><b>NumPy composition</b><br>Combine independent native room, room-first, emitter and tagged camera.</div></div>",
            "<h3>Combined FE</h3><div class='flow'><div><b>Same exit producers</b><br>Current scene, original lane identity, seeds and receiver addressing.</div><div><b>E · recorded loop</b><br>Hold exterior continuation state in Dr.Jit across orders. Keep the owned host handoff.</div><div><b>F · device composition</b><br>Retain FP64 room optical fields and tags on CUDA, upload native room once.</div><div><b>Explicit consumer</b><br>All frame and component arrays CUDA-ready, or the complete original host record on request.</div></div>",
            "<p>The standalone output contract includes diagnostic maps and all native contributions. The trained WL132 adapter uses its own E1/E2/HIGH contract. Native Room uses its original tracer throughout.</p></section>"]
    items = []
    views = []
    for label, row in cases.items():
        for boundary, r in row["outputs"].items():
            items.append((label.split("/")[-1], boundary, *(spread(r["samples"][a]) if a in r["samples"] else "—" for a in ARMS)))
            if boundary == "resident":
                views.append((label.split("/")[-1], *(f"{mid(r['materialization'][a]):.1f}" for a in ("S", "F", "FE"))))
    html.append(sheet("Matched latency and output contracts",
                      table(("Budget", "Boundary", *(f"{a} median [min–max] ms" for a in ARMS)), items),
                      table(("Explicit validation after device readiness", "S ms", "F ms", "FE ms"), views),
                      figure("timing", "Full-validation execution under matched budgets. Each point includes all original components. Resident timing also returns every component on CUDA.")))

    tracks = []
    for name, row in data["traces"]["combined"].items():
        if not name.endswith("/plain"):
            continue
        _, _, key, arm, _ = name.split("/")
        sync = sum(v for k, v in row["api_calls"].items() if "synchronize" in k.lower())
        tracks.append((key, arm, f"{row['kernel_count']:,}", sync,
                       *(f"{row[k]:.1f}" for k in ("wall_ms", "gpu_busy_ms", "gpu_idle_ms", "api_wait_union_ms")),
                       *(f"{row['copy_bytes_by_kind'].get(k, 0)/1e6:.1f}" for k in ("1", "2"))))
    audit = data["trace_audit"]["rows"]
    html.append(sheet("Dispatch and transfer timeline",
                      table(("Boundary", "Arm", "Kernels", "Syncs", "Wall ms", "Busy ms", "Idle ms", "CUDA wait ms", "H→D MB", "D→H MB"), tracks),
                      figure("timeline", "Actual CUDA kernel, copy and host wait intervals. These intervals can overlap. Elapsed speedups come from independent uninstrumented samples."),
                      f"<p>S independent native room medians {mid(audit['uniform_1/native_room_separate']):.1f} / {mid(audit['historical/native_room_separate']):.1f} ms and room-first medians {mid(audit['uniform_1/room_first_separate']):.1f} / {mid(audit['historical/room_first_separate']):.1f} ms at uniform 1 / historical.</p>",
                      "<p>Full FE exports two additional RGB arrays because it produces HIGH and RAW on CUDA. Resident FE keeps the same arrays on CUDA and stages only the remaining backend data. The Torch–Dr.Jit interop is still host-mediated.</p>"))

    held = []
    for name, row in data["held"]["cases"].items():
        for mode, value in row["outputs"].items():
            arms = ("S", "E" if mode == "camera" else "FE")
            a, b = (value["samples"][k] for k in arms)
            held.append((name, mode, spread(a), spread(b), f"{mid(a)/mid(b):.3f}×"))
    motion = data["motion"]
    cold = data["primary"]["cold"]
    memo = [max(s["torch_memory"]["peak_allocated"] for s in low[k])/1e6 for k in ("S", "FE")]
    html.append(sheet("Geometry coverage and frame lifetime",
                      table(("Fixture / pose / budget", "Boundary", "S median [min–max] ms", "E or FE median [min–max] ms", "Ratio"), held),
                      f"<p>Consecutive V0/V1/V0/V1 at uniform 4 spp took {mid(motion['samples']['S']):.1f} → {mid(motion['samples']['FE']):.1f} ms complete. The moved placement bound the current archived maps and resident checkpoint in {motion['edit']['bind']['wall_ms']:.1f} ms. Forward reconstruction is separate.</p>",
                      f"<p>Fresh binding {cold['resident_binding']['wall_ms']:.1f} ms. First FE full frame {cold['first_FE_full']['wall_ms']:.1f} ms, including backend JIT or cache lookup. Uniform-1 full frame Torch peak {memo[0]:.1f} → {memo[1]:.1f} MB. Compact controls retain a frame through a subsequent pose render and request its original validation arrays again.</p>"))
    html.append(sheet("Matched optical HIGH and RAW", figure("frames", "Original historical optical-camera budget at 32 spp. The residual shows max absolute paired RGB deviation in linear radiance. Each scene uses shared exposure.")))

    witnesses = [(wl, r["spp_per_half"], r["historical"]["FE"]["verdict"], f"{r['paired_roi']['rel_l1'] or 0:.3g}",
                  all(x["bitwise"] for x in r["candidate_halves"])) for wl, r in data["history"].items()]
    isolated = [(k, r["rays"], r["same_class"], r["same_radiance"], f"{mid(r['samples']['S']):.1f}", f"{mid(r['samples']['E']):.1f}")
                for k, r in data["isolated"].items()]
    html.append(sheet("Matched continuation and historical references",
                      table(("Exit record", "Rays", "Exact class", "Exact RGB", "S ms", "E ms"), isolated),
                      table(("Witness", "SPP per half", "Historical rule", "Paired ROI L1", "Both halves exact"), witnesses),
                      figure("witnesses", "S128 is a room-first control. L132 tests the original lens-first tape and receiver path. These historical readers do not exercise the new pt86 exterior solver. The isolated exit records and full 32-spp frames exercise it directly.")))

    trained = data["d3"]
    rows, stages = [], []
    for spp, r in trained["spp"].items():
        for arm, stats in r["full"].items():
            proof = r["paired"][arm]
            exact = sum(x["bitwise"] for x in proof["components"].values())
            rows.append((spp, arm, spread(stats), f"{exact}/{len(proof['components'])}", proof["XRI"]["bitwise"],
                         proof["cam_diag"].get("exits", 0)))
            if spp == "4":
                stages.append((arm, *(f"{proof['stages'][k]['seconds']*1000:.1f}" for k in
                                     ("camera_walk", "cam_excursion", "cam_continuation", "record_output"))))
    html.append(sheet("Trained WL132 D3 portability",
                      table(("Camera spp", "Arm", "Complete host ms", "Exact components", "XRI exact", "Optical exits"), rows),
                      table(("4-spp stage snapshot", "Camera walk ms", "Internal excursion ms", "Functional continuation ms", "Record ms"), stages),
                      f"<p>Original D01 SPH carrier at {trained['resolution']} × {trained['resolution']} with trained seed 13211 and {trained['forward_atoms']:,} atoms on the shared resident forward state. Original, S and SF retain the event labels, functional sources and receiver state. S enables the earlier smooth scheduling candidates. SF also composes the trained pipeline's float32 E1/E2/HIGH record on CUDA.</p>",
                      "<p>The integrated walk exports per-order vertices required by functional receiver callbacks. Standalone E returns per-exit radiance with no per-vertex consumer and is outside this integration adapter. The observed times refer to the actual trained D01 carrier, with BMW27 unmeasured.</p>"))

    html.append(sheet("Interpretation and reproduction",
                      f"<p>Paired camera and complete-record numerical-envelope misses: <b>{len(data['failures'])}</b>. The scoped recorded loop preserves original random inputs, geometric decisions and event bounds. The full image and every runtime contribution remain available. The matched FP64 comparisons keep all 16 optical families.</p>",
                      "<h3>Architecture verdict · PARTIALLY SUPPORTED</h3><p>Recorded exterior control lowers dispatch in the standalone stack. Device composition reduces host arithmetic, and the resident path preserves downstream fields without camera readback. The OptiX handoff uses owned staging and the native room estimator still dominates substantial complete-frame work. Rough camera continuation is tested with its existing stochastic internal path. Deployment and the 10–20 ms target remain open.</p>",
                      f"<p><a href='{WORKLOG}'>Worklog and reproduction commands</a> · <a href='../../experiments/ecro_frame135b/protocol.json'>Frozen protocol</a> · <a href='metrics.json'>Numerical evidence</a> · <a href='manifest.json'>SHA-256 manifest</a></p>"))
    html.append("</body></html>")
    (out / "index.html").write_text("\n".join(html)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    metrics = data_from(args.raw)
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    figures(args.raw, metrics, args.out)
    render(metrics, args.out)
    print("Paired output failures", metrics["failures"], flush=True)
