"""Create the human-readable WL134C evidence package from frozen local artifacts."""

import argparse
import hashlib
import html
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[2]
LUMA = np.array([.2126, .7152, .0722])
COL = {"O_CAM0": "#284858", "B": "#a15f34", "BD": "#08776b", "C": "#6b6c91", "D": "#58789a"}
POINTS = [1, 4, 8, 16, 32]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def times(record):
    return [v["wall_ms"] for v in record]


def ms(record):
    return median(times(record))


def collect(run):
    names = ("baseline", "screen_b", "screen_c_packed", "screen_d", "scaling", "held")
    results = {n: load(run / n / "measurements.json") for n in names}
    assert all(v["complete"] for v in results.values())
    results["trace"] = {k: load(run / f"trace_{k}.attribution.json")["cases"] for k in ("baseline", "bc", "final")}
    results["history"] = {k: load(run / "history" / f"{k}.json") for k in ("S128", "L132", "changing_pose", "moved_update")}
    results["contracts"] = load(run / "contracts.json")
    results["interop_changing"] = load(run / "interop_changing.json")
    results["receiver_check"] = load(run / "receiver_check.json")
    results["cuda_export_probe"] = load(run / "bridge_probe.json")
    results["failures"] = {p.name: p.read_text(encoding="utf-8", errors="replace")[-3500:]
                          for p in (run / "probe_export.log", run / "screen_c.log")}
    assert all(results[k]["complete"] for k in ("contracts", "interop_changing"))
    assert all(not z["mismatches"] for z in results["receiver_check"]["cases"].values())
    findings = []
    for name in ("baseline", "screen_b", "screen_c_packed", "screen_d", "scaling", "held"):
        for case, book in results[name]["cases"].items():
            for spp, stage in book["spp"].items():
                for mode in ("camera", "complete"):
                    if mode not in stage:
                        continue
                    for arm, fields in stage[mode]["parity"].items():
                        findings.extend((name, case, spp, mode, arm, key) for key, v in fields.items() if not v["pass"])
    results["paired_comparison_failures"] = findings
    results["tagged_rgb"] = {}
    for case in ("B_SPH_V0", "B_SPH_V1", "E2_MOV_V0", "A_PRISM_V0", "E1_COL_V0"):
        with np.load(run / "held" / f"{case}_O_CAM0.npz") as old, np.load(run / "held" / f"{case}_BD.npz") as new:
            a, b = old["camera_tagged"], new["camera_tagged"]
            partition = {}
            for i, tag in enumerate(("R", "T0", "T1", "T2p")):
                for j, family in enumerate(("emit", "native", "fix", "bounce")):
                    slot = 4 * i + j
                    left, right = a[..., slot, :], b[..., slot, :]
                    den = np.abs(left).sum((0, 1))
                    absolute = np.abs(left - right).sum((0, 1))
                    partition[f"{tag}/{family}"] = {"energy_o0": left.sum((0, 1)).tolist(), "energy_bd": right.sum((0, 1)).tolist(),
                                                      "abs_l1_rgb": absolute.tolist(), "rel_l1_rgb": [float(x / y) if y else None for x, y in zip(absolute, den)]}
            results["tagged_rgb"][case] = partition
    monitor = [json.loads(s) for s in (run / "campaign.jsonl").read_text(encoding="utf-8").splitlines()]
    results["pause"] = load(run.parent / "pause.json")
    results["contention"] = {"foreign_steps": sorted({v["step"] for v in monitor if v.get("foreign_compute")}),
                             "peak_gate_gpu_pct": max((r["gpu_pct"] for r in monitor if r.get("phase") == "gate"), default=0)}
    results["raw_artifacts"] = {x.relative_to(run).as_posix(): {"sha256": sha(x), "bytes": x.stat().st_size}
                                for x in sorted(run.rglob("*")) if x.is_file()}
    return results


def scaling_plot(results, out):
    run = results["scaling"]["cases"]["B_SPH/V0"]["spp"]
    fig, axes = plt.subplots(1, 3, figsize=(13.1, 3.7), layout="constrained")
    for ax, mode, title in zip(axes[:2], ("camera", "complete"), ("Domain-first optical camera", "Complete frame")):
        for arm in ("O_CAM0", "B", "BD"):
            xs = [times(run[str(s)][mode]["samples"][arm]) for s in POINTS]
            ax.plot(POINTS, [median(x) for x in xs], marker="o", lw=1.7, label=arm, color=COL[arm])
            ax.fill_between(POINTS, [min(x) for x in xs], [max(x) for x in xs], color=COL[arm], alpha=.13)
        ax.set(title=title, xlabel="Optical camera samples / pixel", ylabel="Wall time (ms)", xticks=POINTS)
        ax.legend(fontsize=8)
    trace = results["trace"]["final"]
    for arm in ("O_CAM0", "BD"):
        y = [trace[f"trial/{arm}/{s}/plain"] for s in POINTS]
        axes[2].plot(POINTS, [a["kernel_count"] for a in y], marker="s", lw=1.7, label=arm, color=COL[arm])
    axes[2].set(title="Separate CUDA capture", xlabel="Optical camera samples / pixel", ylabel="Kernels", xticks=POINTS)
    axes[2].legend(fontsize=8)
    fig.savefig(out / "scaling.png", dpi=150)
    plt.close(fig)


def tone(a, white):
    return np.clip(a / max(float(white), 1e-30), 0, 1) ** (1 / 2.2)


def reference_white():
    with np.load(ROOT / "results/cam130a/scenes/B_SPH/images_V0.npz") as old:
        mean = (old["Q0"].astype(np.float64) + old["Q1"].astype(np.float64)) / 2
        emit = ((old["cover0"] + old["cover1"]) / 2)[..., 3] > 0
        cfg = load(ROOT / "experiments/ecro_cam130a/protocol/protocol130a.json")
        radius = cfg["eval"]["emit_dilate"]
        if radius:
            emit = binary_dilation(emit, iterations=radius)
        return np.percentile((mean @ LUMA)[~emit], 99)


def image_delta(ax, figure, a, b):
    error = np.abs(a - b).max(axis=-1)
    peak = float(error.max())
    if peak == 0:
        ax.imshow(error, cmap="magma", vmin=0, vmax=1)
        ax.text(.5, .5, "Pixelwise equal", ha="center", va="center", color="white", fontsize=8, transform=ax.transAxes)
    else:
        power = int(np.floor(np.log10(peak)))
        mapped = ax.imshow(error * 10. ** (-power), cmap="magma", vmin=0)
        figure.colorbar(mapped, ax=ax, fraction=.047, label=f"Radiance ×10^{power}")


def frame_plot(run, out):
    white = reference_white()
    fig, axes = plt.subplots(3, 5, figsize=(13.2, 6.8), layout="constrained")
    for i, (fixture, view) in enumerate((("B_SPH", "V0"), ("B_SPH", "V1"), ("E2_MOV", "V0"))):
        with np.load(run / "held" / f"{fixture}_{view}_O_CAM0.npz") as old, np.load(run / "held" / f"{fixture}_{view}_BD.npz") as new:
            images = (old["optical_HIGH"], new["optical_HIGH"], old["RAW"], new["RAW"])
            for j, a in enumerate(images):
                axes[i, j].imshow(tone(a, white))
            image_delta(axes[i, 4], fig, images[0], images[1])
        titles = ("O_CAM0 HIGH", "BD HIGH", "O_CAM0 RAW", "BD RAW", "Paired HIGH ΔRGB")
        for ax, label in zip(axes[i], titles):
            ax.set_title(f"{fixture} {view} · {label}", fontsize=8)
            ax.set_axis_off()
    fig.savefig(out / "frames.png", dpi=155)
    plt.close(fig)


def witness_plot(run, out):
    fig, axs = plt.subplots(2, 5, figsize=(13.1, 5), layout="constrained", gridspec_kw={"height_ratios": (.5, 1)})
    for i, wl in enumerate(("S128", "L132")):
        with np.load(run / "history" / f"{wl}.npz") as x:
            roi = x["roi"]
            ys, xs = np.nonzero(roi)
            crop = np.s_[max(0, ys.min()-5):ys.max()+6, max(0, xs.min()-5):xs.max()+6]
            white = np.percentile((x["R0"] @ LUMA)[roi], 99)
            for j, arm in enumerate(("R0", "R1", "O_CAM0", "BD")):
                axs[i, j].imshow(tone(x[arm][crop], white))
                axs[i, j].contour(roi[crop], levels=[.5], linewidths=.4, colors="white")
            image_delta(axs[i, 4], fig, x["O_CAM0"][crop], x["BD"][crop])
        for ax, label in zip(axs[i], ("R0", "R1", "O_CAM0", "BD", "Paired ΔRGB")):
            ax.set_title(wl + " · " + label, fontsize=9)
            ax.set_axis_off()
    fig.savefig(out / "witnesses.png", dpi=150)
    plt.close(fig)


def table(head, rows):
    def wrap(row, tag):
        return "<tr>" + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in row) + "</tr>"
    return "<table><thead>" + wrap(head, "th") + "</thead><tbody>" + "".join(wrap(r, "td") for r in rows) + "</tbody></table>"


def section(out, title, *parts):
    out.append(f"<section class='sheet'><h2>{title}</h2>" + "\n".join(parts) + "</section>")


def figure(name, caption):
    return f"<figure><img alt='{name}' src='{name}.png'><figcaption>{caption}</figcaption></figure>"


def render(data, out):
    css = """*{box-sizing:border-box}body{font:15px/1.38 system-ui,Segoe UI,sans-serif;color:#17313b;max-width:1190px;margin:22px auto;padding:0 22px}
    h1{font-size:30px;line-height:1.1;margin:5px 0 10px}h2{font-size:21px;margin:8px 0 9px}p{margin:7px 0 10px}a{color:#147161}
    table{width:100%;border-collapse:collapse;font-size:12px;margin:7px 0 10px}th,td{text-align:left;padding:4px 7px;border-bottom:1px solid #cddee0;vertical-align:top}th{background:#edf5f3}
    .sheet{border-top:1px solid #cddcdd;padding-top:7px;margin:0 0 26px}.summary{border-top:3px solid #18786a}.flow{background:#edf5f3;padding:7px 11px;margin:6px 0}
    figure{margin:0}figure img{display:block;width:100%;height:auto;object-fit:contain;object-position:left center}figcaption,.meta{font-size:12px;color:#435e67}
    @page{size:A4 landscape;margin:11mm 13mm 12mm;@bottom-left{content:'WL134C · Reviewer package';font:8pt system-ui;color:#455f6a}
    @bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#455f6a}}
    @media print{html{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{margin:0;padding:0;max-width:none;font-size:10pt}
    .sheet{break-before:page;margin:0}.summary{break-before:auto}figure img{max-height:152mm}tr,figure{break-inside:avoid}h2{break-after:avoid}}"""
    run = data["scaling"]["cases"]["B_SPH/V0"]
    src = data["baseline"]["cases"]["B_SPH/V0"]
    timing = run["spp"]["32"]
    before, after = (ms(timing["complete"]["samples"][a]) for a in ("O_CAM0", "BD"))
    doc = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>WL134C | Geometry-general camera execution</title><style>{css}</style></head><body><main>",
           "<section class='sheet summary'><p class='meta'>WL134C · Reviewer package</p><h1>Geometry-general camera-side execution optimization</h1>",
           f"<p>The retained O_CAM0 and final BD evaluate the same learned optical representation. The complete paired 32-spp median was {before:.1f} → {after:.1f} ms. "
           "The 10–20 ms project target applies to the complete frame.</p>",
           "<div class='flow'><b>Camera sampler</b> · fixed seeds and chunk sizes → original current first hit → retained learned smooth-response reuse and original importance policy</div>",
           "<div class='flow'><b>B · compact state</b> · one ordered index selection for live lanes → current interior geometry, frozen weights, and existing optical exit groups</div>",
           "<div class='flow'><b>Exterior continuation</b> · original OptiX rays and native walk plus receiver readout. C measured packed host staging; BD retains the original staging.</div>",
           "<div class='flow'><b>D · receiver address</b> · current actual face and coordinates → exact fused bin lookup → original FIX/BOUNCE, LOW/HIGH and RAW composition</div>",
           "<p>The measured frame includes native camera room rendering and room-first optical transfer. Geometry reconstruction is a separate measured boundary.</p></section>"]

    intervals = []
    for s in POINTS:
        row = run["spp"][str(s)]
        opt = row["camera"]["samples"]
        full = row["complete"]["samples"]
        intervals.append((s, *(f"{ms(v):.1f} [{min(times(v)):.1f}–{max(times(v)):.1f}]" for v in (opt["O_CAM0"], opt["BD"], full["O_CAM0"], full["BD"])),
                          f"{ms(opt['O_CAM0'])-ms(opt['BD']):+.1f}", f"{ms(full['O_CAM0'])-ms(full['BD']):+.1f}", f"{ms(full['O_CAM0'])/ms(full['BD']):.3f}×",
                          f"{row['workload']['BD']['entry_rows']:,}", f"{row['workload']['BD']['exits']:,}"))
    section(doc, "Optical SPP scaling and complete-frame cost",
            table(("SPP", "O_CAM0 camera ms", "BD camera ms", "O_CAM0 complete ms", "BD complete ms", "Camera saved", "Frame saved", "Frame ratio", "Entry rows", "Exits"), intervals),
            figure("scaling", "Medians and observed repeat spreads. Native room remains 64 spp and room-first optical stays 16/256 spp in every complete frame."))

    traces = data["trace"]["final"]
    trace_table = []
    for n in POINTS:
        for arm in ("O_CAM0", "BD"):
            row = traces[f"trial/{arm}/{n}/plain"]
            syncs = sum(value for name, value in row["api_calls"].items() if "synchronize" in name.lower())
            trace_table.append((n, arm, f"{row['wall_ms']:.1f}", f"{row['gpu_busy_ms']:.1f}", f"{row['gpu_wait_overlap_ms']:.1f}",
                                f"{row['kernel_count']:,}", f"{syncs:,}", f"{row['api_wait_union_ms']:.1f}", f"{row['copy_bytes_by_kind'].get('1',0)/1e6:.1f}",
                                f"{row['copy_bytes_by_kind'].get('2',0)/1e6:.1f}"))
    section(doc, "Correlated CUDA and transfer accounting",
            table(("SPP", "Arm", "Trace wall ms", "GPU union ms", "GPU/wait overlap ms", "Kernels", "CUDA syncs", "CUDA wait union ms", "H→D MB", "D→H MB"), trace_table),
            "<p>The Nsight ranges are a separate measurement tier. GPU and CUDA API wait intervals can overlap. Use synchronized uninstrumented samples for elapsed speedup. Native traversal and tensor exports contribute distinct operations.</p>")

    screens = []
    for setname in ("screen_b", "screen_c_packed", "screen_d"):
        for case, book in data[setname]["cases"].items():
            for n, row in book["spp"].items():
                for key in ("camera", "complete"):
                    if key in row:
                        vals = row[key]["samples"]
                        screens.append((case, n, key, " · ".join(f"{arm} {ms(v):.1f}" for arm, v in vals.items())))
    fixed = [(k, f"{ms(v):.1f}") for k, v in src["invariant_stages"].items()]
    interop_c = data["interop_changing"]["cases"]
    interop_ok = all(v["stream_and_rng_exact"] and v["view_changed"] and all(all(x["pass"] for x in pair.values())
                     for pair in v["pair"]) for v in interop_c.values())
    section(doc, "Independent changes and initialization",
            table(("Scene", "SPP", "Range", "Matched arm medians (ms)"), screens),
            table(("Retained fixed stage", "Separate warm median ms"), fixed),
            f"<p>Fresh-process resident binding and first O_CAM0 complete frame were {src['setup']['wall_ms']:.1f} and {src['first_complete']['wall_ms']:.1f} ms. "
            f"The final run first BD frame was {run['first_complete_candidate']['wall_ms']:.1f} ms after its separate resident bind. "
            f"The exact compiled-address probe measured {data['receiver_check']['compile_load_ms']:.1f} ms compile/load and {data['receiver_check']['retained_bytes']} B of layout metadata.</p>",
            f"<p>Packed C consecutive-pose replay checks on sphere and prism passed: {interop_ok}.</p>")

    tests = []
    for fit, book in data["held"]["cases"].items():
        for spp, row in book["spp"].items():
            opt = row["camera"]["samples"]
            whole = row.get("complete", {}).get("samples", {})
            tests.append((fit, spp, f"{ms(opt['O_CAM0']):.1f}", f"{ms(opt['BD']):.1f}",
                          f"{ms(whole['O_CAM0']):.1f}" if whole else "—", f"{ms(whole['BD']):.1f}" if whole else "—"))
    sequence = data["history"]["changing_pose"]["cases"]
    upd = data["history"]["moved_update"]
    section(doc, "Current poses, current maps and the real geometry update",
            table(("Scene / camera", "SPP", "O_CAM0 optical ms", "BD optical ms", "O_CAM0 full ms", "BD full ms"), tests),
            f"<p>Consecutive V0/V1/V0/V1 on resident maps measured {ms(sequence['complete']['samples']['O_CAM0']):.1f} → "
            f"{ms(sequence['complete']['samples']['BD']):.1f} ms at 32 optical spp. "
            f"The separately timed original-budget E2_MOV map reconstruction was {upd['maps_ms']['wall_ms']/1000:.3f} s. "
            f"Moved geometry and frame-state binding took {upd['geometry_bind']['wall_ms']+upd['frame_bind']['wall_ms']:.1f} ms together. "
            f"Binding, reconstruction and complete frames totalled {upd['total_geometry_update_ms']['O_CAM0']/1000:.3f} s and "
            f"{upd['total_geometry_update_ms']['BD']/1000:.3f} s with the shared rebuild. This forward cost is outside optical camera timing.</p>")

    matters = []
    for fit, case in data["contracts"]["cases"].items():
        matters.append((fit, case["stream_and_rng_exact"], case["view_changed"], "/".join(str(v) for v in case["exit_groups"]),
                        case.get("zero_green_maps", "—"), case.get("zero_green_camera", "—")))
    rows = []
    for s in POINTS:
        v = run["spp"][str(s)]
        w = v["workload"]["BD"]
        peaks = [max(a["torch_memory"]["peak_allocated"] for a in v["camera"]["samples"][c]) / 1e6 for c in ("O_CAM0", "BD")]
        rows.append((s, f"{w['interior_rows']:,}", f"{sum(len(x)-1 for x in w['orders']):,}",
                     f"{w['reuse']['evaluated_calls']:,}", f"{w['reuse']['evaluated_rows']:,}", *(f"{p:.1f}" for p in peaks)))
    edges = data["contracts"].get("edge_contracts", {})
    edge_summary = " · ".join(f"{name.replace('_', ' ')}: exercised {v['exercised']}, exact stream/RNG {v['stream_and_rng_exact']}"
                              for name, v in edges.items())
    section(doc, "Ordered optical state, RNG and allocation",
            table(("Scene", "Ordered exits and RNG exact", "Pose changes output", "Groups, V0/V1/V0", "Zero-green maps", "Zero-green camera"), matters),
            table(("SPP", "Interior rows", "Interior order groups", "Evaluated learned calls", "Evaluated learned rows", "O_CAM0 Torch peak MB", "BD Torch peak MB"), rows),
            f"<p>Numerical output failures against the frozen replay envelope: {len(data['paired_comparison_failures'])}. The complete validation records HIGH, RAW, individual components, coverage and continuation diagnostics.</p>",
            f"<p>{edge_summary}.</p>" if edges else "")

    section(doc, "Optical HIGH and complete RAW", figure("frames", "All views use the historical B_SPH V0 exposure. Paired absolute HIGH residuals use a separate labelled scale."))

    rows = []
    for wl in ("S128", "L132"):
        z = data["history"][wl]
        for arm in ("O_CAM0", "BD"):
            h = z["historical"][arm]
            rows.append((wl, z["spp_per_half"], arm, h["verdict"], f"{h['eps']:.5f}", f"{h['n_eff']:.2f}",
                         f"{z['paired_roi']['rel_l1'] or 0:.3g}" if arm == "BD" else "—"))
    section(doc, "Historical concentrated transport witnesses",
            table(("Witness", "SPP/half", "Arm", "Historical rule", "Debiased L2", "Effective blocks", "Paired ROI L1"), rows),
            figure("witnesses", "Original matched path families, exposure, and physical-reference ROI. Each witness uses 64 spp per half. Its historical physical verdict is evaluated separately from the paired residual."))

    fixed_trace = [traces[f"trial/receiver_room_first_{a}/32/annotated"] for a in ("O_CAM0", "BD")]
    address_sites = {"original_receiver_address", "compiled_receiver_address"}
    addresses = [sum(r["kernel_count"] for r in trace["source_call_sites"] if r["phase"] in address_sites)
                 for trace in fixed_trace]
    section(doc, "Interpretation and provenance",
            "<p>B reduces repeated dynamic selections without changing the learned-call or interior-order workload. D replaces discrete address construction within the current first-hit backend. The packed interop experiment preserved outputs and showed mixed timing effects, so the final arm uses the original host staging.</p>",
            f"<p>In the isolated room-first trace, address launches fell from {addresses[0]:,} to {addresses[1]:,}. Elapsed time was {fixed_trace[0]['wall_ms']:.1f} → {fixed_trace[1]['wall_ms']:.1f} ms with identical first-hit work.</p>",
            "<h3>Remaining critical path</h3><p>Native room and room-first optical rendering dominate the low-spp complete frame. The retained learned network, native continuation and geometry traversal still execute the original physical workload. Cross-runtime host staging, dispatch and dynamic selection are observable overhead. This batch measures a bounded reduction in elapsed time while preserving the representation.</p>",
            "<h3>Architecture verdict</h3><p>Retain B and the BD combination as execution candidates for the tested descriptors. D showed value on top of B in the sphere sweep. Packed C showed mixed elapsed effects. Deployment, additional geometry families, cache lifetime across large layout sets and real-time operation remain unverified.</p>",
            "<p>The paired scaling sweep restarted from 1 spp after the GPU pause. Partial measurements remain in <code>scaling_interrupted</code>. The table uses the restarted run.</p>",
            "<p><a href='../../docs/worklogs/134C_WORKLOG_GEOMETRY_GENERAL_CAMERA_SIDE_EXECUTION_OPTIMIZATION.md'>Worklog</a> · <a href='../../experiments/ecro_cam134c/protocol.json'>Protocol</a> · <a href='../../experiments/ecro_cam134c/final_selection.json'>Cumulative selection</a> · <a href='metrics.json'>Numeric evidence</a> · <a href='manifest.json'>Manifest</a></p>")
    doc.append("</main></body></html>")
    (out / "index.html").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = collect(args.raw)
    (args.out / "metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scaling_plot(data, args.out)
    frame_plot(args.raw, args.out)
    witness_plot(args.raw, args.out)
    render(data, args.out)
    print("Paired failures:", data["paired_comparison_failures"], flush=True)
