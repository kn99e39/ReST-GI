"""Render the WL134 review figures and HTML from finished, frozen numeric evidence."""

import argparse
import hashlib
import html
import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import binary_dilation

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
LAB = ("O0", "OA", "OB", "OC", "OD", "OCB")
COL = dict(zip(LAB, ("#263e4b", "#688c9c", "#bc622f", "#127a70", "#7263a6", "#b52c50")))
LUMA = np.array([.2126, .7152, .0722])


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(fig, out, name):
    fig.savefig(out / name, dpi=160)
    plt.close(fig)


def tone(image, white):
    return np.clip(image / max(float(white), 1e-30), 0, 1) ** (1 / 2.2)


def orders_plot(zero, b, detail, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.15), layout="constrained")
    for row in zero["orders"]:
        order = np.arange(1, len(row["active"]) + 1)
        axes[0].step(order, row["active"], where="mid", label=row["source"].upper())
    axes[0].set(title="Original active rows", xlabel="Interior order", ylabel="Rows in the first production batch")
    axes[0].legend()
    for fixture, row in b["fixtures"].items():
        for fraction, candidate in row["cases"].items():
            data = np.asarray(candidate["per_order_rows"])
            axes[1].step(np.arange(1, len(data) + 1), data[:, 1] / max(data[0, 0], 1), where="mid",
                         linestyle="--" if fraction == "0.001" else "-", label=f"{fixture} {float(fraction):g}")
    axes[1].set(title="Adaptive queue occupancy", xlabel="Interior order", ylabel="Fraction of entry rows",
                ylim=(0, 1.3))
    axes[1].set_yscale("symlog", linthresh=.001)
    axes[1].legend(fontsize=6.8)
    traces = {key: row["order_ms"] for key, row in detail.get("cases", {}).items()}
    if not traces:
        traces = {"O0 BOUNCE": zero["orders"][1]["order_ms"]}
    for label, values in traces.items():
        axes[2].plot(np.arange(1, len(values) + 1), values, color=COL.get(label), label=label, linewidth=1.1)
    axes[2].set(title="CUDA order-boundary time", xlabel="Interior order", ylabel="Milliseconds", yscale="log")
    axes[2].legend(fontsize=7.8, ncols=2)
    fig.suptitle("WL134 · Forward composition profiles", fontweight="bold")
    save(fig, out, "orders.png")


def economics_plot(full, out):
    fig, axs = plt.subplots(1, 3, figsize=(13.3, 4.3), layout="constrained")
    ordered = [n for n in LAB if n in full["B_SPH"]]
    moved = [n for n in LAB if n in full["E2_MOV"]]
    for ax, scene, labels in zip(axs[:2], ("B_SPH", "E2_MOV"), (ordered, moved)):
        vals = [full[scene][n]["complete_ms"] / 1000 for n in labels]
        ax.bar(labels, vals, color=[COL[n] for n in labels])
        ax.set(title=f"{scene} complete update", ylabel="Seconds, map and frame")
        ax.set_ylim(0, max(vals) * 1.15)
        for i, v in enumerate(vals):
            ax.text(i, v + .65, f"{v:.1f}", ha="center", fontsize=8)
    offsets = {"OA": (-19, 7), "O0": (5, 3), "OB": (6, 2), "OCB": (-21, 5)}
    for scene, marker in (("B_SPH", "o"), ("E2_MOV", "s")):
        for name, row in full[scene].items():
            value = row.get("images_vs_o0", {}).get("optical_HIGH", {}).get("rel_l1") or 0
            axs[2].scatter(row["complete_ms"] / 1000, max(value, 1e-16), marker=marker, color=COL[name], s=31)
            if scene == "B_SPH":
                axs[2].annotate(name, (row["complete_ms"] / 1000, max(value, 1e-16)),
                                xytext=offsets.get(name, (5, 4)), textcoords="offset points", fontsize=8)
    axs[2].set(title="Accuracy–cost comparison", xlim=(0, 57), ylim=(4e-17, 7e-5), yscale="log",
               xlabel="Complete update, seconds", ylabel="Optical HIGH relative L1 vs O0")
    axs[2].grid(axis="y", alpha=.3)
    axs[2].legend(handles=[Line2D([], [], marker=marker, linestyle="", color="#465d68", label=scene)
                           for scene, marker in (("B_SPH", "o"), ("E2_MOV", "s"))], loc="center left", fontsize=8)
    fig.suptitle("WL134 · Full historical sampling budgets")
    save(fig, out, "economics.png")


def frame_plot(run, out):
    scene = "B_SPH"
    with np.load(ROOT / "results/cam130a/scenes" / scene / "images_V0.npz") as ref:
        q = (ref["Q0"].astype(np.float64) + ref["Q1"].astype(np.float64)) / 2
        emitted = ((ref["cover0"].astype(np.float64) + ref["cover1"].astype(np.float64)) / 2)[..., 3] > 0
        settings = load(ROOT / "experiments/ecro_cam130a/protocol/protocol130a.json")["eval"]
        radius = settings["emit_dilate"]
        no_emit = ~binary_dilation(emitted, iterations=radius) if radius else ~emitted
        white = np.percentile((q @ LUMA)[no_emit], 99)
    keys = ("optical_HIGH", "RAW")
    arms = ("O0", "OC", "OD", "OCB")
    images = {}
    for name in arms:
        with np.load(run / "full" / f"{scene}_{name}.npz") as part:
            images[name] = {key: part[key] for key in keys}
    fig, ax = plt.subplots(2, 5, figsize=(14, 5.9), layout="constrained")
    for row, key in enumerate(keys):
        for col, name in enumerate(arms):
            ax[row, col].imshow(tone(images[name][key], white))
            ax[row, col].set_title(f"{name} · {key.replace('_', ' ')}", fontsize=9)
        delta = np.abs(images["OCB"][key] - images["O0"][key]).max(2)
        peak = max(float(delta.max()), 1e-30)
        exponent = int(np.floor(np.log10(peak)))
        scale = 10.0 ** exponent
        im = ax[row, -1].imshow(delta / scale, cmap="magma", vmin=0, vmax=peak / scale)
        ax[row, -1].set_title(f"OCB − O0 · max RGB", fontsize=9)
        fig.colorbar(im, ax=ax[row, -1], fraction=.056, label=rf"Radiance ($10^{{{exponent}}}$)")
    for a in ax.ravel():
        a.set_axis_off()
    fig.suptitle("B_SPH V0 · Optical HIGH and complete RAW", fontweight="bold")
    save(fig, out, "frames.png")


def historical_plot(run, hist, out):
    fig, ax = plt.subplots(2, 5, figsize=(13.2, 4.9), layout="constrained",
                           gridspec_kw={"height_ratios": (.48, 1)})
    for row, (wl, arm) in enumerate((("S128", "OCB"), ("L132", "OB"))):
        root = run / "historical"
        with np.load(root / f"{wl}_references.npz") as z:
            roi, reference, native, o0 = (z[key] for key in ("roi", "R0", "R1", "O0"))
        with np.load(root / f"{wl}_{arm}.npz") as z:
            candidate = (z["half0"] + z["half1"]) / 2
        yy, xx = np.nonzero(roi)
        crop = np.s_[max(0, yy.min() - 6):yy.max() + 7, max(0, xx.min() - 6):xx.max() + 7]
        white = np.percentile((reference @ LUMA)[roi], 99)
        for col, (name, array) in enumerate((("R0 reference", reference), ("R1 historical", native),
                                             ("O0 retained", o0), (arm + " candidate", candidate))):
            ax[row, col].imshow(tone(array[crop], white))
            ax[row, col].contour(roi[crop], levels=[.5], colors="w", linewidths=.4)
            ax[row, col].set_title(f"{wl} · {name}", fontsize=9)
        delta = np.abs(candidate - o0).max(2)[crop]
        exponent = int(np.floor(np.log10(max(float(delta.max()), 1e-30))))
        im = ax[row, 4].imshow(delta / 10. ** exponent, cmap="magma")
        ax[row, 4].set_title(f"{arm} − O0 · max RGB", fontsize=9)
        fig.colorbar(im, ax=ax[row, 4], fraction=.053, label=rf"Radiance ($10^{{{exponent}}}$)")
    for axis in ax.ravel():
        axis.set_axis_off()
    fig.suptitle("Historical matched families · Original ROI and exposure", fontweight="bold")
    save(fig, out, "witnesses.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), layout="constrained")
    for axis, (wl, row) in zip(axes, hist["witnesses"].items()):
        footprint = row["footprints"][wl]
        x = 100 * np.array(footprint["radial_edges_m"][:-1])
        for name, r in footprint["arms"].items():
            if name == "R2":
                continue
            axis.plot(x, r["radial_energy"], linewidth=1.2, label=name, color=COL.get(name))
        axis.set(title=f"{wl} radial profile", xlabel="Radius from R0 centroid (cm)", ylabel="Radiance sum in the ROI")
        axis.legend(ncols=3, fontsize=8)
    save(fig, out, "radial.png")


def row(values, header=False):
    tag = "th" if header else "td"
    return "<tr>" + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in values) + "</tr>"


def table(headers, rows):
    return "<table><thead>" + row(headers, True) + "</thead><tbody>" + "".join(row(v) for v in rows) + "</tbody></table>"


def write_review(out, full, hist, builds, zero, b, c, d, mixed, detail):
    modes = {"O0": "Retained WL133A", "OA": "Exact active queue", "OB": "Adaptive 10⁻⁴",
             "OC": "Compiled sphere", "OD": "Fitted sphere profile", "OCB": "Compiled + adaptive"}
    timings = []
    for label in LAB:
        t = full["B_SPH"][label]
        m = full["E2_MOV"].get(label)
        oc = max((r["resident_bytes"] for key, r in builds.items() if key.startswith(label + "/")), default=0)
        rel = t.get("images_vs_o0", {}).get("optical_HIGH", {}).get("rel_l1", 0) or 0
        timings.append((label, modes[label], f"{t['map_ms']/1000:.2f}", f"{t['complete_ms']/1000:.2f}",
                        f"{m['complete_ms']/1000:.2f}" if m else "—", f"{oc/1e6:.3f}",
                        f"{rel:.2g}", f"{t['memory']['peak_allocated']/1e6:.0f}"))
    witnesses = []
    for wl, data in hist["witnesses"].items():
        for name, metric in data["historic_controls"].items():
            witnesses.append((wl, name, f"{metric['eps']:.5f}", f"{metric['se']:.5f}", f"{metric['n_eff']:.2f}",
                              metric["verdict"], "—", "—", "—"))
        for name, status in data["cases"].items():
            metric = status["historic_metric"]
            footprint = data["footprints"][wl]["arms"][name]
            witnesses.append((wl, name, f"{metric['eps']:.5f}", f"{metric['se']:.5f}", f"{metric['n_eff']:.2f}",
                              metric["verdict"], f"{status['paired_roi']['rel_l1']:.2g}",
                              f"{footprint['peak_ratio']:.4f}", f"{footprint['centroid_shift_mm']:.3f}"))
    held = []
    for scene in ("B_SPH", "E2_MOV", "E4_TSPH2"):
        cr, dr = c["fixtures"][scene]["held"], d["fixtures"][scene]["held"]
        held.append((scene, cr["queries"], f"{cr['max_exit_position_m']:.2g}", f"{cr['max_exit_direction_l2']:.2g}",
                     f"{cr['flux_l1']:.2g}", f"{dr['flux_l1']:.2g}"))
    ledger = []
    for scene, fixture in b["fixtures"].items():
        control = fixture["cases"]["0.0001"]
        bound = control["entry_bound_check"]
        ledger.append((scene, control["candidate_ledger"]["orders"], f"{sum(control['omitted_rgb']):.3g}",
                       f"{sum(bound['bound_rgb']):.3g}", f"{sum(bound['exit_loss_rgb']):.3g}",
                       f"{sum(bound['receiver_l1_rgb']):.3g}", f"{control['candidate_ledger']['closure_rel']:.2g}"))
    scaling = []
    for label, case in detail["cases"].items():
        profile = case["profile_16384"]
        medians = [f"{case['batch_scaling'][size]['stats']['median']:.1f}" for size in ("2048", "16384", "205985")]
        scaling.append((label, *medians, f"{profile['kernel_launches']:,}", f"{profile['kernel_time_ms']:.1f}"))
    css = """*{box-sizing:border-box}body{font:15px/1.4 system-ui,Segoe UI,sans-serif;color:#182f3a;max-width:1160px;margin:24px auto;padding:0 22px}
    h1{font-size:31px;line-height:1.1;margin:5px 0 10px}h2{font-size:21px;margin:8px 0 10px}h3{font-size:15px;margin:12px 0 5px}
    p{margin:7px 0 10px}a{color:#176a60}table{width:100%;border-collapse:collapse;font-size:12px;margin:8px 0 12px}
    th,td{padding:4px 7px;text-align:left;border-bottom:1px solid #cbdcdd;vertical-align:top}th{background:#edf5f4}
    .callout{background:#edf5f4;border-left:3px solid #17786d;padding:8px 12px}
    .sheet{border-top:1px solid #cadbdf;padding-top:6px;margin:0 0 30px}.summary{border-top:3px solid #17786d}
    .flow{margin:7px 0;background:#eef5f4;padding:7px 10px}figure{margin:0}figure img{display:block;width:100%;height:auto;object-fit:contain;object-position:left center}
    figcaption{color:#405d68;font-size:12px;margin-top:8px}.meta{color:#405d68}code{font-family:Consolas,monospace}
    @page{size:A4 landscape;margin:11mm 13mm 12mm;@bottom-left{content:'WL134 · Reviewer package';font:8pt system-ui;color:#405d68}
    @bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#405d68}}
    @media print{html{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{margin:0;padding:0;max-width:none;font-size:10pt}.sheet{break-before:page;margin:0}.summary{break-before:auto}
    tr,figure{break-inside:avoid}figure img{max-height:150mm}h2{break-after:avoid}}"""
    output = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>WL134 | Internal optical transport economics</title>",
              f"<style>{css}</style></head><body><main>",
              "<section class='sheet summary'><p class='meta'>WL134 · Reviewer package</p><h1>Internal optical transport economics</h1>",
              "<p>Retained WL133A versus exact execution, bounded termination, a compiled sphere operator and an order-resolved functional profile. Full-budget matched frames on one RTX 5080.</p>",
              table(("Arm", "Mechanism", "B_SPH maps s", "B_SPH update s", "E2_MOV update s", "Intrinsic MB", "B_SPH HIGH rel L1", "B_SPH peak MB"), timings),
              "<p class='callout'>Full-budget update times are single synchronized replays per arm. Warm batch and camera measurements used repeated synchronized intervals. E2_MOV O0 is the authenticated Stage 0 replay. Peak memory here is allocated Torch memory during map construction.</p>",
              "<p>OC retained the sphere's measured optical fidelity through the rigid edit. OCB helped the tinted fixture and took longer than OC on both clear-sphere fixtures. The learned response and original optical depth stay fixed.</p>",
              "<h2>Execution graph</h2><div class='flow'><b>O0</b> · current entry → historical boundary response and geometry at each order → original exit sink → retained camera excursion</div>",
              "<div class='flow'><b>OA / OB</b> · current entry → compact active rows or account for bounded discarded throughput → original exit sink</div>",
              "<div class='flow'><b>OC / OD</b> · current entry and incidence plane → finite invariant response or fitted per-order weights → continuous exit positions and directions → fresh exterior receiver accumulation</div>",
              "<div class='flow'><b>OCB</b> · compiled operator → bounded active continuation → fresh maps and compiled smooth camera path</div></section>",
              "<section class='sheet'><h2>Held entry queries and invalidation</h2>",
              table(("Fixture", "Held entries", "OC max position Δ (m)", "OC max direction L2", "OC flux rel L1",
                     "OD flux rel L1"), held),
              f"<p>OC camera excursion on B_SPH V0 measured {c['camera_v0']['baseline']['stats']['median']:.1f} → "
              f"{c['camera_v0']['compiled']['stats']['median']:.1f} ms and "
              f"{c['camera_v0']['original_evaluated_rows']:,} → {c['camera_v0']['compiled_evaluated_rows']:,} learned-response rows. "
              "The pose edit reuses the intrinsic sphere binding. Absorption changes require a different intrinsic binding.</p>",
              f"<p>O0's eligible fixed-support E1_COL update took {zero['warm_fixed_support_update']['stats']['median']/1000:.3f} s after a "
              f"{zero['cold_basis_ms']/1000:.3f} s basis build. The compatible OC two-emitter E3_MIX control took "
              f"{mixed['basis_build_ms']/1000:.3f} s to build and {mixed['recompose_ms']:.1f} ms to recompose the maps. "
              "The two independently scaled E3_MIX contributions matched their combined maps bitwise.</p>",
              f"<p>OD stores {d['fixtures']['B_SPH']['resident_bytes']:,} profile bytes per medium. The cold sampled target build took "
              f"{d['fixtures']['B_SPH']['target_ms']:.2f} ms and profile packing {d['fixtures']['B_SPH']['fit_ms']:.3f} ms. "
              "All query weights were derived from the frozen WL130 splitter. The original output correspondence remains continuous.</p></section>",
              "<section class='sheet'><h2>Historical matched-family fidelity</h2>",
              table(("Witness", "Arm", "Debiased L2", "SE", "Eff. blocks", "Historical rule", "Paired ROI L1",
                     "Peak / R0", "Centroid shift mm"), witnesses),
              "<p>The two original map and camera halves use the historical ROI and masked block bootstrap. S128 alone falls below the "
              "historical 20-effective-block minimum, including O0. The paired column measures change to the retained operator. L132 "
              "combines lens-first FIX and room-first FIX. The sphere specialization does not apply to the lens.</p></section>"]
    for figure, title, caption in (
        ("orders.png", "Active state and per-order cost", "The order timer marks a production-sized first BOUNCE batch. The final diagnostic ran with desktop GPU activity and no foreign compute process. Its instrumented durations are separate from the primary complete-update measurements."),
        ("economics.png", "Measured accuracy and update cost", "Circles denote B_SPH and squares E2_MOV. Values below 1e−16 share the plotting floor."),
        ("frames.png", "Optical HIGH and complete RAW", "Every panel of the original B_SPH V0 workload uses the historical scene white point and display gamma. Residuals are absolute radiance."),
        ("witnesses.png", "Floor caustic and lens focal transport", "Each row uses its own historical R0 matched-family exposure and ROI. Residuals compare the tested candidate to the retained optical execution."),
        ("radial.png", "Historic footprint profiles", "Radii use the historical floor-space ROI coordinates and exact-reference centroid. Each curve reports energy in the original 2 cm rings."),
    ):
        output.append(f"<section class='sheet'><h2>{title}</h2><figure><img src='{figure}' alt='{title}'><figcaption>{caption}</figcaption></figure></section>")
    output.extend((
        "<section class='sheet'><h2>Residual accounting and batch scaling</h2><h3>Adaptive 10⁻⁴ control, summed RGB flux</h3>",
        table(("Fixture", "Last order", "Omitted", "Exit bound", "Exit loss", "Receiver L1", "Ledger closure rel"), ledger),
        "<p>The per-entry budget has roundoff slack (1 + 4 × 2⁻²⁴)⁶⁴. Each RGB channel satisfies the bounds independently. "
        "The energy ledger reconciles exit, absorption, masks, losses, trapped state and discarded continuation. "
        "TIR is a subset tag and is excluded from the physical mass sum. Full per-order RGB ledgers are in the numeric results.</p>",
        "<h3>Supplemental B_SPH BOUNCE batch profile</h3>",
        table(("Arm", "2,048 rows (ms)", "16,384 rows (ms)", "205,985 rows (ms)", "Launches at 16,384", "CUDA kernel time (ms)"), scaling),
        "<p>Wall times are medians of four synchronized repeats. Launch counts and summed CUDA kernel time come from a separate "
        "instrumented run at 16,384 rows. Desktop activity reached 31% at the start gate. These diagnostic timings have a separate "
        "provenance from the primary update comparisons.</p></section>",
        "<section class='sheet'><h2>Final mechanism assessment</h2>",
        table(("Arm", "Fidelity and reuse", "Economics and memory", "Readiness"), (
            ("OA", "Exact active states. The rough fallback preserves the original random stream.",
             "Small clear-sphere gain. The injected zero-flux control was 1.21× faster. Queue scratch is transient.",
             "Useful when states become exactly inactive."),
            ("OB", "Bounded outgoing mass with a paired optical residual. L132 retained historical adequacy.",
             "Reduced forward work in clear, TIR and absorptive cases. Budget state is transient.",
             "Requires an explicit local optical error budget."),
            ("OC", "Equivalent finite smooth-sphere composition. Retains both S128 halves pixelwise.",
             "1.63× static update, 1.70× rigid update and 1.52× camera side. Geometry constants occupy 32 bytes.",
             "Strongest fidelity and cost trade-off for tested smooth spheres."),
            ("OD", "Fitted sphere weights with continuous exit positions and directions. Held exit weights differ by about 10⁻⁶.",
             "4.76 MB per medium. B_SPH completed 0.45 s faster than OC in one replay.",
             "A stronger benefit over OC is unestablished."),
            ("OCB", "Sphere reuse with measurable discarded transport.",
             "E4_TSPH2 completed in 19.59 s versus OC at 30.60 s. Both clear-sphere updates took longer than OC.",
             "Conditional option for attenuation-heavy workloads."),
        )),
        "<p>OC leaves a meaningful receiver-map rebuild cost after an actual placement change. The workload scope covers an isolated "
        "smooth sphere, a lens approximation and a prism residual-bound control. General mesh, rough-interface and scene-level CoFLO "
        "economics remain open. The worklog records the 14 scoped architecture verdicts for owner review.</p></section>",
    ))
    output.append("""<section class='sheet'><h2>Provenance and interpretation</h2>
      <p>Baseline freeze <code>af26d008</code>. Candidate freezes <code>bc9f763b</code>, <code>1bb91da2</code>, <code>4c547ad0</code> and <code>32b966e9</code>. Stage D execution correction <code>46c70288</code>. Held matrix freeze <code>34cd8e9e</code>. Supplemental profiler <code>a07bcf36</code>. Witness runner correction <code>7c9cd9b2</code>.</p>
      <p>The residual criterion bounds outgoing radiometric mass by discarded positive throughput with a conservative finite-precision allowance. It permits noncontracting TIR. It does not by itself bound local relative error in the focal region.</p>
      <p>The reusable intrinsic state is separated from geometry-dependent entry rays, exterior flight and receiver accumulation. The moved sphere uses new local entries. The analytic sphere specialization does not supply a lens, rough or general-mesh operator.</p>
      <p>The worklog records the final scoped verdicts and adoption limits. Raw paired arrays, order ledgers, samples, timings and allocator measurements are under <code>results/opt134/primary</code>. <a href='../../docs/worklogs/134_WORKLOG_INTERNAL_OPTICAL_TRANSPORT_ECONOMICS.md'>Worklog</a> · <a href='../../experiments/ecro_opt134/protocol.json'>Protocol</a> · <a href='../../experiments/ecro_opt134/held_protocol.json'>Held evaluation</a> · <a href='metrics.json'>Numeric results</a> · <a href='manifest.json'>Package manifest</a>.</p>
    </section></main></body></html>""")
    (out / "index.html").write_text("\n".join(output), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run, out = args.run, args.out
    out.mkdir(parents=True, exist_ok=True)
    zero, b = load(run / "zero/baseline.json"), load(run / "b/b.json")
    a, c, d = (load(run / name) for name in ("a/a.json", "c/c.json", "d_confirm/d.json"))
    mixed = load(run / "full/E3_MIX_OC.json")
    full = {s: {key: load(v) for key in LAB if (v := run / "full" / f"{s}_{key}.json").exists()}
            for s in ("B_SPH", "E2_MOV", "E4_TSPH2")}
    full["E2_MOV"]["O0"] = {"map_ms": zero["moved_receiver_map_ms"], "complete_ms": zero["moved_update_ms"]}
    hist = load(run / "historical/historical.json")
    assert hist["complete"] and load(run / "full/identity.json")["complete"]
    detail = load(run / "profile.json")
    assert detail["complete"]
    builds = load(run / "full/identity.json")["operator_builds"]
    orders_plot(zero, b, detail, out)
    economics_plot(full, out)
    frame_plot(run, out)
    historical_plot(run, hist, out)
    write_review(out, full, hist, builds, zero, b, c, d, mixed, detail)
    raw = sorted(x for x in run.rglob("*.json") if x.is_file())
    (out / "metrics.json").write_text(json.dumps({
        "zero": zero, "A": a, "B": b, "C": c, "D": d, "full": full, "historic": hist, "builds": builds,
        "mixed_source_control": mixed, "per_order_and_batch_scaling": detail,
        "reports": {x.relative_to(run).as_posix(): sha(x) for x in raw},
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
