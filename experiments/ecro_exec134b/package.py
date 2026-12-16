"""Create the WL134B HTML, figures and reviewed numeric evidence from raw runs."""

import argparse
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
FIXTURES = {"sphere_bounce": "B_SPH BOUNCE", "sphere_fix": "B_SPH FIX",
            "prism_fix": "A_PRISM FIX", "lens_fix": "L132 FIX"}
COLORS = ("#29515a", "#9c7446", "#58798b", "#8981ac", "#14796b", "#315b80")


def tone(image, white):
    return np.clip(image / white, 0, 1) ** (1 / 2.2)


def object_figure(path, arm, out):
    fig, axes = plt.subplots(2, 5, figsize=(13.7, 5.5), layout="constrained")
    name = "B_SPH"
    with np.load(ROOT / f"results/cam130a/scenes/{name}/images_V0.npz") as old:
        q = (old["Q0"].astype(np.float64) + old["Q1"].astype(np.float64)) / 2
        mask = ((old["cover0"] + old["cover1"]) / 2)[..., 3] > 0
        config = json.loads((ROOT / "experiments/ecro_cam130a/protocol/protocol130a.json").read_text(encoding="utf-8"))
        radius = config["eval"]["emit_dilate"]
        external = ~binary_dilation(mask, iterations=radius) if radius else ~mask
        white = np.percentile((q @ LUMA)[external], 99)
    with np.load(path / f"{name}_O0.npz") as old, np.load(path / f"{name}_{arm}.npz") as new, \
         np.load(path / "E2_MOV_O0.npz") as moved0, np.load(path / f"E2_MOV_{arm}.npz") as moved:
        for row, key in enumerate(("optical_HIGH", "RAW")):
            for j, (arr, label) in enumerate(((old[key], "B_SPH O0"), (new[key], f"B_SPH {arm}"),
                                             (moved0[key], "E2_MOV O0"), (moved[key], f"E2_MOV {arm}"))):
                axes[row, j].imshow(tone(arr, white))
                axes[row, j].set_title(label + " · " + key.replace("_", " "), fontsize=9)
            delta = np.abs(moved[key] - moved0[key]).max(-1)
            max_value = float(delta.max())
            power = int(np.floor(np.log10(max(max_value, 1e-30))))
            im = axes[row, 4].imshow(delta * 10. ** (-power), cmap="magma", vmin=0,
                                     vmax=max(1, max_value * 10. ** (-power)))
            axes[row, 4].set_title("E2_MOV paired max |ΔRGB|", fontsize=9)
            fig.colorbar(im, ax=axes[row, 4], fraction=.05, label=f"Radiance ×10^{power}")
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.savefig(out / "frames.png", dpi=145)
    plt.close(fig)


def historic_figure(path, arm, out, historic):
    fig, axes = plt.subplots(2, 5, figsize=(13.8, 5.25), layout="constrained", gridspec_kw={"height_ratios": (.48, 1)})
    radial, plots = plt.subplots(1, 2, figsize=(11.2, 3.2), layout="constrained")
    for i, wl in enumerate(("S128", "L132")):
        with np.load(path / f"{wl}_{arm}.npz") as image:
            roi = image["roi"]
            xs, ys = np.nonzero(roi)
            crop = np.s_[max(0, xs.min()-6):xs.max()+7, max(0, ys.min()-6):ys.max()+7]
            white = np.percentile((image["R0"] @ LUMA)[roi], 99)
            for j, key in enumerate(("R0", "R1", "O0", arm)):
                axes[i, j].imshow(tone(image[key][crop], white))
                axes[i, j].contour(roi[crop], levels=[.5], colors="white", linewidths=.5)
                axes[i, j].set_title(f"{wl} · {key}", fontsize=9)
            delta = np.abs(image[arm] - image["O0"]).max(-1)[crop]
            max_value = float(delta.max())
            axes[i, 4].set_title(f"{wl} · paired max |ΔRGB|", fontsize=9)
            if max_value == 0:
                axes[i, 4].imshow(delta, cmap="magma", vmin=0, vmax=1)
                axes[i, 4].text(.5, .5, "Pixelwise equal", color="white", fontsize=9,
                                ha="center", va="center", transform=axes[i, 4].transAxes)
            else:
                power = int(np.floor(np.log10(max_value)))
                m = axes[i, 4].imshow(delta * 10. ** (-power), cmap="magma", vmin=0, vmax=max(1, max_value * 10. ** (-power)))
                fig.colorbar(m, ax=axes[i, 4], fraction=.05, label=f"Radiance ×10^{power}")
        row = historic[wl]["footprint"][wl]
        for color, (label, trace) in zip(COLORS, row["arms"].items()):
            bins = 100 * np.asarray(row["radial_edges_m"][:-1])
            plots[i].plot(bins, trace["radial_energy"], color=color, label=label, lw=1.5)
        plots[i].set(title=wl, xlabel="Distance from R0 centroid (cm)", ylabel="ROI radiance sum")
        plots[i].legend(fontsize=8)
    for ax in axes.ravel():
        ax.set_axis_off()
    fig.savefig(out / "witnesses.png", dpi=145)
    radial.savefig(out / "radial.png", dpi=145)
    plt.close(fig)
    plt.close(radial)


def economics_image(full, trace, final, out):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), layout="constrained")
    cases = [(s, full[s]) for s in ("B_SPH", "E2_MOV", "E4_TSPH2")]
    set_arms = tuple(dict.fromkeys(("O0", "A", "AB", "ABC", final)))
    for i, ((scene, data), clr) in enumerate(zip(cases, COLORS)):
        items = [(arm, data[arm]) for arm in set_arms if arm in data]
        offsets = np.arange(len(items)) + i * 5.6
        maps = [v["maps"]["wall_ms"] / 1000 for _, v in items]
        rest = [(v["frame"]["wall_ms"] + v["binding"]["wall_ms"]) / 1000 for _, v in items]
        axes[0].bar(offsets, maps, width=.7, color=clr)
        axes[0].bar(offsets, rest, width=.7, bottom=maps, color=clr, alpha=.38)
        for x, (arm, _), y in zip(offsets, items, np.asarray(maps) + rest):
            axes[0].text(x, -2.3, arm, ha="center", va="top", fontsize=7)
            axes[0].text(x, y+.9, f"{y:.1f}", ha="center", fontsize=7)
        axes[0].text(np.mean(offsets), 2, scene, color="white", ha="center", fontsize=7)
    axes[0].set(title="Complete update", ylabel="Seconds", ylim=(-5.5, 65), xticks=[])
    labels = ("sphere_bounce", "prism_fix", "lens_fix")
    for i, label in enumerate(labels):
        for j, arm in enumerate(("O0", "A", final)):
            row = trace[f"trial/{label}_{arm}/16384/plain"]
            axes[1].bar(i + .24*(j-1), row["kernel_count"] / 1000, width=.22, color=COLORS[j], label=arm if i == 0 else None)
            axes[2].bar(i + .24*(j-1), row["api_wait_union_ms"], width=.22, color=COLORS[j], label=arm if i == 0 else None)
    for ax, title, y in zip(axes[1:], ("CUDA launch count", "Host CUDA wait interval union"), ("Thousands of kernels", "Milliseconds")):
        ax.set(title=title, ylabel=y, xticks=range(3), xticklabels=("Sphere", "Prism", "Lens"))
        ax.legend(fontsize=8)
    fig.savefig(out / "economics.png", dpi=150)
    plt.close(fig)


def table(headers, data):
    def row(items, tag):
        return "<tr>" + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in items) + "</tr>"
    return "<table><thead>" + row(headers, "th") + "</thead><tbody>" + "".join(row(v, "td") for v in data) + "</tbody></table>"


def timing(raw):
    return median(x["wall_ms"] for x in raw)


def handle(out, title, *parts):
    out.append(f"<section class='sheet'><h2>{title}</h2>" + "\n".join(parts) + "</section>")


def shot(path, title, caption):
    return f"<figure><img alt='{title}' src='{path}'><figcaption>{caption}</figcaption></figure>"


def write_page(run, raw, out):
    final = raw["final_arm"]
    full, trace, historic = raw["full"], raw["trace"]["cases"], raw["historical"]
    object_figure(run / "full", final, out)
    historic_figure(run / "held", final, out, historic)
    economics_image(full, trace, final, out)
    css = """*{box-sizing:border-box}body{font:15px/1.38 system-ui,Segoe UI,sans-serif;color:#182f39;max-width:1170px;margin:22px auto;padding:0 22px}
    h1{font-size:31px;line-height:1.1;margin:6px 0 11px}h2{font-size:21px;margin:8px 0 10px}h3{font-size:14px;margin:10px 0 6px}
    p{margin:7px 0 10px}a{color:#186f61}table{width:100%;border-collapse:collapse;font-size:12px;margin:7px 0 11px}
    th,td{padding:4px 7px;text-align:left;border-bottom:1px solid #cbdbde;vertical-align:top}th{background:#edf5f3}
    .sheet{border-top:1px solid #cadbdf;padding-top:6px;margin:0 0 26px}.summary{border-top:3px solid #18796a}
    .flow,.callout{padding:7px 10px;background:#eef5f4;margin:7px 0}.callout{border-left:3px solid #18796a}
    figure{margin:0}figure img{display:block;width:100%;height:auto;object-fit:contain;object-position:left center}figcaption,.meta{font-size:12px;color:#425f68}
    @page{size:A4 landscape;margin:11mm 13mm 12mm;@bottom-left{content:'WL134B · Reviewer package';font:8pt system-ui;color:#425f68}
    @bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#425f68}}
    @media print{html{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{margin:0;padding:0;max-width:none;font-size:10pt}
    .sheet{break-before:page;margin:0}.summary{break-before:auto}figure img{max-height:150mm}tr,figure{break-inside:avoid}h2{break-after:avoid}}"""
    doc = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>WL134B | Geometry-general device-side optical addressing</title>",
           f"<style>{css}</style><body><main><section class='sheet summary'><p class='meta'>WL134B · Reviewer package</p>",
           "<h1>Geometry-general device-side optical addressing</h1>",
           "<p class='callout'>The experiment measures exact current-query execution changes. The original learned response, source support, 64-order path and retained camera are used throughout.</p>",
           f"<p>Full-budget B_SPH changed from {full['B_SPH']['O0']['complete_ms']/1000:.2f} to {full['B_SPH'][final]['complete_ms']/1000:.2f} s. "
           f"E2_MOV changed from {full['E2_MOV']['O0']['complete_ms']/1000:.2f} to {full['E2_MOV'][final]['complete_ms']/1000:.2f} s. "
           "Both historical S128 and L132 pairs preserve the authenticated output pixelwise.</p>",
           "<div class='flow'><b>O0</b> · current exit → per-face host predicates and indexed scatter → port deposit → original exterior query → repeated receiver binning and selected payloads</div>",
           "<div class='flow'><b>A</b> · retain actual receiver selection → generate one address and RGB payload → reuse for family and order maps → keep separate TIR selection</div>",
           "<div class='flow'><b>B</b> · current face and point → indexed geometry descriptor and reference tangent → current normal and directional bin → exact port deposit</div>",
           "<div class='flow'><b>C</b> · bind the current emitter position → unchanged exterior hit and occlusion → one coordinate quantization and receiver metadata lookup</div>",
           "<div class='flow'><b>D</b> · one local NVRTC kernel assembles current normal inputs inside the original compositor → retain original Torch normalization</div>",
           f"<p><b>Final evaluated arm {final}</b> combines the measured sink changes. The same row-wise addressing operator handles the admitted sphere, prism and lens descriptors. The optical path and renderer are outside the changed sink.</p></section>"]

    vals = []
    compared = tuple(dict.fromkeys(("O0", "A", "B", "C", "AB", "ABC", final)))
    for name, case in raw["compact"]["cases"].items():
        for n, size in case["sizes"].items():
            timings = size["times"]
            baseline = timing(timings["O0"])
            vals.append((FIXTURES[name], f"{int(n):,}", *(f"{timing(timings[k]):.1f}" for k in compared),
                         f"{baseline/timing(timings[final]):.2f}×"))
    handle(doc, "Independent and cumulative execution timings",
           table(("Fixture", "Rows", *(f"{k} ms" for k in compared), "Compared speedup"), vals),
           "<p>The compact comparisons use five synchronized, rotated or reversed measurements after two warm-ups. All arms consume the same tensors in a given case. Full-budget and profiler durations have distinct timing boundaries.</p>")

    rows = []
    for label, evidence in raw["corrected_address_audit"]["cases"].items():
        for mode in ("real", "seams"):
            c = evidence[mode]
            rows.append((FIXTURES[label], mode, f"{c['rows']:,}", c["bad_patch"], c["bad_bin"], f"{c['frame_max_abs']:.2g}",
                         f"{c['coordinate_max_abs']:.2g}", f"{c['zero_flux_rows']:,}", evidence["descriptor"]["boundary_bytes"]))
    handle(doc, "Discrete boundary and receiver correctness",
           table(("Fixture", "Regime", "Rows checked", "Patch differences", "Angular differences", "Frame max Δ", "Coordinates max Δ", "Zero RGB rows", "Boundary bytes"), rows),
           "<p>The initial dense division differed at exact prism seams. The confirmed candidate reproduces the original scalar reciprocal multiplication. The one-cell primitive descriptor omits unused fractional coordinates.</p>",
           "<p>Exterior first-hit, selected receiver indices and RGB payload were checked directly against the original query. Separate tests cover invalid receiver faces, duplicates, exact zero RGB, a current translated and rotated pose, stale-placement rejection and a changed emitter. The rough witness uses the same sink and original stochastic response.</p>")

    metrics = []
    memory = []
    for label in ("sphere_bounce", "prism_fix", "lens_fix"):
        for arm in ("O0", "A", final):
            row = trace[f"trial/{label}_{arm}/16384/plain"]
            metrics.append((FIXTURES[label], arm, f"{row['wall_ms']:.1f}", f"{row['gpu_busy_ms']:.1f}",
                            f"{row['kernel_count']:,}", f"{row['api_count']:,}", f"{row['copy_count']:,}",
                            f"{row['api_wait_union_ms']:.1f}"))
        stats = raw["compact"]["cases"][label]["sizes"]["16384"]["times"]
        base_alloc, final_alloc = (median(x["torch_allocator_delta"]["allocation.all.allocated"] for x in stats[a])
                                   for a in ("O0", final))
        base_peak, final_peak = (max(x["torch_memory"]["peak_allocated"] for x in stats[a]) / 1e6
                                 for a in ("O0", final))
        memory.append((FIXTURES[label], f"{base_alloc:,.0f}", f"{final_alloc:,.0f}", f"{base_peak:.2f}", f"{final_peak:.2f}"))
    handle(doc, "Kernel launches, synchronization and memory",
           table(("Fixture", "Arm", "Trace ms", "GPU union ms", "Kernels", "CUDA APIs", "Copies", "Wait union ms"), metrics),
           table(("Fixture", "O0 allocation requests", f"{final} allocation requests", "O0 Torch peak MB", f"{final} Torch peak MB"), memory),
           "<p>These Nsight ranges attribute kernels to initiating CUDA API calls. A second Python context was observed during profiling. Profiler durations are observational. The allocation table uses the separate uninstrumented repeats, where the monitor observed no other compute context.</p>")

    timings = []
    for label, c in raw["contracts"]["cases"].items():
        subs = c["selected_order_7_substage"]
        timings.append((FIXTURES[label], *(f"{timing(v):.3f}" for v in subs.values()), c["resident"]["boundary_bytes"], c["resident"]["receiver_bytes"]))
    handle(doc, "Boundary, exterior flight and receiver substage costs",
           table(("Fixture", "Boundary O0 ms", "Boundary B ms", "Flight O0 ms", "Bound flight C ms", "Receiver O0 ms", "Receiver C ms", "Boundary bytes", "Receiver bytes"), timings),
           "<p>One identical 16,384-row exit group is used per substage. The exterior solver remains the replaceable original backend. The measured change is in repeated emitter transfer and downstream receiver addressing. Source spans and memory accounting are recorded separately for all matched ranges.</p>")

    updates = []
    for scene in ("B_SPH", "E2_MOV", "E4_TSPH2"):
        for arm, row in full[scene].items():
            updates.append((scene, arm, f"{row['binding']['wall_ms']:.3f}", f"{row['maps']['wall_ms']/1000:.3f}",
                            f"{row['frame']['wall_ms']/1000:.3f}", f"{row['complete_ms']/1000:.3f}",
                            f"{row['image_parity']['optical_HIGH']['relative_l1'] or 0:.3g}",
                            f"{row['image_parity']['RAW']['relative_l1'] or 0:.3g}"))
    mix = raw["mixed"]
    warm = timing(mix["warm_recomposition"]["rgb_basis_apply"])
    rgb_edit = mix.get("warm_colour_edit_to_frame", {}).get("colour_edit_to_frame")
    warm_text = f"Warm colour edit through frame generation measured {timing(rgb_edit)/1000:.3f} s." if rgb_edit else ""
    handle(doc, "Original-budget optical and dynamic updates",
           table(("Scene", "Arm", "Bind ms", "Maps s", "Frame s", "Complete s", "HIGH rel L1", "RAW rel L1"), updates),
           "<p>Each row is one complete synchronized replay with original FIX/BOUNCE support and current-geometry entry states. Bind cost is included. E4 uses a source with exactly zero green.</p>",
           f"<p>E3's original two-emitter RGB basis took {mix['cold_build']['wall_ms']/1000:.3f} s to build with {final} and "
           f"retained {mix['rgb_basis_resident_bytes']/1e6:.1f} MB. Warm map recomposition took {warm:.2f} ms. {warm_text} "
           "The basis rejects changed support.</p>")
    residual = []
    for fixture in ("sphere_bounce", "prism_fix", "lens_fix"):
        row = trace[f"trial/{fixture}_{final}/16384/annotated"]
        leading = sorted((x for x in row["source_call_sites"] if x["site"] != "—"),
                         key=lambda x: x["cpu_exclusive_ns"], reverse=True)[:3]
        residual.append((FIXTURES[fixture], *(f"{x['phase'].replace('_', ' ')} · {x['cpu_exclusive_ns']/1e6:.1f} ms"
                                                for x in leading)))
    handle(doc, "Cumulative economics and remaining work", shot("economics.png", "Update timings and correlated costs",
           "Opaque segments contain receiver-map construction. Translucent segments contain bind and frame work. The other panels show separate bounded Nsight captures."),
           table(("Fixture", "Largest exclusive host span", "Second", "Third"), residual),
           "<p>The annotated spans include API calls and waits. GPU execution can overlap those spans. The table identifies observed remaining work.</p>")
    handle(doc, "Optical HIGH and complete RAW", shot("frames.png", "Static and moved optical output",
           "Original exposure for B_SPH V0 applies to both views. Absolute residuals use their own labelled scale. Optical HIGH exposes transport differences independently of the full frame."))
    handle(doc, "Historical caustic and focal correspondence", shot("witnesses.png", "WL130B concentrated-light witnesses",
           "Each row uses the historical path family, ROI and R0-matched exposure. The native scalar result R1 is a historical information-loss control."))
    witnesses = []
    for name, case in historic.items():
        for key in ("O0", final):
            x = case["historical"][key]
            f = case["footprint"][name]["arms"][key]
            witnesses.append((name, key, f"{x['eps']:.5f}", f"{x['se']:.5f}", f"{x['n_eff']:.2f}", x["verdict"],
                              f"{f['peak_ratio']:.4f}", f"{f['centroid_shift_mm']:.4f}",
                              f"{case['paired_roi']['rel_l1'] or 0:.2g}" if key == final else "—"))
    handle(doc, "Historical footprint and assessment", table(("Witness", "Arm", "Debiased L2", "SE", "Eff. blocks", "Historical rule", "Peak / R0", "Centroid Δ mm", "Paired rel L1"), witnesses),
           shot("radial.png", "Historical radial energy", "Distance is measured in the original floor plane relative to R0's centroid. Paired parity and historical physical qualification are reported separately."))
    handle(doc, "Provenance and scope",
           "<p>Experiment coverage includes the authenticated original-budget geometry edit, absorptive zero-green source, two-emitter reuse, held history and rough RNG. The worklog assigns the separate final dispositions and explains the compilation decision.</p>",
           "<p>General arbitrary-mesh execution, integration into a future carrier and scene-level CoFLO speedup remain open. Runtime experiments are local to this batch.</p>",
           "<p><a href='../../docs/worklogs/134B_WORKLOG_GEOMETRY_GENERAL_DEVICE_SIDE_OPTICAL_ADDRESSING.md'>Worklog</a> · <a href='../../experiments/ecro_exec134b/protocol.json'>Protocol</a> · <a href='../../experiments/ecro_exec134b/held_protocol.json'>Held matrix</a> · <a href='metrics.json'>Numeric evidence</a> · <a href='manifest.json'>Manifest</a></p>")
    doc.append("</main></body></html>")
    (out / "index.html").write_text("\n".join(doc) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    write_page(args.run, json.loads((args.out / "metrics.json").read_text(encoding="utf-8")), args.out)
