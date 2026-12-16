"""Build a standalone WL134A reviewer package from the finished diagnostic evidence."""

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

NS = 1_000_000
COLORS = ("#226c64", "#386080", "#a86c39", "#855780", "#6a7f85")
FIXTURES = ("sphere_bounce", "prism_fix", "lens_fix")
LABEL = {"sphere_bounce": "B_SPH BOUNCE", "sphere_fix": "B_SPH FIX", "prism_fix": "A_PRISM FIX",
         "lens_fix": "L132 FIX", "camera": "B_SPH V1 camera"}
ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def avg(rows):
    return median(r["wall_ms"] for r in rows)


def cell(*value):
    return tuple(str(x) for x in value)


def table(columns, rows):
    def render(items, tag):
        return "<tr>" + "".join(f"<{tag}>{html.escape(str(v))}</{tag}>" for v in items) + "</tr>"
    return "<table><thead>" + render(columns, "th") + "</thead><tbody>" + "".join(render(row, "td") for row in rows) + "</tbody></table>"


def chart(fig, out, name):
    fig.savefig(out / name, dpi=155)
    plt.close(fig)


def timeline(trace, out):
    data = trace["timeline_excerpt"]
    width = min(data["width_ms"], 25)
    bins = np.linspace(0, width, 251)
    fig, ax = plt.subplots(figsize=(12.7, 3.75), layout="constrained")
    palettes = {"boundary": "#845a89", "network": "#355f85", "exterior": "#147a70", "other": "#8199a0"}

    def cpu_group(name):
        if name.startswith(("receiver", "exterior", "world_transform")):
            return "exterior"
        if name.startswith(("exit_boundary", "port_", "port")):
            return "boundary"
        if name.startswith(("network", "feature", "branch_weights", "boundary_kinematics")):
            return "network"
        return "other"

    for lo, hi, group in data["main_thread_nvtx"]:
        if lo < width:
            ax.broken_barh([(lo, min(hi, width) - lo)], (3.5, .68), facecolors=palettes[cpu_group(group)])
    for y, key, color in ((2.5, "launch_api", "#366184"), (1.5, "api_wait", "#b06439"), (.5, "device", "#167b67")):
        channel = np.zeros(len(bins) - 1)
        for lo, hi, _ in data[key]:
            channel += np.maximum(0, np.minimum(bins[1:], hi) - np.maximum(bins[:-1], lo))
        ax.bar(bins[:-1], .69 * np.clip(channel / np.diff(bins), 0, 1), bottom=y, width=np.diff(bins),
               align="edge", color=color, linewidth=0)
    ax.set(xlim=(0, width), ylim=(.25, 4.5), yticks=(.85, 1.85, 2.85, 3.85),
           yticklabels=("GPU kernels/copies", "Host API waiting", "Host launch APIs", "Host source phases"),
           xlabel="Milliseconds since start of first interior order",
           title="B_SPH BOUNCE · synchronized 16,384-row range · same capture clock")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=color, label=name) for name, color in palettes.items()],
              loc="upper center", bbox_to_anchor=(.5, -.19), ncols=4, frameon=False)
    ax.grid(axis="x", alpha=.22)
    chart(fig, out, "timeline.png")


def order_plot(atr, sink, causal, out):
    fig, axes = plt.subplots(2, 3, figsize=(13.3, 6.3), layout="constrained", sharex=True)
    for col, name in enumerate(FIXTURES):
        row = atr[name]["16384"]["annotated"]["per_order"]
        range_orders = np.arange(1, 65)
        results = []
        for k in range_orders:
            groups = row[str(k)]
            porter = sum(v["cpu_exclusive_ns"] for key, v in groups.items() if key.startswith("exit_boundary"))
            exterior = sum(v["cpu_exclusive_ns"] for key, v in groups.items() if key.startswith(("exterior", "receiver", "world_transform")))
            network = sum(v["cpu_exclusive_ns"] for key, v in groups.items() if key.startswith(("network", "feature", "branch_weights")))
            total = sum(v["cpu_exclusive_ns"] for key, v in groups.items() if key not in ("uncorrelated_gpu", "other_host_thread"))
            results.append((porter, exterior, network, max(total - porter - exterior - network, 0)))
        axes[0, col].stackplot(range_orders, (np.asarray(results) / NS).T, colors=COLORS[:4], alpha=.86,
                               labels=("Boundary address + deposit", "Exterior / receiver", "Features / learned", "Other annotated host"))
        axes[0, col].set(title=LABEL[name], ylabel="Host span, ms" if col == 0 else None)
        state = sink["cases"][name]["per_order"]
        exits = causal["cases"][name]["branch_counts"][1:]
        axes[1, col].plot(range_orders, [x["processed"] for x in state], label="Processed", color="#28434d", lw=1.7)
        axes[1, col].plot(range_orders, [x["active"] for x in state], label="Active", color=COLORS[1], linestyle="--")
        axes[1, col].plot(range_orders, [x["positive_exit_rows"] for x in exits], label="Positive exits", color=COLORS[2])
        axes[1, col].set(xlabel="Interior order", ylabel="Atom rows" if col == 0 else None, ylim=(0, 18100))
    axes[0, 0].legend(loc="upper right", fontsize=7)
    axes[1, 0].legend(loc="lower left", fontsize=8)
    fig.suptitle("The original sink processes every materialized exit row")
    chart(fig, out, "orders.png")


def css():
    return """*{box-sizing:border-box}body{font:15px/1.37 system-ui,Segoe UI,sans-serif;color:#18323a;max-width:1170px;margin:22px auto;padding:0 22px}
    h1{font-size:32px;line-height:1.09;margin:5px 0 10px}h2{font-size:21px;margin:8px 0 10px}h3{font-size:15px;margin:11px 0 5px}
    p{margin:7px 0 10px}a{color:#176a60}table{width:100%;border-collapse:collapse;font-size:12px;margin:7px 0 11px}
    th,td{padding:4px 7px;text-align:left;border-bottom:1px solid #cbdddc;vertical-align:top}th{background:#edf5f3}
    .callout,.flow{background:#edf5f3;padding:8px 11px}.callout{border-left:3px solid #247b6c}.flow{margin:6px 0}
    .sheet{border-top:1px solid #cadbdf;padding-top:6px;margin:0 0 28px}.summary{border-top:3px solid #247b6c}
    figure{margin:0}figure img{display:block;width:100%;height:auto;object-fit:contain;object-position:left center}
    figcaption,.meta{color:#41616b;font-size:12px}code{font-family:Consolas,monospace}
    @page{size:A4 landscape;margin:11mm 13mm 12mm;@bottom-left{content:'WL134A · Reviewer package';font:8pt system-ui;color:#41616b}
    @bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#41616b}}
    @media print{html{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{margin:0;padding:0;max-width:none;font-size:10pt}
    .sheet{break-before:page;margin:0}.summary{break-before:auto}tr,figure{break-inside:avoid}figure img{max-height:149mm}h2{break-after:avoid}}"""


def section(out, heading, *body):
    out.append(f"<section class='sheet'><h2>{heading}</h2>" + "\n".join(body) + "</section>")


def figure(name, heading, caption):
    return f"<figure><img src='{name}' alt='{heading}'><figcaption>{caption}</figcaption></figure>"


def ranked(row, key):
    values = sorted(row["source_call_sites"], key=lambda q: q[key], reverse=True)[:9]
    return table(("Call site", "Operation", "Invocations", "Host span ms", "Kernels", "GPU sum ms", "Wait API calls", "Wait sum ms"),
                 ((x["site"], x["phase"].replace("_", " "), x["calls"], f"{x['cpu_exclusive_ns']/NS:.2f}",
                   f"{x['kernel_count']:,}", f"{x['kernel_ns']/NS:.2f}", x["wait_count"], f"{x['wait_ns']/NS:.2f}") for x in values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run, out = args.run, args.out
    args.out.mkdir(parents=True, exist_ok=True)
    tier1, complete, sink, causal = (load(run / f"{name}.json") for name in ("tier1", "complete", "sink", "causal"))
    assert all(x["complete"] for x in (tier1, complete, sink, causal))
    locked = load(run / "bounce_tier1.json")
    assert locked["complete"]
    tier1["cases"]["sphere_bounce_locked"] = locked["cases"]["sphere_bounce"]
    verified = load(run / "verification.json")
    atr = {}
    for label in LABEL:
        trace = load(run / f"trace_{label}.attribution.json")["cases"]
        atr[label] = {n: {tag: trace[f"trial/{label}/{n}/{tag}"] for tag in ("plain", "annotated")}
                      for n in tier1["cases"][label]["sizes"]}
    deep = load(run / "trace_deep_sphere_bounce.attribution.json")["cases"]["trial/sphere_bounce/16384/annotated"]
    extra = load(run / "trace_causal.attribution.json")["cases"]
    sphere = atr["sphere_bounce"]["16384"]["annotated"]
    timeline(sphere, out)
    order_plot(atr, sink, causal, out)

    doc = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>WL134A | General optical execution overhead</title>",
           f"<style>{css()}</style></head><body><main>", "<section class='sheet summary'><p class='meta'>WL134A · Reviewer package</p>",
           "<h1>General optical execution overhead attribution</h1>",
           "<p class='callout'>The strongest shared cost lies in preparing the original exit sink. Boundary addressing repeatedly evaluates face predicates on the host and materializes dynamically sized indices. Exterior flight and receiver addressing contribute many small CUDA kernels. Accumulation with prepared addresses is small in the bounded replay.</p>",
           f"<p>The full B_SPH replay took {complete['complete_ms']/1000:.2f} s, including {complete['maps']['wall_ms']/1000:.2f} s for original-budget receiver maps. Both archived receiver families reproduced bitwise. The diagnostic ranges below preserve the original 64-order forward execution and kept the retained camera policy.</p>",
           "<h2>Actual execution graph</h2>",
           "<div class='flow'><b>FIX / BOUNCE source → entry</b> · historical emitter or room atoms → object-local position, face, direction and incident RGB → boundary K → exterior reflection + interior continuation</div>",
           "<div class='flow'><b>Each original interior order</b> · geometry flight → validity + Beer attenuation → frozen response and branch kinematics → weighted exit + updated continuation → host any predicate</div>",
           "<div class='flow'><b>Sink for each exit group</b> · object-local patch/bin and boundary deposit → rigid transform → six-plane room hit and light occlusion → receiver bins → family, TIR and grouped-order deposits</div>",
           "<div class='flow'><b>Retained camera path</b> · Torch camera sampling and domain mask → smooth chain and original importance policy → exterior continuation and irradiance → host-staged Dr.Jit native walk → Torch readout</div>",
           "<p>The evidence covers the general composition used by sphere, prism and lens fixtures. The completed diagnostic does not establish a general runtime speedup.</p></section>"]

    basic = []
    for name, items in atr.items():
        for size, traces in items.items():
            base = avg(tier1["cases"][name]["sizes"][size]["timings"])
            tr, an = traces["plain"], traces["annotated"]
            basic.append(cell(LABEL[name], size, f"{base:.1f}", f"{tr['wall_ms']:.1f}", f"{an['wall_ms']:.1f}",
                              f"{tr['gpu_busy_ms']:.1f}", f"{tr['kernel_sum_ms']:.1f}", f"{tr['kernel_count']:,}",
                              f"{tr['api_count']:,}", f"{tr['copy_count']:,}"))
    section(doc, "Original cost and batch-size dependence",
            table(("Workload", "Rows", "Untraced ms", "Trace ms", "Annotated ms", "GPU union ms", "Kernel sum ms", "Kernels", "API calls", "Copies"), basic),
            "<p>Uninstrumented measurements are five-repeat medians. Each correlated entry is one synchronized Nsight range. The initial BOUNCE ranges regenerate the historical room state. A serialized-input repeat in the numeric evidence verifies exact cross-tier input identity for that workload. GPU union and kernel sum describe the same trace.</p>",
            "<p>Sphere BOUNCE scales weakly from 2,048 to 16,384 rows. Lens rises much more at its production size as its original interior geometry work increases. The three sphere points provide a local scaling observation.</p>")
    cpu = []
    for name in (*FIXTURES, "camera"):
        tr = atr[name]["V1" if name == "camera" else "16384"]["plain"]
        cpu.append(cell(LABEL[name], *(f"{tr[k]:.1f}" for k in ("gpu_wait_overlap_ms", "gpu_exclusive_of_api_wait_ms",
                        "api_wait_exclusive_of_gpu_ms", "neither_gpu_nor_api_wait_ms", "gpu_idle_during_launch_api_ms")),
                        f"{tr['api_start_to_kernel_start']['p50_us']:.1f} / {tr['api_start_to_kernel_start']['p95_us']:.1f}"))
    section(doc, "Correlated CPU and GPU timeline",
            figure("timeline.png", "Correlated sphere timeline", "GPU, API wait and launch lanes show occupied fractions of 0.1 ms bins. Source spans indicate the initiating host call sites. A host span includes any CUDA calls it issued."),
            table(("Workload", "GPU + wait ms", "GPU without wait ms", "Wait without GPU ms", "Neither ms", "GPU idle during launch API ms", "API start → kernel p50 / p95 μs"), cpu),
            "<p>The first four timing columns partition each trace window without double counting. The last duration can overlap the preceding categories. CPU scheduler slices and device-global activity from other processes are outside this capture.</p>")
    section(doc, "Ranked host elapsed spans", ranked(sphere, "cpu_exclusive_ns"),
            "<p>The nine largest exclusive source spans are from the 16,384-row sphere BOUNCE annotation. Host span includes Python, framework work, API calls and possible scheduling. It does not measure exclusive Python compute.</p>")
    section(doc, "Ranked CUDA kernel sources", ranked(sphere, "kernel_count"),
            "<p>Launch attribution uses CUDA API correlation IDs and the initiating CPU NVTX leaf. Largest kernel source and largest wait source differ. Per-kernel mean, median, p95 and implementation groups are in the numeric evidence.</p>")
    detail = [x for x in deep["source_call_sites"] if x["phase"].startswith("port_")]
    mem = []
    for name, size in [(x, "16384") for x in FIXTURES] + [("camera", "V1")]:
        stats = atr[name][size]["plain"]
        framework = tier1["cases"][name]["sizes"][size]["timings"]
        mem.append(cell(LABEL[name], int(median(z["torch_allocator_delta"]["allocation.all.allocated"] for z in framework)),
                        max(z["torch_memory"]["peak_allocated"] for z in framework) // 1_000_000,
                        max(z["torch_memory"]["reserved"] for z in framework) // 1_000_000,
                        sum(x["events"] for x in stats["device_memory_usage_events"].values()),
                        f"{stats['copy_bytes_by_kind'].get('8', 0)/1e6:.2f}",
                        f"{stats['copy_bytes_by_kind'].get('2', 0)/1e6:.3f}",
                        f"{stats['copy_bytes_by_kind'].get('1', 0)/1e6:.3f}"))
    section(doc, "Dynamic shapes, allocation and copies",
            table(("Port call site", "Operation", "Range entries", "CUDA wait calls", "CPU span ms", "Kernel count"),
                  ((x["site"], x["phase"].replace("_", " "), x["calls"], x["wait_count"], f"{x['cpu_exclusive_ns']/NS:.1f}", x["kernel_count"]) for x in detail)),
            table(("Workload", "Torch allocations", "Torch peak MB", "Torch reserved MB", "CUDA memory events", "D→D MB", "D→H MB", "H→D MB"), mem),
            "<p>Host any decisions and dynamic index materialization make frequent, small reads. The dominant byte volume in forward traces is device-to-device. Torch allocation requests reuse cached segments. The Nsight memory event column is confined to the measured warm range.</p>")
    section(doc, "Per-order substage cost and state",
            figure("orders.png", "Per-order substage host spans and optical states", "Host spans are exclusive NVTX intervals. Atom counts come from a separate bounded diagnostic. An exit can retain zero RGB mass; the original sink still processes its materialized row."),
            "<p>Source timings, launch counts, wait durations, active rows, exit rows, receiver hits and RGB ledger values for all orders are in the numeric evidence. Estimated state bytes cover current position, direction, throughput, TIR count and active mask.</p>")
    frows = []
    grows = []
    for name in FIXTURES:
        case = sink["cases"][name]
        frows.append(cell(LABEL[name], *(f"{avg(x):.2f}" for x in case["timings"].values()),
                          f"{case['capture_referenced_bytes']/1e6:.1f}", f"{case['preaddressed_referenced_bytes']/1e6:.1f}"))
        row = causal["cases"][name]
        anchor = avg(row["cases"]["G0"]["timings"])
        for key in ("G1", "G2", "G3"):
            var = avg(row["cases"][key]["timings"])
            base_tr = extra[f"trial/{name}/16384/G0"]
            count = extra[f"trial/{name}/16384/{key}"]
            grows.append(cell(LABEL[name], key, f"{anchor:.2f}", f"{var:.2f}", f"{var-anchor:+.2f}",
                               count["kernel_count"] - base_tr["kernel_count"], count["copy_count"] - base_tr["copy_count"]))
    section(doc, "Exit sink and exterior accumulation isolation",
            table(("Fixture", "F0 full ms", "F1 empty ms", "F2 capture ms", "F3 sink ms", "F4 deposits ms", "Exit refs MB", "Address refs MB"), frows),
            "<p>F1 omits the exterior sink. F2 preserves every exact sink argument for 65 visits. F3 sends the captured exits through the original sink. F4 uses prepared ordered addresses and payloads for the same <code>index_add_</code> calls. It omits the geometry and addressing work from the timed range.</p>",
            f"<p>Original, empty and capture upstream ledgers and RNG matched exactly. Maximum replay map relative L1 difference was {verified['sink_map_max_relative_l1']:.2e}. Reference bytes are logical tensor sizes and can include views of shared storage. Timing cases are non-additive.</p>")
    section(doc, "Causal counterfactuals",
            table(("Fixture", "Control", "G0 ms", "Intervention ms", "Δ wall ms", "Δ kernels", "Δ copies"), grows),
            "<p>G1 replays exact face predicate outcomes inside boundary addressing. G2 reuses the family deposit's exact selected addresses and RGB for grouped-order deposit. G3 replays the continuation predicate. G1 and G3 depend on this frozen input. Kernel and copy differences are from separate same-input traces.</p>",
            f"<p>The ordered exit streams, branch labels, energy ledgers and RNG matched. Maximum measured diagnostic map relative L1 difference was {verified['causal_map_max_relative_l1']:.2e}. These scoped interventions isolate dependencies for a future execution study.</p>")
    section(doc, "Decision and provenance",
            "<p>Prioritize common boundary and receiver addressing on the device, with explicit treatment of face predicates, dynamic shapes and repeated masked materialization. Future validation must retain exact spatial-angular exits and the original family/order ownership across supported geometries.</p>",
            "<p>Exterior geometry and receiver addressing remain large launch sources. A future dispatch experiment needs stable shape and host-branch constraints. Graph capture, fusion, allocator changes and a persistent runtime have no demonstrated end-to-end benefit in this batch.</p>",
            "<p>Stage 0 frozen at <code>24a78a5b</code>. Causal controls frozen at <code>2e4b7978</code>. The timing tiers, source paths, trace provenance and confidence of each attribution are in the worklog. Raw SQLite and Nsight reports accompany their manifests under <code>results/diag134a/primary</code>.</p>",
            "<p><a href='../../docs/worklogs/134A_WORKLOG_GENERAL_OPTICAL_EXECUTION_OVERHEAD_ATTRIBUTION.md'>Worklog</a> · <a href='../../experiments/ecro_diag134a/protocol.json'>Measurement freeze</a> · <a href='../../experiments/ecro_diag134a/causal_protocol.json'>Causal freeze</a> · <a href='metrics.json'>Numeric evidence</a> · <a href='manifest.json'>Manifest</a></p>")
    doc.append("</main></body></html>")
    (out / "index.html").write_text("\n".join(doc) + "\n", encoding="utf-8")
    raw = sorted(x for x in run.iterdir() if x.is_file())
    artifacts = {x.name: {"bytes": x.stat().st_size, "sha256": sha(x)} for x in raw}
    locked_trace = load(run / "trace_locked_bounce.attribution.json")["cases"]
    (out / "metrics.json").write_text(json.dumps({"original": tier1, "complete": complete, "trace": atr, "locked_bounce_trace": locked_trace,
                                                 "deep_port_trace": deep, "sink": sink, "causal": causal,
                                                 "causal_cuda": extra, "verification": verified,
                                                 "raw_artifacts": artifacts}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
