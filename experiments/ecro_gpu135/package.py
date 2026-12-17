"""Build the WL135 reviewer package from local, inspectable evidence."""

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


ROOT = Path(__file__).resolve().parents[2]
COLORS = {"BD": "#2a4c63", "T": "#a05d29", "G": "#05786f"}
LUMA = np.array([.2126, .7152, .0722])
BUDGETS = ("uniform_1", "uniform_4", "historical")
WORKLOG = "../../docs/worklogs/135_WORKLOG_GPU_NATIVE_OPTICAL_EXECUTION_COMPILATION.md"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def wall(samples):
    return [sample["wall_ms"] for sample in samples]


def mid(samples):
    return median(wall(samples))


def spread(samples):
    values = wall(samples)
    return f"{median(values):.1f} [{min(values):.1f}–{max(values):.1f}]"


def failures(rows):
    return [(label, mode, arm, field) for label, row in rows.items() for mode, values in row["ranges"].items()
            for arm, outputs in values["parity"].items() for field, compare in outputs.items() if not compare["pass"]]


def load(raw):
    experiments = {name: read(raw / name / "measurements.json") for name in ("baseline", "primary", "held")}
    assert all(row["complete"] for row in experiments.values())
    for name in ("smoke", "final_contracts", "integration", "native_diagnostic", "interop_inventory"):
        experiments[name] = read(raw / f"{name}.json")
    experiments["trace"] = read(raw / "trace_compilation.attribution.json")["cases"]
    experiments["trace_pid"] = read(raw / "trace_compilation.json")["pid"]
    experiments["changing"] = read(raw / "changing" / "changing.json")
    experiments["historical"] = {wl: read(raw / "history" / f"{wl}.json") for wl in ("S128", "L132")}
    experiments["paired_failures"] = failures(experiments["primary"]["cases"]) + failures(experiments["held"]["cases"])
    with (raw / "campaign.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    experiments["contention"] = {"flagged_contexts": sorted({(r["step"], *ctx) for r in records for ctx in r.get("foreign_compute", [])})}
    experiments["raw_artifacts"] = {x.relative_to(raw).as_posix(): {"sha256": hash_file(x), "bytes": x.stat().st_size}
                                    for x in sorted(raw.rglob("*")) if x.is_file()}
    return experiments


def budget_plot(data, folder):
    cases = data["primary"]["cases"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.65), layout="constrained")
    x = np.arange(len(BUDGETS))
    for axe, key, heading in zip(axes[:2], ("camera", "complete"), ("Optical camera", "Complete frame")):
        for shift, arm in zip((-.23, 0, .23), ("BD", "T", "G")):
            samples = [wall(cases[f"B_SPH/V0/{p}"]["ranges"][key]["samples"][arm]) for p in BUDGETS]
            y = [median(a) for a in samples]
            err = [[m - min(a) for m, a in zip(y, samples)], [max(a) - m for m, a in zip(y, samples)]]
            axe.bar(x + shift, y, .21, color=COLORS[arm], yerr=err, capsize=2, label=arm)
        axe.set(title=heading, ylabel="Median ms", xticks=x, xticklabels=("Uniform 1", "Uniform 4", "Historical"))
        axe.legend(frameon=False, fontsize=8)
    traces = data["trace"]
    for shift, arm in ((-.14, "BD"), (.14, "G")):
        axes[-1].bar(x + shift, [traces[f"trial/{p}/camera/{arm}/plain"]["kernel_count"] for p in BUDGETS],
                     .26, color=COLORS[arm], label=arm)
    axes[-1].set(title="Separate camera CUDA capture", ylabel="Kernel launches", xticks=x,
                 xticklabels=("Uniform 1", "Uniform 4", "Historical"))
    axes[-1].legend(frameon=False, fontsize=8)
    fig.savefig(folder / "budgets.png", dpi=160)
    plt.close(fig)


def tone(image, white):
    return np.clip(image / max(white, 1e-30), 0, 1) ** (1 / 2.2)


def delta(axe, fig, a, b):
    absolute = np.abs(a - b).max(axis=-1)
    peak = float(absolute.max())
    if not peak:
        axe.imshow(absolute, vmin=0, vmax=1, cmap="magma")
        axe.text(.5, .5, "Pixelwise equal", transform=axe.transAxes, ha="center", va="center", color="white", fontsize=7)
    else:
        power = int(np.floor(np.log10(peak)))
        surface = axe.imshow(absolute / (10. ** power), vmin=0, cmap="magma")
        fig.colorbar(surface, ax=axe, fraction=.045, label=f"Linear radiance ×10^{power}")


def frames(raw, folder):
    fig, axes = plt.subplots(3, 5, figsize=(13.8, 7.4), layout="constrained")
    for i, (folder_name, fixture) in enumerate((("primary", "B_SPH"), ("held", "A_PRISM"), ("held", "E2_MOV"))):
        left = raw / folder_name / f"{fixture}_V0_BD.npz"
        right = raw / folder_name / f"{fixture}_V0_G.npz"
        with np.load(left) as retained, np.load(right) as compiled:
            radiance = retained["RAW"] @ LUMA
            white = float(np.percentile(radiance, 98))
            for j, image in enumerate((retained["HIGH"], compiled["HIGH"], retained["RAW"], compiled["RAW"])):
                axes[i, j].imshow(tone(image, white))
            delta(axes[i, 4], fig, retained["HIGH"], compiled["HIGH"])
        for axe, text in zip(axes[i], ("BD HIGH", "G HIGH", "BD RAW", "G RAW", "HIGH ΔRGB")):
            axe.set_title(f"{fixture} · {text}", fontsize=8)
            axe.set_axis_off()
    fig.savefig(folder / "frames.png", dpi=165)
    plt.close(fig)


def historical(raw, folder):
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 4.9), layout="constrained", gridspec_kw={"height_ratios": (.5, 1)})
    for i, witness in enumerate(("S128", "L132")):
        with np.load(raw / "history" / f"{witness}.npz") as arr:
            roi = arr["roi"]
            py, px = np.nonzero(roi)
            region = np.s_[max(py.min() - 5, 0):py.max()+6, max(px.min() - 5, 0):px.max()+6]
            white = np.percentile((arr["R0"] @ LUMA)[roi], 99)
            for j, arm in enumerate(("R0", "O_CAM0", "G")):
                axes[i, j].imshow(tone(arr[arm][region], white))
                axes[i, j].contour(roi[region], levels=[.5], colors="white", linewidths=.4)
            delta(axes[i, 3], fig, arr["O_CAM0"][region], arr["G"][region])
        for ax, title in zip(axes[i], ("physical reference", "retained BD", "compiled G", "paired ΔRGB")):
            ax.set_title(f"{witness} · {title}", fontsize=9)
            ax.set_axis_off()
    fig.savefig(folder / "witnesses.png", dpi=155)
    plt.close(fig)


def table(head, data):
    def tr(values, tag):
        return "<tr>" + "".join(f"<{tag}>{html.escape(str(x))}</{tag}>" for x in values) + "</tr>"

    return "<table><thead>" + tr(head, "th") + "</thead><tbody>" + "".join(tr(v, "td") for v in data) + "</tbody></table>"


def sheet(head, *contents):
    return f"<section><h2>{head}</h2>" + "\n".join(contents) + "</section>"


def figure(name, caption):
    return f"<figure><img src='{name}.png' alt='{name}'><figcaption>{caption}</figcaption></figure>"


def traces(data):
    for budget in BUDGETS:
        for mode in ("camera", "complete"):
            for arm in ("BD", "G"):
                r = data["trace"][f"trial/{budget}/{mode}/{arm}/plain"]
                sync = sum(count for name, count in r["api_calls"].items() if "synchronize" in name.lower())
                yield (budget, mode, arm, f"{r['kernel_count']:,}", f"{sync:,}",
                       *(f"{r[k]:.1f}" for k in ("wall_ms", "gpu_busy_ms", "gpu_idle_ms", "api_wait_union_ms")),
                       *(f"{r['copy_bytes_by_kind'].get(k, 0) / 1e6:.1f}" for k in ("1", "2")))


def nets(data):
    for budget in BUDGETS:
        case = data["primary"]["cases"][f"B_SPH/V0/{budget}"]
        base, queue = (case["workload"][key] for key in ("BD", "G"))
        g = queue["tape"]
        yield (budget, f"{base['exits']:,}", f"{base['reuse']['evaluated_rows']:,}", base["reuse"]["evaluated_calls"],
               sum(len(t["evaluation_tiles_per_arm"]) for t in g), sum(t["padded_blocks_per_arm"] for t in g),
               f"{max(t['queue_index_bytes'] for t in g) / 1e6:.2f}")


def render(data, out):
    css = """*{box-sizing:border-box}body{font:15px/1.39 system-ui,Segoe UI,sans-serif;margin:22px auto;max-width:1220px;color:#183444;padding:0 24px}
    h1{font-size:31px;line-height:1.08;margin:.4em 0}h2{font-size:22px;margin:5px 0 8px}h3{font-size:15px;margin:12px 0 4px}p{margin:8px 0}a{color:#087064}
    section{padding:12px 0 16px;border-top:1px solid #c8dadc}.cover{border-top:3px solid #057b6e}td,th{vertical-align:top;text-align:left;padding:4px 6px;border-bottom:1px solid #d6e3e4}
    th{background:#ecf5f3}table{border-collapse:collapse;width:100%;font-size:12px;margin:6px 0 8px}small,figcaption{font-size:12px;color:#486571}
    .flow{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:8px;margin:12px 0}.flow div{background:#edf5f3;padding:10px;border-top:2px solid #198778}
    figure{margin:4px 0}img{display:block;width:100%;height:auto;object-fit:contain;object-position:left center}
    @page{size:A4 landscape;margin:10mm 13mm 11mm;@bottom-left{content:'WL135 · Reviewer package';font:8pt system-ui;color:#486571}
    @bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#486571}}
    @media print{body{margin:0;padding:0;max-width:none;font-size:10pt}html{print-color-adjust:exact;-webkit-print-color-adjust:exact}
    section{break-before:page;padding-top:7px}.cover{break-before:auto}tr,figure{break-inside:avoid}img{max-height:155mm}}"""
    primary = data["primary"]["cases"]
    low = primary["B_SPH/V0/uniform_1"]["ranges"]
    old, new = (mid(low["complete"]["samples"][a]) for a in ("BD", "G"))
    content = [f"<!doctype html><html lang='en'><meta charset='utf-8'><title>WL135 | GPU-native optical execution compilation</title><style>{css}</style><body>",
               "<section class='cover'><small>ReST-GI / CoFLO · WL135 reviewer package</small><h1>GPU-native optical execution compilation</h1>",
               f"<p>At 512 × 512 and uniform 1 spp, the retained and compiled complete frames took {old:.1f} and {new:.1f} ms at the median. Each arm consumes the same independent pass budgets and output contract.</p>",
               "<div class='flow'><div><b>Current geometry</b><br>Original intersections, Snell directions, Fresnel importance and Beer absorption define each admitted event.</div><div><b>Ordered event tape</b><br>Per-chunk samples, optical order, incidence, direction and distance remain on the device.</div><div><b>Frozen response</b><br>Forward and reciprocal events share tiled feature preparation and the original fixed-shape network.</div><div><b>Device replay</b><br>One CUDA lane accumulates its own ordered throughput and returns the original exit groups.</div></div>",
               "<p>The original Dr.Jit continuation, receiver addresses, emitter ownership and LOW/HIGH composition consume those exits. T uses the same tape with Torch throughput replay. G also compiles the replay. The physical scheduling phase continues to call the original geometry backend.</p></section>"]

    baseline = []
    for k, row in data["baseline"]["budgets"].items():
        cfg = row["settings"]
        baseline.append((k, "/".join(str(cfg[n]) for n in ("spp_n", "opt_spp1", "opt_spp2", "spp_cam")),
                         f"{mid(row['camera']):.1f}", f"{mid(row['complete']):.1f}", f"{row['workload']['exits']:,}"))
    points = []
    for k, row in primary.items():
        for mode, group in row["ranges"].items():
            s = group["samples"]
            a, b = mid(s["BD"]), mid(s["G"])
            points.append((k.split("/")[-1], mode, *(spread(s[i]) for i in ("BD", "T", "G")), f"{a-b:+.1f}", f"{a/b:.3f}×"))
    content.append(sheet("Sampling budgets and matched elapsed performance",
                         table(("Baseline schedule", "Native / OPT1 / OPT2 / camera spp", "Camera ms", "Complete ms", "Exits"), baseline),
                         table(("Budget", "Range", "Retained BD ms", "Tape T ms", "CUDA G ms", "G saves ms", "BD / G"), points),
                         figure("budgets", "Warm medians with min/max repeat ranges. OPT2 traces independent first and second queries; the historical mixed budgets preserve their original semantics.")))

    content.append(sheet("CUDA dispatch, transfers and learned workload",
                         table(("Budget", "Range", "Arm", "Kernels", "Syncs", "Trace ms", "Busy ms", "Idle ms", "Wait ms", "H→D MB", "D→H MB"), traces(data)),
                         table(("Budget", "Exit rows", "Learned rows per arm", "BD evaluation calls", "G response tiles", "G fixed blocks", "G largest index MB"), nets(data)),
                         "<p>Profiled intervals and uninstrumented wall time use separate evidence. GPU busy and CUDA waits can overlap. Copy counts include required frame materialization and original cross-runtime staging.</p>"))

    kits = []
    for case, row in data["held"]["cases"].items():
        for label, value in row["ranges"].items():
            a, b = (value["samples"][k] for k in ("BD", "G"))
            kits.append((case, label, f"{mid(a):.1f}", f"{mid(b):.1f}", f"{mid(a)/mid(b):.3f}×"))
    cold = data["primary"]["first_frame"]
    poses = data["changing"]
    edit = poses["edit"]
    integration = data["integration"]
    peak = primary["B_SPH/V0/historical"]["ranges"]["complete"]["samples"]
    mem = [max(r["torch_memory"]["peak_allocated"] for r in peak[a]) / 1e6 for a in ("BD", "G")]
    content.append(sheet("Transfer across geometry and resident changes",
                         table(("Fixture / pose / budget", "Range", "BD median ms", "G median ms", "BD / G"), kits),
                         f"<p>The V0/V1/V0/V1 resident sequence at uniform 4 spp took {mid(poses['modes']['camera']['samples']['BD']):.1f} → "
                         f"{mid(poses['modes']['camera']['samples']['G']):.1f} ms in the camera and {mid(poses['modes']['complete']['samples']['BD']):.1f} → "
                         f"{mid(poses['modes']['complete']['samples']['G']):.1f} ms complete. Binding E2_MOV with its current archived maps and the resident network took {edit['binding']['wall_ms']:.1f} ms. The geometry comparison starts from valid maps.</p>",
                         f"<p>Fresh G first frame {cold['measured']['wall_ms']:.1f} ms, including {cold['nvrtc_module_ms']:.1f} ms CUDA compile/load. Historical full-frame Torch peak size was {mem[0]:.1f} → {mem[1]:.1f} MB. A loaded module is resident, and the per-chunk tape and queues are released after use.</p>",
                         f"<p>WL132 D01 interface smoke exercised {len(integration['compiled_tape'])} compiled chunk(s). The existing LearnK checkpoint ran through the integrated camera entry point with a physical surrounding carrier. Whole trained D3 deployment remains unmeasured.</p>"))

    content.append(sheet("Matched HIGH and complete RAW frames", figure("frames", "Historical 32 camera spp. Exposure is held equal within each scene. Residuals show maximum absolute RGB deviation in linear radiance.")))
    rows = []
    for wl, row in data["historical"].items():
        h = row["historical"]["G"]
        pair = row["paired_roi"]
        rows.append((wl, row["spp_per_half"], row["roi_pixels"], h["verdict"], f"{h['n_eff']:.2f}", f"{pair['rel_l1'] or 0:.3g}",
                     all(value["bitwise"] for value in row["candidate_halves"])))
    content.append(sheet("Original concentrated-light witnesses",
                         table(("Witness", "SPP per half", "ROI pixels", "Historical rule", "Effective blocks", "Paired ROI L1", "Both halves exact"), rows),
                         figure("witnesses", "Original archived maps, seeds and reference ROI. S128 is a room-first control. L132 traverses the compiled optical camera boundary.")))

    quality = len(data["paired_failures"])
    content.append(sheet("Interpretation, fidelity and reproduction",
                         f"<p>Paired numeric failures against the prior replay envelope across the primary and held cameras and complete frames: <b>{quality}</b>. "
                         "Focused state checks retain order, sample identity, weights, exit direction, TIR, truncation and original receiver contribution ownership. The optical chain still admits its original physical work.</p>",
                         "<h3>Architecture verdict · PARTIALLY SUPPORTED</h3><p>The measured speedup transfers across the tested smooth standalone fixtures. The broader device-native and real-time deployment goals remain open.</p>",
                         "<p>The original cross-runtime optical continuation and consumed output materialization remain. The geometry predictor and traversal run in the original backend, with active-row control still managed on the host. Rough evaluation follows its existing stochastic schedule. The optical mechanism is not established for the full integrated CoFLO runtime.</p>",
                         "<p>The native diagnostic probe establishes readout independence of the unused domain-first native buffer. The matched benchmarks preserve the original native split and frame outputs. Map reconstruction, forward transport and correspondence remain separate lifecycle costs.</p>",
                         f"<p><a href='{WORKLOG}'>Worklog and reproduction commands</a> · <a href='../../experiments/ecro_gpu135/comparison.json'>Frozen comparison</a> · <a href='metrics.json'>Numerical evidence</a> · <a href='manifest.json'>SHA-256 manifest</a></p>"))
    content.append("</body></html>")
    (out / "index.html").write_text("\n".join(content) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load(args.raw)
    (args.out / "metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    budget_plot(data, args.out)
    frames(args.raw, args.out)
    historical(args.raw, args.out)
    render(data, args.out)
    print("Matched output failures", data["paired_failures"], flush=True)
