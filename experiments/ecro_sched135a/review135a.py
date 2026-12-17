"""Same-source HTML evidence, Nsight timeline and matched render figures."""

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_gpu135"))
from package import hash_file, read, wall, mid, spread, tone, delta, table, sheet, figure, LUMA, plt, np
sys.path.insert(0, str(HERE.parent / "ecro_diag134a"))
from analyze import read_trace, is_wait, union

BUDGETS = ("uniform_1", "uniform_4", "historical")
ARMS = ("G", "S")
COLOR = {"G": "#335a75", "S": "#14796f"}
WORKLOG = "../../docs/worklogs/135A_WORKLOG_DEVICE_RESIDENT_OPTICAL_SCHEDULING.md"


def load(raw):
    data = {key: read(raw / key / "measurements.json") for key in ("primary", "held")}
    assert all(x["complete"] for x in data.values())
    data["contract"] = {name: read(raw / f"{name}.json") for name in ("contracts", "contracts_development", "contracts_reduction")}
    data["trace"] = read(raw / "trace_scheduling.attribution.json")["cases"]
    data["trace_pid"] = read(raw / "trace_scheduling.json")["pid"]
    data["changing"] = read(raw / "changing" / "changing.json")
    data["integration"] = read(raw / "integration.json")
    data["historical"] = {k: read(raw / "history" / f"{k}.json") for k in ("S128", "L132")}
    data["envelope_misses"] = [(stage, case, key, arm, f) for stage in ("primary", "held")
                              for case, info in data[stage]["cases"].items() for key, timing in info["ranges"].items()
                              for arm, outputs in timing["parity"].items() for f, row in outputs.items() if not row["pass"]]
    monitor = [json.loads(x) for x in (raw / "campaign.jsonl").read_text(encoding="utf-8").splitlines()]
    data["contention"] = sorted({(x["step"], *ctx) for x in monitor for ctx in x.get("foreign_compute", [])})
    data["raw_artifacts"] = {x.relative_to(raw).as_posix(): {"sha256": hash_file(x), "bytes": x.stat().st_size}
                             for x in sorted(raw.rglob("*")) if x.is_file()}
    return data


def timing_plot(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(11.7, 3.25), layout="constrained")
    keys = np.arange(3)
    cases = data["primary"]["cases"]
    for ax, key, title in zip(axes, ("camera", "complete"), ("Optical camera", "Complete frame")):
        for offset, arm in ((-.15, "G"), (.15, "S")):
            values = [cases[f"B_SPH/V0/{budget}"]["ranges"][key]["samples"][arm] for budget in BUDGETS]
            medians = [mid(v) for v in values]
            errors = [[m - min(wall(v)) for v, m in zip(values, medians)], [max(wall(v)) - m for v, m in zip(values, medians)]]
            ax.bar(keys + offset, medians, .27, label=arm, color=COLOR[arm], yerr=errors, capsize=2)
        ax.set(title=title, ylabel="Median ms", xticks=keys, xticklabels=("Uniform 1", "Uniform 4", "Historical mixed"))
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "timings.png", dpi=155)
    plt.close(fig)


def timeline(raw, out):
    trials, _, api, kernels, copies, _, *_ = read_trace(raw / "trace_scheduling.sqlite")
    fig, ax = plt.subplots(figsize=(12.7, 2.6), layout="constrained")
    rows = []
    edge = 0
    for index, arm in enumerate(ARMS):
        start, stop, _, _ = next(t for t in trials if t[2] == f"trial/uniform_1/camera/{arm}/plain")
        edge = max(edge, (stop-start)/1e6)
        tracks = (("device kernels", kernels, "#11786d"), ("device copies", copies, "#9a592f"),
                  ("CPU CUDA waits", (a for a in api if is_wait(a[4])), "#496681"))
        for j, (name, record, color) in enumerate(tracks):
            ranges = union((max(start, a[0]), min(stop, a[1])) for a in record if a[0] < stop and a[1] > start)
            y = 7 - (index*4+j)
            ax.broken_barh([((a-start)/1e6, (b-a)/1e6) for a, b in ranges], (y-.3, .6), facecolor=color)
            rows.append((y, f"{arm}  {name}"))
    ax.set(xlim=(0, edge*1.01), yticks=[y for y, _ in rows], yticklabels=[k for _, k in rows],
           xlabel="Elapsed time within uniform 1-spp optical-camera capture (ms)", ylim=(.45, 7.6))
    ax.grid(axis="x", alpha=.22)
    ax.tick_params(axis="both", labelsize=8)
    fig.savefig(out / "timeline.png", dpi=175)
    plt.close(fig)


def images(raw, out):
    fig, axis = plt.subplots(3, 5, figsize=(13.7, 7.35), layout="constrained")
    for i, (folder, fixture) in enumerate((("primary", "B_SPH"), ("held", "A_PRISM"), ("held", "E2_MOV"))):
        with np.load(raw/folder/f"{fixture}_V0_G.npz") as left, np.load(raw/folder/f"{fixture}_V0_S.npz") as right:
            exposure = float(np.percentile(left["RAW"] @ LUMA, 98))
            for j, radiance in enumerate((left["HIGH"], right["HIGH"], left["RAW"], right["RAW"])):
                axis[i, j].imshow(tone(radiance, exposure))
            delta(axis[i, 4], fig, left["HIGH"], right["HIGH"])
        for ax, name in zip(axis[i], ("G HIGH", "S HIGH", "G RAW", "S RAW", "paired HIGH ΔRGB")):
            ax.set_title(f"{fixture} · {name}", fontsize=8)
            ax.set_axis_off()
    fig.savefig(out / "frames.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(2, 4, figsize=(11.1, 4.5), layout="constrained", gridspec_kw={"height_ratios": (.5, 1)})
    for i, wl in enumerate(("S128", "L132")):
        with np.load(raw/"history"/f"{wl}.npz") as f:
            roi = f["roi"]
            y, x = np.nonzero(roi)
            crop = np.s_[max(y.min()-5, 0):y.max()+6, max(x.min()-5, 0):x.max()+6]
            exposure = float(np.percentile((f["R0"] @ LUMA)[roi], 99))
            for j, key in enumerate(("R0", "O_CAM0", "S")):
                axis[i, j].imshow(tone(f[key][crop], exposure))
                axis[i, j].contour(roi[crop], levels=[.5], colors="white", linewidths=.45)
            delta(axis[i, 3], fig, f["O_CAM0"][crop], f["S"][crop])
        for ax, name in zip(axis[i], ("physical reference", "retained G", "candidate S", "paired ΔRGB")):
            ax.set_title(f"{wl} · {name}", fontsize=8)
            ax.set_axis_off()
    fig.savefig(out / "witnesses.png", dpi=160)
    plt.close(fig)


def matched_rows(cases, full_label=False):
    for case, row in cases.items():
        for name, stage in row["ranges"].items():
            old, new = (stage["samples"][a] for a in ARMS)
            a, b = mid(old), mid(new)
            yield (case if full_label else case.split("/")[-1], name, spread(old), spread(new), f"{a-b:+.1f}", f"{a/b:.3f}×")


def runtime_rows(trace):
    for budget in BUDGETS:
        for boundary in ("camera", "complete"):
            for arm in ARMS:
                r = trace[f"trial/{budget}/{boundary}/{arm}/plain"]
                sync = sum(n for k, n in r["api_calls"].items() if "synchronize" in k.lower())
                yield (budget, boundary, arm, f"{r['kernel_count']:,}", sync,
                       *(f"{r[k]:.1f}" for k in ("wall_ms", "gpu_busy_ms", "gpu_idle_ms", "api_wait_union_ms")),
                       *(f"{r['copy_bytes_by_kind'].get(k,0)/1e6:.1f}" for k in ("1", "2")))


def render(data, out):
    css = """*{box-sizing:border-box}body{font:15px/1.4 system-ui,Segoe UI,sans-serif;color:#193644;max-width:1230px;margin:24px auto;padding:0 23px}
    h1{font-size:31px;line-height:1.1;margin:7px 0 11px}h2{font-size:21px;margin:7px 0}h3{font-size:15px;margin:11px 0 3px}p{margin:7px 0 10px}
    .cover{border-top:3px solid #13776d}section{border-top:1px solid #c9dcde;padding:8px 0 18px}a{color:#126d61}
    .flow{display:grid;gap:6px;grid-template-columns:repeat(4,1fr);margin:6px 0 12px}.flow div{background:#edf5f4;border-top:2px solid #2a8176;padding:8px 9px}
    table{width:100%;border-collapse:collapse;font-size:12px;margin:7px 0}td,th{text-align:left;vertical-align:top;padding:4px 7px;border-bottom:1px solid #d5e4e5}th{background:#edf5f4}
    figure{margin:4px 0}figure img{display:block;width:100%;height:auto;object-fit:contain;object-position:left center}figcaption,small{font-size:12px;color:#43616e}
    @page{size:A4 landscape;margin:10mm 13mm 11mm;@bottom-left{content:'WL135A · Reviewer package';font:8pt system-ui;color:#496573}
    @bottom-right{content:counter(page) ' / ' counter(pages);font:8pt system-ui;color:#496573}}
    @media print{html{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{margin:0;padding:0;max-width:none;font-size:10pt}
    section{break-before:page;padding:6px 0 0}.cover{break-before:auto}figure,tr{break-inside:avoid}figure img{max-height:153mm}}"""
    a = data["primary"]["cases"]
    low = a["B_SPH/V0/uniform_1"]["ranges"]["complete"]["samples"]
    content = [f"<!doctype html><html lang='en'><meta charset='utf-8'><title>WL135A | Device-resident optical scheduling</title><style>{css}</style><body>",
               "<section class='cover'><small>ReST-GI / CoFLO · WL135A</small><h1>Device-resident optical scheduling</h1>",
               f"<p>At uniform 1 spp and 512 × 512, matched complete-frame median was {mid(low['G']):.1f} ms with G and {mid(low['S']):.1f} ms with S. The same four estimators, ray streams, learned checkpoint and outputs are measured.</p>",
               "<h3>G · host-progressed tape</h3><div class='flow'><div><b>Host per order</b><br>Inspect and compact live rows.</div><div><b>Boundary query</b><br>Launch original Torch geometry and prior.</div><div><b>Host progression</b><br>Update dynamic tensors and advance.</div><div><b>Device consumers</b><br>Batch the frozen response and replay weights.</div></div>",
               "<h3>S · compiled optical progression</h3><div class='flow'><div><b>Device count</b><br>Each lane follows current geometry, TIR, Beer attenuation and original termination.</div><div><b>Stable device scan</b><br>Rank each valid event by order and sample.</div><div><b>One host boundary</b><br>Read group sizes; allocate compact storage; launch device emission.</div><div><b>Same device consumers</b><br>Retained tiles, throughput replay and receiver continuation.</div></div>",
               "<p>The primary classifier, exterior Torch/Dr.Jit continuation, native room, receiver readout and required frame materialization remain in the scored render. The device descriptor is bound from current geometry for each camera chunk.</p></section>"]
    header = ("Budget", "Boundary", "G median [min–max] ms", "S median [min–max] ms", "Saved ms", "G / S")
    content.append(sheet("Matched camera and complete-frame economics", table(header, matched_rows(a)),
                         figure("timings", "Four synchronized, rotated, warm repeats per arm. The uniform and historical mixed sampling budgets are compared only within each point.")))
    content.append(sheet("GPU dispatch and recorded activity",
                         table(("Budget", "Range", "Arm", "Kernels", "Syncs", "Trace ms", "Busy ms", "Idle ms", "CUDA wait ms", "H→D MB", "D→H MB"), runtime_rows(data["trace"])),
                         figure("timeline", "Actual CUDA kernel, copy and host wait intervals from the separate uniform-1 profile, relative to each optical-camera range start. Intervals can overlap."),
                         "<p>Uniform-1 optical progression changes from 320 attributed waits across the active, boundary and direction ranges to a single 264-byte layout readback. Required output and native continuation traffic remain about 123.9 MB D→H.</p>"))
    poses = data["changing"]
    own = poses["boundaries"]["complete"]["samples"]
    old, new = (mid(own[a]) for a in ARMS)
    edit = poses["edit"]
    cold = data["primary"]["cold"]
    mem = a["B_SPH/V0/uniform_1"]["ranges"]["complete"]["samples"]
    peaks = [max(x["torch_memory"]["peak_allocated"] for x in mem[k])/1e6 for k in ARMS]
    content.append(sheet("Geometry coverage and state lifetime", table(("Fixture / pose / budget", *header[1:]), matched_rows(data["held"]["cases"], True)),
                         f"<p>Consecutive resident poses V0/V1/V0/V1 at uniform 4 spp took {old:.1f} → {new:.1f} ms at the complete-frame median. E2_MOV state binding from the current map archive and the resident network took {edit['state_bind']['wall_ms']:.1f} ms. Forward recomputation is outside this readout boundary.</p>",
                         f"<p>Fresh first complete S frame took {cold['first_complete']['wall_ms']:.1f} ms, including {cold['scheduler_compile_load_ms']:.1f} ms new scheduler compile/load. Uniform-1 full-frame Torch peak allocations were {peaks[0]:.1f} and {peaks[1]:.1f} MB. CUDA modules are resident and per-query descriptors, size metadata and events follow the input lifetime.</p>"))
    content.append(sheet("Matched optical HIGH and complete RAW", figure("frames", "32-spp optical camera at the historical mixed budget. Each scene uses its own shared exposure. The residual is maximum absolute paired RGB deviation in linear radiance.")))
    rows = []
    for name, pair in data["historical"].items():
        h = pair["historical"]["S"]
        rows.append((name, pair["spp_per_half"], h["verdict"], f"{h['n_eff']:.2f}", f"{pair['paired_roi']['rel_l1'] or 0:.3g}",
                     all(x["bitwise"] for x in pair["candidate_halves"])))
    content.append(sheet("Original concentrated-light witnesses", table(("Witness", "SPP per half", "Historical rule", "Effective blocks", "Paired ROI L1", "Both halves exact"), rows),
                         figure("witnesses", "Original reference ROI, maps and independent seeds. S128 is an unchanged room-first control. L132 uses the same compiled scheduler as other admitted smooth geometry.")))
    misses = len(data["envelope_misses"])
    integration = data["integration"]
    exact = sum(v["bitwise"] for v in integration["comparison"].values())
    content.append(sheet("Fidelity, portability and remaining limits",
                         f"<p>Matched WL135 numerical-envelope misses in primary and held render comparisons: <b>{misses}</b>. The compact probes verify exact sample and face ordering, variable populations, TIR, an empty tape, an invalid chord and capacity fallback. The initial prismatic floating-point issue was corrected by matching the retained Torch size-three reduction order.</p>",
                         f"<p>The real WL132 D01 optical smoke with the frozen C2 checkpoint and its original physical surrounding carrier matched {exact}/{len(integration['comparison'])} component arrays bitwise. The fully trained integrated D3 path remains unmeasured.</p>",
                         "<h3>Architecture verdict · PARTIALLY SUPPORTED</h3><p>The smooth internal schedule moves off the host's per-order control path. Geometry intersections run across multiple orders on the device and feed existing tape consumers. The host still reserves buffers at each chunk, and the original exterior continuation, renderer boundaries, learned blocks, output staging and the rough path remain.</p>",
                         f"<p>The lowest scored complete-frame median is {mid(low['S']):.1f} ms. The long-term 10–20 ms target applies to the complete frame.</p>",
                         f"<p><a href='{WORKLOG}'>Worklog and reproduction</a> · <a href='../../experiments/ecro_sched135a/protocol.json'>Frozen protocol</a> · <a href='metrics.json'>Numerical evidence</a> · <a href='manifest.json'>SHA-256 manifest</a></p>"))
    content.append("</body></html>")
    (out/"index.html").write_text("\n".join(content)+"\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    data = load(args.raw)
    (args.out/"metrics.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    timing_plot(data, args.out)
    timeline(args.raw, args.out)
    images(args.raw, args.out)
    render(data, args.out)
    print("Matched envelope misses", data["envelope_misses"], flush=True)
