"""Build the WL133A reviewer package from completed raw qualification reports."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def med(timing):
    return timing["stats"]["median"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fidelity_figure(path, keys, title, control_label, output):
    colors = ("#052f49", "#005f73", "#0a9396")
    with np.load(path) as z:
        fig, axes = plt.subplots(len(keys), 3, figsize=(11, 3.4 * len(keys)), squeeze=False, layout="constrained")
        for row, (key, name) in enumerate(keys):
            baseline = z[f"baseline/{key}"].astype(np.float64)
            candidate = z[f"candidate/{key}"].astype(np.float64)
            cap = np.percentile(np.maximum(baseline, 0), 99)
            if cap <= 0:
                cap = baseline.max()
            cap = max(cap, 1e-20)

            def tone(arr):
                return np.clip(np.log1p(10 * np.maximum(arr, 0) / cap) / np.log(11), 0, 1)

            delta = np.abs(candidate - baseline).max(-1)
            peak = max(float(delta.max()), 1e-30)
            exponent = int(np.floor(np.log10(peak)))
            scale = 10.0 ** exponent
            axes[row, 0].imshow(tone(baseline))
            axes[row, 1].imshow(tone(candidate))
            image = axes[row, 2].imshow(delta / scale, vmin=0, vmax=peak / scale, cmap="magma")
            fig.colorbar(image, ax=axes[row, 2], fraction=0.046, label=rf"Absolute radiance ($10^{{{exponent}}}$)")
            for column, label in enumerate((f"{name}, {control_label}", f"{name}, retained", "Max RGB residual")):
                axes[row, column].set_title(label, color=colors[column])
                axes[row, column].set_axis_off()
        fig.suptitle(title, fontweight="bold")
        fig.savefig(output, dpi=150)
        plt.close(fig)


def performance_figure(stage_a, stage_b, stage_c, optical, output):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    palette = ["#264653", "#287271", "#e9c46a", "#e76f51"]
    for ax, name in zip(axes[0], ("D3_FF", "D4_FF_native")):
        a = stage_a["timing"][name]
        c = stage_c["arm_timing"][name]
        vals = [med(a["baseline"]), med(a["candidate"]), med(c["candidate"])]
        ax.barh(["Original", "A", "A+B+C"], vals, color=palette[:3])
        ax.invert_yaxis()
        ax.set(xlabel="Milliseconds, synchronized", title=f"E2 {name} warm chain")
        for i, v in enumerate(vals):
            ax.text(v + .13, i, f"{v:.2f}", va="center")
        ax.set_xlim(0, max(vals) * 1.18)
    source = stage_b["lifecycle_timing"]["source"]
    vals = [med(source[k]) for k in ("baseline", "a", "b")]
    ax = axes[1, 0]
    ax.barh(["Original", "A", "A+B"], vals, color=palette[:3])
    ax.invert_yaxis()
    ax.set(xlabel="Milliseconds, including 16 spp readout", title="E2 fixture/held-light update")
    for i, v in enumerate(vals):
        ax.text(v + .75, i, f"{v:.1f}", va="center")
    ax.set_xlim(0, max(vals) * 1.18)
    ax = axes[1, 1]
    scaled = [med(optical[k]) / 1000 for k in ("baseline", "e1")]
    ax.barh(["Original", "E1"], scaled, color=palette[:2])
    ax.invert_yaxis()
    ax.set(xlabel="Seconds, 512 × 512 at 32 spp", title="B_SPH learned camera excursion")
    ax.set_xlim(0, max(scaled) * 1.22)
    for i, v in enumerate(scaled):
        ax.text(v + .014, i, f"{v:.3f}", va="center")
    fig.suptitle("WL133A synchronized time by qualified execution stage", fontweight="bold")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def update_waterfalls(stage_b, stage_e2, output):
    optical = stage_e2["cases"]["E1_COL"]["complete_update_ms"]
    functional = stage_b["lifecycle_timing"]["source"]
    original = next(row["ms"] for row in optical["original_e1"] if not row["reuse"])
    e1 = float(np.median([row["ms"] for row in optical["original_e1"] if row["reuse"]]))
    e2 = float(np.median(optical["e1_e2"]))
    panels = (
        ("E2 source update", [med(functional[k]) for k in ("baseline", "a", "b")],
         ["Original", "A savings", "B savings", "A+B"], "Milliseconds"),
        ("E1_COL update", [x / 1000 for x in (original, e1, e2)],
         ["Original", "E1 savings", "E2 savings", "E1+E2"], "Seconds"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, (title, values, labels, units) in zip(axes, panels):
        beginning, intermediate, final = values
        starts = [0, intermediate, final, 0]
        heights = [beginning, beginning - intermediate, intermediate - final, final]
        ax.bar(labels, heights, bottom=starts, color=["#264653", "#2a9d8f", "#2a9d8f", "#e76f51"])
        ax.set(title=title, ylabel=units, ylim=(0, beginning * 1.15))
        for index, (start, height) in enumerate(zip(starts, heights)):
            ax.text(index, start + height + beginning * .019,
                    f"{'-' if index in (1, 2) else ''}{height:.2f}", ha="center")
    fig.suptitle("Matched update timing by optimization stage", fontweight="bold")
    fig.savefig(output, dpi=150)
    plt.close(fig)


def worst(values):
    return max((value.get("rel_l1") or 0 for value in values), default=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("review", type=Path)
    options = parser.parse_args()
    root, review = options.results, options.review
    review.mkdir(parents=True, exist_ok=True)
    sources = {
        "baseline_functional": root / "baseline/functional_base.json",
        "baseline_optical": root / "baseline/optical_base.json",
        "A": root / "primary_a/stage_a.json",
        "B": root / "primary_b/stage_b.json",
        "C": root / "primary_c/stage_c.json",
        "D": root / "primary_d/stage_d.json",
        "D_trace": root / "primary_d/trace_summary.json",
        "E1": root / "primary_e1/stage_e1.json",
        "E2": root / "primary_e2/stage_e2.json",
        "F": root / "functional_final.json",
        "edit_detail": root / "edit_detail.json",
        "camera_final": root / "camera_final.json",
    }
    r = {key: read(path) for key, path in sources.items() if path.exists()}
    a, b, c, d, e1 = (r[key] for key in ("A", "B", "C", "D", "E1"))
    e2, f = r.get("E2", {}), r.get("F", {})
    performance_figure(a, b, c, e1["cases"]["B_SPH"]["timing"], review / "timing.png")
    if e2.get("qualified"):
        update_waterfalls(b, e2, review / "update_waterfall.png")
    fidelity_figure(root / "primary_c/E2_T1_L119_c.npz",
                    (("hl|D3_FF|patch", "Cohort HIGH"), ("RAW/D3_FF", "Complete RAW")),
                    "WL126D E2 T1 held light, 1,024 spp", "A+B control", review / "functional_fidelity.png")
    optical_path = root / ("primary_e2/E1_COL_e2.npz" if e2.get("qualified") else "primary_e1/E1_COL_e1.npz")
    fidelity_figure(optical_path, (("optical_HIGH", "Optical HIGH"), ("RAW", "Complete RAW")),
                    "WL130A E1_COL V0 at the WL133 sample counts",
                    "E1 control" if e2.get("qualified") else "original", review / "optical_fidelity.png")
    summary = {
        "reports": {key: {"path": path.as_posix(), "sha256": digest(path), "revision": r[key].get("revision"),
                          "fidelity_pass": r[key].get("qualified")} for key, path in sources.items() if key in r},
        "dispositions": {"A": "RETAIN", "B": "RETAIN", "C": "CONDITIONAL", "D": "REJECT",
                         "E1": "RETAIN", "E2": "CONDITIONAL", "E3": "DEFER"},
        "protocols_sha256": {
            name: digest(Path(__file__).with_name(name)) for name in ("protocol.json", "optical_e2_controls.json")
        },
        "functional": {
            "warm_chain_ms": {
                arm: {"original": med(a["timing"][arm]["baseline"]), "A": med(a["timing"][arm]["candidate"]),
                      "C_previous": med(row["previous"]), "C": med(row["candidate"])}
                for arm, row in c["arm_timing"].items()
            },
            "updates_ms": {event: {arm: med(value) for arm, value in modes.items()}
                           for event, modes in b["lifecycle_timing"].items()},
            "final_updates_ms": {
                event: {k: med(shifts[k]) for k in ("original", "a_b_c")} for event, shifts in f.get("events", {}).items()
            },
            "coefficient_accounting": {arm: row["accounting"] for arm, row in c["arm_timing"].items()},
            "render_max_rel_l1": {stage: worst(m for v in r[stage]["views"].values() for m in v["render"].values())
                                  for stage in ("A", "B", "C")},
            "operator_bytes": a["inventory"],
            "frozen_parameter_digests": a["authenticated_parameters"],
            "checkpoints_sha256": a["checkpoints"],
            "edit_detail": r.get("edit_detail", {}).get("result"),
        },
        "readout": {
            "D_ms": {view: {key: {name: med(value) for name, value in modes.items()}
                           for key, modes in row.items() if key.startswith("timing_")} for view, row in d["views"].items()},
            "D_trace": {key: row["medians"] for key, row in r["D_trace"].items()},
        },
        "optical": {
            "E1_camera_ms": {case: {label: med(t) for label, t in row["timing"].items()}
                             for case, row in e1["cases"].items()},
            "E1_accounting": {case: row["counts"] for case, row in e1["cases"].items()},
            "E2": {case: {k: row[k] for k in ("build_ms", "resident_bytes", "complete_update_ms", "baseline_maps_ms",
                                              "basis_build")}
                   | {"recomposition_ms": med(row["recomposition"])} for case, row in e2.get("cases", {}).items()},
            "camera_final": r.get("camera_final", {}).get("result"),
        },
    }
    (review / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
