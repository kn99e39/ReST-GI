"""WL140A reviewer package: training of the Global generator on the mesh scenes (evaluation/140A/).

    python training_report.py <plan.json> [--out evaluation/140A] [--commit NAME] [--no-pdf]

The plan names the inputs and the words of the page; this file draws and computes no verdict. Inputs per scene are the pictures of
view_run.py (<scene>_view_h{0,1}.npz), their scores (view_score.py), the path-traced references (WL140's <scene>_R0.npz and
parts_reference.py) and the trainings' histories or logs.

plan = {"title", "intro": [html], "sections": [
  {"kind": "text", "title", "html": [...]},
  {"kind": "loss"},                                                      where each loss settles, from its formula
  {"kind": "curves", "title", "text", "file", "panels": [{"title", "runs": [[label, log, note], ...]}]},
  {"kind": "validation", ... as "curves"},                               error per patch and light at the validations instead of the light in the steps
  {"kind": "scene", "scene", "title", "text", "folder", "reference", "parts", "arms": [[arm, label], ...], "main": arm},   both readouts; reference, parts: files
  {"kind": "lego", "title", "text", "folder", "reference": folder of R0_h*.npz, "arms": [[generator, label], ...]},   outputs of lego_run.py state and score
  {"kind": "learned", "scene", "title", "text", "folder", "arms": [[arm, label], ...], "mark": {"group": number, "label"}, "materials": {group: name}},
                                                                         outputs of training_eval.py (scene "lego": of lego_run.py evaluate)
  {"kind": "places", "scene", "title", "text", "folder", "arms": [[arm, label], ...], "detail": [x, y]},   where on the patches the light lies, as the camera
                                                                         sees it (training_eval.py); detail: the corner of a part shown four times larger
  {"kind": "table", "title", "text", "head": [...], "rows": [[...]]}]}

Every difference panel of the package has one absolute scale M (the 99.5th percentile of the absolute luminance differences on
scored pixels of the panels that show bounces n >= 3, the Global part alone or the light on the patches, what a Global generator can change), recorded in
the manifest. Images have one exposure per row, from the row's first image."""

import argparse
import html
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "coflo139"))
sys.path.insert(0, str(HERE))                         # before coflo139, which has a report.py of its own
from phase_d_report import fmt, lum, sha, table                              # noqa: E402
from report import CLIP_PCT, CSS, panel_grid, plt, to_pdf                     # noqa: E402
from view_score import NONE, Pictures                                         # noqa: E402

INK, SOFT, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ("#f47230", "#257de0", "#00b894")            # first three slots of the validated palette, the original loss in orange
SCENE = {"lr3": "Living room 3 (LR3)", "bmw27": "BMW27", "spaceship": "Spaceship", "lego": "Lego"}


def axes_style(ax):
    ax.grid(True, color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=SOFT, labelsize=8.5, length=0)


def reference_line(ax, y, label, x=.995, lift=9):
    ax.axhline(y, color=SOFT, lw=1.5, dashes=(4, 2.7), zorder=1.5)
    ax.annotate(label, (x, y), (0, lift), xycoords=ax.get_yaxis_transform(), textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=SOFT)


# ---------------------------------------------------------------------- where each loss settles
FORMS = (("original loss (Eq. 20): the error of a patch over the light it should have", lambda v: np.exp(-v), lambda w: np.exp(-2 * w)),
         ("the error over the light the generator gives it, every patch alike", np.exp, np.ones_like),
         ("used here: the same, and every patch counts by its light", np.ones_like, np.ones_like))


def loss_figure(out):
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5), layout="constrained")
    x = np.linspace(0, 2, 200)
    for ax, k, xlabel, ylabel, title in (
            (axes[0], 1, "spread of the prediction errors over the patches (standard deviation of the log ratio)", "light of the scene at which the training settles, 1 = right",
             "Early training: predictions still scatter"),
            (axes[1], 2, "noise of the light-traced target of a patch (standard deviation of the log)", "light of a patch at which the training settles, 1 = right",
             "Late training: the targets are noisy")):
        for form, colour, width in zip(FORMS, SERIES, (2, 4.5 if k == 2 else 2, 2)):          # two lines lie on each other on the right
            ax.plot(x, form[k](x ** 2), color=colour, lw=width, solid_capstyle="round", label=form[0])
        ax.set_yscale("log")
        ax.set_ylim(2e-4, 100)
        ax.set_xlim(0, 2)
        ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10, 100], ["0.001", "0.01", "0.1", "1", "10", "100"])
        ax.minorticks_off()
        ax.set_xlabel(xlabel, fontsize=9, color=INK)
        ax.set_ylabel(ylabel, fontsize=9, color=INK)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        axes_style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=1, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("The light each form of the loss leads to (calculated for log-normal errors)", fontsize=11.5, color=INK)
    fig.savefig(out, dpi=125)
    plt.close(fig)


# ---------------------------------------------------------------------- training curves
def read_log(path):
    """[(step, predicted light, traced light, gradient norm)] of a training: its history (.json, every step) or its log (one JSON object
    per line; this package's or the development driver's keys)."""
    rows, text = [], Path(path).read_text(encoding="utf8")
    for e in json.loads(text)["history"] if str(path).endswith(".json") else (json.loads(x) for x in text.splitlines() if x.strip().startswith("{")):
        if "step" not in e or "event" in e:
            continue
        p, t = (e.get(a, e.get(b)) for a, b in (("predicted", "p"), ("traced", "t")))
        if p is not None and t:
            rows.append((e["step"], p, t, e.get("grad_norm", e.get("g"))))
    return np.array(rows, dtype=np.float64)


def running(rows, width):
    """Step and predicted / traced light of `width` steps in turn, and the largest gradient norm in them."""
    n = max(1, len(rows) // width)
    parts = np.array_split(rows, n)
    return (np.array([q[:, 0].mean() for q in parts]), np.array([q[:, 1].sum() / q[:, 2].sum() for q in parts]),
            np.array([q[:, 3].max() for q in parts]))


def curves_figure(sec, out, sources, width=20):
    n = len(sec["panels"])
    fig, axes = plt.subplots(2, n, figsize=(5.8 * n, 6.2), layout="constrained", squeeze=False, sharex="col")
    floor = 1e-6
    for j, panel in enumerate(sec["panels"]):
        for (label, log, *_), colour in zip(panel["runs"], SERIES):
            path = ROOT / log
            sources.append(path)
            step, light, grad = running(read_log(path), sec.get("width", width))
            axes[0, j].plot(step, np.maximum(light, floor), color=colour, lw=2, label=label, solid_capstyle="round", solid_joinstyle="round")
            axes[1, j].plot(step, np.maximum(grad, floor), color=colour, lw=2, solid_capstyle="round", solid_joinstyle="round")
        reference_line(axes[0, j], 1., "right amount of light, 1")
        axes[0, j].set_title(panel["title"], fontsize=10, color=INK, loc="left")
        axes[0, j].set_ylim(floor * .6, 30)
        axes[1, j].set_xlabel("training step", fontsize=9, color=INK)
        for i, name in enumerate(("predicted light / traced light", "largest gradient norm")):
            axes[i, j].set_yscale("log")
            axes[i, j].minorticks_off()
            axes[i, j].set_ylabel(name, fontsize=9, color=INK)
            axes_style(axes[i, j])
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(sec["title"], fontsize=11.5, color=INK)
    fig.savefig(out, dpi=125)
    plt.close(fig)


def read_validation(path):
    """[(step, predicted / traced light, patch error)] of the validations of a training, from its history (.json) or its log."""
    text = Path(path).read_text(encoding="utf8")
    rows = json.loads(text)["validation"] if str(path).endswith(".json") else \
        [e for x in text.splitlines() if x.strip().startswith("{") and (e := json.loads(x)).get("event") == "validation"]
    rows = [dict(e.get("record", e), step=e["step"]) for e in rows]
    return np.array([(e["step"], sum(e["flux_ratio"]) / 3, e.get("patch_l2", e.get("bin_l2"))) for e in rows], dtype=np.float64)


def validation_figure(sec, out, sources):
    """Error of the light per patch and total light at the validations of the trainings, one column per panel."""
    n = len(sec["panels"])
    fig, axes = plt.subplots(2, n, figsize=(5.8 * n, 6.2), layout="constrained", squeeze=False, sharex="col", sharey="row", height_ratios=(3, 2))
    for j, panel in enumerate(sec["panels"]):
        for (label, log, *_), colour in zip(panel["runs"], SERIES):
            path = ROOT / log
            sources.append(path)
            step, light, error = read_validation(path).T
            for ax, y in ((axes[0, j], error), (axes[1, j], light)):
                ax.plot(step, y, color=colour, lw=2, marker="o", ms=5.5, mec="white", mew=1, label=label, solid_capstyle="round", solid_joinstyle="round")
            axes[0, j].annotate(f"{error[-1]:.2f}", (step[-1], error[-1]), (7, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        reference_line(axes[1, j], 1., "right amount of light, 1")
        axes[0, j].set_title(panel["title"], fontsize=10, color=INK, loc="left")
        axes[1, j].set_ylim(0, 2)
        axes[0, j].set_xlim(0, 1.1 * axes[0, j].dataLim.x1)
        axes[1, j].set_xlabel("training step", fontsize=9, color=INK)
        for i, name in enumerate(("error of the light per patch (1 = no light)", "predicted light / traced light")):
            if j == 0:
                axes[i, j].set_ylabel(name, fontsize=9, color=INK)
            axes_style(axes[i, j])
    axes[0, 0].set_ylim(0, None)                                # after all panels are drawn: they share the axis, and a set limit no longer follows the data
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(sec["title"], fontsize=11.5, color=INK)
    fig.savefig(out, dpi=125)
    plt.close(fig)


# ---------------------------------------------------------------------- one scene
class Scene:
    """Pictures of one scene, its path-traced references and the scores."""

    def __init__(self, sec, sources):
        folder, self.name, self.sec = ROOT / sec["folder"], sec["scene"], sec
        self.p = Pictures(folder, self.name, ROOT / sec["reference"], ROOT / sec["parts"])
        scores = folder / f"{self.name}_view_scores.json"
        self.scores = json.loads(scores.read_text(encoding="utf8"))["rows"]
        sources += [*self.p.files, scores]


def scene_plans(S, add):
    """[(file, caption, rows, title, roi)] of the image figures of a scene."""
    sec, title, roi, p = S.sec, SCENE.get(S.name, S.name), S.p.on, S.p
    label = dict(sec["arms"])
    main, difference = sec.get("main", next(iter(label))), lambda x, r: lum(x) - lum(r)
    ref = {k: x.mean(0) for k, x in p.reference.items()}
    views = [(f"CoFLO, {label[main]}, first hit", p.picture(main, "total", "first hit").mean(0)), (f"CoFLO, {label[main]}, second hit", p.picture(main, "total").mean(0)),
             ("without the Global part, second hit", p.picture(NONE, "total").mean(0))]
    plans = [(f"{S.name}_total_image_reference_vs_coflo.png",
              f"{title}: the whole image against the independent path-traced reference, in both readouts, with the trained generator and without any Global part.",
              [("total image", [("path-traced reference", ref["total"], "img"), *((k, x, "img") for k, x in views)]),
               ("difference", [("", None, "img"), *((f"{k} − reference", difference(x, ref["total"]), "diff") for k, x in views)])],
              f"{title}: the whole image", roi)]
    for band, name, head, says in (
            ("n3p", "light_of_third_and_higher_order", "light of three bounces and more", "the light of three bounces and more: Single-flight and explicit parts, which every arm computes in the same way, and the generator's part"),
            ("tail", "global_part_alone", "the Global part alone", "the light of the fourth and later bounces, counted from the point where the state is read, which the generator alone provides")):
        arms = [(label[a], p.picture(a, band).mean(0)) for a in label if band == "n3p" or a != NONE]
        plans.append((f"{S.name}_{name}_reference_vs_learned.png", f"{title}: {says}. Second-hit readout against the path-traced reference.",
                      [(head, [("path-traced reference", ref[band], "img"), *((k, x, "img") for k, x in arms)]),
                       ("difference", [("", None, "img"), *((f"{k} − reference", add(difference(x, ref[band]), roi), "diff") for k, x in arms)])], f"{title}: {head}", roi))
    return plans


class Lego:
    """Means of the Lego scene (lego_run.py state, arm "learned", --generators) and the volume-path-traced reference."""

    def __init__(self, sec, sources):
        folder, self.sec = ROOT / sec["folder"], sec
        files, ref = [folder / f"learned_h{h}.npz" for h in (0, 1)], [ROOT / sec["reference"] / f"R0_h{h}.npz" for h in (0, 1)]
        z = [np.load(f) for f in files]
        self.x = {k: np.stack([z[0][k], z[1][k]]).astype(np.float64).mean(0) for k in z[0].files if k != "part"}
        parts = len(json.loads((folder / "learned_h0.json").read_text(encoding="utf8"))["parts"])
        self.roi = (z[0]["part"] < parts) & (z[1]["part"] < parts)
        self.ref = np.mean([np.load(f)["R"].reshape(self.roi.shape + (3,)) for f in ref], 0).astype(np.float64)
        self.scores = json.loads((folder / "scores.json").read_text(encoding="utf8"))
        sources += files + ref + [folder / "scores.json"]

    def part(self, name, arm):
        return self.x[f"prod_{name}@{arm}" if arm else f"prod_{name}"]


def lego_plans(S, add):
    x, roi, title = S.x, S.roi, SCENE["lego"]
    diff = lambda x, r, scale=True: add(lum(x) - lum(r), roi) if scale else lum(x) - lum(r)
    traced, total, low = x["phys_Yh"], [("path-traced reference", S.ref, "img")], [("", None, "img")]
    top, bottom = [("light-traced", traced, "img")], [("", None, "img")]
    for arm, label in S.sec["arms"]:
        tail = S.part("learned", arm) + S.part("explicit", arm)
        top.append((label, tail, "img"))
        bottom.append((f"{label} − light-traced", diff(tail, traced), "diff"))
        image = x["EMIT"] + x["L1"] + x["L2"] + S.part("single", arm) + tail
        total.append((label, image, "img"))
        low.append((f"{label} − reference", diff(image, S.ref, False), "diff"))
    return [("lego_light_of_third_and_higher_order_traced_vs_learned.png", f"{title}: the light from the third bounce on, part of which the Global generator gives. All images "
             "are read through the same camera records.", [("bounces n ≥ 3", top), ("difference", bottom)], f"{title}: light from the third bounce on, light-traced against learned", roi),
            ("lego_total_image_reference_vs_coflo.png", f"{title}: the whole image against the independent path-traced reference.",
             [("total image", total), ("difference", low)], f"{title}: reference against CoFLO", roi)]


def places_plans(sec, sources, add):
    """The light that leaves the points the camera sees over all directions: traced, of every generator, and the differences; whole and a part."""
    name, file = sec["scene"], ROOT / sec["folder"] / f"{sec['scene']}_training_view.npz"
    sources.append(file)
    z, title, plans = np.load(file), SCENE.get(sec["scene"], sec["scene"]), []
    traced, roi = z["traced"].astype(np.float64), z["surface"]
    arms = [(label, z[arm].astype(np.float64)) for arm, label in sec["arms"]]
    diff = {label: add(lum(x) - lum(traced), roi) for label, x in arms}
    says = "The light that leaves every visible point over all directions, as the generator gives it at the places of its patch (mean radiance, bounces the generator is trained on), against the same light traced"
    parts = [("", lambda x: x, f"{title}: {says}.")]
    if "detail" in sec:
        (x0, y0), (h, w) = sec["detail"], (roi.shape[0] // 4, roi.shape[1] // 4)
        enlarge = lambda x: np.repeat(np.repeat(x[y0:y0 + h, x0:x0 + w], 4, 0), 4, 1)
        parts.append(("_detail", enlarge, f"{title}: a part of the figure before, four times larger."))
    for suffix, cut, caption in parts:
        top = [("light-traced", cut(traced), "img")] + [(label, cut(x), "img") for label, x in arms]
        bottom = [("", None, "img")] + [(f"{label} − light-traced", cut(diff[label]), "diff") for label, _ in arms]
        plans.append((f"{name}_light_on_the_patches_traced_vs_learned{suffix}.png", caption, [("light on the patches", top), ("difference", bottom)],
                      f"{title}: where on the patches the light lies" + (", detail" if suffix else ""), cut(roi)))
    return plans


def lego_table(S):
    state, image, of = "transport state", "image against the path-traced reference", lambda arm: f"learned: production@{arm}: " if arm else "learned: production: "
    arms = S.sec["arms"]
    keys = [(of(arm) + "the learned part alone, n>=4", state, label, "Global part alone (b4 on)") for arm, label in arms]
    keys += [(of(arm) + "n>=3 orders", state, label, "bounces n ≥ 3") for arm, label in arms]
    keys += [(of(arms[0][0]) + "without the learned part, n>=3 orders", state, "no Global part", "bounces n ≥ 3"),
             ("learned: state n>=3 orders", state, "orders composed one by one, no generator", "bounces n ≥ 3")]
    keys += [(of(arm) + "camera total", image, label, "total image") for arm, label in arms]
    keys += [("learned: camera total", image, "orders composed one by one, no generator", "total image"),
             ("learned: control: light-traced states, total", "control", "light-traced states", "total image")]
    rows = [[what, html.escape(label), part, fmt(r["eps"]), fmt(r["se"]) if r["se"] is not None else "—", f"{r['n_eff']:.0f}" if r["n_eff"] else "—",
             fmt(sum(r["flux_ratio"]) / 3, 3), html.escape(r["verdict"] or "—")] for key, what, label, part in keys if (r := S.scores.get(key))]
    return table(rows, ["compared", "arm", "part of the light", "relative error", "SE", "n_eff", "light, CoFLO / reference", "three-state"])


def learned_figure(sec, out, sources):
    """The generators' own output S E against the light they are trained to give, per patch (training_eval.py); returns its table.
    The patches on the boundaries of a medium or of glass are a part of their own: there the output is E."""
    lego = sec["scene"] == "lego"
    files = [ROOT / sec["folder"] / f"{'' if lego else sec['scene'] + '_'}training_eval.{e}" for e in ("npz", "json")]
    sources += files
    z, rows = np.load(files[0]), json.loads(files[1].read_text(encoding="utf8"))["rows"]
    y, group, title = z["traced"].mean(0).sum(1), z["border"].astype(int) if lego else z["patch_group"], SCENE.get(sec["scene"], sec["scene"])
    top = float(y.max()) * 3
    low = top * 1e-7
    glass = not lego and any("boundary" in r for r in rows.values())
    mark = dict(group=1, label="patches of the medium and the glass") if lego else sec.get("mark") or (dict(group=-1, label="patches of the glass") if glass else None)
    parts = ("surfaces", "medium and glass") if lego else ("", "glass") if glass else ("",)
    row = lambda arm, part: rows[arm].get("boundary") if part == "glass" else rows[f"{arm}: {part}" if part else arm]         # (a control that knows no glass has none there)
    n = len(sec["arms"])
    fig, axes = plt.subplots(1, n, figsize=(3.7 * n + .4, 4.3), layout="constrained", squeeze=False, sharey=True)
    for ax, (arm, label) in zip(axes[0], sec["arms"]):
        x = z[f"light_{arm}"].mean(0).sum(1)
        ax.plot([low, top], [low, top], color=SOFT, lw=1.5, dashes=(4, 2.7), zorder=3)
        for which, colour, text in ((group != mark["group"], SERIES[1], "other patches"), (group == mark["group"], SERIES[0], mark["label"])) if mark else ((y > 0, SERIES[1], None),):
            i = which & (y > 0)
            ax.scatter(y[i], np.maximum(x[i], low), s=7, color=colour, alpha=.28 if colour == SERIES[1] else .6, lw=0, rasterized=True, label=text)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(low, top)
        ax.set_ylim(low * .8, top)
        ax.set_title(f"{label}\npatch error " + ", ".join(f"{row(arm, p)['patch']:.3f} {p}".strip() for p in parts if row(arm, p)), fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("light-traced light of the patch", fontsize=9, color=INK)
        axes_style(ax)
    axes[0, 0].set_ylabel("light the generator gives the patch", fontsize=9, color=INK)
    if mark:
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, names, loc="outside lower center", ncol=2, frameon=False, fontsize=9, labelcolor=INK, markerscale=2.5)
    fig.suptitle(f"{title}: what the generators have learned, patch by patch (dashed: equal)", fontsize=11.5, color=INK)
    fig.savefig(out, dpi=125)
    plt.close(fig)
    against = lambda r, k, plain: f"{r[k]:.3f} ± {r[k + '_se']:.3f} ({r[plain]:.3f})" if k in r else "—"
    of, names = json.loads(files[1].read_text(encoding="utf8")).get("materials", {}), sec.get("materials", {})
    bright = sorted(of, key=lambda g: -of[g]["light"])[:6]
    more = "" if not of else table([[html.escape(names.get(g, of[g]["name"][:60])), f"{of[g]['patches']:,}", f"{of[g]['area']:.1%}", f"{of[g]['light']:.1%}"] +
                                    [f"{rows[arm]['groups'][g]['patch']:.3f}" for arm, _ in sec["arms"]] for g in bright],
                                   ["the materials with the most light", "patches", "share of the area", "share of the light", *(f"patch error, {label}" for _, label in sec["arms"])])
    sets = lambda r: [("", r)] + ([(f" (without the {len(r['bright'])} brightest patches)" if len(r["bright"]) > 1 else " (without the brightest patch)", r["rest"])] if r.get("bright") else [])
    return table([[html.escape((f"{label}, {p}" if p else label) + which), f"{r['patch']:.3f} ± {r['patch_se']:.3f}", f"{r['bin']:.3f} ± {r['bin_se']:.3f}", against(r, "profile", "flat"), against(r, "inside", "even"),
                   " / ".join(f"{v:.3f}" for v in r["flux_ratio"]), " / ".join(f"{v:.2f}" for v in r["bands"])] for p in parts for arm, label in sec["arms"] if row(arm, p) for which, r in sets(row(arm, p))],
                 ["generator", "patch error", "error per patch and direction", "error of the places on a patch (of evenly spread light)", "error inside patch and direction (of evenly spread light)", "light, generator / traced (R / G / B)",
                  "the same from the brightest to the dimmest patches"]) + more


KIND = {"control": "control", "camera": "second-hit image", "first hit": "first-hit image"}
BAND = {"total": "whole image", "n3p": "three bounces and more", "tail": "Global part alone"}


def score_table(S):
    label = {NONE: "no Global part", **dict(S.sec["arms"])}
    rows = [[KIND[r["kind"]], html.escape(label.get(r["arm"], r["arm"])), BAND[r["band"]], fmt(r["eps"]), fmt(r["se"]), f"{r['n_eff']:.0f}", fmt(r["energy"], 3),
             html.escape(r["verdict"])] for r in S.scores if r["arm"] in label or r["kind"] == "control"]
    return table(rows, ["compared with the path-traced reference", "arm", "part of the light", "relative error", "SE", "n_eff", "light, CoFLO / reference", "three-state"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--out", default="evaluation/140A")
    ap.add_argument("--commit", default="working tree")
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    plan, out = json.loads(Path(a.plan).read_text(encoding="utf8")), ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pool, sources, body, figures, scenes = [], [Path(a.plan).resolve()], [], [], {}

    def add(d, roi):
        pool.append(np.abs(d)[roi])
        return d

    for i, sec in enumerate(plan["sections"]):              # differences first: one scale for the whole package
        if sec["kind"] == "scene":
            S = Scene(sec, sources)
            scenes[i] = S, scene_plans(S, add)
        elif sec["kind"] == "lego":
            S = Lego(sec, sources)
            scenes[i] = S, lego_plans(S, add)
        elif sec["kind"] == "places":
            scenes[i] = None, places_plans(sec, sources, add)
    M = float(np.percentile(np.concatenate(pool), CLIP_PCT)) if pool else 1.

    def figure(name, caption, title):
        figures.append(name)
        body.append(f'<figure><img src="{name}" alt="{html.escape(title)}"><figcaption>{html.escape(caption)}</figcaption></figure>')

    def draw(plans):
        for file, caption, rows, title, roi in plans:
            panel_grid(rows, M, title, out / file, roi)
            figure(file, caption, title)

    for i, sec in enumerate(plan["sections"]):
        body.append(f"<h2>{html.escape(sec.get('title', ''))}</h2>" + "".join(f"<p>{t}</p>" for t in sec.get("html", [])))
        if sec["kind"] == "loss":
            loss_figure(out / "brightness_each_loss_leads_to.png")
            figure("brightness_each_loss_leads_to.png", sec["caption"], "brightness each form of the loss leads to")
        elif sec["kind"] in ("curves", "validation"):
            (curves_figure if sec["kind"] == "curves" else validation_figure)(sec, out / sec["file"], sources)
            figure(sec["file"], sec["caption"], sec["title"])
        elif sec["kind"] == "learned":
            name = f"{sec['scene']}_light_per_patch_generator_vs_traced.png"
            body.append(learned_figure(sec, out / name, sources))
            figure(name, f"{SCENE.get(sec['scene'], sec['scene'])}: every point is a patch, its light in fresh packets against the light the generator gives it. Patches without "
                         "light in the prediction lie on the lower edge.", name)
        elif sec["kind"] == "table":
            body.append(table(sec["rows"], sec["head"]))
        elif sec["kind"] == "scene":
            S, plans = scenes[i]
            body.append("<h3>Errors</h3>" + score_table(S))
            draw(plans)
        elif sec["kind"] == "lego":
            S, plans = scenes[i]
            body.append("<h3>Errors</h3>" + lego_table(S))
            draw(plans)
        elif sec["kind"] == "places":
            draw(scenes[i][1])
    how = ("<h2>How to read the figures</h2><ul><li>Images are tone-mapped with one exposure per row, taken from the row's first image.</li>"
           f"<li>Difference panels show the signed luminance difference (RGB sum of radiance) on one absolute scale for the whole package, M = {M:.4g}, with a signed "
           "square-root colour scale; the colour bar is in radiance units.</li><li>Relative errors are free of noise: they come from two independent halves of both sides "
           "(8 × 8 pixel blocks of the scored pixels, or patches). Three-state verdict: tolerance 0.05, SE ≤ 0.015, n_eff ≥ 20.</li></ul>")
    page = out / "index.html"
    page.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(plan['title'])}</title><style>{CSS}</style></head><body>"
                    f"<h1>{html.escape(plan['title'])}</h1><p>Code revision: {html.escape(a.commit)}.</p>" + "".join(f"<p>{t}</p>" for t in plan.get("intro", []))
                    + how + "\n".join(body) + "</body></html>", encoding="utf8", newline="\n")
    made = ["index.html"] + figures
    if not a.no_pdf and to_pdf(page, out / "index.pdf"):
        made.append("index.pdf")
    def rel(p):
        p = Path(p).resolve()
        return (str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name).replace("\\", "/")

    manifest = dict(batch="WL140A", commit=a.commit, error_scale_M=M,
                    error_scale_rule=f"{CLIP_PCT}th percentile of |luminance difference| over the scored pixels of the difference panels of bounces n >= 3, of the Global part alone and of the light on the patches",
                    files={n: sha(out / n) for n in made}, sources={rel(p): sha(p) for p in dict.fromkeys(sources)})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8", newline="\n")
    print(json.dumps(dict(figures=len(figures), M=M, out=str(out)), indent=1))


if __name__ == "__main__":
    main()
