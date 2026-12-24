"""WL140 reviewer package: figures, HTML and its PDF, manifest (evaluation/140/).

Reads the outputs of the WL140 runs under results/coflo140 and draws them; it computes no verdict (the scores come
from requal_compare.py, retention_summary.py and scene_run.py score). A section appears when its inputs exist:

  stageA/<scene>_check.json, <scene>_patch_map.png, <scene>_chart_uv.png       mesh carrier on the three scenes
  requal/compare.json                                                         requalification of the WL139 evidence
  retention/summary.json (+ <fixture>_rows.json)                              information retention of the layouts
  scenes/<scene>/<scene>_<arm>_h{0,1}.npz, _scores.json, <scene>_R0.npz       target scenes
  dev/<name>/...                                                              development checks (labelled as such)

Every difference panel of the package uses one absolute scale M (the 99.5th percentile of the absolute luminance
differences of all panels, on scored pixels), recorded in the manifest."""

import argparse
import hashlib
import html
import re
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "coflo139"))
from phase_d_report import EDGE, colorbar, fmt, lum, sha, signed, table, tone  # noqa: E402

CLIP_PCT = 99.5
SCENE = {"lr3": "Living room 3 (LR3)", "bmw27": "BMW27 (no-glass scene)", "spaceship": "Spaceship", "devroom": "development room"}
ARM = {"family": "learned family operators where the material is in a family, scene BSDF elsewhere",
       "oracle": "scene BSDF operators for every material (labelled oracle control)"}
BAND = {"n1": "first bounce (n = 1)", "n2": "second bounce (n = 2)", "n3p": "higher orders (n ≥ 3)", "total": "total image"}
N3 = {"prod": "production: Single-flight + explicit b3 + learned Global tail", "noG": "without the Global tail",
      "orders": "explicit repeated composition (diagnostic, no generator)"}
SHORT = {"prod": "production", "noG": "without the Global tail", "orders": "repeated composition"}
NOTE = {"bmw27": "On the coated hood and roof the camera's direct estimate of the first bounce is very noisy: in a hood region its two halves "
                 "average 4.46 and 4.17 against 4.35 in R0, but its median pixel is 2.0 against 4.4 and 31 % of its light lies in the "
                 "brightest 1 % of the pixels. The region therefore looks dark in the difference panels although its mean agrees."}


def panel_grid(rows, M, title, out, roi):
    """The panels of phase_d_report.panel_grid (same exposure and colour rules) in cells of the images' own aspect ratio."""
    ncol = max(len(r[1]) for r in rows)
    shape = next(p[1].shape for r in rows for p in r[1] if p[1] is not None)
    w = 4.1 if ncol <= 4 else 3.4
    h = w * shape[0] / shape[1] + .34
    fig, axes = plt.subplots(len(rows), ncol, figsize=(w * ncol + .4, h * len(rows) + .5), squeeze=False, layout="constrained")
    im_d = None
    for i, (label, panels) in enumerate(rows):
        imgs = [p[1] for p in panels if p[2] == "img" and p[1] is not None]
        exposure = max(float(np.percentile(lum(imgs[0])[roi], 99.5)), 1e-12) / 3 if imgs else 1.0
        for j in range(ncol):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if j >= len(panels) or panels[j][1] is None:
                ax.axis("off")
                continue
            name, img, kind = panels[j]
            if kind == "img":
                ax.imshow(tone(img / 3, exposure / 3))
            elif kind == "mask":
                ax.imshow(np.where(img, .85, .35), cmap="gray", vmin=0, vmax=1)
            else:
                im_d = ax.imshow(signed(img, M), cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_title(name, fontsize=9)
        axes[i, 0].set_ylabel(label, fontsize=9)
    if im_d is not None:
        colorbar(fig, axes.ravel().tolist(), im_d, M, "luminance difference (radiance, RGB sum)")
    fig.suptitle(title, fontsize=11.5)
    fig.savefig(out, dpi=125 if ncol <= 5 else 85)
    plt.close(fig)


class Scene:
    """Outputs of scene_run.py for one scene and arm, means over the two halves."""

    def __init__(self, folder, scene, arm):
        self.folder, self.scene, self.arm = Path(folder), scene, arm
        self.tag = f"{scene}_{arm}"
        z = [np.load(self.folder / f"{self.tag}_h{h}.npz") for h in (0, 1)]
        self.x = {k: (z[0][k] + z[1][k]) / 2 for k in z[0].files if not k.startswith("roi_")}
        ref = np.load(self.folder / f"{scene}_R0.npz")
        r = ref["R0"].mean(0)
        self.ref = {"n1": r[0], "n2": r[1], "n3p": r[2], "total": r.sum(0)}
        self.roi = z[0]["roi_surface"].astype(bool) & z[1]["roi_surface"].astype(bool) & ref["surface"].astype(bool)
        self.record = [json.loads((self.folder / f"{self.tag}_h{h}.json").read_text(encoding="utf8")) for h in (0, 1)]
        s = self.folder / f"{self.tag}_scores.json"
        self.scores = json.loads(s.read_text(encoding="utf8")) if s.exists() else None

    def has(self, key):
        return key in self.x

    def n3(self):
        """{arm: image of the n >= 3 band} of the arms this run has."""
        x, out = self.x, {}
        if self.has("part_learned"):
            out["prod"] = x["part_single"] + x["part_explicit"] + x["part_learned"]
            out["noG"] = x["part_single"] + x["part_explicit"]
        if self.has("part_explicit_orders"):
            out["orders"] = x["part_single"] + x["part_explicit_orders"]
        return out

    def title(self):
        return f"{SCENE.get(self.scene, self.scene)}, {'family' if self.arm == 'family' else 'oracle'} operators"


def scene_plans(S, add, slug):
    """[(file name, caption, rows, title, roi)] of one scene and arm."""
    x, r, roi = S.x, S.ref, S.roi
    n3 = S.n3()
    main = "prod" if "prod" in n3 else next(iter(n3), None)
    plans = []
    rows = []
    for band, mine in (("total", None if main is None else x["L1"] + x["L2"] + n3[main]), ("n1", x["L1"]), ("n2", x["L2"]),
                       ("n3p", None if main is None else n3[main])):
        if mine is None:
            continue
        rows.append((BAND[band], [("path-traced reference R0", r[band], "img"), ("CoFLO", mine, "img"),
                                  ("CoFLO − R0", add(lum(mine) - lum(r[band]), roi), "diff")] +
                     ([("scored pixels", roi, "mask")] if band == "total" else [])))
    plans.append((f"{slug}_reference_vs_coflo_all_bands.png",
                  f"{S.title()}: camera bands against the independent path-traced reference. The first two bounces are the "
                  f"camera's own direct estimates; the higher orders are read from the transport state "
                  f"({N3.get(main, main)}). {NOTE.get(S.scene, '')}", rows, f"{S.title()}: reference against CoFLO, every band", roi))
    if len(n3) > 1 or S.has("phys_Yh"):
        phys = x["phys_Y2"] + (x["phys_Yh"] if S.has("phys_Yh") else 0)
        top = [("path-traced reference R0", r["n3p"], "img"), ("light-traced states (control)", phys, "img")]
        bottom = [("", None, "img"), ("control − R0", add(lum(phys) - lum(r["n3p"]), roi), "diff")]
        for k, v in n3.items():
            top.append((SHORT[k], v, "img"))
            bottom.append((f"{SHORT[k]} − R0", add(lum(v) - lum(r["n3p"]), roi), "diff"))
        plans.append((f"{slug}_higher_orders_arms_vs_reference.png",
                      f"{S.title()}: the higher-order band of every arm and of the physical light-traced control, against R0.",
                      [("band n ≥ 3", top), ("difference", bottom)], f"{S.title()}: higher orders of every arm", roi))
    rows = [("Single-flight state (b2)", [("light-traced", x["phys_Y2"], "img"), ("CoFLO state", x["part_single"], "img"),
                                          ("CoFLO − light-traced", add(lum(x["part_single"]) - lum(x["phys_Y2"]), roi), "diff")])]
    third = "part_explicit" if S.has("part_explicit") else "part_order3" if S.has("part_order3") else None
    if third:
        rows.append(("third order (b3)", [("light-traced", x["phys_b3"], "img"), ("CoFLO state", x[third], "img"),
                                          ("CoFLO − light-traced", add(lum(x[third]) - lum(x["phys_b3"]), roi), "diff")]))
    if S.has("phys_Yh"):
        for key, lab in (("part_explicit_orders", "repeated composition"),):
            if S.has(key):
                rows.append((lab, [("light-traced", x["phys_Yh"], "img"), ("CoFLO state", x[key], "img"),
                                   ("CoFLO − light-traced", add(lum(x[key]) - lum(x["phys_Yh"]), roi), "diff")]))
        if S.has("part_learned"):
            el = x["part_explicit"] + x["part_learned"]
            rows.append(("b3 + Global tail", [("light-traced b3 … b(D−1)", x["phys_Yh"], "img"), ("CoFLO state", el, "img"),
                                                               ("CoFLO − light-traced", add(lum(el) - lum(x["phys_Yh"]), roi), "diff")]))
    plans.append((f"{slug}_state_space_coflo_vs_light_traced.png",
                  f"{S.title()}: state-space control. Both columns are read through the same camera records, so camera-side "
                  f"and reference noise do not enter.", rows, f"{S.title()}: transport states against light-traced states", roi))
    return plans


def score_table(S):
    if S.scores is None:
        return ""
    rows = [[r["kind"], html.escape(r["arm"]), html.escape(r["against"]), html.escape(r["band"]), fmt(r["eps"]), fmt(r["se"]),
             "—" if r["n_eff"] is None else f"{r['n_eff']:.0f}", fmt(r["energy"], 3),
             r["verdict"] + (f" ({r['label']})" if r.get("label") else "")] for r in S.scores["rows"]]
    return table(rows, ["row", "arm", "against", "band", "debiased relative L2", "SE", "n_eff", "energy ratio", "three-state"])


def summary(scenes):
    """The outcome of every target scene and arm in one table, from the score files."""
    rows = []
    for S in scenes:
        if S.scores is None:
            continue
        f = S.scores["findings"]
        find = lambda arm, against, band: next((r for r in S.scores["rows"] if (r["arm"], r["against"], r["band"]) == (arm, against, band)), None)
        cell = lambda r: "—" if r is None else f"{r['verdict']} ({fmt(r['eps'])} ± {fmt(r['se'])}, energy {fmt(r['energy'], 3)})"
        L4 = f.get("L4_scene", {})
        rows.append([html.escape(S.title()), f["L3_control"], L4.get("prod", {}).get("label", "—"), L4.get("orders", {}).get("label", "—"),
                     cell(find("prod", "phys_Y2+Yh", "n3p")), cell(find("orders", "phys_Y2+Yh", "n3p")),
                     cell(find("prod" if "prod" in L4 else "orders", "R0", "total")), f["L5_fits_16gb"]["label"]])
    return ("<h2>Outcome in one table</h2><div class='note'>The Global generator of the production arm collapsed to a zero output in "
            "the training of all three scenes, so the production tail equals the tail without it. The repeated composition is a "
            "diagnostic without a generator. The oracle arms have no production tail.</div>"
            + table(rows, ["scene and arm", "L3 light-traced control", "L4 production", "L4 repeated composition", "state n ≥ 3, production",
                           "state n ≥ 3, repeated composition", "camera total (production, or repeated composition in the oracle arm)", "L5 memory"]))


def cost_table(S):
    rec = S.record[0]
    t, m, L = rec["timing"], rec["peak_torch_gb"], rec["layout"]
    dev = rec.get("peak_process_gpu_gb") or {}
    gb = lambda b: f"{b / 2 ** 30:.2f}"
    rows = [["patches", f"{rec['patches']:,}"], ["lattice classes", str(len(L["classes"]))],
            ["incident state", f"{gb(L['incident_bytes'])} GiB (uniform (7, 7): {gb(L['dense_incident_bytes'])})"],
            ["outgoing state", f"{gb(L['outgoing_bytes'])} GiB (uniform (5, 11): {gb(L['dense_outgoing_bytes'])})"],
            ["operators", f"{rec['operator_count']} ({gb(rec['operator_bytes'])} GiB)"],
            ["state storage", rec.get("storage", "device")],
            ["kept states (SceneState)", f"{', '.join(rec['state_names'])} ({gb(rec['state_bytes'])} GiB)"]]
    for key, lab in (("layout", "layout rule"), ("spatial_weights", "spatial weights"), ("operators", "operator compilation"),
                     ("generator_geometry", "generator geometry (patch relations)"), ("state_build", "state build"),
                     ("state_store", "stored-state round trip"), ("camera_trace", "camera trace"),
                     ("camera_read", "camera read"), ("explicit_orders", "repeated composition (diagnostic)"),
                     ("physical_probes", "physical probes (control)")):
        if key in t:
            d = dev.get(key)
            rows.append([lab, f"{t[key]:.1f} s; peak device memory of the process {'—' if d is None else f'{d:.2f} GiB'}, "
                              f"torch {m[key]:.2f} GB"])
    if "frame" in t:
        rows.append(["frame (camera trace + read)", f"{t['frame']:.2f} s at {rec['resolution'][0]} × {rec['resolution'][1]}"])
    st = rec.get("state_store")
    if st:
        diff = max(st["reading_max_abs_difference"].values())
        rows.append(["stored SceneState file", f"{gb(st['bytes'])} GiB, written in {st['save_seconds']:.1f} s, read in "
                                               f"{st['load_seconds']:.1f} s; largest difference of the readings {diff:.3g}"])
    if rec.get("host_peak_gb") is not None:
        rows.append(["host memory, process peak", f"{rec['host_peak_gb']:.1f} GiB"])
    return table(rows, ["quantity", f"half 0 ({html.escape(rec['gpu'])})"])


def findings_table(S):
    f = (S.scores or {}).get("findings")
    if not f:
        return ""
    rows = [["L3 control (light-traced states against R0, n ≥ 3)", f["L3_control"]]]
    for k, v in f["L4_scene"].items():
        rows.append([f"L4 scene label, {html.escape(N3.get(k, k).split(':')[0])}",
                     v["label"] + (f" ({html.escape('; '.join(v['failing']))})" if v["failing"] else "")])
    if f.get("L5_fits_16gb"):
        rows.append(["L5 peak device memory of state build, stored-state round trip and frame",
                     f"{f['L5_fits_16gb']['peak_process_gpu_gb']:.2f} GiB: {f['L5_fits_16gb']['label']}"])
    g = f["L6_learned_scope"]
    rows.append(["L6 patches on learned family operators", f"{g['patches_on_learned_family_operators']:,} of {g['patches']:,} "
                                                           f"({100 * g['share']:.1f} %)"])
    return table(rows, ["finding", "outcome"])


def training_table(S):
    h = S.folder / f"{S.tag}_history.json"
    if not h.exists():
        return ""
    d = json.loads(h.read_text(encoding="utf8"))
    rows = [["steps", f"{d.get('steps', len(d['history'])):,}"], ["parameters", f"{d['parameters']:,}"],
            ["training time (this process)", f"{d['seconds_this_process'] / 3600:.2f} h"],
            ["selected checkpoint", f"step {d['selected']['step']:,}, validation loss {d['selected']['loss']:.4g}"],
            ["peak torch memory", f"{d['peak_gb']:.2f} GB"]]
    if d.get("peak_process_gpu_gb") is not None:
        rows.append(["peak device memory of the process", f"{d['peak_process_gpu_gb']:.2f} GiB"])
    val = [[f"{v['step']:,}", f"{v['mean_loss']:.4g}", f"{v['record']['rel_l2']:.4f}",
            " ".join(f"{x:.3f}" for x in v["record"]["flux_ratio"])] for v in d["validation"]]
    return (table(rows, ["Global generator training", ""])
            + table(val, ["step", "validation loss", "relative L2 of the moments", "flux ratio (R G B)"]))


def group_table(S):
    rows = []
    for g in S.record[0]["groups"]:
        alb = g.get("albedo")
        ref = g.get("albedo_bsdf")
        rows.append([g["group"], html.escape(g["bsdf"]), html.escape(str(g.get("id", ""))), len(g.get("surfaces", [])), g.get("patches", "—"),
                     html.escape(g["operator"]), "×".join(str(n) for n in (g.get("nodes") or [])) or "—",
                     "—" if alb is None else " ".join(f"{v:.3f}" for v in alb),
                     "—" if ref is None else " ".join(f"{v:.3f}" for v in ref), html.escape(g.get("family_note") or "")])
    return table(rows, ["group", "BSDF", "first id", "surfaces", "patches", "operator", "angular nodes (in × out)",
                        "operator albedo (R G B)", "scene BSDF albedo", "note"])


def carrier_table(S, sources):
    """Carrier check run by the scene's chain on its own carrier (protocol field carrier_check): where light and camera
    hits land by the role of the shape, and the address errors of the carrier."""
    f = S.folder / f"{S.scene}_carrier_check.json"
    if not f.exists():
        return ""
    d = json.loads(f.read_text(encoding="utf8"))
    sources.append(f)
    roles = ("surface", "emitter", "transmissive", "unsupported", "nothing")
    rows = []
    for k, v in d.get("landing_by_role", {}).items():
        lab = "camera first hits (share of rays)" if k == "camera" else f"light order {k[1:]} (share of arriving flux)"
        rows.append([lab] + [f"{v[r]:.4f}" for r in roles] + ["—" if "flux_of_launched" not in v else f"{v['flux_of_launched']:.4f}"])
    err = [[("camera first hits" if k == "camera" else f"light order {k[1:]}"), f"{r['hits']:,}", f"{r['flux_without_address']:.2e}",
            f"{r['point_distance']['p999']:.1e}", f"{r['direction_angle_deg']['p999']:.3f}", f"{r['point_only_patch_match']:.6f}"]
           for k, r in list(sorted(d["light"].items())) + [("camera", d["camera"])]]
    budget = d.get("surface_budget")
    return (f"<p>Carrier of this run: {d['NP']:,} patches on {d['surfaces']} surfaces, patch size {d['patch_size']}"
            + (f", at most {budget:,} patches per surface by area ({len(d.get('surface_sizes', {}))} surfaces enlarged)" if budget else "")
            + f". Shapes by role: {html.escape(', '.join(f'{v} {k}' for k, v in d.get('shapes_by_role', {}).items()))}. A hit on a "
              "transmissive shape, an emitter or nothing ends the packet or the camera segment: that share is not represented "
              "by the carrier (the reference traces it).</p>"
            + table(rows, ["hits", "carrier surface", "emitter", "transmissive shape", "unsupported shape", "nothing",
                           "arriving flux / launched flux"])
            + table(err, ["hits", "count", "flux without address", "point distance p99.9", "direction angle p99.9 (deg)",
                          "point-only patch match"]))


def stage_a_section(root, out, sources):
    """(html, files) of the mesh-carrier checks on the three scenes."""
    folder, rows, figs, files = root / "stageA", [], [], []
    for scene in ("lr3", "bmw27", "spaceship"):
        f = folder / f"{scene}_check.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text(encoding="utf8"))
        sources.append(f)
        records = [(f"light order {k[1:]}", v) for k, v in sorted(d["light"].items())] + [("camera first hits", d["camera"])]
        for i, (lab, r) in enumerate(records):
            head = [SCENE.get(scene, scene), f"{d['NP']:,}", d["surfaces"], f"{d['build_seconds']:.1f}", f"{d['carrier_bytes'] / 2 ** 20:.0f}",
                    d["mesh_fallbacks"]] if i == 0 else [""] * 6
            rows.append(head + [lab, f"{r['hits']:,}", f"{r['addressed'] / max(r['hits'], 1):.6f}", f"{r['flux_without_address']:.2e}",
                                f"{r['flux_closed_two_sided_back']:.2e}", f"{r['point_distance']['p999']:.1e}",
                                f"{r['direction_angle_deg']['p999']:.3f}", f"{r['point_only_patch_match']:.6f}"])
        for src, name, cap in ((f"{scene}_patch_map.png", f"stage_a_{scene}_patch_identities_from_the_camera.png",
                                "patch identities at the camera's first hits (one colour per patch; black: no carrier surface)"),
                               (f"{scene}_chart_uv.png", f"stage_a_{scene}_patch_chart_coordinates.png",
                                "chart coordinates inside each patch at the camera's first hits (red, green: the two coordinates)")):
            if (folder / src).exists():
                shutil.copyfile(folder / src, out / name)
                sources.append(folder / src)
                files.append(name)
                figs.append(f'<figure><img src="{name}" alt="{html.escape(cap)}"><figcaption>{html.escape(SCENE.get(scene, scene))}: '
                            f'{html.escape(cap)}. Patch size {d["patch_size"]}, back policy {html.escape(str(d["back"]))}.</figcaption></figure>')
    if not rows:
        return "", []
    text = ("<h2>Stage A: mesh surface carrier on the three scenes</h2><p>Physical rays only (no state, no learned part): light "
            "paths of orders 1 to 4 and the camera's first hits are addressed to (patch, bin, chart coordinates) and decoded back. "
            "Share addressed: hits that received an address. Flux without address: share of the landed flux that received none, "
            "and the part of it that landed on the back of a closed or two-sided surface. Point distance and direction angle: "
            "decoded against traced (99.9th percentile). Point-only match: share of hits whose patch is found from the point "
            "alone, without the primitive index.</p>"
            + table(rows, ["scene", "patches", "surfaces", "carrier build (s)", "carrier (MiB)", "mesh fallbacks", "record", "hits",
                           "share addressed", "flux without address", "of which back side", "point distance p99.9",
                           "direction angle p99.9 (deg)", "point-only patch match"]))
    return text + "".join(figs), files


def requal_section(root, sources):
    """One block per compared package: the final package (amendment 2, run new2) first, then the first snapshot."""
    blocks = [requal_block(root / "requal" / name, title, sources)
              for name, title in (("compare_new2.json", "final package (the snapshot of the target-scene runs, run new2)"),
                                  ("compare.json", "first snapshot (snap_requal, run new)"))]
    if not any(blocks):
        return ""
    return ("<h2>Requalification of the WL139 evidence</h2><p>The WL139 Phase D fixtures and the WL130B I5 arrays rerun on "
            "LabServer69 with the WL140 package (new), with the WL139 close-out revision 70c51f37 (base) and with the base a "
            "second time (base2, the repeat floor of this machine); frozen = the WL139 Phase D evidence. A run that lacks "
            "its Phase D scores has no Q1 and Q2 rows.</p>" + "".join(blocks) + i5_relative(root, sources))


def i5_relative(root, sources):
    """Size of the I5 differences from Stage 1 by kind of array (development diagnostic diag_i5_relative.py)."""
    f = root / "dev/i5_relative/i5_relative.json"
    if not f.exists():
        return ""
    sources.append(f)
    groups = {}
    for k, v in json.loads(f.read_text(encoding="utf8")).items():
        case, rest = k.split("/", 1)
        kind = re.sub(r"_(B4|C2_s\d+)$", "", rest.split("/")[-1])
        where = "receiver state" if rest.startswith("receiver") else "stack maps" if "/maps_" in rest else "stack images"
        groups.setdefault((case, where, kind), []).append(v)

    def span(vs, key, fmt="{:.1e}"):
        lo, hi = min(abs(v[key]) for v in vs), max(abs(v[key]) for v in vs)
        return fmt.format(hi) if hi - lo <= 0.05 * hi else f"{fmt.format(lo)} to {fmt.format(hi)}"

    rows = [[case, where, html.escape(kind), len(vs), span(vs, "max_abs_ref", "{:.2g}"), span(vs, "max_abs_diff"),
             span(vs, "rel_l2"), span(vs, "rel_sum"), span(vs, "share_differing", "{:.2f}")]
            for (case, where, kind), vs in groups.items()]
    return ("<h3>Size of the I5 differences from WL139 Stage 1 on LabServer69</h3><p>Development diagnostic, no rule of the "
            "protocol: the I5 arrays of the final-package run (bitwise equal to the base run's) against the Stage 1 arrays. "
            "The element-wise differences are of the size of another Monte Carlo realisation; the totals agree far more "
            "closely. The cause was not measured.</p>"
            + table(rows, ["fixture", "file", "array", "arrays", "largest reference value", "largest absolute difference",
                           "element-wise relative L2", "relative difference of the sums", "share of elements that differ"]))


def i5_cell(v):
    """(text, all equal) of an I5 comparison against the Stage 1 arrays: per case, arrays bitwise equal and the largest difference."""
    parts, same = [], True
    for case, c in v.items():
        worst = max((r.get("max_abs_diff") or 0.0 for r in c.get("rows", {}).values()), default=0.0)
        parts.append(f"{case}: {c['bitwise_equal']} of {c['arrays']} arrays bitwise equal (largest absolute difference {worst:.1e})")
        same &= c["bitwise_equal"] == c["arrays"]
    return "; ".join(parts), same


def requal_block(f, title, sources):
    if not f.exists():
        return ""
    d = json.loads(f.read_text(encoding="utf8"))
    sources.append(f)
    text = [f"<h3>Package under test: {html.escape(title)}</h3><p>Phase D rows per run: "
            f"{html.escape(', '.join(f'{k} {v}' for k, v in d.get('rows', {}).items()))}.</p>"]
    rows = []
    for name, v in d.get("eps_differences", {}).items():
        w = v.get("worst_row") or {}
        rows.append([html.escape(name.replace("_vs_", " against ")), v["rows"], "—" if v["max"] is None else f"{v['max']:.2e}",
                     "—" if v["median"] is None else f"{v['median']:.2e}", "—" if v["p90"] is None else f"{v['p90']:.2e}",
                     len(v["verdict_changes"]),
                     html.escape(" / ".join(str(x) for x in w.get("key", []) if x is not None and str(x) != "None"))])
    text.append("<h4>Score differences (rows with n_eff ≥ 20 in both runs)</h4>"
                + table(rows, ["pair", "rows", "max |Δ eps|", "median", "90th percentile", "three-state verdict changes", "row of the maximum"]))
    q, ok, machine = [], True, False
    if "Q1_verdicts" in d:
        v = d["Q1_verdicts"]
        q.append(["Q1 finding labels", f"{v['labels_new_differs_from_frozen']} labels of new differ from frozen, "
                  f"{v['of_which_base_differs_too']} of them differ in base too; unexplained: {len(v['unexplained'])}",
                  ("REPRODUCED AGAINST BASE" if v["labels_new_differs_from_frozen"] else "REPRODUCED") if v["reproduced"]
                  else "NOT REPRODUCED"])
        ok &= bool(v["reproduced"])
        machine |= bool(v["labels_new_differs_from_frozen"])
    else:
        q.append(["Q1 finding labels", "no Phase D score of the new run", "NO VALUE"])
        ok = False
    if "Q2_numbers" in d:
        v = d["Q2_numbers"]
        q.append(["Q2 numbers", f"max |eps_new − eps_base| = {v['new_vs_base']:.2e}; bound max(2 × repeat floor, 1e-4) = "
                  f"{v['bound']:.2e} (repeat floor {v['repeat_floor']:.2e})", "WITHIN" if v["within"] else "OUTSIDE"])
        ok &= bool(v["within"])
    else:
        q.append(["Q2 numbers", "no Phase D score of the new run", "NO VALUE"])
        ok = False
    i5 = d.get("i5", {})
    stage1 = {n: i5_cell(i5[n]) for n in ("new_vs_stage1", "base_vs_stage1") if n in i5}
    literal = stage1.get("new_vs_stage1", ("", False))[1]
    base_literal = stage1.get("base_vs_stage1", ("", False))[1]
    for n, (cell, same) in stage1.items():
        who = n.split("_vs_")[0]
        q.append([f"Q3 I5, {who} against WL139 Stage 1 (the literal row)", html.escape(cell),
                  "IDENTICAL" if same else ("DIFFERENT" if who == "new" and base_literal
                                            else "NOT EVALUABLE ON THIS MACHINE" if who == "new" else "DIFFERENT (machine)")])
    same_as_base = False
    if "new_vs_base" in i5:
        v = i5["new_vs_base"]
        same_as_base = v["equal"] == v["arrays"] and not v["missing"]
        q.append(["Q3 I5, new against base on this machine", f"{v['equal']} of {v['arrays']} arrays bitwise equal; missing "
                  f"{len(v['missing'])}", "IDENTICAL" if same_as_base else "DIFFERENT"])
    ok &= literal or (not base_literal and same_as_base)
    machine |= not literal
    label = "NOT_REQUALIFIED" if not ok else "REQUALIFIED_AGAINST_BASE" if machine else "REQUALIFIED"
    text.append("<h4>Frozen requalification rows</h4>" + table(q, ["row", "measured", "outcome"])
                + f"<p>Label of the protocol for this package: <b>{label}</b>"
                + (" (machine differences from the frozen evidence, none between base and new)."
                   if label == "REQUALIFIED_AGAINST_BASE" else ".") + "</p>")
    ch = d.get("label_changes", {})
    runs = [n.split("_vs_")[0] for n in ch if n.endswith("_vs_frozen")]
    keys = sorted({k for n in runs for k in ch[f"{n}_vs_frozen"]})
    if keys:
        body = []
        for k in keys:
            frozen = next((ch[f"{n}_vs_frozen"][k][1] for n in runs if k in ch[f"{n}_vs_frozen"]), None)
            body.append([html.escape(k), html.escape("—" if frozen is None else str(frozen))]
                        + [html.escape(str(ch[f"{n}_vs_frozen"][k][0])) if k in ch[f"{n}_vs_frozen"] else "as frozen" for n in runs])
        text.append("<h4>Finding labels that differ from the frozen Phase D labels</h4>"
                    + table(body, ["finding", "frozen"] + [f"{n} on LabServer69" for n in runs])
                    + "<p>The D7 entries differ because the I5 arrays of a rerun are compared separately (Q3), not inside "
                      "Phase D. The coat rows are the subject of the next section.</p>")
    for name, v in ch.items():
        if name.endswith("_vs_frozen"):
            continue
        pair = html.escape(name.replace("_vs_", " against "))
        if v:
            text.append(f"<h4>Finding labels that differ, {pair}</h4>"
                        + table([[html.escape(k), html.escape(str(x[0])), html.escape(str(x[1]))] for k, x in v.items()],
                                ["finding"] + name.split("_vs_")))
        else:
            text.append(f"<p>No finding label differs, {pair}.</p>")
    return "".join(text)


COAT = {"coat_iid_1": ("coat_test83_iid_1_L2", "coated room, iid 1, two lights"),
        "coat_iid_0": ("coat_test83_iid_0_L2", "coated room, iid 0, two lights"),
        "coat_hard_1": ("coat_test83_hard_1_L1", "coated room, hard 1, one light")}


def requal_coat(root, frozen, add, sources):
    """The coat fixtures of Phase D, frozen run beside the base revision rerun on LabServer69: band n >= 3 of the
    production and oracle states and the physical probe. Returns (plans, html of the table and the diagnostic)."""
    plans, rows = [], []
    for group, (tag, lab) in COAT.items():
        fz = [frozen / "groups" / group / f"{tag}_h{h}.npz" for h in (0, 1)]
        bs = [root / "requal/base/phase_d/groups" / group / f"{tag}_h{h}.npz" for h in (0, 1)]
        if not all(p.exists() for p in fz + bs):
            continue
        sources.extend(fz + bs)
        a = [np.load(p) for p in fz]
        b = [np.load(p) for p in bs]
        mean = lambda z, k: (z[0][k].astype(np.float64) + z[1][k].astype(np.float64)) / 2
        roi = a[0]["roi_surface@A"].astype(bool)
        figure = []
        for arm, name in (("prod@A", "production operators"), ("oracle@A", "oracle operators (scene BSDF)")):
            x, y, p0, p1 = mean(a, arm)[2], mean(b, arm)[2], mean(a, "phys_Y2@A"), mean(b, "phys_Y2@A")
            rows.append([html.escape(lab), name, f"{x.sum():.1f}", f"{y.sum():.1f}", f"{y.sum() / x.sum() - 1:+.1%}",
                         f"{p0.sum():.1f}", f"{p1.sum():.1f}"])
            figure.append((name, [("frozen run (RTX 5080)", x, "img"), ("base revision on LabServer69", y, "img"),
                                  ("physical state probe, LabServer69", p1, "img"),
                                  ("LabServer69 − frozen", add(lum(y) - lum(x), roi), "diff"),
                                  ("frozen − physical probe", add(lum(x) - lum(p0), roi), "diff"),
                                  ("LabServer69 − physical probe", add(lum(y) - lum(p1), roi), "diff")]))
        plans.append((f"requalification_{tag}_higher_orders_frozen_run_vs_base_on_labserver69.png",
                      f"Requalification, {lab}: band n ≥ 3 of the composed state, WL139 close-out revision, frozen run beside "
                      f"its rerun on LabServer69, and the physical state probe read through the same camera records.", figure,
                      f"Requalification, {lab}: higher orders, frozen run against the base revision on LabServer69", roi))
    if not rows:
        return [], ""
    text = ["<h3>Base revision on LabServer69 against the frozen run: coat fixtures</h3><p>The rerun of the WL139 close-out "
            "revision on LabServer69 does not reproduce the frozen Phase D rows of the three coat fixtures: the composed "
            "state of the orders n ≥ 3 is lower there, in the production and the oracle arm alike. Bands n = 1 and n = 2 and "
            "the physical state probe agree. Sums over the image, mean of the two halves:</p>",
            table(rows, ["fixture", "operators", "n ≥ 3, frozen run", "n ≥ 3, LabServer69", "difference",
                         "physical probe, frozen run", "physical probe, LabServer69"])]
    drows = []
    for tag, lab in COAT.values():
        f = root / "dev/diag_coat" / f"{tag}.json"
        if not f.exists():
            continue
        sources.append(f)
        d = json.loads(f.read_text(encoding="utf8"))
        for g, x in d["groups"].items():
            drows.append([html.escape(lab), html.escape(d["specs"][int(g)]), x["candidates"], x["wrong_hit"],
                          html.escape("; ".join(f"patch {c['patch']}: " + ("no response (probe hits another surface)" if c["hit"] != c["surface"]
                                                else f"mean sample weight {np.mean(c['physical']['weight']):.3f}") for c in x["chosen"]))])
    if drows:
        text.append("<p>Measured cause (development diagnostic, base revision, LabServer69): the WL139 harness compiles the coat "
                    "operators from two patch centres per group, drawn by a random permutation of the installed torch version "
                    "(2.3.1 on LabServer69, 2.8.0 for the frozen run). Nine of the cube's 42 patch centres lie on its bottom "
                    "face, which rests on the floor; the response probe there hits the floor and the compiled operator is "
                    "zero. On LabServer69 one of the cube's two points is such a point, so the cube's operator is half of its "
                    "response. The draw of the frozen run was not measured.</p>"
                    + table(drows, ["fixture", "group", "patch centres", "centres without a response", "the two points drawn on LabServer69"]))
    return plans, "".join(text)


RET_FIXTURE = {"area_baseline": "area light room", "coat_test83_iid_1_L2": "coated room, iid 1, two lights",
               "coat_test83_iid_0_L2": "coated room, iid 0, two lights", "coat_test83_hard_1_L1": "coated room, hard 1, one light",
               "near_0": "near-mirror room", "sss_0": "subsurface room"}


def retention_plans(root, reference, add, sources):
    """[(file name, caption, rows, title, roi)]: band n >= 3 of the layout states beside the reference-lattice states."""
    plans = []
    for fixture, lab in RET_FIXTURE.items():
        ref_file = reference / f"{fixture}_R0.npz"
        files = sorted((root / "retention").glob(f"{fixture}_composed_*.npz"))
        if not files or not ref_file.exists():
            continue
        x, roi = {}, None
        for f in files:
            z = np.load(f)
            roi = z["surface"].astype(bool)
            x.update({k: z[k].mean(0)[2] for k in z.files if "@" in k})
            sources.append(f)
        sources.append(ref_file)
        r0 = np.load(ref_file)["R0"].mean(0)[2]
        rows = []
        for kind, new, old in (("incident state read at x1", "E-L@x1", "E-F2@x1"), ("outgoing state read at x2", "B-L@x2", "B-F2@x2")):
            if new in x and old in x:
                rows.append((kind, [("path-traced reference R0", r0, "img"), ("reference lattices", x[old], "img"),
                                    ("per-patch layout", x[new], "img"),
                                    ("reference lattices − R0", add(lum(x[old]) - lum(r0), roi), "diff"),
                                    ("layout − R0", add(lum(x[new]) - lum(r0), roi), "diff"),
                                    ("layout − reference lattices", add(lum(x[new]) - lum(x[old]), roi), "diff")]))
        if rows:
            plans.append((f"retention_{fixture}_layout_vs_reference_lattices_higher_orders.png",
                          f"Retention, {lab}: band n ≥ 3 of the composed states (physical operators) on the per-patch layout "
                          f"beside the (7, 7) / (5, 11) states and the frozen Phase A reference.", rows,
                          f"Retention, {lab}: higher orders, layout against reference lattices", roi))
    return plans


def retention_tables(root, sources):
    f = root / "retention" / "summary.json"
    if not f.exists():
        return ""
    d = json.loads(f.read_text(encoding="utf8"))
    sources.append(f)
    rows = [[html.escape(RET_FIXTURE.get(r["fixture"], r["fixture"])), {"E": "incident, x1", "B": "outgoing, x2"}[r["kind"]],
             f"{fmt(r['layout']['eps'])} ± {fmt(r['layout']['se'])}", r["layout"]["verdict"],
             f"{fmt(r['reference']['eps'])} ± {fmt(r['reference']['se'])}", r["reference"]["verdict"],
             f"{r['delta']:+.4f} ± {r['delta_se']:.4f}", "—" if r["n_eff"] is None else f"{r['n_eff']:.0f}", r["finding"]]
            for r in d["primary"]]
    t2 = d["T2_overall"]
    text = ["<p>Frozen primary rows (composed mode, band n ≥ 3, surface pixels, against the Phase A reference R0). "
            f"T2 overall: <b>{t2['label']}</b> ({t2['judged']} of {t2['rows']} rows judged"
            + (f"; failing: {html.escape('; '.join(t2['failing']))}" if t2["failing"] else "") + ").</p>",
            table(rows, ["fixture", "state", "layout: debiased relative L2", "three-state", "reference lattices", "three-state",
                         "difference (layout − reference)", "n_eff", "T1 finding"])]
    size = []
    gb = lambda b: "—" if b is None else f"{b / 2 ** 20:.0f}"
    for fx, s in d.get("sizes", {}).items():
        size.append([html.escape(RET_FIXTURE.get(fx, fx)), gb(s.get("E-F2")), gb(s.get("E-L")), gb(s.get("B-F2")), gb(s.get("B-L")),
                     html.escape(", ".join(f"{k}: {v:.0f} s" for k, v in s.get("seconds", {}).items())),
                     html.escape(", ".join(f"{k}: {v / 2 ** 30:.1f} GiB" for k, v in s.get("peak_gpu_bytes", {}).items()))])
    if size:
        text.append("<h3>T3: state sizes and cost per fixture</h3>"
                    + table(size, ["fixture", "incident (7, 7) (MiB)", "incident layout (MiB)", "outgoing (5, 11) (MiB)",
                                   "outgoing layout (MiB)", "two halves, time", "peak GPU memory"]))
    if d.get("medium"):
        text.append("<h3>Medium pixels of the subsurface room (secondary)</h3>"
                    + table([[html.escape(r["fixture"]), f"{fmt(r['layout']['eps'])} ± {fmt(r['layout']['se'])}", r["layout"]["verdict"],
                              f"{fmt(r['reference']['eps'])} ± {fmt(r['reference']['se'])}", r["reference"]["verdict"]]
                             for r in d["medium"]], ["fixture", "layout", "three-state", "reference lattices", "three-state"]))
    return "".join(text)


def to_pdf(page, pdf):
    pdf.unlink(missing_ok=True)                 # an old file would look finished before the new one is written
    profile = tempfile.mkdtemp(prefix="edge_pdf_")
    subprocess.Popen([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer",
                      f"--print-to-pdf={pdf}", page.resolve().as_uri()])
    last, stable = -1, 0
    for _ in range(240):
        time.sleep(1)
        size = pdf.stat().st_size if pdf.exists() else -1
        stable = stable + 1 if size == last and size > 0 else 0
        last = size
        if stable >= 3:
            break
    shutil.rmtree(profile, ignore_errors=True)
    return pdf.exists()


CSS = """
body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;padding:0 18px;color:#1c1c1c;line-height:1.45}
h1{font-size:23px} h2{font-size:18px;margin-top:34px;border-bottom:1px solid #ccc;padding-bottom:4px} h3{font-size:15px}
table{border-collapse:collapse;font-size:12.5px;margin:10px 0} th,td{border:1px solid #c9c9c9;padding:3px 8px;text-align:left}
th{background:#f0f0f0} figure{margin:18px 0} figure img{max-width:100%} figcaption{font-size:12.5px;color:#333;margin-top:4px}
.note{background:#f6f6f0;border-left:3px solid #b9a44c;padding:8px 12px;font-size:13px} code{font-size:12px}
@page{size:A4;margin:12mm} @page wide{size:A4 landscape;margin:10mm}
@media print{body{max-width:none;margin:0} h2{break-after:avoid} table{break-inside:auto} tr{break-inside:avoid}
figure{break-before:page;break-inside:avoid;page:wide;margin:0} figure img{max-height:6.1in;max-width:100%;object-fit:contain}
figcaption{break-before:avoid}}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/coflo140")
    ap.add_argument("--out", default="evaluation/140")
    ap.add_argument("--commit", default="working tree")
    ap.add_argument("--scenes", default="lr3:family,lr3:oracle,bmw27:family,bmw27:oracle,spaceship:family,spaceship:oracle")
    ap.add_argument("--dev", default="", help="development checks to show: [folder/]scene:arm under dev/ (folder defaults to the scene)")
    ap.add_argument("--phase-a", default="results/coflo139/phase_a", help="frozen WL139 Phase A references of the retention fixtures")
    ap.add_argument("--phase-d", default="results/coflo139/phase_d", help="frozen WL139 Phase D outputs (coat groups)")
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()
    root, out = ROOT / a.results, ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    pool, plans, body, sources = [], [], [], []

    def add(d, roi):
        pool.append(np.abs(d)[roi])
        return d

    def load(folder, spec):
        scene, arm = spec.split(":")
        if not (folder / f"{scene}_{arm}_h1.npz").exists() or not (folder / f"{scene}_R0.npz").exists():
            return None
        return Scene(folder, scene, arm)

    sections = []
    for spec in [s for s in a.scenes.split(",") if s]:
        S = load(root / "scenes" / spec.split(":")[0], spec)
        if S is not None:
            sections.append(("Target scene", S, f"{S.scene}_{S.arm}_operators"))
    for spec in [s for s in a.dev.split(",") if s]:
        folder, _, spec = spec.rpartition("/")
        S = load(root / "dev" / (folder or spec.split(":")[0]), spec)
        if S is not None:
            sections.append(("Development check (not a result of the batch)", S, f"development_{S.scene}_{S.arm}_operators"))
    for kind, S, slug in sections:
        p = scene_plans(S, add, slug)
        plans.append((kind, S, p))
        sources += [S.folder / f"{S.tag}_h{h}.npz" for h in (0, 1)] + [S.folder / f"{S.scene}_R0.npz"]
    coat, coat_text = requal_coat(root, ROOT / a.phase_d, add, sources)
    retention = retention_plans(root, ROOT / a.phase_a, add, sources)
    M = float(np.percentile(np.concatenate(pool), CLIP_PCT)) if pool else 1.0
    figures = []
    stage_a, files = stage_a_section(root, out, sources)
    body.append(stage_a)
    figures += files
    body.append(requal_section(root, sources))
    body.append(coat_text)
    for name, cap, rows, title, roi in coat:
        panel_grid(rows, M, title, out / name, roi)
        figures.append(name)
        body.append(f'<figure><img src="{name}" alt="{html.escape(title)}"><figcaption>{html.escape(cap)}</figcaption></figure>')
    tables = retention_tables(root, sources)
    if tables or retention:
        body.append("<h2>Information retention of the per-patch lattice layout on the WL139 fixtures</h2><p>Method of the WL139 "
                    "Phase A representation diagnosis, physical operators only: the composed incident and outgoing states on the "
                    "per-patch layout beside the current (7, 7) / (5, 11) states, same machine, seeds and packets.</p>" + tables)
    for name, cap, rows, title, roi in retention:
        panel_grid(rows, M, title, out / name, roi)
        figures.append(name)
        body.append(f'<figure><img src="{name}" alt="{html.escape(title)}"><figcaption>{html.escape(cap)}</figcaption></figure>')
    checked = set()
    for kind, S, p in plans:
        body.append(f"<h2>{html.escape(kind)}: {html.escape(S.title())}</h2>")
        body.append(f"<p>Operators: {html.escape(ARM[S.arm])}. Scored pixels: surface pixels of the carrier "
                    f"({int(S.roi.sum()):,} of {S.roi.size:,}).</p>")
        body.append("<h3>Scores</h3>" + score_table(S))
        body.append(("<h3>Findings of the frozen protocol</h3>" + findings_table(S)) if findings_table(S) else "")
        body.append("<h3>Memory and time</h3>" + cost_table(S))
        body.append(("<h3>Training</h3>" + training_table(S)) if training_table(S) else "")
        body.append("<h3>Material groups</h3>" + group_table(S))
        check = "" if S.scene in checked else carrier_table(S, sources)
        checked.add(S.scene)
        body.append(("<h3>Carrier check: what the carrier does not represent</h3>" + check) if check else "")
        for name, cap, rows, title, roi in p:
            panel_grid(rows, M, title, out / name, roi)
            figures.append(name)
            body.append(f'<figure><img src="{name}" alt="{html.escape(title)}"><figcaption>{html.escape(cap)}</figcaption></figure>')
    how = ("<h2>How to read the figures</h2><ul>"
           "<li>Images are tone-mapped with one exposure per row (taken from the row's first image).</li>"
           f"<li>Difference panels show the signed luminance difference (RGB sum of radiance) on one absolute scale for the "
           f"whole package, M = {M:.4g}, with a signed square-root colour scale; the colour bar is in radiance units.</li>"
           "<li>Scores: debiased relative L2 over 8 × 8 pixel blocks of the scored pixels from two independent halves "
           "(stats_b); three-state verdict with tolerance 0.05, SE ≤ 0.015 and n_eff ≥ 20.</li>"
           "<li>State-space rows compare CoFLO's transport states with physical light-traced states read through the same "
           "camera records; camera rows compare with the independent path-traced reference R0.</li></ul>")
    body.insert(0, summary([S for kind, S, _ in plans if kind == "Target scene"]))
    page = out / "index.html"
    page.write_text("<!doctype html><html><head><meta charset='utf-8'><title>WL140 reviewer package</title>"
                    f"<style>{CSS}</style></head><body><h1>WL140 — canonical CoFLO on mesh scenes: mesh surface carrier and "
                    f"scalable functional state</h1><p>Code revision: {html.escape(a.commit)}. Machine: LabServer69, RTX 3090.</p>"
                    + how + "\n".join(body) + "</body></html>", encoding="utf8", newline="\n")
    made = ["index.html"] + figures
    if not a.no_pdf and to_pdf(page, out / "index.pdf"):
        made.append("index.pdf")
    manifest = dict(batch="WL140", commit=a.commit, error_scale_M=M, error_scale_rule=f"{CLIP_PCT}th percentile of |luminance difference| "
                    "over the scored pixels of every difference panel",
                    files={n: sha(out / n) for n in made},
                    sources={str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in sources})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8", newline="\n")
    print(json.dumps(dict(figures=len(figures), M=M, out=str(out)), indent=1))


if __name__ == "__main__":
    main()
