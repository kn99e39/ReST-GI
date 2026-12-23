"""WL141 reviewer package: figures, index.html, index.pdf and manifest.json from the raw outputs and summary.json.

    python report141.py --raw results/coflo141/primary --out evaluation/141

One absolute error scale per quantity, used in every figure of that quantity:
FIELD_ERROR_MAX for the known-field readouts (field units, the field is of order 1) and TRANSPORT_ERROR_MAX for the
H band of the transport fixtures (radiance units). Radiance images share one exposure.
"""
import argparse, hashlib, json, re, shutil, subprocess, tempfile, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

FIELD_ERROR_MAX = 0.05
TRANSPORT_ERROR_MAX = 0.003
EXPOSURE = 1.4
BAND_GAIN = 4
ERROR_CMAP = "magma"
EDGE = "#1a1a1a"


def patch_colours(patch):
    """Deterministic colour per patch index (hashed), dark lines where the index changes; -1 is white."""
    p = np.asarray(patch).astype(np.int64)
    h = (p * 2654435761) & 0xffffffff
    rgb = np.stack(((h & 255), ((h >> 8) & 255), ((h >> 16) & 255)), -1) / 255.0
    rgb = 0.35 + 0.6 * rgb
    rgb[p < 0] = 1.0
    edge = np.zeros(p.shape, bool)
    edge[:, 1:] |= p[:, 1:] != p[:, :-1]
    edge[1:, :] |= p[1:, :] != p[:-1, :]
    rgb[edge & (p >= 0)] = 0.1
    return rgb


def filled(a, patch=None):
    """Fill isolated empty pixels of a splatted map (NaN, or patch index -1) from their filled neighbours: pixels
    with at least five filled neighbours of the 3 x 3 window. Float maps take the mean, the patch map the largest."""
    a = np.array(a)
    is_patch = a.dtype.kind == "i"
    for _ in range(2):
        empty = (a < 0) if is_patch else ~np.isfinite(a).reshape(a.shape[0], a.shape[1], -1).all(-1)
        if not empty.any():
            break
        pad = np.pad(a.astype(np.float64), ((1, 1), (1, 1)) + ((0, 0),) * (a.ndim - 2), constant_values=-1 if is_patch else np.nan)
        stack = np.stack([pad[1 + dy:pad.shape[0] - 1 + dy, 1 + dx:pad.shape[1] - 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])
        ok = (stack >= 0) if is_patch else np.isfinite(stack)
        count = ok.reshape(8, a.shape[0], a.shape[1], -1).all(-1).sum(0)
        value = np.where(ok, stack, -1).max(0) if is_patch else np.nanmean(np.where(ok, stack, np.nan), 0)
        fill = empty & (count >= 5)
        a[fill] = value[fill].astype(a.dtype)
    return a


def tone(x):
    return np.clip(np.clip(np.nan_to_num(x), 0, None) * EXPOSURE, 0, 1) ** (1 / 2.2)


def unit_colour(v):
    """A unit vector field as colour (0.5 + 0.5 v), white where undefined."""
    c = 0.5 + 0.5 * np.asarray(v, np.float64)
    c[~np.isfinite(c).all(-1)] = 1.0
    return np.clip(c, 0, 1)


def chart_colour(q):
    q = np.asarray(q, np.float64)
    c = np.stack((q[..., 0], q[..., 1], 0.5 * np.ones(q.shape[:-1])), -1)
    c[~np.isfinite(c).all(-1)] = 1.0
    return np.clip(c, 0, 1)


def grid(rows, titles, row_labels, path, title, error_rows=(), vmax=None, cell=3.1, caption=None):
    """rows: list of lists of images ([h, w, 3] colour or [h, w] error). error_rows: indices drawn with the error map."""
    nr, nc = len(rows), max(len(r) for r in rows)
    first = next(x for r in rows for x in r if x is not None)
    aspect = first.shape[0] / first.shape[1]
    fig, axes = plt.subplots(nr, nc, figsize=(cell * nc + 0.9, cell * aspect * nr + 0.9 + 0.25 * nr), squeeze=False)
    im = None
    for i, row in enumerate(rows):
        for j in range(nc):
            ax = axes[i][j]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j >= len(row) or row[j] is None:
                continue
            if i in error_rows:
                im = ax.imshow(row[j], cmap=ERROR_CMAP, vmin=0, vmax=vmax, interpolation="nearest")
            else:
                ax.imshow(row[j], interpolation="nearest")
            if i == 0 or (i in error_rows and titles and len(titles) > nc):
                ax.set_title(titles[j], fontsize=9)
        axes[i][0].set_ylabel(row_labels[i], fontsize=9)
    fig.suptitle(title, fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0.02 if caption else 0, 0.94 if im is not None else 1, 0.97))
    if im is not None:
        cax = fig.add_axes([0.95, 0.12, 0.012, 0.6])
        cb = fig.colorbar(im, cax=cax)
        cb.ax.tick_params(labelsize=8)
        cb.formatter = matplotlib.ticker.FormatStrFormatter("%.4g")
        cb.update_ticks()
        cb.set_label("absolute error", fontsize=8)
    if caption:
        fig.text(0.01, 0.005, caption, fontsize=8, va="bottom")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def image(a, width, height):
    return np.asarray(a, np.float64).reshape(height, width, -1)


def load_unit(path):
    d = np.load(path)
    return d, json.loads(str(d["info"]))


def sphere_figures(raw, out):
    m = np.load(raw / "repr" / "repr_maps.npz")
    made = []
    columns = (("P0", "A", "primitive 12 x 6, adopted readout"), ("M0-96", "L", "imported mesh carrier (96), lumped"),
               ("M0-96", "A", "imported (96), assembled"), ("C-96", "A", "candidate (96), assembled"),
               ("C-96", "R", "candidate (96), with reconstruction"), ("C-54", "R", "candidate (54), with reconstruction"))
    for number, view, label in ((5, "pole", "pole of the lat-long sphere (+y of the object frame)"),
                                (6, "corner", "corner of the cell partition (direction 1, 1, 1)"), (7, "equator", "equator (+x)")):
        reads, errors, parts = [], [], []
        for key, ro, _ in columns:
            read, truth = filled(m[f"{key}|{view}|{ro}"]), filled(m[f"{key}|{view}|truth"])
            reads.append(np.clip(np.nan_to_num(read / 1.6, nan=1.0), 0, 1))
            errors.append(np.abs(read - truth)[..., 0])
            parts.append(patch_colours(filled(m[f"{key}|{view}|patch"])))
        name = f"{number:02d}_sphere_{view}_closeup.png"
        grid([parts, reads, errors], [c[2] for c in columns], ["partition", "read field (towards the viewer)", "abs error, channel 1"],
             out / name, f"Known smooth field A on the sphere: {label}", error_rows=(2,), vmax=FIELD_ERROR_MAX,
             caption=f"Orthographic view in the object frame. Error scale 0 to {FIELD_ERROR_MAX} (field units, the field is of order 1), the same in every field figure.")
        made.append(name)
    return made


VIEW_LABELS = {"front": "seen along -z", "top": "seen along -y", "corner": "seen along -(1, 1, 1)"}     # object frame


def object_figures(raw, out):
    made = []
    for number, sid in ((3, "Cushions_0001"), (4, "Sofa_0001")):
        m = {arm: np.load(raw / "lr3" / f"lr3_object_maps_{sid}_{arm}.npz") for arm in ("M0", "C")}
        rows, labels = [], []
        for view in ("front", "top", "corner"):
            rows.append([patch_colours(filled(m["M0"][f"{view}|patch"])), patch_colours(filled(m["C"][f"{view}|patch"])),
                         chart_colour(filled(m["C"][f"{view}|chart"])), unit_colour(filled(m["C"][f"{view}|tangent"]))])
            labels.append(VIEW_LABELS[view])
        name = f"{number:02d}_partition_lr3_{sid.lower()}.png"
        grid(rows, ["imported: partition", "candidate: partition", "candidate: chart coordinates (u red, v green)",
                    "candidate: tangent in the object frame"], labels, out / name,
             f"LR3 {sid}: partition, local coordinates and frames on the actual mesh")
        made.append(name)
        rows, labels = [], []
        for view in ("front", "top", "corner"):
            truth = filled(m["C"][f"{view}|truth"])
            rows.append([np.abs(filled(m["M0"][f"{view}|L"]) - filled(m["M0"][f"{view}|truth"]))[..., 0],
                         np.abs(filled(m["C"][f"{view}|A"]) - truth)[..., 0], np.abs(filled(m["C"][f"{view}|R"]) - truth)[..., 0]])
            labels.append(VIEW_LABELS[view])
        name = f"{number + 6:02d}_field_error_lr3_{sid.lower()}.png"
        grid(rows, ["imported, lumped", "candidate, assembled", "candidate, with reconstruction"], labels, out / name,
             f"LR3 {sid}: absolute error of the known smooth field A", error_rows=(0, 1, 2), vmax=FIELD_ERROR_MAX,
             caption=f"Error scale 0 to {FIELD_ERROR_MAX}, the same in every field figure.")
        made.append(name)
    return made


def scene_figure(raw, out):
    rows = []
    summary = json.loads((raw / "lr3" / "lr3_scene.json").read_text())
    width, height = summary["film"]
    for arm in ("M0", "C"):
        m = np.load(raw / "lr3" / f"lr3_scene_maps_{arm}.npz")
        rows.append([patch_colours(m["patch"].reshape(height, width)), chart_colour(image(m["q"], width, height)),
                     unit_colour(image(m["tangent"], width, height))])
    name = "01_partition_lr3_scene.png"
    grid(rows, ["partition", "chart coordinates (u red, v green)", "tangent (world)"],
         [f"imported ({summary['arms']['M0']['patches']} patches)", f"candidate ({summary['arms']['C']['patches']} patches)"],
         out / name, "LR3 through its own camera: partition and local frames at patch size 0.25", cell=5.2)
    return [name]


def edit_figures(folder, out, arms, number, title, name):
    """Partition and frames seen by the fixture camera before and after the rigid edit."""
    rows, labels = [], []
    for arm, label in arms:
        for pose in ("rest", "edit"):
            path = folder / f"maps_{arm}_{pose}_0.npz"
            if not path.exists():
                continue
            d, info = load_unit(path)
            w, h = info["resolution"]
            rows.append([patch_colours(d["patch"].reshape(h, w)), chart_colour(image(d["q"], w, h)),
                         unit_colour(image(d["tangent_local"], w, h)), unit_colour(image(d["tangent"], w, h))])
            labels.append(f"{label}, {pose} ({info['patches']} patches)")
    file = f"{number:02d}_{name}.png"
    grid(rows, ["partition", "chart coordinates (u red, v green)", "tangent in the frame of the object's pose", "tangent in the world"],
         labels, out / file, title, cell=3.4)
    return [file]


def transport_figure(folder, out, columns, pose, reference_kinds, number, title, name):
    """Full image and H band of each arm against the reference of its scene."""
    refs = {}
    for kind in reference_kinds:
        rs = [np.load(p)["reference"] for p in sorted(folder.glob(f"reference_{kind}_{pose}_*.npz"))]
        refs[kind] = np.mean(rs, 0)
    n = next(iter(refs.values())).shape[1]
    w = h = int(round(np.sqrt(n)))
    full, band, err, titles = [], [], [], []
    for kind in reference_kinds:
        full.append(tone(image(refs[kind].sum(0), w, h))); band.append(tone(image(refs[kind][3], w, h) * BAND_GAIN)); err.append(None)
        titles.append(f"reference ({kind} scene)")
    for arm, ro, kind, label in columns:
        paths = sorted(folder.glob(f"state_{arm}_{pose}_*.npz"))
        if not paths:
            continue
        d = np.load(paths[0])
        hb = d[f"H_{ro}"].astype(np.float64)
        full.append(tone(image(d["EMIT"] + d["L1"] + d["L2"] + hb, w, h))); band.append(tone(image(hb, w, h) * BAND_GAIN))
        diff = image(hb - refs[kind][3], w, h)
        diff = diff.reshape(h // 4, 4, w // 4, 4, 3).mean((1, 3))          # the 4 x 4 blocks of the metric
        err.append(np.abs(diff).mean(-1)); titles.append(label)
    file = f"{number:02d}_{name}.png"
    blank = np.ones((h, w, 3))
    grid([full, band, [blank[..., 0] * 0 if e is None else e for e in err]], titles,
         ["full image", f"H band (orders 3 to 8), x {BAND_GAIN}", "abs error of the H band, 4 x 4 blocks"], out / file, title, error_rows=(2,),
         vmax=TRANSPORT_ERROR_MAX, cell=2.9,
         caption=f"One state seed, {w} x {h}, exposure {EXPOSURE}. Error scale 0 to {TRANSPORT_ERROR_MAX} radiance units, the same in every transport figure.")
    return [file]


def table(header, rows):
    out = ["<table><tr>" + "".join(f"<th>{h}</th>" for h in header) + "</tr>"]
    for r in rows:
        # numbers do not break at the exponent sign or before the percent sign
        out.append("<tr>" + "".join("<td>" + re.sub(r"(\d) %", r"\1&nbsp;%", re.sub(r"e-(\d)", r"e&#8209;\1", str(c))) + "</td>" for c in r) + "</tr>")
    return "\n".join(out) + "</table>"


def pct(x, digits=2):
    return "n/a" if x is None else f"{100 * x:.{digits}f} %"


def mark(x):
    return "holds" if x else "<b>fails</b>"


def build_html(s, figures, out, raw):
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL141 persistent local-space functional carrier</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}"
         "figcaption{font-size:12px;color:#444}"
         # print: one figure per page with its caption, wide figures on a landscape page, table rows kept whole
         "@page{size:A4;margin:12mm}@page wide{size:A4 landscape;margin:10mm}"
         "@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}"
         "h2{break-after:avoid;margin-top:18px}figure{break-before:page;break-after:page;break-inside:avoid;margin:0}figure.wide{page:wide}"
         "figure img{display:block;max-width:100%;max-height:8.9in;object-fit:contain;margin:0 auto 6px}"
         "figure.wide img{max-height:6.2in}}</style></head><body>",
         "<h1>WL141: persistent local-space functional carrier</h1>",
         "<p>Reviewer package. Arms: P0 = analytic primitives with the adopted assembled readout; M0 = mesh carrier as "
         "imported from WL140 (L lumped, A assembled); C = candidate (object-frame partition, linear chart, per-patch sweep "
         "axis; A assembled, R with the edge reconstruction, which is the candidate readout). Criteria and thresholds are those "
         "of section 5 of the worklog, frozen before these runs. The verdicts are in the worklog.</p>"]
    c = s["criteria"]
    h.append("<h2>Criteria</h2>")
    h.append(table(["Verdict", "Criteria"], [(v, ", ".join(f"{k}: {mark(x)}" for k, x in items.items())) for v, items in s["verdict_inputs"].items()]))
    def fig(name, text):
        from PIL import Image
        width, height = Image.open(out / name).size
        h.append(f"<figure class='{'wide' if width > 1.3 * height else 'tall'}'><img src='{name}'><figcaption>{name}. {text}</figcaption></figure>")
    # E1
    h.append("<h2>E1 Synthetic contract fixtures (candidate)</h2>")
    keys = ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8")
    h.append(table(["Fixture"] + list(keys), [[n + (" (outside the mechanism)" if r["outside_mechanism"] else "")] +
                                              [("" if k not in r["criteria"] else mark(r["criteria"][k])) for k in keys] for n, r in s["E1"].items()]))
    fx = json.loads((raw / "fixtures" / "fixtures.json").read_text())
    rows = []
    for n, r in fx.items():
        for arm in ("C", "M0"):
            x = r[arm]
            rows.append([n, arm, x["patches"], f"{x['C5']['worst']['equal']:.4f}", f"{x['C5']['worst']['dq']:.1e}",
                         "yes" if x["C5"]["rebuild"]["identity_equal"] else "no", f"{x['C5']['rebuild'].get('equal', 0):.3f}",
                         f"{x['C4']['chi2_per_dof']:.3f} (&plusmn;{x['C4']['chi2_bound']:.2f})", f"{x['C7']['members']} / {x['C7']['boundary_nodes']}",
                         pct(x["C8"]["L"]["edge_rms"]), pct(x["C8"]["A"]["edge_rms"]), pct(x["C8"]["R"]["edge_rms"]), pct(x["C8"]["R"]["rms"])])
    h.append(table(["Fixture", "Arm", "Patches", "Address equal after edits", "max |dq|", "Rebuild: same identity", "Rebuild: same addresses",
                    "chi2 / dof (allowed)", "Joined / boundary nodes", "Edge step L", "Edge step A", "Edge step R", "RMS R"], rows))
    # E2
    h.append("<h2>E2 Sphere artifact witness (known smooth fields)</h2>")
    rp = json.loads((raw / "repr" / "repr.json").read_text())
    rows = []
    for key, r in rp.items():
        for f, e in r["fields"].items():
            for ro in ("L", "A", "R"):
                if ro in e:
                    x = e[ro]
                    rows.append([r["label"], r["patches"], f, ro, pct(x["rms"], 3), pct(x["max"], 1), pct(x["pole_rms"]), pct(x["worst_cap_rms"]),
                                 pct(x["edge_rms"]), pct(x["edge_p99"]), pct(e["noise"][ro]), f"{x['flux_ratio'] - 1:+.1e}"])
    h.append(table(["Carrier", "Patches", "Field", "Readout", "RMS", "max", "Pole-cap RMS", "Worst-cap RMS", "Edge step RMS", "Edge step p99",
                    "Read noise at 5 % node noise", "Flux change"], rows))
    for name in figures["sphere"]:
        fig(name, "Top: partition. Middle: field read towards the viewer. Bottom: absolute error of the first channel.")
    # E3
    h.append("<h2>E3 Transport fixture with an independent reference</h2>")
    for pose, row in s["E3"].items():
        rows = []
        for arm, e in row["arms"].items():
            for ro, regions in e["readouts"].items():
                rows.append([arm, e["patches"], ro] + [f"{pct(regions[k]['rmse'])} / {regions[k]['bias'] * 100:+.2f} % / {pct(regions[k]['state_seed_rmse'])}"
                                                      for k in ("sphere", "cube", "rest") if k in regions])
        h.append(f"<h3>Pose {pose}: H band against the reference band, relative RMSE / bias / state-seed RMSE</h3>")
        h.append(table(["Arm", "Patches", "Readout", "sphere", "cube", "rest"], rows))
        cr = s["E3_criteria"].get(pose)
        if cr:
            h.append(table(["Region", "Candidate C/R", "Baseline P0/A", "State-seed floor", "Bound", ""],
                           [[k, pct(r["candidate"]), pct(r["baseline"]), pct(r["floor"]), pct(r["bound"]), mark(r["holds"])] for k, r in cr["regions"].items()]))
            h.append("<p>Per-order flux of the candidate against P0: " + ", ".join(f"b{k} {v * 100:+.2f} %" for k, v in cr["flux"].items()) + "</p>")
    for name in figures["transport"]:
        fig(name, "Each arm against the reference of its own scene (analytic shapes for P0, the meshes for M0 and C).")
    for name in figures["edit"]:
        fig(name, "The imported carrier is rebuilt at the edited pose; the candidate keeps its carrier object and takes the pose.")
    # E4
    h.append("<h2>E4 Real mesh: LR3</h2>")
    sc = json.loads((raw / "lr3" / "lr3_scene.json").read_text())
    rows = []
    for arm, r in sc["arms"].items():
        hit = r["camera_hits"]
        rows.append([arm, r["patches"], f"{r['carrier_s']:.1f} s", f"{r['correspondence_s']:.1f} s", f"{r['members']} / {r['boundary_nodes']}",
                     f"{r['chart_bytes'] / 1e6:.1f} MB", f"{hit['with triangle']['maps_back'] * 100:.3f} %", f"{hit['by point']['maps_back'] * 100:.3f} %",
                     f"{hit['with triangle']['addresses_per_s'] / 1e6:.1f} M/s", f"{hit['by point']['addresses_per_s'] / 1e6:.2f} M/s"])
    h.append(f"<p>{sc['shapes']} meshes, {sc['triangles']} triangles, patch size {sc['patch_size']}.</p>")
    h.append(table(["Arm", "Patches", "Carrier build", "Node correspondence", "Joined / boundary nodes", "Chart tables", "Camera hits mapped back (triangle index)",
                    "(point alone)", "Addresses (triangle index)", "(point alone)"], rows))
    ob = json.loads((raw / "lr3" / "lr3_objects.json").read_text())
    rows = []
    for sid, r in ob.items():
        for arm in ("C", "M0"):
            x = r[arm]
            rows.append([sid, r["triangles"], arm, x["patches"], f"{x['C5']['worst']['equal']:.4f}", f"{x['C5']['worst']['dq']:.1e}",
                         "yes" if x["C5"]["rebuild"]["identity_equal"] else "no", f"{x['C5']['pose_update_s'] * 1e3:.2f} ms",
                         pct(x["C8"]["L"]["edge_rms"]), pct(x["C8"]["A"]["edge_rms"]), pct(x["C8"]["R"]["edge_rms"]), pct(x["C8"]["R"]["edge_p99"]), pct(x["C8"]["R"]["rms"])])
    h.append(table(["Object", "Triangles", "Arm", "Patches", "Address equal after edits", "max |dq|", "Rebuild: same identity", "Pose update",
                    "Edge step L", "Edge step A", "Edge step R", "Edge p99 R", "RMS R"], rows))
    rows = []
    for sid, r in ob.items():
        for arm in ("C", "M0"):
            x = r[arm]
            a, c2, c7 = x.get("area_over_nominal"), x["C2"], x["C7"]
            rows.append([sid, arm, f"{c2['with triangle']['equal'] * 100:.3f} %", f"{c2['by point']['equal'] * 100:.3f} %",
                         f"{a['quantiles'][3]:.3f}" if a else "", f"{a['quantiles'][1]:.4f}" if a else "", a["below_1pct"] if a else "",
                         pct(c2.get("chart_without_area", 0.0)), c2.get("nodes_without_mass", ""), c2.get("nodes_below_1pct", ""),
                         f"{c7['members']} / {c7['boundary_nodes']}"])
    h.append("<p>Patches on the real objects. Area is relative to the nominal cell face (patch size squared). A patch that holds "
             "separate pieces of surface along its chart axis has chart coordinates without area and may have u nodes without mass; "
             "no surface point lies there.</p>")
    h.append(table(["Object", "Arm", "Round trip (triangle index)", "(point alone)", "Median patch area", "5 % quantile", "Patches below 1 %",
                    "Chart without area", "u nodes without mass", "u nodes below 1 % of the plain mass", "Joined / boundary nodes"], rows))
    rows = []
    for sid, r in ob.items():
        for arm in ("C", "M0"):
            sp = r[arm]["C7"].get("several_pieces")
            for ro in ("L", "R"):
                parts = r[arm]["C8"][ro].get("edge_parts")
                if not parts:
                    continue
                cell = lambda k: "none" if parts[k]["rms"] is None else f"{pct(parts[k]['rms'])} / {pct(parts[k]['median'], 3)} / {parts[k]['share_of_squares'] * 100:.1f} % (n {parts[k]['n']})"
                rows.append([sid, arm, ro, pct(r[arm]["C8"][ro]["edge_rms"]), pct(r[arm]["C8"][ro].get("edge_median", float("nan")), 3),
                             cell("same normal class, same sweep axis"), cell("same normal class, other sweep axis"), cell("other normal class"),
                             cell("crease"), cell("a small patch"), cell("a patch of several pieces"),
                             f"{sp['patches']} ({sp['area_share'] * 100:.2f} % of the area)" if sp else ""])
    if rows:
        h.append("<p>Where the edge step sits. Each cell: RMS / median / share of the summed squares (samples). The two patches of an edge "
                 "sample have the same normal class and sweep axis, the same class and another sweep axis, or another normal class; "
                 "a crease is a normal change of more than 10 degrees across the edge; a small patch is below a tenth of the nominal "
                 "cell face; the last column counts patches that hold more than one connected piece of surface.</p>")
        h.append(table(["Object", "Arm", "Readout", "Edge step RMS", "Median", "Same class, same axis", "Same class, other axis", "Other normal class",
                        "Crease", "A small patch", "A patch of several pieces", "Patches of several pieces"], rows))
    for pose, row in s["E4_transport"].items():
        rows = []
        for arm, e in row["arms"].items():
            for ro, regions in e["readouts"].items():
                rows.append([arm, e["patches"], ro] + [f"{pct(regions[k]['rmse'])} / {regions[k]['bias'] * 100:+.2f} % / {pct(regions[k]['state_seed_rmse'])}"
                                                      for k in ("cushion", "cube", "rest") if k in regions])
        h.append("<h3>Cushion in the fixture room: H band, relative RMSE / bias / state-seed RMSE</h3>")
        h.append(table(["Arm", "Patches", "Readout", "cushion", "cube", "rest"], rows))
    captions = {"01": "The LR3 scene from its own camera: partition, chart coordinates and tangent frames of the imported (top) and of the "
                      "candidate (bottom) carrier. Meshes as loaded; the scene file is not edited.",
                "03": "One object carried alone in its own frame, three orthographic views. Patch colours are arbitrary per patch.",
                "04": "One object carried alone in its own frame, three orthographic views. Patch colours are arbitrary per patch.",
                "09": "The known smooth field A projected on the carrier and read back towards the viewer; first channel.",
                "10": "The known smooth field A projected on the carrier and read back towards the viewer; first channel.",
                "13": "The cushion and the cube in the fixture room, each arm against the reference of the same scene.",
                "14": "The cushion in the fixture room as each arm partitions it."}
    for name in sorted(figures["lr3"]):
        fig(name, captions.get(name[:2], "LR3 meshes as loaded (the scene file is not edited)."))
    # E5, E6
    learned = raw / "learned" / "learned.json"
    if learned.exists():
        h.append("<h2>E5 Learned components (interface runs, no fidelity claim)</h2><pre style='font-size:11.5px;white-space:pre-wrap'>"
                 + json.dumps(json.loads(learned.read_text()), indent=1) + "</pre>")
    h.append("<h2>E6 Canonical regression</h2>")
    e6 = s["E6"]
    h.append(table(["Tensor (primitive carrier)", "Bitwise equal to the base revision", "max abs difference", "Base run-to-run"],
                   [[k, "yes" if r["bitwise_equal"] else "no", f"{r['max_abs_difference']:.1e}", f"{r['max_abs_run_to_run']:.1e}"] for k, r in e6["primitive_path"].items()]))
    h.append(f"<p>Base {e6['base'][:8]}, head {e6['head'][:8]}. pytest: {' '.join(e6['pytest']['tail'])}</p>")
    h.append("</body></html>")
    (out / "index.html").write_text("\n".join(h), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only-figures", action="store_true")
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    figures = dict(sphere=[], transport=[], edit=[], lr3=[])
    figures["lr3"] += scene_figure(raw, out)
    figures["edit"] += edit_figures(raw / "transport", out, (("M0", "imported"), ("C", "candidate")), 2, "Rigid edit of the fixture objects: partition and frames before and after",
                                    "rigid_edit_before_after")
    figures["lr3"] += object_figures(raw, out)
    figures["sphere"] += sphere_figures(raw, out)
    cols = (("P0", "A", "primitive", "P0, adopted readout"), ("M0", "L", "mesh", "M0, lumped"), ("M0", "A", "mesh", "M0, assembled"),
            ("C", "A", "mesh", "C, assembled"), ("C", "R", "mesh", "C, reconstruction"), ("C54", "R", "mesh", "C (54), reconstruction"))
    figures["transport"] += transport_figure(raw / "transport", out, cols, "rest", ("primitive", "mesh"), 11, "Transport fixture, rest pose", "transport_rest")
    figures["transport"] += transport_figure(raw / "transport", out, cols, "edit", ("primitive", "mesh"), 12, "Transport fixture, after the rigid edit", "transport_edit")
    lcols = (("M0", "L", "mesh", "M0, lumped"), ("M0", "A", "mesh", "M0, assembled"), ("C", "A", "mesh", "C, assembled"), ("C", "R", "mesh", "C, reconstruction"))
    figures["lr3"] += transport_figure(raw / "lr3" / "transport", out, lcols, "rest", ("mesh",), 13, "LR3 cushion in the fixture room", "transport_lr3_cushion")
    figures["lr3"] += edit_figures(raw / "lr3" / "transport", out, (("M0", "imported"), ("C", "candidate")), 14, "LR3 cushion in the fixture room: partition and frames",
                                   "partition_lr3_cushion_in_room")
    if args.only_figures:
        return
    s = json.loads((raw / "summary.json").read_text())
    build_html(s, figures, out, raw)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    # a profile of its own: with another Edge running the headless launcher returns at once and writes later or never
    profile = Path(tempfile.mkdtemp(prefix="edge_wl141_"))
    subprocess.run([edge, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    (out / "index.html").resolve().as_uri()], check=False, timeout=300)
    last = -1
    for _ in range(180):
        time.sleep(1)
        size = pdf.stat().st_size if pdf.exists() else -1
        if size > 0 and size == last:
            break
        last = size
    shutil.rmtree(profile, ignore_errors=True)
    if not pdf.exists():
        raise RuntimeError("index.pdf was not written")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    sources = {str(p.relative_to(raw)).replace("\\", "/"): sha(p) for p in sorted(raw.rglob("*")) if p.is_file() and p.suffix in (".json", ".npz")}
    manifest = dict(worklog="docs/worklogs/141_WORKLOG_PERSISTENT_LOCAL_SPACE_FUNCTIONAL_CARRIER.md", raw=str(raw).replace("\\", "/"),
                    scales=dict(field_error_max=FIELD_ERROR_MAX, transport_error_max=TRANSPORT_ERROR_MAX, exposure=EXPOSURE),
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources=sources)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
