"""WL141A reviewer package: figures, index.html, index.pdf and manifest.json from the raw outputs and summary.json.

    python report141a.py --raw results/coflo141a/primary --out evaluation/141A [--only-figures]

Presentation only: every criterion is evaluated by analyze141a.py. One absolute error scale per quantity, the scales of
the WL141 package: FIELD_ERROR_MAX for the known-field readouts and TRANSPORT_ERROR_MAX for the H band of the transport
rooms. The drawing helpers are those of the WL141 report (experiments/coflo141/report141.py), imported unchanged.
"""
import argparse, hashlib, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo141"), str(HERE)]
import report141 as P                                             # noqa: E402
from report141 import (FIELD_ERROR_MAX, TRANSPORT_ERROR_MAX, EXPOSURE, patch_colours, filled, chart_colour, unit_colour,   # noqa: E402
                       grid, image, load_unit, table, pct, mark)
from assets141a import Scene                                      # noqa: E402

OBJECTS = (("cushion", "LR3 cushion (Cushions_0001), patch 0.125"), ("sofa", "LR3 sofa (Sofa_0001), patch 0.25"),
           ("car_shell", "BMW27 car shell, patch 0.25"))
VIEWS = (("front", "seen along -z"), ("top", "seen along -y"), ("corner", "seen along -(1, 1, 1)"))
ARM_LABEL = dict(M0="M0 imported", C="C (WL141 candidate)", U="U (atlas)", G="G (atlas, UV ignored)", Um="Um (atlas, count of C)",
                 Cm="Cm (WL141 candidate, count of U)")
# categorical colours (fixed order, light surface): reasons for UV left out, kinds of chart
REASON_COLOUR = dict(kept="#2a78b5", no_uv="#b8b8b8", degenerate="#d1603d", anisotropy="#e0a12b", scale="#8a63b8", overlap="#3f9f6b",
                     unused="#7a7a7a", fragment="#c2528f")
KIND_COLOUR = dict(uv="#2a78b5", uv_part="#6fb3dd", uv_axis="#3f9f6b", geometry="#d1603d", packed="#8a63b8")


def maps_of(raw, name, arm):
    path = raw / "objects" / f"object_maps_{name}_{arm}.npz"
    return np.load(path) if path.exists() else None


def per_patch_image(patch_map, values, cmap, vmin, vmax):
    """Colour a patch-index map [h, w] by a per-patch value; white outside, dark lines between patches."""
    p = np.asarray(patch_map).astype(np.int64)
    v = np.asarray(values, np.float64)[np.clip(p, 0, len(values) - 1)]
    rgb = plt.get_cmap(cmap)(np.clip((v - vmin) / max(vmax - vmin, 1e-12), 0, 1))[..., :3]
    rgb[p < 0] = 1.0
    edge = np.zeros(p.shape, bool)
    edge[:, 1:] |= p[:, 1:] != p[:, :-1]
    edge[1:, :] |= p[1:, :] != p[:-1, :]
    rgb[edge & (p >= 0)] = 0.1
    return rgb


def partition_figures(raw, out, objects, number):
    made = []
    for k, (name, label) in enumerate(OBJECTS):
        arms = [a for a in ("C", "Cm", "U", "Um") if maps_of(raw, name, a) is not None]
        m = {a: maps_of(raw, name, a) for a in arms}
        if "U" not in m:
            continue
        rows = []
        for view, _ in VIEWS:
            rows.append([patch_colours(filled(m[a][f"{view}|patch"])) for a in arms]
                        + [chart_colour(filled(m["U"][f"{view}|chart"])), unit_colour(filled(m["U"][f"{view}|tangent"]))])
        titles = [f"{ARM_LABEL[a]}: {objects[name][a]['patches']} patches" for a in arms] + ["U: chart coordinates (u red, v green)", "U: tangent, object frame"]
        file = f"{number + k:02d}_partition_{name}.png"
        grid(rows, titles, [v[1] for v in VIEWS], out / file, f"{label}: partition, chart coordinates and frames", cell=2.9)
        made.append(file)
    return made


def defect_figures(raw, out, objects, number):
    """Where the patches with several pieces and the patches with little support are."""
    made = []
    for k, (name, label) in enumerate(OBJECTS):
        m = {a: maps_of(raw, name, a) for a in ("C", "U")}
        if m["C"] is None or m["U"] is None:
            continue
        rows = []
        for view, _ in VIEWS:
            row = []
            for a in ("C", "U"):
                pm = filled(m[a][f"{view}|patch"])
                size = objects[name][a]["patch_size"]
                row.append(per_patch_image(pm, (m[a]["patch|pieces"] > 1).astype(float), "Reds", -0.35, 1.2))
                row.append(per_patch_image(pm, np.clip(m[a]["patch|area"] / size ** 2, 0, 1), "viridis", 0.0, 1.0))
            rows.append(row)
        file = f"{number + k:02d}_support_{name}.png"
        grid(rows, ["C: several pieces (dark red)", "C: area / nominal (dark = small, yellow = 1)", "U: several pieces (dark red)",
                    "U: area / nominal (dark = small, yellow = 1)"], [v[1] for v in VIEWS], out / file,
             f"{label}: patches that hold separate pieces of surface, and patch support", cell=2.9,
             caption="Same patch size in both arms. Area over the nominal patch area is clipped at 1.")
        made.append(file)
    return made


def error_figures(raw, out, objects, number):
    made = []
    for k, (name, label) in enumerate(OBJECTS):
        arms = [a for a in ("C", "Cm", "Um", "U") if maps_of(raw, name, a) is not None]
        if not arms:
            continue
        m = {a: maps_of(raw, name, a) for a in arms}
        rows = [[np.abs(filled(m[a][f"{view}|read"]) - filled(m[a][f"{view}|truth"]))[..., 0] for a in arms] for view, _ in VIEWS]
        titles = [f"{ARM_LABEL[a]}, {objects[name][a]['patches']} patches" for a in arms]
        file = f"{number + k:02d}_field_error_{name}.png"
        grid(rows, titles, [v[1] for v in VIEWS], out / file, f"{label}: absolute error of the known smooth field A (readout R)",
             error_rows=(0, 1, 2), vmax=FIELD_ERROR_MAX, cell=2.9,
             caption=f"Error scale 0 to {FIELD_ERROR_MAX} (field units, the field is of order 1), the same in every field figure.")
        made.append(file)
    return made


def uv_figure(raw, out, number):
    """Original UV layout of the asset against the transport charts the atlas builds (parameter planes side by side)."""
    made = []
    for k, (name, scene, sid, label) in enumerate((("cushion", "lr3", "Cushions_0001", "LR3 cushion"), ("sofa", "lr3", "Sofa_0001", "LR3 sofa"))):
        m = maps_of(raw, name, "U")
        if m is None:
            continue
        mesh = Scene(scene).mesh(sid)
        F, UV = mesh["F"], mesh["UV"]
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6))
        reasons = ("kept", "no_uv", "degenerate", "anisotropy", "scale", "overlap", "unused", "fragment")
        kinds = ("uv", "uv_part", "uv_axis", "geometry", "packed")
        reason = m["tri|reason"].astype(int)
        ax = axes[0]
        if UV is not None:
            tri = UV[F]
            step = max(1, len(F) // 60000)
            cols = [REASON_COLOUR[reasons[r]] if r >= 0 else "#eeeeee" for r in reason[::step]]
            ax.add_collection(PolyCollection(tri[::step], facecolors=cols, edgecolors="none", alpha=0.55))
            lo, hi = np.nanmin(tri.reshape(-1, 2), 0), np.nanmax(tri.reshape(-1, 2), 0)
            ax.set_xlim(lo[0] - 0.02, hi[0] + 0.02); ax.set_ylim(lo[1] - 0.02, hi[1] + 0.02)
        ax.set_aspect("equal"); ax.set_title("asset UV, triangles coloured by what the atlas does with them", fontsize=9)
        present = [r for i, r in enumerate(reasons) if (reason == i).any()]
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=REASON_COLOUR[r]) for r in present], labels=present, fontsize=8, loc="upper right", frameon=False)
        # transport charts: the parameter plane of every chart, laid out on a row-major shelf
        ab, chart, kind = m["tri|ab"], m["tri|chart"].astype(int), m["tri|kind"].astype(int)
        ok = chart >= 0
        ids = np.unique(chart[ok])
        lo = np.array([ab[chart == c].reshape(-1, 2).min(0) for c in ids])
        hi = np.array([ab[chart == c].reshape(-1, 2).max(0) for c in ids])
        ext = hi - lo
        order = np.argsort(-ext[:, 1])
        width = max(float(np.sqrt((ext[:, 0] * ext[:, 1]).sum()) * 1.6), float(ext[:, 0].max()))
        x = y = shelf = 0.0
        offset = np.zeros((len(ids), 2))
        gap = 0.02 * width
        for i in order:
            if x + ext[i, 0] > width and x > 0:
                x, y, shelf = 0.0, y + shelf + gap, 0.0
            offset[i] = (x - lo[i, 0], y - lo[i, 1])
            x += ext[i, 0] + gap
            shelf = max(shelf, ext[i, 1])
        index = np.full(int(chart.max()) + 1, 0)
        index[ids] = np.arange(len(ids))
        rows = np.nonzero(ok)[0]
        step = max(1, len(rows) // 60000)
        rows = rows[::step]
        tri = ab[rows] + offset[index[chart[rows]]][:, None, :]
        for axis, colours, title in ((axes[1], patch_colours(chart[rows][None])[0], "transport charts (one colour per chart)"),
                                     (axes[2], [KIND_COLOUR[kinds[q]] for q in kind[rows]], "transport charts by kind")):
            axis.add_collection(PolyCollection(tri, facecolors=colours, edgecolors="none"))
            axis.set_xlim(-gap, width + gap); axis.set_ylim(-gap, y + shelf + gap)
            axis.set_aspect("equal"); axis.set_title(f"{title}: {len(ids)} charts, parameter in metres", fontsize=9)
        present = [q for i, q in enumerate(kinds) if (kind[ok] == i).any()]
        axes[2].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=KIND_COLOUR[q]) for q in present], labels=present, fontsize=8, loc="upper right", frameon=False)
        for axis in axes:
            axis.tick_params(labelsize=7)
        fig.suptitle(f"{label}: the UV of the asset and the charts used for transport", fontsize=11)
        fig.tight_layout()
        file = f"{number + k:02d}_uv_and_transport_charts_{name}.png"
        fig.savefig(out / file, dpi=110)
        plt.close(fig)
        made.append(file)
    return made


def audit_figure(s, out, number):
    reasons = ("kept", "fragment", "degenerate", "anisotropy", "scale", "overlap", "unused", "no_uv")
    scenes = list(s["E0"])
    fig, ax = plt.subplots(figsize=(9.5, 1.3 + 0.75 * len(scenes)))
    left = np.zeros(len(scenes))
    for r in reasons:
        v = np.array([s["E0"][n]["reasons"].get(r, 0.0) for n in scenes])
        if not v.any():
            continue
        ax.barh(scenes, v, left=left, color=REASON_COLOUR[r], edgecolor="white", linewidth=2, height=0.55, label=r)
        for i, x in enumerate(v):
            if x > 0.06:
                ax.text(left[i] + x / 2, i, f"{100 * x:.1f} %", ha="center", va="center", fontsize=8, color="#1a1a1a")
        left += v
    ax.set_xlim(0, 1); ax.invert_yaxis()
    ax.set_xlabel("share of surface area", fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    ax.set_title("Asset UV by what the atlas rules do with it (patch size 0.25)", fontsize=10, pad=34)
    fig.tight_layout()
    file = f"{number:02d}_uv_audit.png"
    fig.savefig(out / file, dpi=110)
    plt.close(fig)
    return [file]


def sphere_figures(raw, out, number):
    path = raw / "objects" / "sphere_maps.npz"
    if not path.exists():
        return []
    m = np.load(path)
    made = []
    columns = (("P0", "A", "primitive 12 x 6"), ("C-96", "R", "C on the icosphere"), ("G-96", "R", "atlas on the icosphere (no UV)"),
               ("U-96", "R", "atlas on the lat-long sphere (its unwrap)"), ("G-54", "R", "atlas, icosphere, 54-patch size"),
               ("U-54", "R", "atlas, lat-long, 54-patch size"))
    for k, (view, label) in enumerate((("pole", "pole (+y of the object frame)"), ("corner", "direction (1, 1, 1)"))):
        reads, errors, parts = [], [], []
        for key, ro, _ in columns:
            read, truth = filled(m[f"{key}|{view}|{ro}"]), filled(m[f"{key}|{view}|truth"])
            reads.append(np.clip(np.nan_to_num(read / 1.6, nan=1.0), 0, 1))
            errors.append(np.abs(read - truth)[..., 0])
            parts.append(patch_colours(filled(m[f"{key}|{view}|patch"])))
        file = f"{number + k:02d}_sphere_{view}_closeup.png"
        grid([parts, reads, errors], [c[2] for c in columns], ["partition", "read field (towards the viewer)", "abs error, channel 1"],
             out / file, f"Known smooth field A on the sphere: {label}", error_rows=(2,), vmax=FIELD_ERROR_MAX,
             caption=f"Orthographic view in the object frame. Error scale 0 to {FIELD_ERROR_MAX}, the same in every field figure.")
        made.append(file)
    return made


def scene_figures(raw, out, number):
    made = []
    for k, path in enumerate(sorted((raw / "scene").glob("scene_*.json"))):
        d = json.loads(path.read_text())
        width, height = d["film"]
        rows, labels = [], []
        for arm in ("C", "U"):
            m = np.load(raw / "scene" / f"scene_maps_{d['scene']}_{arm}.npz")
            rows.append([patch_colours(m["patch"].reshape(height, width)), chart_colour(image(m["q"], width, height)),
                         unit_colour(image(m["tangent"], width, height))])
            labels.append(f"{ARM_LABEL[arm]}: {d['arms'][arm]['patches']} patches")
        file = f"{number + k:02d}_partition_scene_{d['scene']}.png"
        grid(rows, ["partition", "chart coordinates (u red, v green)", "tangent (world)"], labels, out / file,
             f"{d['scene'].upper()} through its own camera: partition and local frames at patch size {d['patch_size']}", cell=5.2)
        made.append(file)
    return made


def room_figures(raw, out, s, number):
    made = []
    for k, room in enumerate(sorted(s["E5"])):
        folder = raw / "room" / room
        arms = s["E5"][room]["arms"]["arms"]
        cols = tuple((a, "R", "mesh", f"{ARM_LABEL[a]}, readout R") for a in arms)
        made += P.transport_figure(folder, out, cols, "rest", ("mesh",), number + 2 * k, f"Canonical transport, {room} room", f"transport_room_{room}")
        rows, labels = [], []
        for a in arms:
            path = folder / f"maps_{a}_rest_0.npz"
            if not path.exists():
                continue
            d, info = load_unit(path)
            w, h = info["resolution"]
            rows.append([patch_colours(d["patch"].reshape(h, w)), chart_colour(image(d["q"], w, h)), unit_colour(image(d["tangent"], w, h))])
            labels.append(f"{ARM_LABEL[a]} ({info['patches']} patches)")
        file = f"{number + 2 * k + 1:02d}_partition_room_{room}.png"
        grid(rows, ["partition", "chart coordinates (u red, v green)", "tangent (world)"], labels, out / file,
             f"The {room} room as each arm partitions it", cell=3.6)
        made.append(file)
    return made


def build_html(s, figures, out, raw):
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL141A UV-informed surface partitioning</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4;margin:12mm}@page wide{size:A4 landscape;margin:10mm}"
         "@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}"
         "h2{break-after:avoid;margin-top:18px}figure{break-before:page;break-after:page;break-inside:avoid;margin:0}figure.wide{page:wide}"
         "figure img{display:block;max-width:100%;max-height:8.9in;object-fit:contain;margin:0 auto 6px}"
         "figure.wide img{max-height:6.2in}}</style></head><body>",
         "<h1>WL141A: UV-informed surface partitioning for the persistent local-space carrier</h1>",
         "<p>Reviewer package. Arms: M0 = mesh carrier as imported; C = WL141 candidate (grid partition), the historical control; "
         "U = atlas partition with the asset UV; G = atlas with the UV ignored; Um = atlas at the patch size whose patch count is "
         "closest to that of C; Cm = WL141 candidate at the patch size whose patch count is closest to that of U. C, U, G, Um and Cm "
         "are read with the same readout R. Lattice, fields, transport and seeds are the same in every arm. Criteria are those of "
         "section 5 of the worklog, declared before these runs. Nothing here adopts the candidate.</p>"]

    def fig(name, text):
        from PIL import Image
        width, height = Image.open(out / name).size
        h.append(f"<figure class='{'wide' if width > 1.3 * height else 'tall'}'><img src='{name}'><figcaption>{name}. {text}</figcaption></figure>")
    c = s["criteria"]
    h.append("<h2>Verdicts and criteria</h2>")
    h.append(table(["Verdict", "Outcome of the declared mapping"], list(s["verdicts"].items())))
    h.append(table(["Criterion", "Holds"], [(k, mark(v)) for k, v in c.items()]))
    # E0
    h.append("<h2>E0 Asset UV audit</h2>")
    h.append(table(["Scene", "Meshes", "With UV", "Triangles", "Area", "Degenerate UV", "Mirrored islands", "Seam length on smooth surface", "Kept as chart"],
                   [[n, r["meshes"], r["meshes_with_uv"], r["triangles"], f"{r['area']:.1f}", pct(r["degenerate"], 1), pct(r["mirrored"], 1),
                     pct(r["seam_on_smooth"], 1), pct(r["kept"], 1)] for n, r in s["E0"].items()]))
    for name in figures["audit"]:
        fig(name, "Shares of surface area. Kept: the UV island is used as a transport chart. Every other colour is a reason the UV is left out.")
    for name in figures["uv"]:
        fig(name, "Left: the UV layout of the asset. Middle and right: the parameter planes of the transport charts, laid side by side.")
    # E1
    h.append("<h2>E1 Synthetic controls (arm U; C beside it at the same patch size)</h2>")
    ctl = json.loads((raw / "controls" / "controls.json").read_text())
    keys = ("A1", "C1", "C2", "C3", "C4", "C5", "C6", "C7")
    rows = []
    for n, r in s["E1"].items():
        u, cc = ctl[n]["U"], ctl[n]["C"]
        rows.append([n, r["expect"], r["regime"]] + [mark(r["criteria"][k]) for k in keys]
                    + [f"{u['quality']['patches']} / {cc['quality']['patches']}", f"{pct(u['witness']['R']['edge_rms'], 3)} / {pct(cc['witness']['R']['edge_rms'], 3)}",
                       f"{pct(u['witness']['R']['rms'], 3)} / {pct(cc['witness']['R']['rms'], 3)}"])
    h.append(table(["Control", "Declared regime", "Found"] + list(keys) + ["Patches U / C", "Edge step U / C", "Interior RMS U / C"], rows))
    # E2
    h.append("<h2>E2 Sphere witness</h2>")
    h.append(table(["Field, arm", "S1", "Patches (arm / C)", "Pole RMS (arm / P0 / C)", "Worst cap RMS (arm / P0 / C)", "Edge step (arm / C)", "Interior RMS (arm / C)"],
                   [[n, mark(r["holds"]), f"{r['patches'][0]} / {r['patches'][1]}", " / ".join(pct(v, 3) for v in r["pole"]),
                     " / ".join(pct(v, 3) for v in r["worst_cap"]), " / ".join(pct(v, 3) for v in r["edge"]), " / ".join(pct(v, 3) for v in r["rms"])]
                    for n, r in s["E2"].items()]))
    for name in figures["sphere"]:
        fig(name, "The known smooth field A projected on the carrier and read back towards the viewer; first channel.")
    # E3
    h.append("<h2>E3 Real meshes</h2>")
    obj = json.loads((raw / "objects" / "objects.json").read_text())
    rows = []
    for name, label in OBJECTS:
        for arm in ("M0", "C", "Cm", "U", "Um", "G"):
            if arm not in obj[name]:
                continue
            r = obj[name][arm]
            q = r["quality"]
            w = r["witness"]["A"]["L" if arm == "M0" else "R"]
            wb = r["witness"]["B"]["L" if arm == "M0" else "R"]
            a = q.get("atlas", {})
            rows.append([label if arm == "M0" else "", ARM_LABEL[arm], f"{r['patch_size']:.4g}", r["patches"], q["several_pieces"]["patches"],
                         a.get("patches_by_kind", {}).get("packed", ""), q["area_over_nominal"]["below_5pct"], f"{q['area_over_nominal']['quantiles'][1]:.3f}",
                         q["nodes_below_1pct_mass"], pct(q["edges"]["tangent_turn_deg"]["share_above_45"], 1), pct(q["correspondence"]["joined_share"], 1),
                         pct(w["edge_rms"], 3), pct(w["edge_p99"], 2), pct(w["rms"], 3), pct(wb["edge_rms"], 3), pct(wb["rms"], 3), f"{r['build_s']:.1f}"])
    h.append(table(["Object", "Arm", "Patch size", "Patches", "Several pieces", "Packed", "Below 5 % of nominal", "Area / nominal, 5th percentile",
                    "Nodes below 0.25 % of the patch", "Tangent turn > 45 deg at smooth edges", "Boundary nodes joined",
                    "A: edge step RMS", "A: edge step p99", "A: interior RMS", "B: edge step RMS", "B: interior RMS", "Build s"], rows))
    rows = []
    for name, label in OBJECTS:
        for pairing, p in s["E3"][name]["pairings"].items():
            rows.append([label, pairing, f"{p['patches'][0]} / {p['patches'][1]}", "yes" if p["matched"] else "<b>no</b>"]
                        + [mark(p[k]) for k in ("Q1", "Q2", "Q3", "Q4")]
                        + [f"{mark(p['fields'][f]['W1'])} / {mark(p['fields'][f]['W2'])}" for f in ("A", "B")])
    h.append("<p>Matched pairings (atlas arm against grid arm), the criteria of the protocol:</p>")
    h.append(table(["Object", "Pairing", "Patches", "Matched within 15 %", "Q1 pieces", "Q2 small patches", "Q3 light nodes", "Q4 tangent turn",
                    "Field A: W1 / W2", "Field B: W1 / W2"], rows))
    rows = [[label, arm, mark(v)] for name, label in OBJECTS for arm, v in s["E3"][name]["contract"].items()]
    h.append(table(["Object", "Arm", "O1 contract (round trip, area, measure, rigid edit, ownership)"], rows))
    rows = []
    for name, label in OBJECTS:
        a = obj[name].get("U", {}).get("quality", {}).get("atlas")
        if a:
            rows.append([label, a["charts"], ", ".join(f"{k} {v}" for k, v in a["charts_by_kind"].items() if v),
                         ", ".join(f"{k} {pct(v, 1)}" for k, v in a["area_by_kind"].items() if v),
                         ", ".join(f"{k} {pct(v, 1)}" for k, v in a["area_by_reason"].items() if v), a["merged_parts"], pct(a["curved_share"], 1)])
    h.append(table(["Object (arm U)", "Charts", "Charts by kind", "Area by kind", "UV by outcome", "Merged cell parts", "Curved zone"], rows))
    for group, text in (("partition", "Each colour is one patch. Chart coordinates and tangent are those of arm U."),
                        ("support", "Dark red: a patch that holds separate pieces of surface. Second map of each arm: patch area over the nominal patch area."),
                        ("error", "Absolute error of the field read back, first channel, towards the viewer.")):
        for name in figures[group]:
            fig(name, text)
    # E4
    h.append("<h2>E4 Whole scenes (patch size 0.25)</h2>")
    rows = []
    for path in sorted((raw / "scene").glob("scene_*.json")):
        d = json.loads(path.read_text())
        for arm in ("C", "U"):
            r = d["arms"][arm]
            hit = r["camera_hits"]
            rows.append([d["scene"] if arm == "C" else "", ARM_LABEL[arm], r["patches"], r.get("several_pieces", "n/a"), r["support"]["below_1_percent"],
                         r["support"]["below_10_percent"], f"{r['carrier_s']:.1f}", f"{r['correspondence_s']:.1f}", f"{r['chart_bytes'] / 2**20:.0f}",
                         f"{hit['with triangle']['maps_back']:.6f}", f"{hit['by point']['maps_back']:.6f}",
                         f"{hit['with triangle']['addresses_per_s'] / 1e6:.2f}", f"{hit['by point']['addresses_per_s'] / 1e6:.2f}",
                         f"{1e3 * r['edit']['pose_update_s']:.1f}", "yes" if r["edit"]["tables_unchanged"] and r["edit"]["identity_unchanged"] else "no"])
    h.append(table(["Scene", "Arm", "Patches", "Several pieces", "Below 1 % of nominal", "Below 10 %", "Construction s", "Correspondence s", "Chart MiB",
                    "Camera hits map back (triangle)", "(by point)", "M addresses / s (triangle)", "(by point)", "Rigid edit ms", "Identity and tables kept"], rows))
    h.append(table(["Scene", "Patches U / C", "R1", "R5 (ratio <= 1.15)"], [[n, f"{r['patches'][0]} / {r['patches'][1]} = {r['ratio']:.3f}", mark(r["R1"]), mark(r["R5"])]
                                                                           for n, r in s["E4"].items()]))
    for name in figures["scene"]:
        fig(name, "Meshes as loaded (the scene file is not edited).")
    # E5
    h.append("<h2>E5 Canonical transport in the room fixture</h2>")
    for room, r in s["E5"].items():
        arms = r["arms"]
        h.append(f"<p><b>{room} room.</b> Patches on the object: " + ", ".join(f"{k} {v}" for k, v in arms["object_patches"].items())
                 + f"; matched patch size of Cm {arms['matched_size']:.4g}.</p>")
        t = r["table"]["rest"]
        rows = []
        for arm, e in t["arms"].items():
            for ro, regions in e["readouts"].items():
                rows.append([ARM_LABEL[arm], ro, e["patches"]] + [f"{pct(v['rmse'], 2)} (bias {pct(v['bias'], 2)}, seeds {pct(v['state_seed_rmse'], 2)})"
                                                                   for k, v in regions.items() if k != "silhouette"])
        regions = [k for k in next(iter(t["arms"].values()))["readouts"]["R"] if k != "silhouette"]
        h.append(table(["Arm", "Readout", "Patches (room)"] + [f"H band RMSE, {k}" for k in regions], rows))
        ref = next(iter(t["reference"].values()))
        h.append("<p>Reference seed-to-seed RMSE: " + ", ".join(f"{k} {pct(v['seed_rmse'], 2)}" for k, v in ref.items() if k != "silhouette") + ".</p>")
        rows = []
        for base, crit in r["baselines"].items():
            for k, v in crit["regions"].items():
                rows.append([f"U against {base}", k, pct(v["candidate"], 2), pct(v["baseline"], 2), pct(v["floor"], 2), pct(v["bound"], 2), mark(v["holds"])])
            rows.append([f"U against {base}", "flux orders", ", ".join(f"{o}: {100 * x:+.2f} %" for o, x in crit["flux"].items()), "", "", "1 %", mark(crit["flux_holds"])])
        h.append(table(["Comparison", "Region", "U", "Baseline", "State-seed floor of U", "Bound", "T1 / T2"], rows))
    for name in figures["room"]:
        fig(name, "Full image, H band and its error against the reference of the same room; or the partition seen by the room camera.")
    # E6
    h.append("<h2>E6 Regression</h2>")
    h.append(f"<p>{s['E6']['tests']} tests, return code {s['E6']['returncode']}: {' '.join(s['E6']['tail'][-3:])}</p>")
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
    s = json.loads((raw / "summary.json").read_text())
    objects = json.loads((raw / "objects" / "objects.json").read_text())
    figures = dict(audit=audit_figure(s, out, 1), uv=uv_figure(raw, out, 2), partition=partition_figures(raw, out, objects, 4),
                   support=defect_figures(raw, out, objects, 7), error=error_figures(raw, out, objects, 10),
                   sphere=sphere_figures(raw, out, 13), scene=scene_figures(raw, out, 15), room=room_figures(raw, out, s, 17))
    if args.only_figures:
        return
    build_html(s, figures, out, raw)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl141a_"))       # a profile of its own: see report141.py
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
    manifest = dict(worklog="docs/worklogs/141A_WORKLOG_UV_INFORMED_SURFACE_PARTITIONING.md", raw=str(raw).replace("\\", "/"),
                    scales=dict(field_error_max=FIELD_ERROR_MAX, transport_error_max=TRANSPORT_ERROR_MAX, exposure=EXPOSURE),
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources=sources)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
