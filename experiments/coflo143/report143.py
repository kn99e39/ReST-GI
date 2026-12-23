"""WL143 reviewer package: figures, index.html, index.pdf, summary.json and manifest.json under evaluation/143.

    python report143.py --raw results/coflo143/primary --out evaluation/143

Measurement only: the summary restates the raw audit files and evaluates the implementation checks of the protocol.
Colour scales are fixed here: TOKEN_MAX for every token map, STATE_MAX for every map of a state change or error,
RENDER_ERROR_MAX (radiance units) for every rendered difference.
"""
import argparse, hashlib, json, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "coflo142"), str(HERE.parent / "coflo141")]
import report141 as P                                             # noqa: E402
from report141 import table, pct, mark, tone, image, EXPOSURE     # noqa: E402
from report142 import per_patch                                   # noqa: E402

ARMS = (("P", "analytic sphere and box"), ("C", "mesh carrier (WL141 candidate)"))
EDITS = (("nudge", "sphere moved by 0.11"), ("sphere_far", "sphere to its far pose"), ("cube_turn", "cube turned in place"), ("both", "both objects"))
MODELS = (("trained", "trained checkpoint (WL139 Phase C, another scene)"), ("untrained", "untrained generator (seeded initialisation)"))
TOKEN_MAX, STATE_MAX, RELATION_MAX = 0.5, 0.2, 0.2
RENDER_GAIN, RENDER_ERROR_MAX = 40.0, 0.001        # display gain of the rendered Global contribution; error scale in radiance units
VARIANTS = (("full", "full edit"), ("features_only", "only position, normal, tangent and bin directions edited"),
            ("relation_only", "only the relation F and the open fraction edited"), ("full_with_rest_means", "full edit, round means held at rest"))
CHECK_TOLERANCE = 1e-5                                             # relative to the state's largest value


def maps_figure(raw, out, arm, label, model, model_label, number):
    d = np.load(raw / f"maps_{arm}.npz")
    w = int(round(np.sqrt(d["patch_rest"].size)))
    spec = (("relation_row", "relation F:\nL1 change of the row", RELATION_MAX, "viridis", False),
            ("token_full", "tokens, last round:\nfull edit", TOKEN_MAX, "viridis", True),
            ("token_rest_means", "tokens: full edit,\nround means held at rest", TOKEN_MAX, "viridis", True),
            ("state_both", "Global state:\nchange with the edit", STATE_MAX, "magma", True),
            ("state_factors_only", "state change from\nthe factors alone", STATE_MAX, "magma", True),
            ("state_source_only", "state change from\nthe source alone", STATE_MAX, "magma", True),
            ("error_source_refreshed", "error: only the\nsource refreshed", STATE_MAX, "magma", True),
            ("error_source_and_edited_patches_refreshed", "error: source and edited\npatches' tokens refreshed", STATE_MAX, "magma", True))
    rows = [[] for _ in spec]
    for e, _ in EDITS:
        pm = P.filled(d[f"patch_{e}"].reshape(w, w).astype(np.int64))
        for k, (key, _, vmax, cmap, per_model) in enumerate(spec):
            rows[k].append(per_patch(pm, d[f"{model}_{key}_{e}" if per_model else f"{key}_{e}"], 0, vmax, cmap))
    file = f"{number:02d}_maps_{arm}_{model}.png"
    P.grid(rows, [t for _, t in EDITS], [t for _, t, *_ in spec], out / file,
           f"Arm {arm} ({label}), {model_label}:\nwhat an edit changes in the Global generator, per patch", cell=2.6,
           caption=f"Seen by the fixture camera at the edited pose. Row 1: 0 to {RELATION_MAX} (viridis). Rows 2 and 3: relative L2 change of a patch's token, 0 to {TOKEN_MAX} (viridis).\n"
                   f"Rows 4 to 8: L1 difference of the patch's incident Global state / mean patch L1, 0 to {STATE_MAX} (magma); rows 7 and 8 are differences against the full recomputation at the edited state.")
    return file


def render_figure(raw, out, arm, label, number):
    """The outgoing Global contribution S E read by the camera: full recomputation, partial refreshes and their differences."""
    d = np.load(raw / f"renders_{arm}.npz")
    w = int(round(np.sqrt(d["rest"].shape[0])))
    shown = (("full", "full recomputation\nat the edited state"), ("stale_state", "stale: the rest state\nread after the edit"),
             ("source_refreshed", "only the source\nrefreshed"))
    errors = (("stale_state", "abs difference\nstale - full"), ("source_refreshed", "abs difference\nsource refreshed - full"),
              ("source_and_edited_patches_refreshed", "abs difference, source and\nedited patches' tokens - full"),
              ("all_but_round_means_refreshed", "abs difference, all but\nthe round means - full"))
    rows = [[] for _ in range(len(shown) + len(errors))]
    for e, _ in EDITS:
        full = d[f"full_{e}"].astype(np.float64)
        for k, (key, _) in enumerate(shown):
            rows[k].append(tone(image(d[f"{key}_{e}"].astype(np.float64) * RENDER_GAIN, w, w)))
        for k, (key, _) in enumerate(errors):
            rows[len(shown) + k].append(np.abs(image(d[f"{key}_{e}"].astype(np.float64) - full, w, w)).mean(-1) * 1e3)   # in 1e-3 radiance units
    file = f"{number:02d}_rendered_{arm}.png"
    P.grid(rows, [t for _, t in EDITS], [t for _, t in shown] + [t for _, t in errors], out / file,
           f"Arm {arm} ({label}), trained checkpoint:\nthe Global contribution S E read by the camera after each edit",
           error_rows=tuple(range(len(shown), len(shown) + len(errors))), vmax=RENDER_ERROR_MAX * 1e3, cell=2.6,
           caption=f"Camera H band of S E, readout {str(d['readout'])}, one pass, {w} x {w}, exposure {EXPOSURE}, display gain {RENDER_GAIN}. Error scale (colour bar, in units of 1e-3): 0 to {RENDER_ERROR_MAX} radiance units in every rendered figure.\n"
                   "The checkpoint was trained on another scene: these images show what its output does under the edit, not the light transport of this room.")
    return file


def token_figure(s, out, number):
    """Share of stationary patches whose token changed by more than 1e-3, after the input layer and after each round."""
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.6), sharey=True)
    colours = ("#2a78b5", "#e0a12b", "#3f9a5b", "#8c8c8c")
    for r, (arm, _) in enumerate(ARMS):
        for c, (e, text) in enumerate(EDITS):
            ax = axes[r, c]
            tok = s["arms"][arm]["edits"][e]["trained"]["tokens"]
            rounds = len(tok["full"])
            x = np.arange(rounds)
            for k, (name, label) in enumerate(VARIANTS):
                v = [tok[name][l]["stationary"]["above_0.001"] for l in range(rounds)]
                ax.bar(x + (k - 1.5) * 0.2, v, 0.19, color=colours[k], label=label)
            ax.set_xticks(x, ["input"] + [f"round {l}" for l in range(1, rounds)], fontsize=8)
            ax.set_title(f"arm {arm}, {e}", fontsize=9)
            ax.set_ylim(0, 1.05)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axes[r, 0].set_ylabel("share of stationary patches", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="lower center", ncol=2)
    fig.suptitle("Stationary patches whose token changes by more than 1e-3 (relative L2), trained checkpoint: by round and by which input is edited", fontsize=10)
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    file = f"{number:02d}_token_rounds.png"
    fig.savefig(out / file, dpi=110)
    plt.close(fig)
    return file


def error_figure(s, out, number):
    """Total relative L1 error of each partial refresh against the full recomputation, and the total change of the state."""
    keys = (("stale_state", "nothing refreshed (stale state)", "#8c8c8c"), ("source_refreshed", "source refreshed, factors of the rest pose", "#e0a12b"),
            ("source_and_edited_patches_refreshed", "source and the edited patches' tokens refreshed", "#2a78b5"),
            ("all_but_round_means_refreshed", "everything refreshed except the round means", "#3f9a5b"))
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 4.3), sharey=True)
    k = 0
    for arm, _ in ARMS:
        for model, _ in MODELS:
            ax = axes[k]; k += 1
            x = np.arange(len(EDITS))
            for j, (key, label, colour) in enumerate(keys):
                v = [s["arms"][arm]["edits"][e][model]["refresh_error"][key]["total"] for e, _ in EDITS]
                ax.bar(x + (j - 1.5) * 0.2, v, 0.19, color=colour, label=label)
            ax.set_xticks(x, [e for e, _ in EDITS], fontsize=8)
            ax.set_title(f"arm {arm}, {model}", fontsize=9)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("relative L1 error of the incident Global state", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8.5, frameon=False, loc="lower center", ncol=2)
    fig.suptitle("Error of partial refreshes of the generator against the full recomputation at the edited state", fontsize=10)
    fig.tight_layout(rect=(0, 0.14, 1, 0.93))
    file = f"{number:02d}_refresh_error.png"
    fig.savefig(out / file, dpi=110)
    plt.close(fig)
    return file


def summarise(raw):
    s = dict(arms={a: json.loads((raw / f"audit_{a}.json").read_text()) for a, _ in ARMS})
    ok = True
    for a, _ in ARMS:
        r = s["arms"][a]
        ok &= r["rest"]["same_seed_repeat"]["x_equal"] and r["rest"]["same_seed_repeat"]["F_equal"]
        for c in r["checks"].values():
            ok &= c["tokens_equal_package"] and c["state_max_abs_difference"] <= CHECK_TOLERANCE * c["state_scale"]
    s["checks_hold"] = bool(ok)
    return s


def build_html(s, figures, out):
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL143 Global generator dependencies under rigid edits</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4;margin:12mm}@page wide{size:A4 landscape;margin:10mm}"
         "@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}"
         "h2{break-after:avoid;margin-top:18px}figure{break-before:page;break-after:page;break-inside:avoid;margin:0}figure.wide{page:wide}"
         "figure img{display:block;max-width:100%;max-height:8.9in;object-fit:contain;margin:0 auto 6px}"
         "figure.wide img{max-height:6.2in}}</style></head><body>",
         "<h1>WL143 (provisional number): what the canonical Global generator depends on under a rigid edit</h1>",
         "<p>Reviewer package of a measurement. The Global generator of the canonical package is given the geometry of the WL141 room "
         "at rest and after each rigid edit of WL142. Its inputs, tokens, factors, sender terms and its incident Global state are compared. "
         "Two generators: the trained checkpoint of WL139 Phase C (trained on another scene, so its output here carries no fidelity "
         "claim) and an untrained generator with a seeded initialisation. Nothing is redesigned and nothing is adopted.</p>"]

    def fig(name, text):
        from PIL import Image
        width, height = Image.open(out / name).size
        h.append(f"<figure class='{'wide' if width > 1.3 * height else 'tall'}'><img src='{name}'><figcaption>{name}. {text}</figcaption></figure>")
    arms = s["arms"]
    h.append("<h2>Implementation checks and set-up</h2>")
    h.append(table(["Arm", "Patches", "Same seed gives the same inputs", "Harness tokens equal the package's (trained / untrained)",
                    "Harness state against the package's, largest difference / largest value (trained)", "Relation density at rest",
                    "Relation s", "Features s", "Source s", "Generator application s (trained)"],
                   [[a, arms[a]["patches"], mark(arms[a]["rest"]["same_seed_repeat"]["x_equal"] and arms[a]["rest"]["same_seed_repeat"]["F_equal"]),
                     " / ".join(mark(arms[a]["checks"][m]["tokens_equal_package"]) for m, _ in MODELS),
                     f"{arms[a]['checks']['trained']['state_max_abs_difference']:.1e} / {arms[a]['checks']['trained']['state_scale']:.1e}",
                     pct(arms[a]["rest"]["relation_density"], 1), f"{arms[a]['rest']['seconds']['relation_s']:.2f}", f"{arms[a]['rest']['seconds']['features_s']:.3f}",
                     f"{arms[a]['rest']['source_s']:.2f}", f"{arms[a]['rest']['generator_s']['trained']:.3f}"] for a, _ in ARMS]))
    h.append(f"<p>All implementation checks hold: {mark(s['checks_hold'])}. Relation: {arms['P']['relation_rays']:,} rays per patch, the same seed at every pose.</p>")
    h.append("<h2>Inputs of the generator</h2>")
    names = ("position", "normal", "tangent", "log_area", "response", "open_fraction", "bin_world")
    rows = []
    for a, _ in ARMS:
        for e, _ in EDITS:
            i = arms[a]["edits"][e]["inputs"]
            rel = i["relation"]
            rows.append([a, e, arms[a]["edits"][e]["moved_patches"]] + [f"{pct(i[n]['moved']['above_0'], 0)} / {pct(i[n]['stationary']['above_0'], 0)}" for n in names]
                        + [f"{rel['stationary_rows_changed']} of {rel['stationary_rows']}", pct(rel["stationary_pairs_changed"] / max(rel["stationary_pairs"], 1), 1),
                           f"{i['relation_row_l1']['stationary']['median']:.4f} / {i['relation_row_l1']['stationary']['max']:.3f}"])
    h.append(table(["Arm", "Edit", "Edited patches"] + [f"{n}: edited / stationary patches changed" for n in names]
                   + ["Stationary patches whose relation row changed", "Stationary pairs whose F changed", "Row L1 change, stationary: median / max"], rows))
    h.append(table(["Arm", "Relation with another seed at rest: rows changed", "row L1 change median / max", "state change (trained), total"],
                   [[a, f"{arms[a]['rest']['relation_seed_floor']['relation']['rows_changed']} of {arms[a]['patches']}",
                     f"{arms[a]['rest']['relation_seed_floor']['relation_row_l1']['stationary']['median']:.4f} / {arms[a]['rest']['relation_seed_floor']['relation_row_l1']['stationary']['max']:.3f}",
                     pct(arms[a]["rest"]["relation_seed_floor_state"]["trained"]["total"], 2)] for a, _ in ARMS]))
    h.append("<p>A feature counts as changed when any of its values differs at all. The second table is the sampling noise of the relation estimator: "
             "the same geometry with another relation seed.</p>")
    h.append("<h2>Tokens</h2>")
    for model, model_label in MODELS:
        rows = []
        for a, _ in ARMS:
            for e, _ in EDITS:
                tok = arms[a]["edits"][e][model]["tokens"]
                for name, label in VARIANTS:
                    rows.append([a, e, label] + [f"{pct(t['stationary']['above_1e-06'], 0)} / {pct(t['stationary']['above_0.001'], 0)} / {pct(t['stationary']['above_0.01'], 0)}" for t in tok[name]]
                                + [f"{tok[name][-1]['stationary']['median']:.4f}"])
        rounds = len(arms["P"]["edits"]["nudge"][model]["tokens"]["full"])
        h.append(f"<p><b>{model_label}</b>: share of stationary patches whose token changed by more than 1e-6 / 1e-3 / 1e-2 (relative L2).</p>")
        h.append(table(["Arm", "Edit", "What is edited", "after the input layer"] + [f"after round {l}" for l in range(1, rounds)] + ["median change after the last round"], rows))
    fig(figures["tokens"], "The input layer sees a stationary patch's own features only (its open fraction can change). From round 1 on a token also receives the relation-weighted messages and the mean over all patches.")
    h.append("<h2>Factors and sender terms (full edit)</h2>")
    for model, model_label in MODELS:
        rows = []
        for a, _ in ARMS:
            for e, _ in EDITS:
                r = arms[a]["edits"][e][model]
                f, st = r["factors"], r["sender_terms"]
                rows.append([a, e] + [f"{f[k]['stationary']['median']:.4f} / {f[k]['stationary']['max']:.3f}" for k in ("c", "Q", "P", "a")]
                            + [pct(st["both"]["stationary"]["above_0.001"], 0), pct(st["factors_only"]["total"], 2), pct(st["source_only"]["total"], 2), pct(st["both"]["total"], 2),
                               " ".join(f"{v:.3f}" for v in r["round_means"])])
        h.append(f"<p><b>{model_label}</b></p>")
        h.append(table(["Arm", "Edit", "c: relative change, stationary patches, median / max", "Q", "P", "a", "Stationary sender terms changed by more than 1e-3",
                        "Common latent g: change from the factors alone", "from the source alone", "both", "Round means: relative change, rounds 1..n"], rows))
    h.append("<h2>Incident Global state</h2>")
    for model, model_label in MODELS:
        rows = []
        for a, _ in ARMS:
            for e, _ in EDITS:
                r = arms[a]["edits"][e][model]
                sc, er = r["state_change"], r["refresh_error"]
                rows.append([a, e, pct(arms[a]["edits"][e]["source_state_change"]["total"], 2), pct(sc["both"]["total"], 2), pct(sc["factors_only"]["total"], 2), pct(sc["source_only"]["total"], 2),
                             pct(sc["both"]["stationary"]["above_0.01"], 0), pct(er["stale_state"]["total"], 2), pct(er["source_refreshed"]["total"], 2),
                             pct(er["source_and_edited_patches_refreshed"]["total"], 2), pct(er["all_but_round_means_refreshed"]["total"], 2)])
        h.append(f"<p><b>{model_label}</b>: totals are relative L1 over all addresses.</p>")
        h.append(table(["Arm", "Edit", "Source state s: change", "Global state: change with the edit", "from the factors alone", "from the source alone",
                        "Stationary patches changed by more than 1 %", "Error: stale state", "Error: source refreshed only",
                        "Error: source and edited patches' tokens refreshed", "Error: everything but the round means refreshed"], rows))
    fig(figures["errors"], "A partial refresh is an approximation; the bar is its error against the full recomputation. The stale state is the state of the rest pose kept in its addresses.")
    for name, text in figures["renders"]:
        fig(name, text)
    for name, text in figures["maps"]:
        fig(name, text)
    h.append("</body></html>")
    (out / "index.html").write_text("\n".join(h), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = summarise(raw)
    figures = dict(maps=[], renders=[])
    figures["tokens"] = token_figure(s, out, 1)
    figures["errors"] = error_figure(s, out, 2)
    n = 3
    for arm, label in ARMS:
        figures["renders"].append((render_figure(raw, out, arm, label, n),
                                   "Rows 1 to 3: rendered images. Rows 4 to 7: differences against the full recomputation, one scale."))
        n += 1
    for arm, label in ARMS:
        for model, model_label in MODELS:
            figures["maps"].append((maps_figure(raw, out, arm, label, model, model_label, n),
                                    "Per patch maps for the four edits. The relation row (top) does not depend on the generator."))
            n += 1
    build_html(s, figures, out)
    (out / "summary.json").write_text(json.dumps(s, indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl143_"))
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
    manifest = dict(worklog="docs/worklogs/143_WORKLOG_GLOBAL_GENERATOR_DEPENDENCY_AUDIT.md", raw=str(raw).replace("\\", "/"),
                    scales=dict(token_max=TOKEN_MAX, state_max=STATE_MAX, relation_max=RELATION_MAX, render_gain=RENDER_GAIN, render_error_max=RENDER_ERROR_MAX, exposure=EXPOSURE),
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"},
                    sources={p.name: sha(p) for p in sorted(raw.iterdir()) if p.is_file() and p.suffix in (".json", ".npz")})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("checks hold:", s["checks_hold"])


if __name__ == "__main__":
    main()
