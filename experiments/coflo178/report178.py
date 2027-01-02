"""report178.py --out evaluation/178 --commit abc: worklog 178: the tables, the figures and the reviewer package: the relation's pair table dense against sparse. Reads C:/Projects/ReST-GI/results/coflo178
(probe_lr3.json, frames_<scene>.json and .npz of frames.py). The arms have the same patches: no partition is drawn."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import measures, shown                                    # noqa: E402
LOG = "docs/worklogs/178_WORKLOG_SPARSE_PAIR_TABLES_SAVE_THE_MEMORY_OF_THE_TABLES_AND_COST_LR3_THREE_MILLISECONDS.md"
TITLE = dict(lr3="Living Room 3", pillars="Spaceship among pillars", dining="Dining Room", bmw27="BMW27")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); ap.add_argument("--log", default=LOG); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, figs, src, SCALE, summary = Path("C:/Projects/ReST-GI/results/coflo178"), [], [], .03, {}
f64 = lambda v: v.astype(np.float64)
mean = lambda v: float(np.mean(v))
rows_of = lambda s: json.loads((O / f"frames_{s}.json").read_text()) if (O / f"frames_{s}.json").is_file() else []
scenes = [s for s in ("lr3", "pillars", "dining", "bmw27") if rows_of(s)]
tb = ""

# ---------------------------------------------------------------------------------------------------- the table itself, on one relation (probe)
if (O / "probe_lr3.json").is_file():
    probe = json.loads((O / "probe_lr3.json").read_text()); src.append(O / "probe_lr3.json"); summary["probe_lr3"] = probe
    head = ["LR3, one relation held both ways", *probe]
    line = lambda name, f: [name, *(f(p) for p in probe.values())]
    tb += "<h2>The table itself: Living Room 3, one relation held both ways (7,152 patches)</h2>" + table(head, [
        line("places of the table that are not 0", lambda p: f"{p['filled']:,} of {p['patches'] ** 2:,} ({100 * p['share']:.1f} %)"),
        line("places held sparse (a pair can stand twice); of them of standing links", lambda p: f"{p['places']:,}; {p['places_standing']:,}"),
        line("held: two dense tables / the sparse form, MB", lambda p: f"{p['dense_mb']:.0f} / {p['sparse_mb']:.0f}"),
        line("table made from the sparse form against the dense one: largest difference (largest entry)", lambda p: f"{p['table_difference']:.1e} ({p['table_largest']:.2f})"),
        line("F @ x, x of 128 columns: sparse against dense in float32 (largest number)", lambda p: f"{p['product_difference']:.1e} ({p['product_largest']:.2f})"),
        line(".. the dense product by tensor cores against dense in float32 (what the renderer does today)", lambda p: f"{p['product_tensor_cores_difference']:.1e}"),
        line("row sums: sparse against dense (largest sum)", lambda p: f"{p['sums_difference']:.1e} ({p['sums_largest']:.2f})"),
        line("tokens of the generator, relative: sparse against dense float32; tensor cores against dense float32", lambda p: f"{p['tokens_sparse_against_dense']:.1e}; {p['tokens_tensor_cores_against_dense']:.1e}"),
        line("one product, ms: dense by tensor cores / dense float32 / sparse, 4 columns a lane / 1 column a lane / cuSPARSE",
             lambda p: " / ".join(f"{p['ms'][k]:.2f}" if isinstance(p['ms'][k], float) else "-" for k in ("dense_product_tensor_cores", "dense_product", "sparse_product", "sparse_product_one", "cusparse_product"))),
        line("the generator's tokens (three products), ms: dense by tensor cores / sparse", lambda p: f"{p['ms']['tokens_dense_tensor_cores']:.2f} / {p['ms']['tokens_sparse']:.2f}"),
        line("filling at an update, ms: dense (of it the copy of the standing table) / sparse", lambda p: f"{p['ms']['dense_fill']:.2f} ({p['ms']['dense_fill_copy_alone']:.2f}) / {p['ms']['sparse_fill']:.2f}")])

# ---------------------------------------------------------------------------------------------------- frames and memory
def both(rows, key, f=lambda v: v):
    """{pairs: [value of each run]} of the arms that fit and have the key."""
    return {p: [f(r[key]) for r in rows if r["pairs"] == p and r.get("fits") and key in r] for p in ("dense", "sparse")}


def cell(v, form="{:.2f}"):
    return " / ".join(form.format(x) for x in v) if v else "does not fit"


def gap(v):
    """(sparse - dense of the means, the larger of what the two runs of one arm differ by) or None."""
    d, s = v["dense"], v["sparse"]
    if not d or not s:
        return None
    return mean(s) - mean(d), max([max(x) - min(x) for x in (d, s) if len(x) > 1], default=float("nan"))


frames = []
for s in scenes:
    rows = rows_of(s); src.append(O / f"frames_{s}.json"); e = summary[s] = dict(rows=rows)
    peak = lambda stage, what="allocated": {p: [r["peaks"][stage][what] for r in rows if r["pairs"] == p and stage in r["peaks"]] for p in ("dense", "sparse")}
    last = [k for k in ("frames 1", "frames 4", "first edit", "image", "rest", "made") if all(peak(k)[p] for p in ("dense", "sparse"))]
    ms4, ms1, tok, prod, fill, tabs = (both(rows, k) for k in ("ms_4", "ms_1", "tokens_ms", "product_ms", "shares_ms", "tables_mb"))
    e.update(last_stage_both_reached=last[0] if last else None, gap_ms_4=gap(ms4), gap_ms_1=gap(ms1), gap_tokens=gap(tok), gap_shares=gap(fill))
    delta = lambda v, form="{:+.2f} ({:.2f})": "-" if gap(v) is None else form.format(*gap(v))
    frames.append([f"{TITLE[s]}, {rows[0]['patches']:,} patches", cell(tabs["dense"][:1], "{:.0f}"), cell(tabs["sparse"][:1], "{:.0f}"),
                   *(f"{cell(peak(last[0])['dense'], '{:.2f}')} | {cell(peak(last[0])['sparse'], '{:.2f}')}" if last else "-" for _ in (0,)),
                   f"{cell(ms4['dense'])} | {cell(ms4['sparse'])}", delta(ms4), f"{cell(ms1['dense'])} | {cell(ms1['sparse'])}", delta(ms1), f"{cell(tok['dense'])} | {cell(tok['sparse'])}", f"{cell(fill['dense'])} | {cell(fill['sparse'])}"])
tb += ("<h2>Memory and time in the renderer (an object moves at every frame; the scene's generator; no Reconstructor; dense | sparse, the runs of an arm apart by /)</h2>"
       + table(["scene", "tables dense, MB", "sparse, MB", "peak of torch, GiB, at the last stage both reached", "frame at 4 samples, ms", "sparse - dense (two runs of one arm differ by)", "frame at 1 sample, ms", "sparse - dense (runs)",
                "tokens, ms", "filling, ms"], frames))

# ---------------------------------------------------------------------------------------------------- memory by stage, and failures
for s in scenes:
    rows = rows_of(s); stages = [k for k in ("made", "rest", "image", "first edit", "frames 4", "frames 1", "steps", "images") if any(k in r["peaks"] for r in rows)]
    body = [[r["arm"], *(f"{r['peaks'][k]['allocated']:.2f} ({r['peaks'][k]['reserved']:.2f})" if k in r["peaks"] else "-" for k in stages), "yes" if r["fits"] else f"no: {r.get('failed_at')}: {r.get('out_of_memory', '')}"] for r in rows]
    tb += f"<h2>{TITLE[s]}: peak of torch's device memory after each stage, GiB allocated (reserved)</h2>" + table(["arm", *stages, "fits 13.6 GiB"], body)
    for r in rows:
        if not r["fits"] and r.get("largest"):
            tb += f"<p>{r['arm']} ran out of memory at: {r['failed_at']} ({' &lt; '.join(reversed(r.get('where', [])))}). {r.get('torch_says', '')} The largest tensors of the renderer then (MB):</p>" + table(["MB", "tensor", "shape", "type"], [[x["mb"], x["name"], "x".join(map(str, x["shape"])), x["type"]] for x in r["largest"]])
            f = O / f"frames_{s}_{r['arm']}_memory.txt"
            if f.is_file():
                src.append(f); (out / f"{s}_{r['arm']}_memory_summary.txt").write_text(f.read_text(encoding="utf8"), encoding="utf8")

# ---------------------------------------------------------------------------------------------------- images
images = []
for i, s in enumerate(scenes):
    if not (O / f"frames_{s}.npz").is_file():
        continue
    z = np.load(O / f"frames_{s}.npz"); src.append(O / f"frames_{s}.npz"); e = summary[s]["images"] = {}
    at = sorted({int(k.rsplit("_", 1)[1]) for k in z.files if not k.startswith("reference")})
    white = float(np.percentile(f64(z[f"dense_0_{at[0]}"]), 99.5)) if s in ("lr3", "bmw27") and f"dense_0_{at[0]}" in z.files else 1.      # (the ships and the Dining Room are shown as the earlier worklogs show them: white 1)
    look = lambda x: shown(f64(x) / white)
    for k in at:
        have = lambda n: f"{n}_{k}" in z.files
        pair = lambda x, y: dict(largest=float(np.abs(f64(z[f"{x}_{k}"]) - f64(z[f"{y}_{k}"])).max()), relative_l2=float(np.linalg.norm(f64(z[f"{x}_{k}"]) - f64(z[f"{y}_{k}"])) / np.linalg.norm(f64(z[f"{y}_{k}"]))),
                                 largest_shown=float(np.abs(look(z[f"{x}_{k}"]) - look(z[f"{y}_{k}"])).max()), brightest=float(f64(z[f"{y}_{k}"]).max()))
        c = e[k] = dict(white=white)
        if have("sparse_0") and have("dense_0"):
            c["sparse_dense"] = pair("sparse_0", "dense_0")
        if have("dense_1") and have("dense_0"):
            c["dense_dense"] = pair("dense_1", "dense_0")
        if have("sparse_1") and have("sparse_0"):
            c["sparse_sparse"] = pair("sparse_1", "sparse_0")
        if have("reference"):
            c["against_path_tracing"] = {n: measures(f64(z[f"{n}_{k}"]), f64(z[f"reference_{k}"])) for n in ("dense_0", "dense_1", "sparse_0", "sparse_1") if have(n)}
        q = lambda name, key, form="{:.1e}": form.format(c[name][key]) if name in c else "-"
        ref = c.get("against_path_tracing", {})
        images.append([f"{TITLE[s]}, arrangement {k}", q("sparse_dense", "largest"), q("dense_dense", "largest"), q("sparse_sparse", "largest"), q("sparse_dense", "brightest", "{:.2f}"), q("sparse_dense", "relative_l2"), q("dense_dense", "relative_l2"),
                       q("sparse_dense", "largest_shown"), q("dense_dense", "largest_shown"), " | ".join(f"{ref[n]['psnr']:.3f}" for n in ("dense_0", "dense_1", "sparse_0", "sparse_1") if n in ref) or "no reference here"])
    k = at[0]
    if f"sparse_0_{k}" not in z.files or f"dense_0_{k}" not in z.files:
        continue
    d, sp = look(z[f"dense_0_{k}"]), look(z[f"sparse_0_{k}"])
    panels = [("dense tables (the default), 128 samples, no Reconstructor", d, None), ("sparse pairs, the same random numbers", sp, None), ("sparse - dense", sp - d, 1), ("sparse - dense, a hundred times enlarged", 100 * (sp - d), 1)]
    if f"dense_1_{k}" in z.files:
        panels += [("dense once more - dense, a hundred times enlarged (what two askings differ by)", 100 * (look(z[f"dense_1_{k}"]) - d), 1)]
    if f"reference_{k}" in z.files:
        panels += [("dense - path traced (32,768 samples)", d - look(z[f"reference_{k}"]), 1)]
    n = -(-len(panels) // 2)
    fig, axes = plt.subplots(n, 2, figsize=(17, 5.2 * n * d.shape[0] / d.shape[1] * 16 / 9), gridspec_kw=dict(wspace=.02, hspace=.12))
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    for ax, (t, v, err) in zip(axes.ravel(), panels):
        h = ax.imshow(v if err is None else v.mean(2), interpolation="nearest", **({} if err is None else dict(cmap="RdBu_r", vmin=-SCALE, vmax=SCALE))); ax.set_title(t, loc="left", fontsize=11.5); ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.03, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours; one scale in all panels and all figures")
    f = f"0{i + 1}_{s}_dense_against_sparse_arrangement_{k}.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig)
    figs.append((f, f"{TITLE[s]}, arrangement {k} of the measured motion, {d.shape[1]} x {d.shape[0]}" + (f", shown with white at {white:.2f}" if white != 1 else "") + ". The patches are the same in both arms."))
if images:
    tb += ("<h2>The image: sparse against dense with the same random numbers, beside what two runs of one arm differ by (128 samples, no Reconstructor)</h2>"
           + table(["", "largest difference, radiance: sparse - dense", "dense - dense", "sparse - sparse", "brightest pixel", "relative L2: sparse - dense", "dense - dense", "largest difference of the shown image: sparse - dense", "dense - dense",
                    "PSNR against path tracing, dB: dense | dense | sparse | sparse"], images))
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL178: sparse pair tables</title><style>{STYLE}</style></head><body><h1>WL178: the relation\'s pair tables held sparse, never built dense</h1>'
    f'<p>2027-01-02, local RTX 5080, code {a.commit}. With a generator the relation among the patches holds the share of every patch\'s directions that every other one fills in two tables of P x P numbers. '
    f'ClusterRelation(pairs="sparse") (in the renderer: clusters=dict(pairs="sparse")) holds the places that something fills alone, six bytes each, filled from the links without ever making a table; the default is unchanged. '
    f'Below: what that changes in memory, in the time of a frame and in the image. Numbers, conditions, the rejection condition and limits: {a.log}.</p>{tb}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=a.log, commit=a.commit, date="2027-01-02", machine="local RTX 5080", scenes=summary), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=a.log, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
