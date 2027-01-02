"""report178.py --out evaluation/178 --commit abc: worklog 178: the tables, the figures and the reviewer package: the relation's pair table dense against sparse. Reads C:/Projects/ReST-GI/results/coflo178
(probe_lr3.json, frames_<scene>.json and frames_<scene>_<arm>.npz of frames.py, tables_bmw27.json and tables_lr3.json of tables.py). The arms have the same patches: no partition is drawn."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import measures, shown                                    # noqa: E402
LOG = "docs/worklogs/178_WORKLOG_PAIR_TABLES_HELD_SPARSE_SAVE_THEIR_MEMORY_AND_COST_ONE_TO_THREE_MILLISECONDS_A_FRAME.md"
TITLE = dict(lr3="Living Room 3", pillars="Spaceship among pillars", dining="Dining Room", bmw27="BMW27")
WAYS = dict(dense="dense tables (the default)", sparse="sparse pairs", exact="control: dense tables, products in full float32")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); ap.add_argument("--log", default=LOG); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, figs, src, SCALE, summary, GIB = Path("C:/Projects/ReST-GI/results/coflo178"), [], [], .03, {}, 2 ** 30
f64 = lambda v: v.astype(np.float64)
mean = lambda v: float(np.mean(v))


def rows_of(s):
    f = O / f"frames_{s}.json"
    return sorted(json.loads(f.read_text()), key=lambda r: (r["run"], ("dense", "sparse", "exact").index(r["way"]))) if f.is_file() else []


scenes = [s for s in ("lr3", "pillars", "dining", "bmw27", "bmw27_8e-5") if rows_of(s)]
TITLE["bmw27_8e-5"] = "BMW27 at a price of 8e-5"
tb = ""

# ---------------------------------------------------------------------------------------------------- the table itself, on one relation (probe)
if (O / "probe_lr3.json").is_file():
    probe = json.loads((O / "probe_lr3.json").read_text()); src.append(O / "probe_lr3.json"); summary["probe_lr3"] = probe
    line = lambda name, f: [name, *(f(p) for p in probe.values())]
    tb += "<h2>The table itself: Living Room 3, one relation held both ways (7,152 patches), at two arrangements</h2>" + table(["", *probe], [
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
        line("the generator's tokens (three products), ms: dense by tensor cores / dense float32 / sparse", lambda p: f"{p['ms']['tokens_dense_tensor_cores']:.2f} / {p['ms']['tokens_dense']:.2f} / {p['ms']['tokens_sparse']:.2f}"),
        line("filling at an update, ms: dense (of it the copy of the standing table) / sparse", lambda p: f"{p['ms']['dense_fill']:.2f} ({p['ms']['dense_fill_copy_alone']:.2f}) / {p['ms']['sparse_fill']:.2f}")])


# ---------------------------------------------------------------------------------------------------- frames and memory
def by_way(rows, f):
    """{way: [value of each run]} of the arms for which f gives one."""
    got = {w: [] for w in WAYS}
    for r in rows:
        try:
            v = f(r)
        except (KeyError, TypeError):
            continue
        if v is not None:
            got[r["way"]].append(v)
    return got


def cell(v, form="{:.2f}"):
    return " / ".join(form.format(x) for x in v) if v else "-"


def gap(v, a="sparse", b="dense"):
    """(a - b of the means, the largest of what two runs of one arm differ by) or None."""
    if not v[a] or not v[b]:
        return None
    return mean(v[a]) - mean(v[b]), max([max(x) - min(x) for x in (v[a], v[b]) if len(x) > 1], default=float("nan"))


frames, memory, keeps, rest = [], [], [], []
for s in scenes:
    rows = rows_of(s); src.append(O / f"frames_{s}.json"); e = summary[s] = dict(rows=rows); P = rows[0]["patches"]
    stages = [k for k in ("made", "rest", "image", "first edit", "frames 4", "frames 1", "steps", "images") if any(k in r["peaks"] for r in rows)]
    last = [k for k in reversed(stages) if all(by_way(rows, lambda r: r["peaks"][k]["allocated"])[w] for w in ("dense", "sparse"))]
    ms4, ms1, tok, prod, fill = (by_way(rows, lambda r, k=k: r[k] if r["fits"] else None) for k in ("ms_4", "ms_1", "tokens_ms", "product_ms", "shares_ms"))
    tabs = by_way(rows, lambda r: r["tables_mb"])
    both = by_way(rows, lambda r: sum(v for k, v in r["steps"].items()))
    peak = by_way(rows, lambda r: r["peaks"][last[0]]["allocated"]) if last else {w: [] for w in WAYS}
    reserved = by_way(rows, lambda r: r["peaks"][last[0]]["reserved"]) if last else {w: [] for w in WAYS}
    e.update(last_stage_both_reached=last[0] if last else None, gap_ms_4=gap(ms4), gap_ms_1=gap(ms1), gap_ms_4_exact=gap(ms4, "exact"), gap_tokens=gap(tok), gap_shares=gap(fill), gap_steps=gap(both), gap_peak_gib=gap(peak),
             dense_tables_gib=8 * P * P / GIB, sparse_gib=mean(tabs["sparse"]) * 1e6 / GIB if tabs["sparse"] else None)
    delta = lambda v, a="sparse", form="{:+.2f} ({:.2f})": "-" if gap(v, a) is None else form.format(*gap(v, a))
    frames.append([f"{TITLE[s]}, {P:,} patches", f"{cell(ms4['dense'])} | {cell(ms4['sparse'])} | {cell(ms4['exact'])}", delta(ms4), delta(ms4, "exact"), f"{cell(ms1['dense'])} | {cell(ms1['sparse'])} | {cell(ms1['exact'])}", delta(ms1),
                   f"{cell(both['dense'])} | {cell(both['sparse'])}", f"{cell(tok['dense'])} | {cell(tok['sparse'])} | {cell(tok['exact'])}", f"{cell(prod['dense'])} | {cell(prod['sparse'])}", f"{cell(fill['dense'])} | {cell(fill['sparse'])}"])
    memory.append([f"{TITLE[s]}, {P:,} patches", f"{8 * P * P / GIB:.3f}", cell([x * 1e6 / GIB for x in tabs["sparse"][:1]], "{:.3f}"), last[0] if last else "none that both reached", f"{cell(peak['dense'], '{:.3f}')} | {cell(peak['sparse'], '{:.3f}')}",
                   delta(peak, form="{:+.3f} ({:.3f})"), f"{cell(reserved['dense'])} | {cell(reserved['sparse'])}", " | ".join("yes" if all(r["fits"] for r in rows if r["way"] == w) else "no" for w in ("dense", "sparse"))])
    made = by_way(rows, lambda r: sum(r["renewed_a_build"]) / len(r["renewed_a_build"]))
    keeps.append([f"{TITLE[s]}, {P:,} patches", *(cell(made[w], "{:.1f}") for w in WAYS), *(cell(by_way(rows, lambda r: 100 * r["renewed"]["mean_change"])[w], "{:.2f}") for w in WAYS)])
    err = by_way(rows, lambda r: (r["rest"]["error"], r["rest"]["standard_error"], r["rest"]["light"]))
    if any(err.values()):
        rest.append([TITLE[s], *(" / ".join(f"{x[0]:.2f} +- {x[1]:.2f}" for x in err[w]) or "-" for w in WAYS), *(" / ".join(f"{x[2]:.2f}" for x in err[w]) or "-" for w in ("dense", "sparse"))])
tb += ("<h2>Runtime: the time of a frame (an object moves at every frame; the scene's generator; no Reconstructor). dense | sparse | control; the runs of an arm apart by /; every arm in a process of its own</h2>"
       + table(["scene", "frame at 4 samples, ms", "sparse - dense (two runs of one arm differ by)", "control - dense", "frame at 1 sample, ms", "sparse - dense (runs)", "steps of an update one after the other, ms",
                "tokens by themselves, ms", "one product, ms", "filling, ms"], frames))
tb += ("<h2>Memory: the peak of torch's device memory, GiB (2^30 bytes), at the last stage that both arms reached</h2>"
       + table(["scene", "two dense tables", "the sparse form", "stage", "peak allocated: dense | sparse", "sparse - dense (runs)", "peak reserved: dense | sparse", "fits 13.5 GiB: dense | sparse"], memory))
tb += ("<h2>Selective update of the learned Global factors: patches whose factors c and a an edit made again, mean over 20 builds (tolerance 0.1; nothing of the rule was changed)</h2>"
       + table(["scene", *(f"made again: {w}" for w in WAYS), *(f"mean distance of the kept ones, %: {w}" for w in WAYS)], keeps))
if rest:
    tb += ("<h2>Against path tracing at rest: error of the image in debiased blocks, % +- standard error (two halves of 64 samples); light, %</h2>"
           + table(["scene", *(f"error: {w}" for w in WAYS), "light: dense", "light: sparse"], rest))

# ---------------------------------------------------------------------------------------------------- the tables alone in a renderer (tables.py): BMW27, where the dense arm of a whole build runs out of memory, and
# Living Room 3 as a check with a known answer (the whole frame's peak falls by 0.330 GiB there)
for s in ("bmw27", "lr3"):
    if not (O / f"tables_{s}.json").is_file():
        continue
    rows = sorted(json.loads((O / f"tables_{s}.json").read_text()), key=lambda r: (r["pairs"], r["run"])); src.append(O / f"tables_{s}.json")
    d, sp = ([r for r in rows if r["pairs"] == w and "edits" in r] for w in ("dense", "sparse"))          # (a row has its levels once the edits were measured, whatever came after)
    e = summary[f"{s}_tables"] = dict(rows=rows)
    if d and sp:
        P = d[0]["patches"]
        e.update(dense_tables_gib=8 * P * P / GIB, fall_held_at_rest_gib=d[0]["rest"]["rise_gib"] - sp[0]["rest"]["rise_gib"], fall_peak_at_rest_gib=d[0]["rest"]["peak_rise_gib"] - sp[0]["rest"]["peak_rise_gib"],
                 fall_held_through_edits_gib=d[0]["edits"]["rise_gib"] - sp[0]["edits"]["rise_gib"], fall_peak_through_edits_gib=d[0]["edits"]["peak_rise_gib"] - sp[0]["edits"]["peak_rise_gib"],
                 sparse_gib=sp[0]["tables_mb"] * 1e6 / GIB)
    def three(f):
        cells = []
        for r in rows:
            try:
                cells.append(f(r))
            except KeyError:
                cells.append(f"out of memory at: {r.get('failed_at')}" if not r["fits"] else "-")
        return cells
    tb += (f"<h2>{TITLE[s]} with its generator: what the tables alone add to the device memory of the renderer, GiB (the relation brought up to date and the generator's geometry asked, nothing else of a build; at rest and through "
           f"twelve edits)." + (" The dense arm of a whole build runs out of memory: this is the place that both arms reach" if s == "bmw27" else " A check: the peak of whole frames falls by as much (the table of the memory above)") + "</h2>"
           + table(["", *(r["arm"] for r in rows)], [
               ["allocated before the tables (renderer made, relation up to date)", *(f"{r.get('base_gib', float('nan')):.3f}" for r in rows)],
               ["at rest: allocated more with the tables; the peak above the level before", *three(lambda r: f"{r['rest']['rise_gib']:.3f}; {r['rest']['peak_rise_gib']:.3f}")],
               ["after twelve edits: allocated more; the peak above the level before", *three(lambda r: f"{r['edits']['rise_gib']:.3f}; {r['edits']['peak_rise_gib']:.3f}")],
               ["what the tables or the sparse form hold, MB", *three(lambda r: f"{r['tables_mb']:,.1f}")],
               ["places: filled in the table / held sparse; of them of standing links", *three(lambda r: f"{r['filled']:,} of {r['patches'] ** 2:,} ({100 * r['filled'] / r['patches'] ** 2:.2f} %)" if "filled" in r else f"{r['places']:,}; {r['places_standing']:,}")],
               ["one product F @ x of 128 columns / the generator's tokens / filling at an update, ms", *three(lambda r: f"{r['product_ms']:.2f} / {r['tokens_ms']:.2f} / {r['shares_ms']:.2f}")]]))
    if d and sp:
        tb += (f"<p>The two dense tables are {e['dense_tables_gib']:.3f} GiB. The peak above the level before the tables falls by {e['fall_peak_through_edits_gib']:.3f} GiB with the sparse form (through twelve edits; at rest "
               f"{e['fall_peak_at_rest_gib']:.3f}); what is held falls by {e['fall_held_through_edits_gib']:.3f} GiB. The sparse form itself holds {e['sparse_gib']:.3f} GiB.</p>")

# ---------------------------------------------------------------------------------------------------- memory by stage, and failures
for s in scenes:
    rows = rows_of(s); stages = [k for k in ("made", "rest", "image", "first edit", "frames 4", "frames 1", "steps", "images") if any(k in r["peaks"] for r in rows)]
    body = [[r["arm"], *(f"{r['peaks'][k]['allocated']:.2f} ({r['peaks'][k]['reserved']:.2f})" if k in r["peaks"] else "-" for k in stages), "yes" if r["fits"] else f"no: {r.get('failed_at')}: {r.get('out_of_memory', '')}"] for r in rows]
    tb += f"<h2>{TITLE[s]}: peak of torch's device memory after each stage, GiB allocated (reserved)</h2>" + table(["arm", *stages, "fits"], body)
    for r in rows:
        if not r["fits"] and r.get("largest"):
            tb += (f"<p>{r['arm']} ran out of memory at: {r['failed_at']} ({' &lt; '.join(reversed(r.get('where', [])))}); in use {r.get('in_use_gib', 0):.2f} GiB. {r.get('torch_says', '')} The largest tensors reached from the renderer then:</p>"
                   + table(["MB", "tensor", "shape", "type"], [[x["mb"], x["name"], " x ".join(map(str, x["shape"])), x["type"]] for x in r["largest"]]))
        f = O / f"frames_{s}_{r['arm']}_memory.txt"
        if f.is_file():
            src.append(f); (out / f"{s}_{r['arm']}_memory_summary.txt").write_text(f.read_text(encoding="utf8"), encoding="utf8")

# ---------------------------------------------------------------------------------------------------- images
images = []
for i, s in enumerate(scenes):
    z = {}
    for f in sorted(O.glob(f"frames_{s}_*.npz")):
        if f.stem[len(f"frames_{s}_"):] in {r["arm"] for r in rows_of(s)}:
            z.update(np.load(f)); src.append(f)
    arms = sorted({k.rsplit("_", 1)[0] for k in z if not k.startswith("reference")})
    if "dense_0" not in arms:
        continue
    e = summary[s]["images"] = {}
    at = sorted({int(k.rsplit("_", 1)[1]) for k in z if k.startswith("dense_0")})
    white = float(np.percentile(f64(z[f"dense_0_{at[0]}"]), 99.5)) if s.startswith(("lr3", "bmw27")) else 1.          # (the ship and the Dining Room are shown as the earlier worklogs show them: white 1)
    look = lambda x: shown(f64(x) / white)
    for k in at:
        have = lambda *n: all(f"{x}_{k}" in z for x in n)
        pair = lambda x, y: dict(largest=float(np.abs(f64(z[f"{x}_{k}"]) - f64(z[f"{y}_{k}"])).max()), relative_l2=float(np.linalg.norm(f64(z[f"{x}_{k}"]) - f64(z[f"{y}_{k}"])) / np.linalg.norm(f64(z[f"{y}_{k}"]))),
                                 largest_shown=float(np.abs(look(z[f"{x}_{k}"]) - look(z[f"{y}_{k}"])).max()), brightest=float(f64(z[f"{y}_{k}"]).max()))
        c = e[k] = dict(white=white)
        for label, x, y in (("sparse_dense", "sparse_0", "dense_0"), ("dense_dense", "dense_1", "dense_0"), ("sparse_sparse", "sparse_1", "sparse_0"), ("sparse_exact", "sparse_0", "exact_0"), ("exact_dense", "exact_0", "dense_0")):
            if have(x, y):
                c[label] = pair(x, y)
        if have("reference"):
            c["against_path_tracing"] = {n: measures(f64(z[f"{n}_{k}"]), f64(z[f"reference_{k}"])) for n in arms if have(n)}
        q = lambda name, key="relative_l2", form="{:.1e}": form.format(c[name][key]) if name in c else "-"
        ref = c.get("against_path_tracing", {})
        images.append([f"{TITLE[s]}, arrangement {k}", *(f"{q(n)} ({q(n, 'largest')})" for n in ("sparse_dense", "dense_dense", "sparse_sparse", "sparse_exact", "exact_dense")), q("sparse_dense", "brightest", "{:.2f}"),
                       " | ".join(f"{n} {ref[n]['psnr']:.3f}" for n in arms if n in ref) or "no reference here"])
    k = at[0]
    if f"sparse_0_{k}" not in z:
        continue
    d, sp = look(z[f"dense_0_{k}"]), look(z[f"sparse_0_{k}"])
    panels = [("dense tables (the default), 128 samples, no Reconstructor", d, None), ("sparse pairs, the same random numbers", sp, None), ("sparse - dense", sp - d, 1), ("sparse - dense, ten times enlarged", 10 * (sp - d), 1)]
    if f"dense_1_{k}" in z:
        panels += [("dense in another process - dense, ten times enlarged (what two runs differ by)", 10 * (look(z[f"dense_1_{k}"]) - d), 1)]
    if f"exact_0_{k}" in z:
        panels += [("sparse - the control (dense tables, products in full float32), ten times enlarged", 10 * (sp - look(z[f"exact_0_{k}"])), 1)]
    if f"reference_{k}" in z:
        panels += [("dense - path traced (32,768 samples)", d - look(z[f"reference_{k}"]), 1), ("sparse - path traced", sp - look(z[f"reference_{k}"]), 1)]
    n = -(-len(panels) // 2)
    fig, axes = plt.subplots(n, 2, figsize=(17, 1.2 + 8.6 * n * d.shape[0] / d.shape[1]), gridspec_kw=dict(wspace=.02, hspace=.14))
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    for ax, (t, v, err) in zip(axes.ravel(), panels):
        h = ax.imshow(v if err is None else v.mean(2), interpolation="nearest", **({} if err is None else dict(cmap="RdBu_r", vmin=-SCALE, vmax=SCALE))); ax.set_title(t, loc="left", fontsize=11.5); ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.03, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours; one scale in all panels and all figures")
    f = f"0{i + 1}_{s}_dense_against_sparse_arrangement_{k}.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig)
    figs.append((f, f"{TITLE[s]}, arrangement {k} of the measured motion, {d.shape[1]} x {d.shape[0]}" + (f", shown with white at {white:.2f}" if white != 1 else "") + ". The patches are the same in all arms."))
# ---------------------------------------------------------------------------------------------------- the first form of the sparse update (before a006aca2): the defect that the control arm found, kept as evidence
first = [O / "frames_lr3_first_sparse_sparse_0.npz", O / "first/frames_lr3_dense_0.npz", O / "first/frames_lr3_exact_0.npz", O / "first/frames_lr3.json"]
if all(f.is_file() for f in first):
    src += first
    sp0, d0, x0 = (np.load(f) for f in first[:3])
    white = float(np.percentile(f64(d0["dense_0_0"]), 99.5)); look = lambda x: shown(f64(x) / white)
    rel = lambda x, y: float(np.linalg.norm(f64(x) - f64(y)) / np.linalg.norm(f64(y)))
    old_rows = {r["arm"]: r for r in json.loads(first[3].read_text())}
    summary["lr3_first_form"] = dict(sparse_dense={k: dict(relative_l2=rel(sp0[f"sparse_0_{k}"], d0[f"dense_0_{k}"]), largest=float(np.abs(f64(sp0[f"sparse_0_{k}"]) - f64(d0[f"dense_0_{k}"])).max())) for k in (0, 5, 9)},
                                     control_dense={k: dict(relative_l2=rel(x0[f"exact_0_{k}"], d0[f"dense_0_{k}"]), largest=float(np.abs(f64(x0[f"exact_0_{k}"]) - f64(d0[f"dense_0_{k}"])).max())) for k in (0, 5, 9)},
                                     rows={a: {q: r.get(q) for q in ("ms_4", "ms_1", "tokens_ms", "renewed")} | dict(peak_gib=r["peaks"]["images"]["allocated"], renewed_a_build=mean(r["renewed_a_build"])) for a, r in old_rows.items()})
    d, sp, x = look(d0["dense_0_0"]), look(sp0["sparse_0_0"]), look(x0["exact_0_0"])
    panels = [("the FIRST form of the sparse update - dense (launch of 20:40)", sp - d), ("the same, ten times enlarged", 10 * (sp - d)), ("the control of that launch - dense, ten times enlarged", 10 * (x - d))]
    fig, axes = plt.subplots(1, 3, figsize=(17, 1.6 + 5.7 * d.shape[0] / d.shape[1]), gridspec_kw=dict(wspace=.02))
    for ax, (t, v) in zip(axes, panels):
        h = ax.imshow(v.mean(2), interpolation="nearest", cmap="RdBu_r", vmin=-SCALE, vmax=SCALE); ax.set_title(t, loc="left", fontsize=10.5); ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.04, pad=.05, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours; the scale of all figures")
    f = f"0{len(figs) + 1}_lr3_first_form_of_the_sparse_update_against_dense.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig)
    e = summary["lr3_first_form"]
    figs.append((f, f"Living Room 3, arrangement 0: the defect of the first form of the sparse update, which the control arm told apart from the tensor cores' rounding (relative L2 {e['sparse_dense'][0]['relative_l2']:.1e} against "
                    f"{e['control_dense'][0]['relative_l2']:.1e} of the control). It is repaired (a006aca2): the figure of Living Room 3 above is of the form in force."))
if images:
    tb += ("<h2>The image: relative L2 of the difference (largest difference of a pixel, radiance), the same random numbers in every arm (128 samples, no Reconstructor)</h2>"
           + table(["", "sparse - dense", "dense - dense (two processes)", "sparse - sparse (two processes)", "sparse - control", "control - dense", "brightest pixel", "PSNR against path tracing, dB"], images))
verdict = ""
if summary.get("lr3", {}).get("gap_ms_4") and "fall_peak_through_edits_gib" in summary.get("bmw27_tables", {}):
    g4, g1, b = summary["lr3"]["gap_ms_4"], summary["lr3"]["gap_ms_1"], summary["bmw27_tables"]
    verdict = (f"<p><b>Against the rejection condition</b> (written down before the numbers; the worklog, section 2). R2: the frame of Living Room 3 is slower with the sparse form by {g4[0]:.2f} ms at 4 samples and by {g1[0]:.2f} at 1 "
               f"(two runs of an arm differ by {g4[1]:.2f} and {g1[1]:.2f}); the limit was 0.3 ms: met. R1: on BMW27 the peak falls by {b['fall_peak_through_edits_gib']:.3f} GiB with the car moving "
               f"({b['fall_peak_at_rest_gib']:.3f} at rest) and the tables are {b['dense_tables_gib']:.3f} GiB: by the letter met as well; what is short at rest is what the sparse form itself holds there "
               f"({summary['bmw27']['sparse_gib']:.3f} GiB; {b['sparse_gib']:.3f} with the car moved). "
               f"By the condition the form is not worth an option for its own sake and stays one for scenes that do not fit otherwise. With it BMW27 with its generator builds at rest, which it does not with the tables; "
               f"it still runs out of memory at the first edit. The default is unchanged.</p>")
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL178: sparse pair tables</title><style>{STYLE}</style></head><body><h1>WL178: the relation\'s pair tables held sparse, never built dense</h1>'
    f'<p>2027-01-02 and 01-03, local RTX 5080, code {a.commit}. With a generator the relation among the patches holds the share of every patch\'s directions that every other one fills in two tables of P x P numbers. '
    f'ClusterRelation(pairs="sparse") (in the renderer: clusters=dict(pairs="sparse")) holds the places that something fills alone, six bytes each, filled from the links without ever making a table; the default is unchanged. '
    f'Below: what that changes in memory, in the time of a frame and in the image. The control arm has the dense tables and makes the three products in full float32, as the sparse form does: what it differs by from the default is '
    f'the rounding of the tensor cores, not the storage. Numbers, conditions, the rejection condition and limits: {a.log}.</p>{verdict}{tb}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=a.log, commit=a.commit, date="2027-01-02 to 2027-01-03", machine="local RTX 5080", scenes=summary), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=a.log, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
