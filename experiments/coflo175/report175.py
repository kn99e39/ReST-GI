"""report175.py --out evaluation/175 --commit abc: worklog 175: the tables, the figures and the reviewer package of the reuse rule against an oracle and against all factors made anew. Reads what reuse.py
(reuse_SCENE.json), pictures.py (pictures_SCENE.json, .npz) and times.py (times_SCENE.json) wrote to results/coflo175 for the scenes that are there; CPU only. Prints the tables of the worklog (markdown) and writes
index.html, index.pdf, the figures, summary.json (every number) and manifest.json."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
LOG = "docs/worklogs/175_WORKLOG_THE_TOKEN_RULE_IS_FAR_FROM_AN_ORACLE_IN_E_AND_THE_IMAGE_HARDLY_SHOWS_IT.md"
TITLE = dict(lr3="Living Room 3 (7,152 patches)", pillars="Spaceship among pillars (8,228 patches)", floor="Spaceship among pillars, floor of 0.5 (8,228 patches)", dining="Dining Room (4,107 patches)")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); ap.add_argument("--log", default=LOG); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, figs, src, SCALE = Path("C:/Projects/ReST-GI/results/coflo175"), [], [], .03
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
med = lambda v: float(np.median(v)) if len(v) else float("nan")
pc = lambda v, n=3: f"{100 * v:.{n}f}"
TOL = ("0.025", "0.05", "0.1", "0.2", "0.4")
scenes = [s for s in ("lr3", "pillars", "floor", "dining") if (O / f"reuse_{s}.json").is_file()]
summary, html, md = dict(scenes={}), "", []


def both(head, rows):
    """A table for the package and the same in markdown for the worklog."""
    global html
    html += table(head, rows)
    md.extend(["", "| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |", *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)])


def title(text, level=2):
    global html
    html += f"<h{level}>{text}</h{level}>"; md.extend(["", "#" * (level + 1) + " " + text])


# ------------------------------------------------------------------------------------------------ the selective update of the learned factors: E
title("Selective update of the learned Global factors: E against all four factors made anew (same geometry, same source state)")
verdict = {}
for s in scenes:
    d = json.loads((O / f"reuse_{s}.json").read_text()); src.append(O / f"reuse_{s}.json"); E = d["edits"]; names = list(E)
    title(TITLE[s], 3)
    rows = []
    for t in TOL:
        q = lambda kind, key: med([E[n][kind][t][key] for n in names if kind in E[n] and key in E[n][kind][t]])
        pf = lambda v: "-" if v != v else pc(v)
        rows.append([t, f"{pc(q('rule', 'again'), 1)} ({pc(min(E[n]['rule'][t]['again'] for n in names), 1)} to {pc(max(E[n]['rule'][t]['again'] for n in names), 1)})", pc(q("rule", "again_moving"), 0), pc(q("rule", "again_standing"), 1),
                     pc(q("rule", "l2")), pf(q("rule", "field")), pf(q("oracle_field", "field")), pc(q("rule", "flux")), f"{pc(q('rule', 'median'))} / {pc(q('rule', 'ninth'), 2)}", pc(q("oracle", "l2")), pc(q("operator_abs", "l2")), pc(q("operator", "l2")), pc(q("random", "l2")), pc(q("all_four", "l2"))])
    both(["tolerance", "made again, % of the patches: median (least to most)", ".. of what moves, %", ".. of what stands, %", "rule: E off all anew, L2 %", "rule: L2 of the field (per area), %", "oracle of the field at the same number: L2 of the field, %", "flux %", "per patch: median / ninth decile, %",
          "oracle at the same number, L2 %", "oracle that knows no light (by the change of the patch's operator a P, absolute), L2 %", ".. by its relative change, L2 %", "random at the same number, L2 %", "rule with Q and P kept too (all four), L2 %"], rows)
    rows, gaps, diffs, blind, fgaps = [], [], [], [], []
    for n in names:
        e = E[n]; r, o = e["rule"]["0.1"], e["oracle"]["0.1"]; counted = 0 < r["again"] < 1 and r["l2"] > 0
        gap = 1 - o["l2"] / r["l2"] if r["l2"] > 0 else 0.
        fg = 1 - e["oracle_field"]["0.1"]["field"] / r["field"] if "oracle_field" in e and r.get("field", 0) > 0 else float("nan")
        if counted:
            gaps.append(gap); diffs.append(r["l2"] - o["l2"]); blind.append(1 - e["operator_abs"]["0.1"]["l2"] / r["l2"])
            if fg == fg: fgaps.append(fg)
        rows.append([n, f"{e['change']['median']:.4f} / {e['change']['moving']:.3f}", f"{pc(r['again'], 1)} ({e['renewed_by_KeptFactors']})", pc(r["l2"]), pc(o["l2"]), f"{100 * gap:.0f}" if counted else "-", f"{pc(r['field'])} / {pc(e['oracle_field']['0.1']['field'])} ({100 * fg:.0f})" if fg == fg else "-", pc(e["operator_abs"]["0.1"]["l2"]), pc(e["operator"]["0.1"]["l2"]), pc(e["random"]["0.1"]["l2"]),
                     f"{e['oracle_needs']['patches']} of {e['oracle_needs']['rule']}", pc(e["all_four"]["0.1"]["l2"]), pc(e["by_factor"]["c and a"]["l2"]), pc(e["by_factor"]["all four"]["l2"]), f"{e['rank']['whole']:.2f}"])
    both(["edit (making at rest)", "change: median of all / of what moves", "made again at 0.1, % (patches, by KeptFactors itself)", "rule 0.1, L2 %", "oracle, L2 %", "gap 1 - oracle / rule, %", "L2 of the field: rule / its oracle (gap), %", "oracle that knows no light (absolute change of a P), L2 %", ".. relative change, L2 %", "random, L2 %",
          "patches the oracle needs for the rule's L2", "all four kept, L2 %", "nothing made again (c, a of the rest pose), L2 %", "no update at all, L2 %", "rank agreement of the change with the true error"], rows)
    pairs = [(x, y) for x, y in d["pairs"] if x in E and y in E]; noise = [abs(E[x]["rule"]["0.1"]["l2"] - E[y]["rule"]["0.1"]["l2"]) / max((E[x]["rule"]["0.1"]["l2"] + E[y]["rule"]["0.1"]["l2"]) / 2, 1e-30) for x, y in pairs]
    both(["mirrored pair", "rule 0.1, L2 % (the two)", "apart, % of their mean"], [[f"{x} / {y}", f"{pc(E[x]['rule']['0.1']['l2'])} / {pc(E[y]['rule']['0.1']['l2'])}", f"{100 * v:.0f}"] for (x, y), v in zip(pairs, noise)])
    both(["one kind of factor of the rest pose kept on ALL patches, the others new: E off all anew, L2 %, median over the edits (largest)", *("c", "Q", "P", "a", "c and a", "Q and P", "all four")],
         [["", *(f"{pc(med([E[n]['by_factor'][k]['l2'] for n in names]))} ({pc(max(E[n]['by_factor'][k]['l2'] for n in names), 2)})" for k in ("c", "Q", "P", "a", "c and a", "Q and P", "all four"))]])
    v = verdict[s] = dict(edits=len(names), counted=len(gaps), gap_median=med(gaps), gap_largest=float(max(gaps)) if gaps else float("nan"), noise_of_two_placements=med(noise), pairs=len(pairs), difference_median=med(diffs),
                          two_makings=d["two_makings"]["l2"], gap_without_light_median=med(blind), gap_field_median=med(fgaps),
                          noise_field=med([abs(E[x]["rule"]["0.1"]["field"] - E[y]["rule"]["0.1"]["field"]) / max((E[x]["rule"]["0.1"]["field"] + E[y]["rule"]["0.1"]["field"]) / 2, 1e-30) for x, y in pairs if "field" in E[x]["rule"]["0.1"]]),
                          first=[E[n]["where"].get("first") for n in names], rank_median=med([E[n]["rank"]["whole"] for n in names]), rank_operator_median=med([E[n]["rank"]["operator"] for n in names]),
                          error_on_moved_median=med([E[n]["where"]["error_on_moving"] for n in names]), error_held_by_rule_median=med([E[n]["where"]["error_on_held_by_rule"] for n in names]),
                          in_10_patches_median=med([E[n]["where"]["in_10_patches"] for n in names]), oracle_picks_held_by_rule_median=med([E[n]["where"]["picks_that_the_rule_holds"] for n in names]), through_c=med([E[n]["through_c"] for n in names]), lean_check=float(max(E[n].get("lean_check", 0.) for n in names)),
                          needs_median=med([E[n]["oracle_needs"]["patches"] / max(E[n]["oracle_needs"]["rule"], 1) for n in names if E[n]["oracle_needs"]["rule"]]))
    v["R1"] = bool(v["gap_median"] > v["noise_of_two_placements"] and v["difference_median"] > v["two_makings"])
    summary["scenes"][s] = dict(reuse=d, verdict=v)
title("The first condition (R1): the oracle at the number of 0.1 against the rule", 3)
both(["scene", "edits (counted)", "gap 1 - oracle / rule at 0.1: median (largest), %", "noise of two placements (median over the mirrored pairs), %", "rule - oracle, L2 %, median", "two makings of all factors, L2 %",
      "patches the oracle needs for the rule's L2, share of the rule's number, median", "share of the oracle's measure through c", "met (gap above the noise, difference above two makings)",
      "beside the condition: gap of the oracle that knows no light, median, %", "beside the condition: gap in the L2 of the field (per area), median, %; its noise of two placements, %"],
     [[TITLE[s], f"{v['edits']} ({v['counted']})", f"{100 * v['gap_median']:.0f} ({100 * v['gap_largest']:.0f})", f"{100 * v['noise_of_two_placements']:.0f}", pc(v["difference_median"], 4), pc(v["two_makings"], 4), f"{v['needs_median']:.2f}",
       f"{v['through_c']:.3f}", "yes" if v["R1"] else "no", f"{100 * v['gap_without_light_median']:.0f}",
       f"{100 * v['gap_field_median']:.0f}; {100 * v['noise_field']:.0f}" if v["gap_field_median"] == v["gap_field_median"] else "-"] for s, v in verdict.items()])
title("Where the error of kept factors lies (medians over the edits of a scene)", 3)
both(["scene", "share of the true error (squared, each patch kept alone) on the patches of the moved thing", ".. on patches that the rule holds at 0.1", ".. in the 10 patches with most", "share of the oracle's patches that the rule holds",
      "rank agreement of the token's change with the true error", ".. with the change of the patch's operator (no light)"],
     [[TITLE[s], f"{v['error_on_moved_median']:.2f}", f"{v['error_held_by_rule_median']:.2f}", f"{v['in_10_patches_median']:.2f}", f"{v['oracle_picks_held_by_rule_median']:.2f}", f"{v['rank_median']:.2f}", f"{v['rank_operator_median']:.2f}"] for s, v in verdict.items()])
rows = []
for s, v in verdict.items():
    got = [f for f in v["first"] if f]
    if not got: continue
    names_ = sorted({f["surface"] for f in got}, key=lambda n: (-sum(f["surface"] == n for f in got), n)); top1 = [f for f in got if f["surface"] == names_[0]]
    rows.append([TITLE[s], f"{names_[0]} ({len(top1)} of {len(got)} edits)" + (f"; else {', '.join(names_[1:4])}" if len(names_) > 1 else ""), f"{100 * med([f['area_share'] for f in got]):.2f}", f"{100 * med([f['share_of_E_squared'] for f in got]):.1f}",
                 f"{100 * med([f['share_of_the_error'] for f in got]):.0f}", f"{med([f['change'] for f in got]):.3f}", f"{100 * med([f['own_relative'] for f in got]):.1f}", f"{sum(f['held_by_the_rule'] for f in got)} of {len(got)}", f"{sum(f['moves'] for f in got)} of {len(got)}"])
if rows:
    both(["the one patch whose kept factors leave most (medians over the edits)", "its surface", "its share of all area, %", "its share of E squared (as flux), %", "its share of the true error, %", "change of its token", "its own E off with a kept, %",
          "held by the rule at 0.1", "on the moved thing"], rows)
# the curve
fig, axes = plt.subplots(1, len(scenes), figsize=(6.2 * len(scenes), 5.2), squeeze=False)
for ax, s in zip(axes[0], scenes):
    E = summary["scenes"][s]["reuse"]["edits"]; shares = [k for k in next(iter(E.values()))["curve"] if 0 < float(k) < 1]; x = [100 * float(k) for k in shares]
    for kind, colour in (("rule", "#b2182b"), ("oracle", "#2166ac"), ("operator_abs", "#1b7837")):
        if kind not in next(iter(E.values()))["curve"][shares[0]]: continue
        for n in E: ax.plot(x, [100 * max(E[n]["curve"][k][kind], 1e-9) for k in shares], color=colour, lw=.6, alpha=.35)
        ax.plot(x, [100 * med([E[n]["curve"][k][kind] for n in E]) for k in shares], color=colour, lw=2.4, label=dict(rule="largest change of the token first (the rule)", oracle="oracle: largest true error of E first", operator_abs="oracle that knows no light: largest change of the patch's operator a P first")[kind] + ", median of the edits")
    ax.plot([100 * med([E[n]["rule"]["0.1"]["again"] for n in E])], [100 * med([E[n]["rule"]["0.1"]["l2"] for n in E])], "k*", ms=13, label="the rule at 0.1 (medians)")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("patches whose c and a are made again, %"); ax.set_ylabel("E off all four factors made anew, L2 %"); ax.set_title(TITLE[s], fontsize=10.5, loc="left"); ax.grid(alpha=.3, which="both")
handles, labels = axes[0][0].get_legend_handles_labels()                 # one legend under the panels: a legend in each panel ran over into its neighbour
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .02), ncol=2, fontsize=10, frameon=False)
f = "01_deviation_of_E_against_the_share_made_again.png"; fig.savefig(out / f, dpi=80, bbox_inches="tight"); plt.close(fig)
figs.append((f, "The deviation of E from all four factors made anew against the share of the patches whose c and a are made again, in the rule's order, in the oracle's and in that of an oracle that knows no light; thin lines: the single edits. Selective update of the learned factors; no time is in this figure."))

# ------------------------------------------------------------------------------------------------ images
ARMS = ["all anew", *(f"rule {t}" for t in ("0.025", "0.05", "0.1", "0.2", "0.4")), "oracle", "oracle without light", "random", "all four kept", "nothing again", "no update", "all anew, again", "all anew, other asking", "rule 0.1, other asking"]
LABEL = {"all anew": "all four factors made anew", "oracle": "oracle at the number of 0.1", "oracle without light": "oracle that knows no light (relative change of a P), at the number of 0.1", "random": "random at the number of 0.1", "all four kept": "rule 0.1 with Q and P kept too", "nothing again": "nothing made again (c, a of the rest pose)",
         "no update": "no update at all (all four of the rest pose)", "all anew, again": "all anew, composed once more", "all anew, other asking": "all anew, another asking (source state, camera)", "rule 0.1, other asking": "rule 0.1, another asking"}
R2 = {}
if any((O / f"pictures_{s}.json").is_file() for s in scenes):
    title("Selective update of the learned Global factors: the image (one source state for all arms, no camera noise, no Reconstructor)")
k = 2
for s in scenes:
    if not (O / f"pictures_{s}.json").is_file(): continue
    d, z = json.loads((O / f"pictures_{s}.json").read_text()), np.load(O / f"pictures_{s}.npz"); src += [O / f"pictures_{s}.json", O / f"pictures_{s}.npz"]; summary["scenes"][s]["pictures"] = d
    for name, row in d["edits"].items():
        title(f"{TITLE[s]}: {name}", 3); base, rule = row["all anew"]["against_path_tracing"], row["rule 0.1"]["against_path_tracing"]
        other = row.get("rule 0.1, other asking", {}).get("against_path_tracing"); noise = abs(other["l2"] - rule["l2"]) if other else float("nan"); noise_db = abs(other["psnr"] - rule["psnr"]) if other else float("nan")
        rows = []
        for arm in ARMS:
            if arm not in row: continue
            v = row[arm]; x, y = v["against_all_anew"], v["against_path_tracing"]
            rows.append([LABEL.get(arm, arm), v["again"], f"{pc(v['E_flat'])} / {pc(v['E_directed'])}", f"{x['l2']:.4f}", f"{x['psnr']:.1f}" if x["psnr"] < 200 else "same", f"{y['l2']:.3f}", f"{y['blocks']:.3f}", f"{y['psnr']:.3f}",
                         f"{y['l2'] - base['l2']:+.4f}", f"{y['psnr'] - base['psnr']:+.4f}", f"{y['l2'] - rule['l2']:+.4f}"])
        both(["arm", "patches made again", "E as the state holds it, off all anew: flat / with directions, %", "image off all anew: L2 %", "dB", "against path tracing: L2 %", "blocks of 8 x 8, %", "dB",
              "what reuse adds: L2 against path tracing less that of all anew, points", "dB", "L2 against path tracing less that of the rule at 0.1, points"], rows)
        halves = row.get("reference_halves"); md.append(""); note = (f"Two askings of the rule at 0.1 differ against path tracing by {noise:.4f} points of L2 and {noise_db:.4f} dB."
                                                                      + (f" The two halves of the path-traced reference differ by {halves['l2']:.2f} % (L2) and {halves['blocks']:.2f} % in blocks." if halves else ""))
        md.append(note); html += f"<p>{note}</p>"
        R2[f"{s} | {name}"] = dict(noise=noise, **{t: row[f"rule {t}"]["against_path_tracing"]["l2"] - rule["l2"] for t in TOL if f"rule {t}" in row})
        y, x = z[f"{name} | reference"].astype(np.float64), z[f"{name} | all anew"].astype(np.float64); g = lambda arm: show(z[f"{name} | {arm}"].astype(np.float64))
        panels = [("path traced", show(y), None), ("ours, all four factors made anew (256 samples, no Reconstructor)", show(x), None), ("all anew - path traced", show(x) - show(y), 1),
                  ("rule at 0.1 - all anew, ten times enlarged", 10 * (g("rule 0.1") - show(x)), 1), ("nothing made again - all anew, ten times enlarged", 10 * (g("nothing again") - show(x)), 1),
                  ("no update at all - all anew, ten times enlarged", 10 * (g("no update") - show(x)), 1)]
        H, W = y.shape[:2]; fig, axes = plt.subplots(3, 2, figsize=(17, 17 * 3 * H / (2 * W) + 1.6), gridspec_kw=dict(wspace=.02, hspace=.1))
        for ax, (n, v, e) in zip(axes.ravel(), panels):
            h = ax.imshow(v if e is None else v.mean(2), interpolation="nearest", **({} if e is None else dict(cmap="RdBu_r", vmin=-SCALE, vmax=SCALE))); ax.set_title(n, loc="left", fontsize=11.5); ax.set_xticks([]), ax.set_yticks([])
        fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.02, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours; one scale in all panels (the enlargement is in each title)")
        f = f"{k:02d}_{s}_{name.replace(' ', '_').replace('+', 'plus').replace('-', 'minus')}.png"; k += 1; fig.savefig(out / f, dpi=70, bbox_inches="tight"); plt.close(fig)
        figs.append((f, f"{TITLE[s]}, the making at rest, then the edit \"{name}\": the learned factors kept by the rule against all of them made anew, and against path tracing. No arm has other patches than another: the partition is the scene's."))

# ------------------------------------------------------------------------------------------------ runtime
timed = [s for s in scenes if (O / f"times_{s}.json").is_file()]
if timed: title("Runtime (not the selective update itself): what the tolerance costs in motion, the renderer as it is, no Reconstructor")
T2 = {}
for s in timed:
    d = json.loads((O / f"times_{s}.json").read_text()); src.append(O / f"times_{s}.json"); summary["scenes"][s]["times"] = d; title(TITLE[s], 3); arms = d["arms"]
    name = lambda t, i: ("0 (every changed patch again)" if t == 0 else "none ever again" if t > 1e6 else f"{t:g}") + (" (again)" if t == .1 and i else "")
    both(["tolerance", "frame at 4 samples, ms (mean; slowest)", "frame at 1 sample, ms", "build alone, ms", "generator step of the build, ms", "patches made again a frame, % (most)", "peak memory, GB"],
         [[name(r["tolerance"], i), f"{r['ms_4']:.2f} ({r['mean_4']:.2f}; {r['slowest_4']:.1f})", f"{r['ms_1']:.2f}", f"{r['build_ms']:.2f}", f"{r['steps'].get('generator', float('nan')):.2f}", f"{pc(r['again'], 2)} ({pc(r['again_most'], 1)})", f"{r['gb']:.1f}"]
          for i, r in enumerate(arms)])
    base = [r for r in arms if r["tolerance"] == .1]; n4 = abs(base[0]["ms_4"] - base[-1]["ms_4"]) if len(base) > 1 else float("nan"); n1 = abs(base[0]["ms_1"] - base[-1]["ms_1"]) if len(base) > 1 else float("nan")
    T2[s] = dict(noise_4=n4, noise_1=n1, base_4=base[0]["ms_4"], base_1=base[0]["ms_1"], **{f"{r['tolerance']:g}": r["ms_4"] - base[0]["ms_4"] for r in arms if r["tolerance"] != .1})
    note = f"Two measurements of 0.1 in this launch differ by {n4:.2f} ms at 4 samples and {n1:.2f} ms at 1."
    if "alone" in d:
        al = d["alone"]; note += " The factor step alone, at one pose, the device idle before and after (ms): " + ", ".join(f"{q.replace('_', ' ')} {v:.2f}" for q, v in al.items()) + "."
    md.extend(["", note]); html += f"<p>{note}</p>"
# ------------------------------------------------------------------------------------------------ the second condition
if R2 or T2:
    title("The second condition (R2): another tolerance with an image that path tracing does not tell apart, at a lower frame time")
    if R2:
        both(["scene, edit", "two askings of 0.1 differ by, points of L2 against path tracing", *(f"{t}: L2 against path tracing less that of 0.1, points" for t in TOL if t != "0.1")],
             [[n, f"{v['noise']:.4f}", *(f"{v[t]:+.4f}" + (" (within)" if abs(v[t]) <= v["noise"] else " (apart)") for t in TOL if t != "0.1" and t in v)] for n, v in R2.items()])
    if T2:
        both(["scene", "frame at 0.1, 4 samples, ms", "two measurements of 0.1 differ by, ms", *(f"{t}: frame less that of 0.1, ms" for t in ("0.025", "0.05", "0.2", "0.4", "0", "1e+09"))],
             [[TITLE[s], f"{v['base_4']:.2f}", f"{v['noise_4']:.2f}", *(f"{v[t]:+.2f}" if t in v else "-" for t in ("0.025", "0.05", "0.2", "0.4", "0", "1e+09"))] for s, v in T2.items()])
    met = {}
    for t in ("0.025", "0.05", "0.2", "0.4"):
        same = all(abs(v[t]) <= v["noise"] for v in R2.values() if t in v) and bool(R2)
        faster = any(v.get(t, 0.) < -v["noise_4"] for v in T2.values()); slower = any(v.get(t, 0.) > v["noise_4"] for v in T2.values())
        met[t] = dict(not_told_apart=same, faster_somewhere=faster, slower_somewhere=slower, met=bool(same and faster and not slower))
    both(["tolerance", "image not told apart in every edit with a reference", "faster than 0.1 by more than its noise in a scene", "slower in another", "condition met"],
         [[t, *("yes" if v[q] else "no" for q in ("not_told_apart", "faster_somewhere", "slower_somewhere", "met"))] for t, v in met.items()])
    summary["R2"] = dict(images=R2, times=T2, by_tolerance=met)
summary["R1"] = verdict
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL175: the reuse rule against an oracle</title><style>{STYLE}</style></head><body><h1>WL175: the reuse rule at 0.1 against an oracle and against all factors made anew</h1>'
    f'<p>2027-01-02, local RTX 5080, canonical code {a.commit}; nothing of coflo/ is changed. After an edit the renderer keeps the learned factors c and a of a patch whose token (and frame) is within 0.1 of the one they were made from, and makes Q and P anew on every patch. '
    f'Here that rule is measured against all four factors made anew at the same geometry and the same source state, so that no tracing noise enters; against an oracle and a random choice at the same number of patches; with other tolerances; '
    f'and in the image, against path tracing. The tables of the selective update of the learned factors and those of the runtime are kept apart. Scenes: {", ".join(TITLE[s] for s in scenes)}. BMW27 was not run: it does not fit the card with its generator. '
    f'Numbers, conditions and limits: {a.log}.</p>{html}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=a.log, commit=a.commit, date="2027-01-02", machine="local RTX 5080", **summary), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
(out / "manifest.json").write_text(json.dumps(dict(worklog=a.log, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("\n".join(md)); print("OK")
