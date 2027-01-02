"""worklog_tables.py: worklog 171, on the host alone: the tables of the worklog as Markdown, from results/coflo171/tables.json (tables.py) -> results/coflo171/worklog_tables.md, and the same by name in worklog_tables.json
(the worklog's tables are these, put in by name). Nothing is measured here."""
import json
import numpy as np
O = "C:/Projects/ReST-GI/results/coflo171/"; T = json.load(open(O + "tables.json")); out = []
TITLE = dict(lr3="LR3", pillars="Spaceship among pillars", dining="Dining Room")
NAME = dict(present="present rule (mean, by area, price 4e-5)", seed1="present rule, seed 1", seed2="present rule, seed 2", q95="0.95 quantile, equal floats", worst="worst direction, equal floats", noarea="mean without the area, equal floats",
            armrest="present rule, the armrest holds every direction", half="present rule at price 2e-5", all="every direction on every patch")
CHOICE = {"mean": "mean (the present rule, price 4e-5)", "mean by budget": "mean, by a budget of its own floats", "q95": "0.95 quantile", "worst": "worst direction", "noarea": "mean without the area", "q95 noarea": "0.95 quantile without the area",
          "worst noarea": "worst direction without the area", "price 2e-5": "mean at price 2e-5 (not equal floats)", "every direction": "every direction (not equal floats)"}
SIDE = ["the armrest", "the armrest's patches that hold the flux alone now", "the box of worklog 158A"]


named = {}


def table(head, rows, name):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(c) for c in r) + " |" for r in rows)]
    named[name] = "\n".join(lines); out.extend(lines); out.append("")


out.append("### Forms (no ray)\n")
rows = []
for s, S in T.items():
    F = S["forms"]; tq, tw = (np.array([f[k] for f in F.values()]) for k in ("tau_q95", "tau_worst"))
    lobed = [r for f in F.values() for r in f["forms"] if r["numbers"] > 1]; flux = [f["forms"][0] for f in F.values()]
    kind = lambda k, q: np.median([(r["worst"] if q == "worst" else r["q95"]) / r["mean"] for r in lobed if r["kind"].startswith(k)])
    ring = np.bincount([r["worst_ring"] for f in F.values() for r in f["forms"]], minlength=4)
    rows.append([TITLE[s], len(F), sum(len(f["forms"]) for f in F.values()), f"{sum(f['same_kept']['q95'] for f in F.values())} / {sum(f['same_kept']['worst'] for f in F.values())}", f"{tq.min():.2f} / {np.median(tq):.2f} / {tq.max():.2f}", f"{tw.min():.2f} / {np.median(tw):.2f} / {tw.max():.2f}",
                 f"{np.median([r['q95'] / r['mean'] for r in flux]):.2f} / {np.median([r['worst'] / r['mean'] for r in flux]):.2f}", f"{kind('singular', 'q95'):.2f} / {kind('singular', 'worst'):.2f}", f"{kind('bin by bin', 'q95'):.2f} / {kind('bin by bin', 'worst'):.2f}", f"{ring[0]} of {ring.sum()}"])
table(["scene", "responses that are not diffuse", "forms made of them", "responses whose kept forms are the mean's: by the quantile / by the worst direction", "Kendall's tau of the forms' order, mean against quantile: least / median / largest", "mean against worst direction",
       "flux alone: quantile over mean / worst over mean, medians", "forms by singular directions: the same", "forms bin by bin: the same", "forms whose worst node lies in the grazing ring (cosine below 0.25)"], rows, "forms_summary")
for s, S in T.items():
    table([f"{TITLE[s]}: response (mean albedo)", "numbers of the whole response", "forms kept by the mean (numbers)", "by the 0.95 quantile", "by the worst direction"],
          [[f"{g} ({f['albedo']:.2f})", f["whole"], ", ".join(map(str, f["kept"]["mean"])), ", ".join(map(str, f["kept"]["q95"])), ", ".join(map(str, f["kept"]["worst"]))] for g, f in S["forms"].items()], "forms_" + s)

out.append("### Choice at equal floats (no ray)\n")
for s, S in T.items():
    out.append(f"{TITLE[s]}: {S['patches']:,} patches, {S['chain']:,} on chain surfaces (flux alone whatever the rule), {S['patches_that_choose']:,} choose among forms, {S['small']:,} of these below 0.25 of the nominal area; the present rule holds {S['held']:,} floats.\n")
    table(["the forms by", "floats held", "to the present rule", "price found", "steps dealt after it", "patches with other numbers than now (more / fewer)", "gain directions / lose them", f"small patches with directions (of {S['small']:,})",
           f"other patches with directions (of {S['patches_that_choose'] - S['small']:,})", "numbers on the small / on the others"],
          [[CHOICE[a], f"{c['held']:,}", f"{c['to_present']:+,}", "-" if not c.get("budgeted") else f"{c['budgeted']['price']:.3g}", "-" if not c.get("budgeted") else c["budgeted"]["dealt"], f"{c['other']:,} ({c['more']:,} / {c['fewer']:,})",
            f"{c['gained_directions']:,} / {c['lost_directions']:,}", f"{c['small_with_directions']:,}", f"{c['large_with_directions']:,}", f"{c['numbers_on_small']:,} / {c['numbers_on_large']:,}"] for a, c in S["choice"].items() if "held" in c], "choice_" + s)

out.append("### Images against path tracing, frame times, memory\n")
for s, S in T.items():
    I = S.get("images")
    if not I: continue
    regs = ["whole image", "small patches that choose", "patches that choose", "patches that do not choose"]; px = next(iter(I.values()))["pixels"]; lr = s == "lr3"
    cell = lambda e, n: f"{e['mean'][n]['l2']:.3f}" + (f" ({e['mean'][n]['l2_without_noise']:.3f})" if lr else "")
    rows = [[NAME[l], f"{e['held']:,}", *(cell(e, n) for n in regs), f"{e['mean']['whole image']['blocks']:.3f}", f"{e['mean']['whole image']['db']:.3f}", f"{e['ms_4']:.2f}", f"{e['ms_1']:.2f}", f"{e['build_ms']:.2f}", f"{e['gb']:.2f}"] for l, e in I.items() if l in NAME]
    if "seeds" in S:
        rows.append(["**seeds 0, 1, 2 of the present rule differ by**", "", *(f"{S['seeds'][n]['l2']:.4f}" + (f" ({S['seeds'][n]['l2_without_noise']:.4f})" if lr else "") for n in regs), f"{S['seeds']['whole image']['blocks']:.3f}", f"{S['seeds']['whole image']['db']:.3f}",
                     f"{S['seeds_times']['ms_4']:.2f}", f"{S['seeds_times']['ms_1']:.2f}", f"{S['seeds_times']['build_ms']:.2f}", f"{S['seeds_times']['gb']:.2f}"])
    table([f"{TITLE[s]}: relative L2 % against path tracing, mean of the frames {S['frames']}" + (" (in brackets: without the reference's noise)" if lr else ""), "floats held", *(f"{n} ({px[n]:,} px)" for n in regs), "blocks of 8 x 8, %", "PSNR, dB",
           "frame at 4 samples, ms", "at 1 sample, ms", "build, ms", "torch peak, GB"], rows, "images_" + s)
    if "verdict" in S:
        table([f"{TITLE[s]}: the present rule less the arm, L2 points (+: the arm is nearer to path tracing); against what seeds differ by", *regs],
              [[NAME[l], *(f"{v[n]['gain']:+.4f} against {v[n]['seeds']:.4f}: {'NEARER' if v[n]['nearer'] else 'no'}" for n in regs)] for l, v in S["verdict"].items() if l in NAME], "verdict_" + s)
        table([f"{TITLE[s]}: among our own, relative L2 % of an arm's image to the present rule's at seed 0", *regs], [[NAME[l], *(f"{v[n]:.3f}" for n in regs)] for l, v in S["among_our_own"].items() if l in NAME], "own_" + s)
    if S.get("paired"):
        table([f"{TITLE[s]}, beside the condition: the present rule less the arm on the same random numbers, seeds 0; 1; 2 (L2 points, + nearer)", *regs, "frame at 4 samples, arm less present, ms", "at 1 sample", "build", "the arm's image to the present rule's at the same seed, L2 % of the whole image"],
              [[NAME[l], *("; ".join(f"{g:+.4f}" for g in v[n]["gains"]) + (" (one sign)" if v[n]["one_sign"] else "") for n in regs), *("; ".join(f"{g:+.2f}" for g in v["times"][q]) for q in ("ms_4", "ms_1", "build_ms")), "; ".join(f"{g:.4f}" for g in v["distance"])] for l, v in S["paired"].items()], "paired_" + s)

S = T.get("lr3", {})
if "images" in S:
    out.append("### LR3, the armrest\n"); I = S["images"]; at = lambda k: "at rest" if k < 0 else "the sofa 12 cm from its place"
    for k in S["frames"]:
        px = next(iter(I.values()))["regions"][str(k)]
        rows = [[NAME[l], f"{e['held']:,}", *(f"{e['regions'][str(k)][n]['light']:+.2f}; {e['regions'][str(k)][n]['l2']:.3f} ({e['regions'][str(k)][n]['l2_without_noise']:.3f})" for n in SIDE)] for l, e in I.items() if l in NAME]
        if "seeds_by_frame" in S: rows.append(["**seeds 0, 1, 2 differ by**", "", *(f"{S['seeds_by_frame'][str(k)][n]['light']:.2f}; {S['seeds_by_frame'][str(k)][n]['l2']:.3f} ({S['seeds_by_frame'][str(k)][n]['l2_without_noise']:.3f})" for n in SIDE)])
        table([f"with the generator, {at(k)}, against path tracing: light %; L2 % (without the reference's noise)", "floats held", *(f"{n} ({px[n]['pixels']:,} px)" for n in SIDE)], rows, f"armrest_generator_{k}")
    G = S.get("without_generator", {}); regs = ["whole image", "small patches that choose", *SIDE]
    for k in S["frames"] if G else ():
        rows = [[NAME[l], f"{e['held']:,}", *(f"{e['regions'][str(k)][n]['light']:+.2f}; {e['regions'][str(k)][n]['l2']:.2f} ({e['regions'][str(k)][n]['l2_without_noise']:.2f})" for n in regs)] for l, e in G.items()]
        if "without_generator_seeds" in S:
            rows.append(["**two seeds of the present rule differ by**", "", *(f"{S['without_generator_seeds'][str(k)][n]['light']:.2f}; {S['without_generator_seeds'][str(k)][n]['l2']:.2f} ({S['without_generator_seeds'][str(k)][n]['l2_without_noise']:.2f})" for n in regs)])
        table([f"WITHOUT the generator, {at(k)}: the state's light against the light scattered twice, path traced: light %; L2 % (without the reference's noise)", "floats held", *regs], rows, f"armrest_no_generator_{k}")
    out.append(f"The two halves of the path-traced references differ by (L2): all light {', '.join(f'{v:.2f} %' for v in S['reference_halves'].values())}; the light scattered twice {', '.join(f'{v:.2f} %' for v in S['twice_halves'].values())} (frames {S['frames']}).\n")
open(O + "worklog_tables.md", "w", encoding="utf-8", newline="\n").write("\n".join(out)); json.dump(named, open(O + "worklog_tables.json", "w"), indent=1); print(len(out), "lines;", len(named), "tables:", ", ".join(named))
