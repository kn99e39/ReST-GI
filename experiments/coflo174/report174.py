"""report174.py --out evaluation/174 --commit abc: worklog 174: the figures and the reviewer package: the sixteen fixed samples of the relation against finer sets. Reads results/coflo174 (arms_*.npz, table_*.json,
regions_*.npy, times_*.json, reference_*.npz, the logs of the tests and of the room)."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import shown                                              # noqa: E402
LOG = "docs/worklogs/174_WORKLOG_SIXTEEN_SEGMENTS_OF_A_LINK_HOLD_AGAINST_256_SIXTEEN_RAYS_OF_A_BIN_ARE_0_03_POINTS_BEHIND_IN_LR3.md"
STATES = (("lr3", "rest", "LR3 at rest"), ("lr3", "sofa", "LR3, the sofa 40 cm further back"), ("pillars", "0", "Spaceship among pillars, frame 0"), ("pillars", "16", "Spaceship among pillars, frame 16"))
NAME = {"16,16": "16 segments, 16 rays (the default)", "16,16,s1": "the default, seed 1 of renderer and camera", "16,16,r1": "the default, seed 1 of the renderer alone", "64,16": "64 segments", "256,16": "256 segments", "16,64": "64 rays a bin", "16,256": "256 rays a bin",
        "256,256": "256 segments and 256 rays", "256,16,p": "256 segments only for links that 16 see in part"}
REGION = dict(whole="all pixels that show a patch", half="at least half through links seen in part", tenth="the tenth most through links seen in part", narrow="(beside the rule) the tenth most through narrow ways",
              unseen="(beside the rule) the tenth most through links that 16 do not see")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); ap.add_argument("--date", required=True); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, figs, src, SCALE, summary, tb = Path("C:/Projects/ReST-GI/results/coflo174"), [], [], .03, {}, ""
f64 = lambda v: v.astype(np.float64)
for i, (scene, state, title) in enumerate(STATES):
    files = sorted(O.glob(f"arms_{scene}_{state}*.npz")); t = O / f"table_{scene}_{state}.json"
    if not files or not t.is_file(): continue
    z = {}; [z.update(dict(np.load(f))) for f in files]; T = json.loads(t.read_text()); src += [*files, t]; summary[f"{scene}_{state}"] = {k: v for k, v in T.items() if k != "rows"}; summary[f"{scene}_{state}"]["arms_rows"] = T["rows"]
    if scene == "lr3":
        r = O / f"reference_{state}.npz"; y = f64(np.load(r)["halves"]).mean(0); src.append(r)
    else:
        y = f64(np.load(f"C:/Projects/NRC_Scenes/Scenes/runs/reference_pillars_{state}.npz")[f"frame_{state}"])
    x = f64(z["16,16_image"]); have = lambda k: f"{k}_image" in z; d = lambda k: shown(f64(z[f"{k}_image"])) - shown(x)
    panels = [(f"path traced ({' + '.join(str(n) for n in T['samples_of_reference'])} samples a pixel)", shown(y), None), ("ours, every order composed, 256 samples: 16 segments a link, 16 rays a bin (the default)", shown(x), None),
              ("the default - path traced", shown(x) - shown(y), 1)]
    panels += [(f"{NAME[k]} - the default, ten times enlarged", 10 * d(k), 1) for k in ("256,16", "16,256") if have(k)]
    if have("16,256"): panels.append((f"{NAME['16,256']} - the default, as it is (not enlarged)", d("16,256"), 1))
    fig, axes = plt.subplots(3, 2, figsize=(17, 15.5), gridspec_kw=dict(wspace=.02, hspace=.1))
    for ax, (n, v, e) in zip(axes.ravel(), panels):
        h = ax.imshow(v if e is None else v.mean(2), interpolation="nearest", **({} if e is None else dict(cmap="RdBu_r", vmin=-SCALE, vmax=SCALE))); ax.set_title(n, loc="left", fontsize=11.5); ax.set_xticks([]), ax.set_yticks([])
    for ax in axes.ravel()[len(panels):]: ax.axis("off")
    fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.02, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours; one scale in all panels")
    f = f"0{i + 1}_{scene}_{state}_images.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig); figs.append((f, f"{title}, 640 x 360: path tracing, the default, and what the finer sets change."))
    # the regions and the links
    g = O / f"regions_{scene}_{state}.npy"; L = T["rows"].get("256,16", {}).get("links")
    if g.is_file() and L:
        src.append(g); share, half, tenth, narrow, unseen = np.load(g)
        fig, axes = plt.subplots(2, 2, figsize=(17, 10.5), gridspec_kw=dict(wspace=.08, hspace=.18))
        h = axes[0, 0].imshow(np.where(share < 0, np.nan, share), vmin=0, vmax=1, cmap="viridis", interpolation="nearest"); axes[0, 0].set_title("share of a patch's far directions filled through links seen in part (256 segments)", loc="left", fontsize=10.5)
        fig.colorbar(h, ax=axes[0, 0], fraction=.025, pad=.01)
        axes[0, 1].imshow(half + narrow + 2 * unseen, vmin=0, vmax=4, cmap="magma", interpolation="nearest")
        axes[0, 1].set_title(f"regions: at least half through links seen in part ({int(half.sum()):,} pixels); brighter: most through narrow ways ({int(narrow.sum()):,}), through links that 16 do not see ({int(unseen.sum()):,})", loc="left", fontsize=8.5)
        for ax in axes[0]: ax.set_xticks([]), ax.set_yticks([])
        k = np.arange(17); w = .4
        axes[1, 0].bar(k - w / 2, np.array(L["seen_16"]["histogram"]) / L["links"], w, label="by the first 16 segments (what the default reads)", color="#4477aa")
        axes[1, 0].bar(k + w / 2, np.array(L["seen_256"]["histogram"]) / L["links"], w, label="by all 256 segments", color="#ee6677")
        axes[1, 0].set_yscale("log"); axes[1, 0].set_xticks(k); axes[1, 0].set_xticklabels([f"{j}/16" for j in k], fontsize=8); axes[1, 0].set_xlabel("visible share of a link (256 segments: from this sixteenth up to the next)"); axes[1, 0].set_ylabel("share of the links")
        axes[1, 0].legend(frameon=False); axes[1, 0].set_title(f"how much of a link is seen: {L['links']:,} links of the relation with 256 segments", loc="left", fontsize=10.5)
        f16, f256 = f64(z["256,16_lit_16"]), f64(z["256,16_lit_256"]); ok = f256 > 1e-9 * f256.max()
        axes[1, 1].hist(100 * (f16[ok] / f256[ok] - 1), bins=np.linspace(-30, 30, 121), color="#4477aa"); axes[1, 1].set_yscale("log"); axes[1, 1].set_xlabel("far light of a patch by 16 segments against 256, % (by the light on the senders; beyond 30 % not shown)"); axes[1, 1].set_ylabel("patches")
        axes[1, 1].set_title("what the sixteen segments make of the far light of each patch", loc="left", fontsize=10.5)
        f = f"0{i + 1}_{scene}_{state}_links_and_regions.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig); figs.append((f, f"{title}: where light comes through links seen in part, and how the 16 and the 256 segments read the links."))
    # tables
    arms = [k for k in NAME if k in T["against_path_tracing"]]; regions = list(T["regions"])
    tb += f"<h2>{title}</h2><p>{T['regions']['whole']:,} of {T['pixels']:,} pixels show a patch" + "".join(f"; {REGION[k]}: {T['regions'][k]:,}" for k in regions if k != "whole") + ".</p>"
    tb += table(["against path tracing: blocks of 8 x 8, % / pixels, % / light, %", *(REGION[k] for k in regions)], [[NAME[k], *(f"{v['blocks']:.3f} / {v['pixels']:.2f} / {v['light']:+.2f}" for v in (T["against_path_tracing"][k][q] for q in regions))] for k in arms])
    tb += table(["gain over the default (blocks, percentage points; above zero: nearer to path tracing) / noise of the stated rule / noise of the state alone / verdict by the stated rule", *(REGION[k] for k in regions)],
                [[NAME[k], *(f"{v['gain']:+.4f} / {v['noise']:.4f} / {'-' if v['noise_of_state'] is None else format(max(v['noise_of_state'], v['noise_of_reference']), '.4f')} / {'nearer' if v['nearer'] else 'not nearer'}" for v in (T["gain"][k][q] for q in regions))]
                 for k in arms if k in T["gain"]])
    tb += table(["against the default, our own arms: blocks, % / pixels, % / largest block of the shown pictures (0 to 1)", *(REGION[k] for k in regions), "incident light of the patches: sum, % / L2, %"],
                [[NAME[k], *(f"{v['blocks']:.3f} / {v['pixels']:.3f} / {v['largest']:.4f}" for v in (T["among_arms"][k]["16,16"][q] for q in regions)), f"{T['incident'][k]['sum']:+.3f} / {T['incident'][k]['l2']:.3f}"] for k in arms if k != "16,16"])
    if L:
        whole, lit = L["seen_256"]["filled"], L["seen_256"]["lit"]; pc = lambda v: f"{100 * v:.3f}"
        tb += table(["the links of the relation with 256 segments, by the sets within it", "not seen", "seen in part", "seen whole", "directions filled against 256, %", "the same by the light on the senders, %"],
                    [[f"first {n} segments", *(f"{L[f'seen_{n}'][q]:,} ({100 * L[f'seen_{n}'][q] / L['links']:.2f} %)" for q in ("none", "part", "whole")), f"{100 * (L[f'seen_{n}']['filled'] / whole - 1):+.3f}", f"{100 * (L[f'seen_{n}']['lit'] / lit - 1):+.3f}"] for n in (16, 64, 256)])
        kinds = dict(unseen_by_16="all 16 stopped, a way open by 256", part="seen in part by 256", narrow="visible share of at most 1/16 by 256", narrow_unseen_by_16="of these: all 16 stopped", whole_by_16_not_fine="all 16 pass, not all 256",
                     part_by_16="seen in part by 16")
        tb += table(["kinds of links", "links", "% of the links", "% of the directions filled", "% by the light on the senders"], [[n, f"{L[k]['links']:,}", pc(L[k]["links"] / L["links"]), pc(L[k]["filled"] / whole), pc(L[k]["lit"] / lit)] for k, n in kinds.items()]
                    + [["the rule 'the rest only for links that 16 see in part', against all 256", "", "", f"{100 * (L['partial_rule']['filled'] / whole - 1):+.4f}", f"{100 * (L['partial_rule']['lit'] / lit - 1):+.4f}"]])
times = {}
LAUNCH = {"lr3": "11.9 GB of the device allowed", "lr3_b": "13.5 GB allowed", "pillars": "11.9 GB of the device allowed"}
for s in ("lr3", "pillars"):                                             # (every row of every launch: times_S.json, times_S_b.json (more device memory allowed); an arm asked twice in a launch says so)
    d = []
    for key in (s, s + "_b"):
        p = O / f"times_{key}.json"
        if not p.is_file(): continue
        src.append(p); seen = {}
        for r in json.loads(p.read_text()):
            seen[r["arm"]] = seen.get(r["arm"], 0) + 1; d.append(dict(r, launch=LAUNCH.get(key, key) + (", asked again at the end" if seen[r["arm"]] > 1 else ""), file=p.name))
    if d: times[s] = d
summary["times"] = times
for s, rows in times.items():
    tb += f"<h2>What a frame costs: {'LR3, the sofa moving' if s == 'lr3' else 'Spaceship among pillars, the measured motion'} (with the scene's generator, no Reconstructor; state build and image, medians of 40 frames)</h2>" + table(
        ["segments, rays (the launch)", "frame at 4 samples, ms", "frame at 1 sample, ms", "of it the step update, ms", "peak device memory, GB", "the relation with bits and segment ends, GB", "links", "entries"],
        [[f"{NAME.get(r['arm'], r['arm'])} ({r['launch']})", f"{r['ms_4']:.1f}", f"{r['ms_1']:.1f}", f"{r['steps_4'].get('update', 0.):.1f}", f"{r['gb']:.2f}", f"{r['relation_gb'] + r['masks_gb'] + r['spots_gb']:.2f}", f"{r['stats']['links']:,}", f"{r['stats']['entries']:,}"] if r.get("fits")
         else [f"{NAME.get(r['arm'], r['arm'])} ({r['launch']})", "does not fit", "", "", "", "", "", ""] for r in rows])
for n in ("room_before.log", "room_now.log", "room_final.log", "tests_samples.log", "tests_cluster_relation.log", "tests_others.log", "tests_first_hit.log", "tests_links.log"):
    if (O / n).is_file(): src.append(O / n); summary[n] = (O / n).read_text(encoding="utf8", errors="replace").splitlines()[-40:]
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL174: sixteen fixed samples</title><style>{STYLE}</style></head><body><h1>WL174: the sixteen fixed samples of the relation against finer sets</h1>'
    f'<p>{a.date}, local RTX 5080, code {a.commit} (a worktree on Canonical CoFLO eba26ba3). A link is tested by 16 segments and a direction bin by 16 rays, without a random number. Here both numbers are arguments '
    f'(ClusterRelation(segments=, rays=)); the finer sets hold the sixteen. Every order is composed (16), so no generator is in the images; 256 samples, no Reconstructor; every arm is built anew at the state. The arms share every random number '
    f'but for the arm with seed 1. No arm has other patches than the default: there is no other partition to show. Numbers, conditions and limits: {LOG}.</p>{tb}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
RULE = ("'16 is a visible defect' is rejected when the finer arm is not nearer to path tracing than 16 by more than the camera's noise-free seeds differ, in the whole image and in the regions lit through gaps "
        "(results/coflo174/PROGRESS.md, 19:36 on 2027-01-02, before the first number). Verdict by it: each cell of states[..].gain[arm][region].nearer; the worklog's section 9 reads them: mixed")
if (O / "tables.md").is_file(): src.append(O / "tables.md"); summary["tables.md"] = (O / "tables.md").read_text(encoding="utf8").splitlines()
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date=a.date, machine="local RTX 5080", rejection_condition=RULE, states=summary), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
