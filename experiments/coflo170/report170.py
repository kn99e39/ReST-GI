"""report170.py --out evaluation/170 --commit abc: worklog 170: the figures and the reviewer package: the forms of the states by a price and by a budget. Reads results/coflo170 (arms.py: dining.json, lr3.json, pillars.json and
their .npz; bmw.py: bmw.json; relation.py: relation.json; the logs of the tests). No GPU."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156")]
from report156 import STYLE, held_figure, plt, print_pdf, table         # noqa: E402
LOG = "docs/worklogs/170_WORKLOG_A_BUDGET_OF_FLOATS_FINDS_THE_PRICE_BUT_THE_PEAK_MEMORY_DOES_NOT_FOLLOW_THE_FLOATS_ACROSS_SCENES.md"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); ap.add_argument("--log", default=LOG); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, figs, src, SCALE = Path("C:/Projects/ReST-GI/results/coflo170"), [], [], .03
TITLE = dict(dining="Dining Room (4,107 patches, 512 x 512)", pillars="Spaceship among pillars (8,228 patches, 640 x 360)", lr3="Living Room 3 (7,152 patches, 640 x 360)")
COLOUR = dict(dining="#257de0", lr3="#f47230", pillars="#00b894")       # three categorical slots (all pairs told apart)
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
blocks = lambda v: v[:v.shape[0] // 8 * 8, :v.shape[1] // 8 * 8].reshape(v.shape[0] // 8, 8, v.shape[1] // 8, 8, 3).mean((1, 3))
tag = lambda arm: arm.replace("=", "_").replace(",", "_").replace("@", "at")
kind = lambda r: 0 if not r.get("budgeted") else 2 if r["budgeted"]["holds"] == 0 else 1
KINDS = ((0, "o", "by a price"), (1, "s", "by a budget"), (2, "D", "by a budget, holds=0"))       # filled: a price; hollow: a budget
R = {s: [r for r in json.loads((O / f"{s}.json").read_text()) if r.get("fits")] for s in TITLE if (O / f"{s}.json").exists()}; src += [O / f"{s}.json" for s in R]
MEM = {s: [r for r in json.loads((O / f"{s}_mem.json").read_text()) if r.get("fits")] if (O / f"{s}_mem.json").exists() else R[s] for s in R}; src += [O / f"{s}_mem.json" for s in R if (O / f"{s}_mem.json").exists()]      # the launches whose memory is clean


def name(r):
    s, b = r["settings"], r.get("budgeted")
    text = f"budget of {b['budget'] / 1e6:.2f} M floats" + (", the memory alone (holds=0)" if b["holds"] == 0 else "") if b else f"price {s.get('price', 4e-5):g}"
    return text + (f", seed {s['seed']}" if s.get("seed") else "") + (", once more" if "again" in r["arm"] else "")


def short(r):
    b = r.get("budgeted"); return (f"budget {b['budget'] / 1e6:.2f} M" + (", holds=0" if b["holds"] == 0 else "")) if b else f"price {r['settings'].get('price', 4e-5):g}"


def npz(s, r):
    p = O / f"{s}_{tag(r['arm'])}.npz"; src.append(p); return np.load(p)


def twin(s, r):
    """The arm by a price that holds the same floats, with the same seed, if there is one; else the arm of the default price."""
    same = [q for q in R[s] if "budgeted" not in q and "again" not in q["arm"] and q["settings"].get("seed", 0) == r["settings"].get("seed", 0)]
    near = min(same, key=lambda q: abs(q["held"] - r["held"]), default=None)                        # (a budget may leave some floats: within a hundredth)
    return near if near is not None and abs(near["held"] - r["held"]) <= .01 * r["held"] else next((q for q in same if q["settings"].get("price") == 4e-5), None)


tb, summary = "", {}
for s, rows in R.items():
    have = "error" in rows[0]; cells = []; summary[s] = []
    for r in rows:
        b, t, e = r.get("budgeted"), twin(s, r), dict(r)
        if have and t is not None and t is not r:
            x, y = npz(s, r), npz(s, t); ks = [k for k in x.files if k.startswith("image_")]
            e["against_price_arm"] = dict(arm=t["arm"], blocks=float(np.mean([100 * np.linalg.norm(blocks(x[k].astype(np.float64)) - blocks(y[k].astype(np.float64))) / np.linalg.norm(blocks(y[k].astype(np.float64))) for k in ks])),
                                          db=float(np.mean([-10 * np.log10(((show(x[k].astype(np.float64)) - show(y[k].astype(np.float64))) ** 2).mean() + 1e-30) for k in ks])), same_forms=r["parts"] == t["parts"] and r["held"] == t["held"])
        if have and r["arm"] != "price=4e-5":                            # among our own images (not the judge): every arm against the default of seed 0, and what two runs of the same forms differ by
            x, y = npz(s, r), npz(s, rows[0]); ks = [k for k in x.files if k.startswith("image_")]; f64 = lambda v: v.astype(np.float64)
            e["against_default"] = dict(blocks=float(np.mean([100 * np.linalg.norm(blocks(f64(x[k])) - blocks(f64(y[k]))) / np.linalg.norm(blocks(f64(y[k]))) for k in ks])), l2=float(np.mean([100 * np.linalg.norm(f64(x[k]) - f64(y[k])) / np.linalg.norm(f64(y[k])) for k in ks])),
                                        largest_pixel=float(max(np.abs(f64(x[k]) - f64(y[k])).max() for k in ks)), largest_pixel_of_mean=float(max(np.abs(f64(x[k]) - f64(y[k])).max() / f64(y[k]).mean() for k in ks)), same_forms=r["parts"] == rows[0]["parts"] and r["held"] == rows[0]["held"])
        summary[s].append(e)
        cells.append([name(r), f"{r['held'] / 1e6:.2f}", f"{r['lobed']:,}", "" if not b else f"{b['price']:.3g}; {b['dealt']}; {b['left']:,}", f"{r['ms_4']:.2f} ({r['ms_4_runs'][0]:.2f}, {r['ms_4_runs'][1]:.2f})",
                      f"{r['ms_1']:.2f} ({r['ms_1_runs'][0]:.2f}, {r['ms_1_runs'][1]:.2f})", f"{r['build_ms']:.2f}", f"{r['gb']:.2f} ({r['base_gb']:.2f})", f"{r['reserved']:.2f}",
                      *([f"{r['error']['db']:.3f}", f"{r['error']['l2']:.3f}", f"{r['error']['blocks']:.3f}", "" if "against_price_arm" not in e else ("the same forms" if e["against_price_arm"]["same_forms"] else "") + f" {e['against_price_arm']['blocks']:.3f}"] if have else [])])
    d4, d1 = ([abs(r[f"ms_{n}_runs"][0] - r[f"ms_{n}_runs"][1]) for r in rows] for n in (4, 1))
    summary[s + "_two_runs_differ_ms"] = dict(at_4=dict(least=min(d4), median=float(np.median(d4)), most=max(d4)), at_1=dict(least=min(d1), median=float(np.median(d1)), most=max(d1)))
    tb += f"<h2>{TITLE[s]}</h2>" + table(["arm", "floats held, millions", "patches with directions", "budget: price found; steps dealt; floats left", "frame at 4 samples, ms (two runs)", "frame at 1 sample, ms (two runs)", "build, steps one after the other, ms",
                                          "torch at most, GB (left by earlier arms)", "reserved, GB", *(["against path tracing: PSNR, dB", "relative L2, %", "blocks of 8 x 8, %", "against the price's arm of equal floats (else of 4e-5): blocks, %"] if have else [])], cells)
    if not have: continue
    base = next(r for r in rows if r["arm"] == "price=4e-5"); other = next((r for r in rows if r.get("budgeted") and r["budgeted"]["holds"] == 0 and r["held"] <= base["held"] and r["held"] > .9 * base["held"] and not r["settings"].get("seed")), None)
    Z = npz(s, base); k = sorted(q for q in Z.files if q.startswith("image_"))[0]; f = int(k.split("_")[1]); x = Z[k].astype(np.float64)
    ref = (np.load(O / f"{s}_reference.npz")[f"frame_{f}"] if (O / f"{s}_reference.npz").exists() else None)
    if ref is None:
        if s == "dining": src.append(Path("C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz")); ref = np.load(src[-1])["frame_0"]
        else: src.append(Path(f"C:/Projects/NRC_Scenes/Scenes/runs/reference_pillars_{f}.npz")); ref = np.load(src[-1])[f"frame_{f}"]
    ref = ref.astype(np.float64); panels = [("path traced", show(ref), None), (f"{name(base)}: {base['held'] / 1e6:.2f} M floats, 256 samples", show(x), None), ("price - path traced", show(x) - show(ref), 1)]
    if other is not None:
        y = npz(s, other)[k].astype(np.float64)
        panels += [(f"budget of {other['held'] / 1e6:.2f} M floats, holds=0 (the memory alone)", show(y), None), ("budget, holds=0 - path traced", show(y) - show(ref), 1), ("budget, holds=0 - price, ten times enlarged", 10 * (show(y) - show(x)), 1)]
    fig, axes = plt.subplots(2, 3, figsize=(19, 12.5 if s == "dining" else 8), gridspec_kw=dict(wspace=.02, hspace=.1)); h = None
    for ax, (n, v, e) in zip(axes.ravel(), [panels[i] for i in ((0, 1, 3, 2, 4, 5) if other is not None else (0, 1, 2))]):
        q = ax.imshow(v if e is None else v.mean(2), interpolation="nearest", **({} if e is None else dict(cmap="RdBu_r", vmin=-SCALE, vmax=SCALE))); h = q if e is not None else h; ax.set_title(n, loc="left", fontsize=11); ax.set_xticks([]), ax.set_yticks([])
    for ax in axes.ravel()[len(panels):]: ax.axis("off")
    fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.02, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours; one scale in all panels")
    p = f"{len(figs) + 1:02d}_{s}_images_by_price_and_by_budget_frame_{f}.png"; fig.savefig(out / p, dpi=75, bbox_inches="tight"); plt.close(fig); figs.append((p, f"{TITLE[s]}, frame {f}: the images of the price's forms and of a budget's at equal floats, and what they differ by."))
    if any(q.startswith("patch_") for q in Z.files):
        patch = Z[next(q for q in Z.files if q.startswith("patch_"))].astype(int); pick = [r for r in rows if not r["settings"].get("seed") and "again" not in r["arm"] and (not r.get("budgeted") or r["budgeted"]["holds"] == 0 or r["budgeted"]["dealt"] > 0)][:6]
        for i in range(0, len(pick), 3):
            some = pick[i:i + 3]
            if len(some) < 2: some = pick[-2:]
            p = f"{len(figs) + 1:02d}_{s}_patches_and_the_directions_they_hold_{i // 3 + 1}.png"; held_figure(patch, {short(r): npz(s, r)["held"] for r in some}, out / p)
            figs.append((p, f"{TITLE[s]}: the patches as the camera sees them and how many directions their states hold. The partition is the same in every arm; what differs is the form of a patch."))
rows = [[TITLE[s].split(" (")[0], name(r), f"{r['held'] / 1e6:.2f}", f"{r['lobed']:,}", f"{r['gb']:.2f}", f"{r['base_gb']:.2f}", f"{r['reserved']:.2f}", f"{r['card_peak'] - r['card_first']:.2f}"] for s in MEM if (O / f"{s}_mem.json").exists() for r in MEM[s]]
if rows: tb += "<h2>Memory, in the launches where an arm leaves nothing of its renderer behind</h2>" + table(["scene", "arm", "floats held, millions", "patches with directions", "torch at most, GB", "allocated before the arm, GB", "reserved at most, GB", "the card at most, less what it held before the process, GB"], rows)
summary["memory_launches"] = {s: MEM[s] for s in MEM if (O / f"{s}_mem.json").exists()}
# floats against memory and against time: one chart a measure, a panel a scene where the scales differ
Q = json.loads((O / "relation.json").read_text()) if (O / "relation.json").exists() else None; src += [O / "relation.json"] if Q else []
if R:
    fig, ax = plt.subplots(figsize=(9.5, 6)); key = "torch, largest allocation (the stated quantity)"
    for s, rows in MEM.items():
        for k, mark, label in KINDS:
            some = [r for r in rows if kind(r) == k]
            ax.scatter([r["held"] / 1e6 for r in some], [r["gb"] for r in some], s=64, marker=mark, facecolor=COLOUR[s] if not k else "white", edgecolor=COLOUR[s], linewidth=2, zorder=3, label=f"{TITLE[s].split(' (')[0]}, {label}")
        top = max(rows, key=lambda r: r["held"]); ax.annotate(TITLE[s].split(" (")[0], (top["held"] / 1e6, top["gb"]), textcoords="offset points", xytext=(8, 6), fontsize=10, color="#191919")
    if Q:
        line = Q[key]["one_line"]; xs = np.array([0, max(r["held"] for rows in MEM.values() for r in rows) / 1e6 * 1.05]); ax.plot(xs, line["c"] + line["gb_per_million"] * xs, color="#666666", linewidth=2, zorder=2, label=f"one line for all: {line['c']:.2f} GB + {line['bytes_per_float']:.0f} bytes a float")
        ax.fill_between(xs, line["c"] + line["gb_per_million"] * xs - 1, line["c"] + line["gb_per_million"] * xs + 1, color="#efefef", zorder=1, label="within 1.0 GB of it (the margin stated beforehand)")
    ax.set_xlabel("floats that an incident and an outgoing state hold, millions"); ax.set_ylabel("torch's largest allocation over builds and frames, GB"); ax.grid(color="#e5e5e5", linewidth=.8); ax.set_axisbelow(True)
    for side in ("top", "right"): ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right"); p = f"{len(figs) + 1:02d}_floats_held_against_largest_memory.png"; fig.savefig(out / p, dpi=110, bbox_inches="tight"); plt.close(fig)
    figs.append((p, "Every arm of the three scenes: the floats held against the largest memory. Filled: forms by a price; hollow squares: by a budget; hollow diamonds: by a budget with holds=0 (the order of the memory alone)."))
    fig, axes = plt.subplots(1, len(R), figsize=(5.6 * len(R), 4.6))
    for ax, (s, rows) in zip(np.atleast_1d(axes), R.items()):
        for k, mark, label in KINDS:
            some = [r for r in rows if kind(r) == k]
            ax.scatter([r["held"] / 1e6 for r in some], [r["ms_4"] for r in some], s=64, marker=mark, facecolor=COLOUR[s] if not k else "white", edgecolor=COLOUR[s], linewidth=2, zorder=3, label=label)
            for r in some: ax.plot([r["held"] / 1e6] * 2, r["ms_4_runs"], color=COLOUR[s], linewidth=2, zorder=2)
        ax.set_title(TITLE[s].split(" (")[0], loc="left", fontsize=11); ax.set_xlabel("floats held, millions"); ax.set_ylabel("frame at 4 samples, ms (bar: two runs)"); ax.grid(color="#e5e5e5", linewidth=.8); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=9)
        for side in ("top", "right"): ax.spines[side].set_visible(False)
    fig.tight_layout(); p = f"{len(figs) + 1:02d}_floats_held_against_frame_time.png"; fig.savefig(out / p, dpi=110, bbox_inches="tight"); plt.close(fig); figs.append((p, "The frame in motion at 4 samples against the floats held, a panel a scene (their scales differ). Hollow diamonds: holds=0."))
if Q:
    rows = []
    for k, v in Q.items():
        if not isinstance(v, dict) or "one_line" not in v: continue
        rows.append([k, f"{v['one_line']['c']:.2f} GB + {v['one_line']['bytes_per_float']:.1f} B a float; worst arm {v['one_line']['worst']:.2f} GB off ({v['one_line']['worst_arm']})",
                     ", ".join(f"{s} {c:.2f}" for s, c in v["c_a_scene"]["c"].items()) + f" GB + {v['c_a_scene']['bytes_per_float']:.1f} B a float; worst {v['c_a_scene']['worst']:.2f} GB",
                     "; ".join(f"{s}: {q['c']:.2f} GB + {q['bytes_per_float']:.1f} B, worst {q['worst']:.2f}" for s, q in v["own"].items())])
    tb += "<h2>Floats held against memory: one relation?</h2>" + table(["quantity", "one line for all scenes", "one slope, a constant a scene", "a line a scene"], rows)
    tb += table(["the same forms at several places of a process", "arms (arm, place, peak GB, left by earlier arms, reserved)", "peak differs by, GB", "less what was left, GB"], [[f"{e['scene']}, {e['held'] / 1e6:.2f} M", "; ".join(str(tuple(x)) for x in e["arms"]), f"{e['spread']:.2f}", f"{e['spread_less_base']:.2f}"] for e in Q["same_forms"]])
    summary["relation"] = Q
if (O / "bmw.json").exists():
    B = json.loads((O / "bmw.json").read_text()); src.append(O / "bmw.json"); summary["bmw27"] = B
    tb += "<h2>BMW27 (17,757 patches), the responses alone: nothing composed</h2>" + table(["arm", "floats held, millions (MB)", "patches with directions", "patches by the directions they hold", "budget: price found; steps dealt (of them at the first price); refused; floats left", "seconds to make"],
          [[r["arm"], f"{r['held'] / 1e6:.1f} ({4 * r['held'] / 2 ** 20:.0f})", f"{r['lobed']:,}", ", ".join(f"{k}: {v:,}" for k, v in r["forms"].items()), "" if "budgeted" not in r else f"{r['budgeted']['price']:.3g}; {r['budgeted']['dealt']} ({r['budgeted']['dealt_at_first_price']}); {r['budgeted']['refused']}; {r['budgeted']['left']:,}", f"{r['seconds']:.1f}"] for r in B])
tests = {p.name: [l.strip() for l in p.read_text(encoding="utf-8", errors="replace").splitlines() if " tests, " in l or "not passed" in l] for p in sorted(O.glob("tests_*.log"))}; src += sorted(O.glob("tests_*.log")); summary["tests"] = tests
tb += "<h2>Tests</h2>" + table(["log", "result"], [[k, "<br>".join(v)] for k, v in tests.items()])
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL170: the price from a budget</title><style>{STYLE}</style></head><body><h1>WL170: the price of a number from a memory budget</h1>'
    f'<p>2027-01-02, local RTX 5080, canonical code {a.commit} (a worktree of Canonical_CoFLO). <code>FirstHitRenderer(budget=, holds=)</code>: the floats that an incident and an outgoing state may hold; the price is found, and what is left is dealt out in a fixed order. '
    f'Default None: the price as given, nothing changes. Scenes on the partition in force, with their generators, no Reconstructor; images without noise (16 x 16 samples) against path tracing; frames in motion from the edit to the idle device. '
    f'<b>Runtime optimisation</b> only: the selective update of the learned Global factors is not touched by any arm. Numbers, the rule stated beforehand and limits: {a.log}.</p>{tb}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=a.log, commit=a.commit, date="2027-01-02", machine="local RTX 5080", scenes=summary), indent=1, default=float)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=a.log, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in dict.fromkeys(src) if Path(p).exists()}), indent=1)); print("OK", len(figs), "figures")
