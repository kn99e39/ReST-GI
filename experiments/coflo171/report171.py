"""report171.py --out evaluation/171 --commit abc: worklog 171: the figures and the reviewer package: what the rule of the states' forms counts as error. Reads results/coflo171 (tables.json of tables.py, forms_*.json/.npz of
forms.py, arms_*.json/.npz of arms.py). All images are compared on ONE absolute scale (difference of the shown images, 0 to 1, sRGB). The partition is the same in every arm (the arms differ in what a patch
holds, not in the patches), so it is drawn once, with LR3's armrest."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import shown                                              # noqa: E402
from tables import ARMS, EXTRA, name_of, SMALL                          # noqa: E402  (writes tables.json again)
LOG = sorted(Path("C:/Projects/ReST-GI/docs/worklogs").glob("171_WORKLOG_*.md"))[0].as_posix().split("ReST-GI/")[1]
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, figs, src, SCALE = Path("C:/Projects/ReST-GI/results/coflo171"), [], [], .03
T = json.loads((O / "tables.json").read_text()); src.append(O / "tables.json")
TITLE = dict(lr3="LR3 (lamps, no environment; 7,152 patches)", pillars="Spaceship among pillars (8,228 patches)", dining="Dining Room (sky and sun through windows; 4,107 patches)")
NAME = dict(present="the present rule: mean over incident directions, by area, price 4e-5", seed1="the present rule, other random numbers (seed 1)", seed2="the present rule, other random numbers (seed 2)",
            q95="0.95 quantile over incident directions, by area, equal floats", worst="worst incident direction, by area, equal floats", noarea="mean, without the area, equal floats",
            armrest="the present rule, the armrest's patches hold every direction", half="the present rule at half the price (2e-5)", all="every direction on every patch")
SHORT = dict(present="present rule", seed1="present, seed 1", seed2="present, seed 2", q95="0.95 quantile", worst="worst case", noarea="no area", armrest="armrest: every direction", half="price 2e-5", all="every direction")
COLOUR = dict(mean="#1f4e8c", q95="#c96a00", worst="#a0201c")
f64 = lambda v: v.astype(np.float64)
from scipy.ndimage import gaussian_filter                               # noqa: E402
soft = lambda d: gaussian_filter(d, 1.2)                                # the armrest's crops alone: the difference smoothed over 1.2 pixels, as worklog 158A showed it (the reference's noise is larger than what the arms differ by)
bare = lambda axes: [(ax.set_xticks([]), ax.set_yticks([])) for ax in np.ravel(axes)]


def pictures(scene):
    """{label: {frame: image}}, {frame: reference}, {frame: patch of every pixel}."""
    frames = T[scene]["frames"]; maps = np.load(O / f"arms_{scene}_maps.npz"); src.append(O / f"arms_{scene}_maps.npz"); got = {}
    for label, arm in {**ARMS, **EXTRA}.items():
        p = O / f"arms_{scene}_{name_of(arm)}.npz"
        if label in T[scene]["images"] and p.exists():
            z = np.load(p); got[label] = {k: f64(z[f"image_{k}"]) for k in frames}; src.append(p)
    if scene == "lr3":
        ref = np.load(O / "arms_lr3_reference.npz"); src.append(O / "arms_lr3_reference.npz"); truth = {k: f64(ref[f"halves_{k}"]).mean(0) for k in frames}
    elif scene == "pillars":
        truth = {k: f64(np.load(f"C:/Projects/NRC_Scenes/Scenes/runs/reference_pillars_{k}.npz")[f"frame_{k}"]) for k in frames}
    else:
        M = np.load("C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz"); truth = {k: f64(M[f"frame_{i}"]) for i, k in enumerate(frames)}
    return got, truth, {k: maps[f"patch_{k}"] for k in frames}


# 1. what strays of every form, by the three measures
for i, scene in enumerate(s for s in ("lr3", "pillars", "dining") if s in T):
    F = json.loads((O / f"forms_{scene}.json").read_text()); src += [O / f"forms_{scene}.json", O / f"forms_{scene}.npz"]
    used = {}                                                          # the responses by how many patches choose among their forms (the present rule's groups, in the order of the responses)
    for (g, f), q in zip(F["forms"].items(), F["arms"]["mean"]["groups"]):
        used[g] = q["patches"]
    order = sorted(used, key=lambda g: -used[g])[:12]; n = len(order); cols = min(4, n); rows_ = -(-n // cols)
    fig, axes = plt.subplots(rows_, cols, figsize=(4.6 * cols, 3.7 * rows_), squeeze=False, gridspec_kw=dict(wspace=.25, hspace=.38))
    for ax, g in zip(axes.ravel(), order):
        f = F["forms"][g]; rows = sorted(f["forms"], key=lambda r: r["numbers"])
        for stat in ("mean", "q95", "worst"):
            ax.plot([r["numbers"] for r in rows], [max(r[stat], 1e-4) for r in rows], "-", color=COLOUR[stat], lw=1, alpha=.55)
            keep = [r for r in rows if r["numbers"] in f["kept"][stat]]
            ax.plot([r["numbers"] for r in keep], [max(r[stat], 1e-4) for r in keep], "o", color=COLOUR[stat], ms=5, label={"mean": "mean (the rule)", "q95": "0.95 quantile", "worst": "worst direction"}[stat])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(f"response {g}: albedo {f['albedo']:.2f}, {used[g]} patches, whole {f['whole']}", fontsize=9.5, loc="left"); ax.grid(alpha=.25); ax.tick_params(labelsize=8)
    for ax in axes.ravel()[n:]: ax.set_visible(False)
    axes[0, 0].legend(fontsize=8, loc="lower left"); fig.supxlabel("numbers a form holds", fontsize=10); fig.supylabel("share of the sent flux that strays to another outgoing bin (of the mean albedo)", fontsize=10)
    f = f"0{i + 1}_{scene}_what_strays_of_every_form_by_mean_quantile_and_worst_direction.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig)
    figs.append((f, f"{TITLE[scene]}: what strays of every form of the responses that are not diffuse (the {n} with the most patches), by the mean over incident directions (the rule), the 0.95 quantile and the worst direction. Dots: the forms a measure keeps (a form that strays no less than one of fewer numbers is left out). No ray is traced for this."))

# 2. what every patch holds, arm by arm (the patch map of the scene's first frame)
k0 = 4
for i, scene in enumerate(s for s in ("lr3", "pillars", "dining") if s in T):
    N = np.load(O / f"forms_{scene}.npz"); P = N["patch"]; ok = P >= 0; at = np.where(ok, P, 0); base = N["held_mean"]; top = np.log10(max(int(N[k].max()) for k in N.files if k.startswith("held_")))
    fig, axes = plt.subplots(2, 4, figsize=(20, 6.4 if P.shape[0] < P.shape[1] else 10.6), gridspec_kw=dict(wspace=.03, hspace=.22))
    for j, (arm, n) in enumerate((("mean", "present rule"), ("q95", "0.95 quantile, equal floats"), ("worst", "worst direction, equal floats"), ("noarea", "mean without the area, equal floats"))):
        h = N["held_" + arm]; c = T[scene]["choice"][arm]
        im = axes[0, j].imshow(np.where(ok, np.log10(h[at]), np.nan), cmap="magma", vmin=0, vmax=top, interpolation="nearest"); axes[0, j].set_title(f"{n}\n{c['held'] / 1e6:.2f} M floats, {c['lobed']:,} patches with directions", fontsize=9.5, loc="left")
        d = np.sign(h.astype(np.int64) - base)[at] * ok
        im2 = axes[1, j].imshow(d if j else np.where(ok, np.log10(np.maximum(N["area"][at] / T[scene]["nominal"], 1e-3)), np.nan), cmap="RdBu_r" if j else "viridis", vmin=-1 if j else -2, vmax=1 if j else 2, interpolation="nearest")
        axes[1, j].set_title(f"red: more numbers than now, blue: fewer ({c['more']:,} / {c['fewer']:,} patches)" if j else "area of the patch, log10 of nominal areas", fontsize=9.5, loc="left")
        if not j: fig.colorbar(im2, ax=axes[1, 0], fraction=.03, pad=.01)
    bare(axes); fig.colorbar(im, ax=axes[0], fraction=.012, pad=.005).set_label("numbers held, log10")
    f = f"0{k0 + i}_{scene}_numbers_held_by_every_patch.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig)
    figs.append((f, f"{TITLE[scene]}: the numbers that the patch under every pixel holds of its response (1: the flux alone, or a diffuse patch), under the present rule and under the three other measures at the floats the present rule holds; below, where a patch holds more or fewer, and the patches' areas."))

# 3. the images
k0 = 7
for i, scene in enumerate(s for s in ("lr3", "pillars", "dining") if s in T and "images" in T[s]):
    got, truth, maps = pictures(scene); k = T[scene]["frames"][-1]; y, x = truth[k], got["present"][k]; gain = .85 / np.quantile(y, .98) if scene == "lr3" else 1.
    sh = lambda v: shown(gain * v)
    panels = [("path traced", sh(y), None), ("the present rule (mean, by area, price 4e-5)", sh(x), None), ("the present rule - path traced", sh(x) - sh(y), 1)]
    panels += [(f"{SHORT[l]} - path traced", sh(got[l][k]) - sh(y), 1) for l in ("q95", "worst", "noarea") if l in got]
    panels += [(f"ten times ({SHORT[l]} - the present rule)", 10 * (sh(got[l][k]) - sh(x)), 1) for l in ("q95", "worst", "noarea") if l in got]
    panels += [(f"ten times ({SHORT[l]} - the present rule)", 10 * (sh(got[l][k]) - sh(x)), 1) for l in ("seed1", "half", "all") if l in got]
    rows_ = -(-len(panels) // 3); fig, axes = plt.subplots(rows_, 3, figsize=(19.5, (3.9 if y.shape[0] < y.shape[1] else 6.7) * rows_), squeeze=False, gridspec_kw=dict(wspace=.02, hspace=.1))
    for ax, (n, v, e) in zip(axes.ravel(), panels):
        h = ax.imshow(v if e is None else v.mean(2), interpolation="nearest", **({} if e is None else dict(cmap="RdBu_r", vmin=-SCALE, vmax=SCALE))); ax.set_title(n, loc="left", fontsize=10.5)
    for ax in axes.ravel()[len(panels):]: ax.set_visible(False)
    bare(axes); fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.02, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours; one scale in all panels")
    f = f"{k0 + i:02d}_{scene}_images_of_the_arms_against_path_tracing.png"; fig.savefig(out / f, dpi=75, bbox_inches="tight"); plt.close(fig)
    figs.append((f, f"{TITLE[scene]}, {'the sofa 12 cm from its place' if scene == 'lr3' else 'frame %d of the measured motion' % k}: path traced, the present rule, and where every arm is off path tracing; below, ten times what an arm differs from the present rule by (same random numbers), beside what another seed of the present rule differs by."
                 + (" Shown with one gain for all panels (the scene is dim)." if scene == "lr3" else "")))

# 4. LR3's armrest
if "lr3" in T and "images" in T["lr3"]:
    got, truth, maps = pictures("lr3"); arm = np.zeros(T["lr3"]["patches"], bool); arm[np.load(O / "lr3_armrest.npy")] = True; src.append(O / "lr3_armrest.npy"); N = np.load(O / "forms_lr3.npz")
    labels = [l for l in ("present", "half", "armrest", "all", "q95", "worst", "noarea") if l in got]
    for j, k in enumerate(T["lr3"]["frames"]):
        P = maps[k]; on = (P >= 0) & arm[np.maximum(P, 0)]; rr, cc = np.nonzero(on); r0, r1, c0, c1 = max(rr.min() - 14, 0), rr.max() + 14, max(cc.min() - 14, 0), cc.max() + 40
        cut = lambda v: v[r0:r1, c0:c1]; y = truth[k]; gain = .85 / np.quantile(cut(y), .98); sh = lambda v: shown(gain * cut(v))
        Q = cut(P); edge = np.zeros(Q.shape, bool); edge[:-1] |= Q[:-1] != Q[1:]; edge[:, :-1] |= Q[:, :-1] != Q[:, 1:]
        fig, axes = plt.subplots(3, len(labels) + 1, figsize=(3.3 * (len(labels) + 1), 12.5 * (r1 - r0) / (c1 - c0) * 3.3 / 4.2 + 1.5), squeeze=False, gridspec_kw=dict(wspace=.03, hspace=.14))
        axes[0, 0].imshow(sh(y), interpolation="nearest"); axes[0, 0].set_title("path traced", fontsize=10, loc="left")
        part = np.where(edge, 0., np.where(cut(on), 1., .55)); axes[1, 0].imshow(part, cmap="gray", vmin=0, vmax=1, interpolation="nearest"); axes[1, 0].set_title("the partition; white: the armrest", fontsize=10, loc="left")
        hm = axes[2, 0].imshow(np.where(Q >= 0, np.log10(N["area"][np.maximum(Q, 0)] / T["lr3"]["nominal"]), np.nan), cmap="viridis", vmin=-2, vmax=2, interpolation="nearest"); axes[2, 0].set_title("area, log10 of nominal areas", fontsize=10, loc="left")
        for c, l in enumerate(labels, 1):
            z = np.load(O / f"arms_lr3_{name_of({**ARMS, **EXTRA}[l])}.npz")["held"]
            axes[0, c].imshow(sh(got[l][k]), interpolation="nearest"); axes[0, c].set_title(SHORT[l], fontsize=10, loc="left")
            h = axes[1, c].imshow(soft((sh(got[l][k]) - sh(y)).mean(2)), cmap="RdBu_r", vmin=-SCALE, vmax=SCALE, interpolation="nearest"); axes[1, c].set_title("- path traced", fontsize=10, loc="left")
            hn = axes[2, c].imshow(np.where(Q >= 0, np.log10(z[np.maximum(Q, 0)]), np.nan), cmap="magma", vmin=0, vmax=3, interpolation="nearest"); axes[2, c].set_title("numbers held, log10", fontsize=10, loc="left")
        bare(axes); fig.colorbar(h, ax=axes[1], fraction=.012, pad=.005, extend="both").set_label("shown difference (one scale)"); fig.colorbar(hn, ax=axes[2], fraction=.012, pad=.005); fig.colorbar(hm, ax=axes[0], fraction=.012, pad=.005).ax.set_visible(False)
        f = f"{10 + j}_lr3_armrest_{'at_rest' if k < 0 else 'sofa_moved_12_cm'}.png"; fig.savefig(out / f, dpi=80, bbox_inches="tight"); plt.close(fig)
        figs.append((f, f"LR3, the left armrest of the sofa, {'at rest' if k < 0 else 'the sofa 12 cm from its place'} (the gain of these panels is that of the crop): the images of the arms, where they are off path tracing (the scale of the figures before, for this gain; smoothed over 1.2 pixels, since the reference's noise is larger than what the arms differ by), and what the patches hold. The armrest's patches: those of the sofa's own shapes that the camera sees in the crop of worklog 158A's figure."))

# 5. LR3's armrest in the light scattered twice (no generator), as worklog 158A measured it
if "lr3" in T and T["lr3"].get("without_generator"):
    G = T["lr3"]["without_generator"]; ref = np.load(O / "arms_lr3_reference.npz"); maps = np.load(O / "arms_lr3_maps.npz"); arm = np.zeros(T["lr3"]["patches"], bool); arm[np.load(O / "lr3_armrest.npy")] = True
    labels = [l for l in ("present", "half", "armrest", "all", "q95", "worst", "noarea") if l in G]
    for j, k in enumerate(T["lr3"]["frames"]):
        y = f64(ref[f"twice_{k}"]).mean(0); P = maps[f"patch_{k}"]; on = (P >= 0) & arm[np.maximum(P, 0)]; rr, cc = np.nonzero(on); r0, r1, c0, c1 = max(rr.min() - 14, 0), rr.max() + 14, max(cc.min() - 14, 0), cc.max() + 40
        cut = lambda v: v[r0:r1, c0:c1]; gain = .85 / np.quantile(cut(y), .98); sh = lambda v: shown(gain * cut(v))
        Q = cut(P); edge = np.zeros(Q.shape, bool); edge[:-1] |= Q[:-1] != Q[1:]; edge[:, :-1] |= Q[:, :-1] != Q[:, 1:]
        fig, axes = plt.subplots(2, len(labels) + 1, figsize=(3.3 * (len(labels) + 1), 8.4 * (r1 - r0) / (c1 - c0) * 3.3 / 4.2 + 1.2), squeeze=False, gridspec_kw=dict(wspace=.03, hspace=.14))
        axes[0, 0].imshow(sh(y), interpolation="nearest"); axes[0, 0].set_title("path traced, scattered twice", fontsize=10, loc="left")
        axes[1, 0].imshow(np.where(edge, 0., np.where(cut(on), 1., .55)), cmap="gray", vmin=0, vmax=1, interpolation="nearest"); axes[1, 0].set_title("the partition; white: the armrest", fontsize=10, loc="left")
        for c, l in enumerate(labels, 1):
            q = O / f"arms_lr3_{name_of(G[l]['arm'])}.npz"; x = f64(np.load(q)[f"state_{k}"]); src.append(q)
            axes[0, c].imshow(sh(x), interpolation="nearest"); axes[0, c].set_title(SHORT[l], fontsize=10, loc="left")
            h = axes[1, c].imshow(soft((sh(x) - sh(y)).mean(2)), cmap="RdBu_r", vmin=-SCALE, vmax=SCALE, interpolation="nearest"); axes[1, c].set_title("- path traced", fontsize=10, loc="left")
        bare(axes); fig.colorbar(h, ax=axes[1], fraction=.012, pad=.005, extend="both").set_label("shown difference (one scale)"); fig.colorbar(h, ax=axes[0], fraction=.012, pad=.005).ax.set_visible(False)
        f = f"{12 + j}_lr3_armrest_light_scattered_twice_no_generator_{'at_rest' if k < 0 else 'sofa_moved_12_cm'}.png"; fig.savefig(out / f, dpi=80, bbox_inches="tight"); plt.close(fig)
        figs.append((f, f"LR3, the left armrest, {'at rest' if k < 0 else 'the sofa 12 cm from its place'}, without the generator: the part of the image that is read from the state, which is then the light scattered exactly twice (the light in which worklog 158A section 4 measured the armrest), beside that light path traced (depth 3 less depth 2, the same random numbers). The gain is that of the crop; the scale of the differences is that of the other figures, smoothed over 1.2 pixels."))

# the tables
tb, cellf = "", lambda v, f=".3f": "-" if v is None else f"{v:{f}}"
for scene in (s for s in ("lr3", "pillars", "dining") if s in T):
    S = T[scene]; tb += f"<h2>{TITLE[scene]}</h2>"
    tb += f"<p>{S['patches_that_choose']} patches choose among forms ({S['chain']} chain-surface patches hold their flux alone whatever the rule); {S['small']} of those that choose are below {SMALL:g} of the nominal area (a square of the least patch size, {S['least_patch_size']:.3g}). The present rule holds {S['held']:,} floats.</p>"
    rows = [[f"{g} ({f['albedo']:.2f})", ", ".join(str(n) for n in f["kept"]["mean"]), ", ".join(str(n) for n in f["kept"]["q95"]), ", ".join(str(n) for n in f["kept"]["worst"]), f"{f['tau_q95']:.2f}", f"{f['tau_worst']:.2f}",
             " / ".join(f"{r['worst_over_mean']:.1f}" for r in f["forms"][:1] + f["forms"][-1:])] for g, f in S["forms"].items()]
    tb += table(["response (albedo)", "forms kept by the mean, numbers", "by the 0.95 quantile", "by the worst direction", "Kendall's tau, mean and quantile", "mean and worst", "worst over mean: flux alone / the last form made"], rows)
    rows = [[arm, f"{c['held']:,}", f"{c['to_present']:+,}", "-" if not c.get("budgeted") else f"{c['budgeted']['price']:.3g}", "-" if not c.get("budgeted") else str(c["budgeted"]["dealt"]), c["lobed"], c["other"], c["gained_directions"], c["lost_directions"],
             f"{c['small_with_directions']} / {S['small']}", f"{c['large_with_directions']} / {S['patches_that_choose'] - S['small']}", cellf(c["least_area_with_directions"])] for arm, c in S["choice"].items() if "held" in c]
    tb += table(["the forms by (no ray traced)", "floats held", "to the present rule", "price found", "steps dealt after it", "patches with directions", "patches with other numbers than now", "gain directions", "lose them", "small patches with directions", "other patches with directions", "least area with directions, nominal areas"], rows)
    if "images" not in S: continue
    I, regs = S["images"], list(next(iter(S["images"].values()))["mean"])
    rows = [[NAME[l], f"{e['held']:,}", *(cellf(e["mean"][n].get("l2")) + (f" ({e['mean'][n]['l2_without_noise']:.3f})" if "l2_without_noise" in e["mean"][n] else "") for n in regs), f"{e['mean']['whole image']['blocks']:.3f}", f"{e['mean']['whole image']['db']:.3f}",
             f"{e['ms_4']:.2f}", f"{e['ms_1']:.2f}", f"{e['gb']:.2f}"] for l, e in I.items() if l in NAME]
    if "seeds" in S: rows.append(["<b>seeds 0, 1, 2 of the present rule differ by (largest less smallest)</b>", "", *(cellf(S["seeds"][n].get("l2")) + (f" ({S['seeds'][n]['l2_without_noise']:.3f})" if "l2_without_noise" in S["seeds"][n] else "") for n in regs),
                                  f"{S['seeds']['whole image']['blocks']:.3f}", f"{S['seeds']['whole image']['db']:.3f}", f"{S['seeds_times']['ms_4']:.2f}", f"{S['seeds_times']['ms_1']:.2f}", f"{S['seeds_times']['gb']:.2f}"])
    tb += table(["against path tracing, relative L2 %, mean of the frames" + (" (in brackets: without the reference's noise)" if scene == "lr3" else ""), "floats held", *(f"{n} ({next(iter(I.values()))['pixels'][n]:,} px)" for n in regs), "blocks of 8 x 8, %", "PSNR, dB",
                 "frame at 4 samples, ms", "at 1 sample, ms", "torch peak, GB"], rows)
    if scene == "lr3" and "armrest_patches" in S:
        A_ = S["armrest_patches"]
        tb += table([f"LR3's armrest: {A_['patches']} patches (areas {A_['area_least']:.3f} to {A_['area_largest']:.2f} nominal areas, median {A_['area_median']:.2f}; {A_['small']} below {SMALL:g}); numbers held: patches", "the flux alone", "directions"],
                    [[k, v.get("1", 0), ", ".join(f"{n} numbers: {c}" for n, c in v.items() if n != "1")] for k, v in A_["held"].items() if k != "renderer"])
    if scene == "lr3":
        side = ["the armrest", "the armrest's patches that hold the flux alone now", "the box of worklog 158A"]
        for k in S["frames"]:
            rows = [[NAME[l], *(f"{e['regions'][str(k)][n]['l2']:.3f} ({e['regions'][str(k)][n]['l2_without_noise']:.3f}); {e['regions'][str(k)][n]['light']:+.2f}" for n in ["whole image", *side])] for l, e in I.items() if l in NAME]
            if "seeds_by_frame" in S: rows.append(["<b>seeds 0, 1, 2 differ by</b>", *(f"{S['seeds_by_frame'][str(k)][n]['l2']:.3f} ({S['seeds_by_frame'][str(k)][n]['l2_without_noise']:.3f}); {S['seeds_by_frame'][str(k)][n]['light']:.2f}" for n in ["whole image", *side])])
            tb += table([f"LR3 {'at rest' if k < 0 else 'with the sofa 12 cm from its place'}, with the generator, against path tracing: relative L2 % (without the reference's noise); light %", "whole image", *(f"{n} ({next(iter(I.values()))['regions'][str(k)][n]['pixels']:,} px)" for n in side)], rows)
        G = S.get("without_generator", {})
        for k in S["frames"] if G else ():
            rows = [[NAME[l], f"{e['held']:,}", *(f"{e['regions'][str(k)][n]['light']:+.2f}; {e['regions'][str(k)][n]['l2']:.2f} ({e['regions'][str(k)][n]['l2_without_noise']:.2f})" for n in ["whole image", *side])] for l, e in G.items()]
            if "without_generator_seeds" in S: rows.append(["<b>two seeds of the present rule differ by</b>", "", *(f"{S['without_generator_seeds'][str(k)][n]['light']:.2f}; {S['without_generator_seeds'][str(k)][n]['l2']:.2f} ({S['without_generator_seeds'][str(k)][n]['l2_without_noise']:.2f})" for n in ["whole image", *side])])
            tb += table([f"LR3 {'at rest' if k < 0 else 'with the sofa 12 cm from its place'}, WITHOUT the generator: the state's light against the light scattered twice, path traced: light %; relative L2 % (without the reference's noise)", "floats held", "whole image", *side], rows)
    if "verdict" in S:
        rows = [[NAME[l], *(f"{v[n]['gain']:+.4f} against {v[n]['seeds']:.4f}: {'NEARER' if v[n]['nearer'] else 'no'}" for n in regs)] for l, v in S["verdict"].items()]
        tb += table(["nearer to path tracing than the present rule by (L2 points; + is nearer) against what seeds differ by", *regs], rows)
        if S.get("paired"):
            rows = [[NAME[l], *("; ".join(f"{g:+.4f}" for g in v[n]["gains"]) + (" (one sign)" if v[n]["one_sign"] else "") for n in regs), "; ".join(f"{g:+.2f}" for g in v["times"]["ms_4"]), "; ".join(f"{g:+.2f}" for g in v["times"]["ms_1"])] for l, v in S["paired"].items()]
            tb += table(["beside the condition: the present rule less the arm on the SAME random numbers, at the seeds 0; 1; 2 (L2 points against path tracing; + is nearer)", *regs, "frame at 4 samples, arm less present, ms", "at 1 sample, ms"], rows)
        rows = [[NAME[l], *(f"{v[n]:.3f}" for n in regs)] for l, v in S["among_our_own"].items() if l in NAME]
        tb += table(["among our own: relative L2 % of an arm's image to the present rule's (same random numbers; the seeds' rows: other random numbers)", *regs], rows)
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL171: what the rule counts as error</title><style>{STYLE}</style></head><body><h1>WL171: what the rule of the states\' forms counts as error</h1>'
    f'<p>2027-01-02 / 03, local RTX 5080, canonical code {a.commit}; nothing of <code>coflo/</code> is changed, the other measures are put in at run time (<code>experiments/coflo171/lib171.py</code>). A patch takes the form of its response at which '
    f'<i>(area / nominal area) x albedo x strayed + price x (numbers + 230)</i> is least; <i>strayed</i> is a mean over the incident directions of even light. The arms replace the mean by the 0.95 quantile or by the worst incident direction, or leave the area out, '
    f'each at the floats that the present rule holds (a budget; <code>split_states.within</code> finds the price). Images: the scene\'s generator, 256 samples a pixel, no Reconstructor. <b>Runtime Optimization:</b> none adopted, no default changed. '
    f'<b>Global Factor Selective Reuse:</b> not touched. Numbers, conditions and limits: {LOG}.</p>{tb}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2027-01-02 to 2027-01-03", machine="local RTX 5080", small=SMALL, scenes=T), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in dict.fromkeys(src)}), indent=1)); print("OK")
