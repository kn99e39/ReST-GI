"""table.py SCENE STATE: worklog 174: the arms of arms.py (results/coflo174/arms_SCENE_STATE*.npz) against path tracing and against each other, and the verdict by the condition written down before the numbers
(results/coflo174/PROGRESS.md). No device is used.

  e(arm)   relative L2 against path tracing of means over blocks of 8 x 8 pixels, in linear light, over the pixels of a region (a block counts by its pixels in the region); also pixel by pixel, the light
           (sum over sum), the PSNR of the shown images, and the largest difference of a block of the shown images (0 to 1; a step of an 8-bit picture is 0.0039)
  regions  whole: the pixels whose middle shows a patch of the carrier;  half: those whose patch gets at least half of what its links fill of its directions through links that the finest set (256 segments)
           sees in part;  tenth: the tenth of the carrier's pixels with the largest such share
  gain     e(16,16) - e(arm): above zero where the finer arm is nearer to path tracing
  noise    |e(16,16) - e(16,16 with seed 1)|; in LR3 also what the gain differs by between the two halves of the reference; the larger of the two
  verdict  "nearer" where gain > noise

Beside the stated rule (added after the first table of the pillars was read, before any number of LR3): the regions ``narrow`` and ``unseen``: the tenth of the carrier's pixels whose patch gets the largest part
of what its links fill through links with a visible share of at most one sixteenth, and through links of which all sixteen segments are stopped though the 256 find a way (only pixels where that part is above
zero); and the smaller noise of the arm 16,16,r1 (another seed of the renderer with the same numbers of the camera: the state alone), given beside the stated one.

Writes results/coflo174/table_SCENE_STATE.json with every number printed."""
import json, sys
from pathlib import Path
import numpy as np
O = Path("C:/Projects/ReST-GI/results/coflo174"); scene, state = sys.argv[1], sys.argv[2]
z, rows = {}, {}
for f in sorted(O.glob(f"arms_{scene}_{state}*.npz")):
    z.update({k: v for k, v in np.load(f).items()}); rows.update({r["arm"]: r for r in json.loads(f.with_suffix(".json").read_text())})
arms = [a for a, r in rows.items() if r.get("fits")]; base, seeded, again, finest = "16,16", "16,16,s1", "16,16,r1", "256,16"
patch = z["patch"]; H, W = patch.shape; on = patch >= 0
if scene == "lr3":
    ref = np.load(O / f"reference_{state}.npz"); halves, samples = ref["halves"].astype(np.float64), ref["samples"].tolist()
else:
    halves, samples = np.load(f"C:/Projects/NRC_Scenes/Scenes/runs/reference_pillars_{state}.npz")[f"frame_{state}"].astype(np.float64)[None], [32768]
truth = halves.mean(0)
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)


def blocks(v, m):
    """(means over the pixels of m in blocks of 8 x 8 [h, w, 3], how many pixels of m each block has [h, w])."""
    cut = lambda a: a[:H // 8 * 8, :W // 8 * 8]
    n = cut(m).reshape(H // 8, 8, W // 8, 8).sum((1, 3)); s = (cut(v) * cut(m)[..., None]).reshape(H // 8, 8, W // 8, 8, 3).sum((1, 3))
    return s / np.maximum(n, 1)[..., None], n


def numbers(x, y, m):
    (a, n), (b, _) = blocks(x, m), blocks(y, m)
    return dict(blocks=100 * float(np.sqrt((n[..., None] * (a - b) ** 2).sum() / (n[..., None] * b ** 2).sum())), pixels=100 * float(np.linalg.norm((x - y)[m]) / np.linalg.norm(y[m])),
                light=100 * float(x[m].sum() / y[m].sum() - 1), db=float(-10 * np.log10(((show(x) - show(y))[m] ** 2).mean() + 1e-30)),
                largest=float(np.abs(show(a) - show(b)).mean(2)[n == 64].max()) if (n == 64).any() else 0.)            # of the shown pictures, over the blocks that lie in the region whole


# the regions lit through gaps, from the finest set of segments within our own relation
regions, out = dict(whole=on), dict(scene=scene, state=state, samples_of_reference=samples, pixels=int(on.size), arms=arms)
if f"{finest}_filled_part" in z:
    part, all_ = z[f"{finest}_filled_part"].astype(np.float64), z[f"{finest}_filled_256"].astype(np.float64)
    share = np.where(all_ > 0, part / np.maximum(all_, 1e-30), 0.); of_pixel = np.where(on, share[np.maximum(patch, 0)], -1.)
    regions["half"] = on & (of_pixel >= .5); regions["tenth"] = on & (of_pixel >= np.quantile(of_pixel[on], .9))
    out["share_in_part"] = dict(mean_of_patches=float(share.mean()), patches_of_half=int((share >= .5).sum()), patches=len(share), limit_of_tenth=float(np.quantile(of_pixel[on], .9)))
    for name, key in (("narrow", "narrow"), ("unseen", "unseen_by_16")):
        part_ = np.where(all_ > 0, z[f"{finest}_filled_{key}"].astype(np.float64) / np.maximum(all_, 1e-30), 0.); of = np.where(on, part_[np.maximum(patch, 0)], -1.)
        regions[name] = on & (of >= np.quantile(of[on], .9)) & (of > 0); out[f"share_{name}"] = dict(limit_of_tenth=float(np.quantile(of[on], .9)), mean_in_region=float(of[regions[name]].mean()) if regions[name].any() else 0.)
    np.save(O / f"regions_{scene}_{state}.npy", np.stack([of_pixel, *(regions[k].astype(np.float64) for k in ("half", "tenth", "narrow", "unseen"))]).astype(np.float32))
out["regions"] = {k: int(m.sum()) for k, m in regions.items()}
print(f"{scene} {state}: {on.sum()} of {on.size} pixels show a patch; regions", out["regions"], "| reference samples", samples)
print(f"reference: the two halves differ by", {k: round(numbers(halves[0], halves[-1], m)["blocks"], 3) for k, m in regions.items()}, "% (blocks)" if len(halves) > 1 else "(one image)")
out["reference_halves"] = {k: numbers(halves[0], halves[-1], m) for k, m in regions.items()} if len(halves) > 1 else None

img = {a: z[f"{a}_image"].astype(np.float64) for a in arms}; out["against_path_tracing"], out["gain"], out["among_arms"], out["incident"] = {}, {}, {}, {}
print("\nagainst path tracing, by region: blocks % / pixels % / light % / dB")
for a in arms:
    out["against_path_tracing"][a] = {k: numbers(img[a], truth, m) for k, m in regions.items()}
    print(a.ljust(12) + "".join(f"{k}: {v['blocks']:7.3f} {v['pixels']:7.3f} {v['light']:+7.3f} {v['db']:6.2f}   " for k, v in out["against_path_tracing"][a].items()))
e = lambda a, y, m: numbers(img[a], y, m)["blocks"]
print("\ngain over 16,16 in blocks %, its noise, verdict; by region")
for a in arms:
    if a in (base, seeded, again): continue
    out["gain"][a] = {}
    for k, m in regions.items():
        g = e(base, truth, m) - e(a, truth, m); n_seed = abs(e(base, truth, m) - e(seeded, truth, m)) if seeded in arms else None
        per_half = [e(base, h, m) - e(a, h, m) for h in halves] if len(halves) > 1 else None; n_ref = abs(per_half[0] - per_half[1]) if per_half else 0.
        noise = None if n_seed is None else max(n_seed, n_ref); n_state = abs(e(base, truth, m) - e(again, truth, m)) if again in arms else None
        out["gain"][a][k] = dict(gain=g, noise_of_seeds=n_seed, gain_by_half=per_half, noise_of_reference=n_ref, noise=noise, nearer=None if noise is None else bool(g > noise), noise_of_state=n_state,
                                 nearer_by_state_noise=None if n_state is None else bool(g > max(n_state, n_ref)))
    print(a.ljust(12) + "".join(f"{k}: {v['gain']:+.4f} (noise {v['noise'] if v['noise'] is None else round(v['noise'], 4)}; state {v['noise_of_state'] if v['noise_of_state'] is None else round(v['noise_of_state'], 4)}; ref {round(v['noise_of_reference'], 4)}) {'NEARER' if v['nearer'] else 'no'}{'/NEARER' if v['nearer_by_state_noise'] else '/no'}   " for k, v in out["gain"][a].items()))
print("\namong our own arms: blocks % / pixels % against 16,16, and against the finest that is there; by region")
last = next((a for a in ("256,256", "256,16", "16,256") if a in arms), base)
for a in arms:
    out["among_arms"][a] = {other: {k: numbers(img[a], img[other], m) for k, m in regions.items()} for other in (base, last) if other != a and other in arms}
    print(a.ljust(12) + " | ".join(f"against {o}: " + " ".join(f"{k} {v['blocks']:.3f} {v['pixels']:.3f}" for k, v in d.items()) for o, d in out["among_arms"][a].items()))
print("\nincident light of the patches that the relation brings, against 16,16: sum %, relative L2 over the patches %, patches off by more than 1 % / 5 % / 20 % of their own light (patches with light)")
E0 = z[f"{base}_incident"].astype(np.float64).sum(1); known = np.isfinite(E0); E0 = np.where(known, E0, 0.)          # (the patches whose state holds the flux itself)
for a in arms:
    E = np.where(known, z[f"{a}_incident"].astype(np.float64).sum(1), 0.); lit = E0 > 1e-9 * E0.max(); rel = np.abs(E - E0)[lit] / E0[lit]
    out["incident"][a] = dict(sum=100 * float(E.sum() / E0.sum() - 1), l2=100 * float(np.linalg.norm(E - E0) / np.linalg.norm(E0)), over_1=int((rel > .01).sum()), over_5=int((rel > .05).sum()), over_20=int((rel > .2).sum()), patches=int(lit.sum()),
                              median=100 * float(np.median(rel)), p99=100 * float(np.quantile(rel, .99)))
    if a != base: print(a.ljust(12) + "  ".join(f"{k} {round(v, 3) if isinstance(v, float) else v}" for k, v in out["incident"][a].items()))
out["rows"] = rows
if finest in rows and "links" in rows[finest]:
    L = rows[finest]["links"]; whole = L["seen_256"]["filled"]; lit = L["seen_256"]["lit"]
    print(f"\nlinks ({finest}): {L['links']}; by the sets within it (16 and 64 as the arms with so many have them now:", L.get("taken_from_arms"), "):")
    for n in (16, 64, 256):
        v = L[f"seen_{n}"]; print(f"  {n:3d} segments: unseen {v['none']} ({100 * v['none'] / L['links']:.2f} %), in part {v['part']} ({100 * v['part'] / L['links']:.2f} %), whole {v['whole']}; directions filled {v['filled']:.2f} ({100 * (v['filled'] / whole - 1):+.3f} % against 256), by the light on the senders {100 * (v['lit'] / lit - 1):+.3f} %")
    for k in ("unseen_by_16", "part", "narrow", "narrow_unseen_by_16", "whole_by_16_not_fine", "part_by_16"):
        v = L[k]; print(f"  {k}: {v['links']} links ({100 * v['links'] / L['links']:.3f} %), {100 * v['filled'] / whole:.3f} % of the directions filled, {100 * v['lit'] / lit:.3f} % by the light on the senders")
    v = L["partial_rule"]; print(f"  the rule 'the rest only for links seen in part by 16': directions filled {100 * (v['filled'] / whole - 1):+.4f} %, by the light {100 * (v['lit'] / lit - 1):+.4f} % against all 256")
    print("  the share of 16 against that of 256, link by link:", L["share_16_against_fine"])
    # per receiver: what the sixteen get wrong of a patch's far light
    f16, f256 = z[f"{finest}_filled_16"].astype(np.float64), z[f"{finest}_filled_256"].astype(np.float64); l16, l256 = z[f"{finest}_lit_16"].astype(np.float64), z[f"{finest}_lit_256"].astype(np.float64)
    has = l256 > 1e-9 * l256.max(); rel = np.abs(l16 - l256)[has] / l256[has]
    out["per_receiver"] = dict(filled_l2=100 * float(np.linalg.norm(f16 - f256) / np.linalg.norm(f256)), lit_l2=100 * float(np.linalg.norm(l16 - l256) / np.linalg.norm(l256)), median=100 * float(np.median(rel)), p90=100 * float(np.quantile(rel, .9)),
                               p99=100 * float(np.quantile(rel, .99)), largest=100 * float(rel.max()), over_5=int((rel > .05).sum()), over_20=int((rel > .2).sum()), patches=int(has.sum()))
    print("  per receiver, 16 against 256 (far light by the light on the senders):", {k: round(v, 3) if isinstance(v, float) else v for k, v in out["per_receiver"].items()})
json.dump(out, open(O / f"table_{scene}_{state}.json", "w"), indent=1)
