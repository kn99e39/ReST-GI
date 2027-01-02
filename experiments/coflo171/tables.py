"""tables.py: worklog 171, on the host alone: every number of the worklog from what forms.py and arms.py kept (results/coflo171), into results/coflo171/tables.json.

  forms    of every response that is not diffuse: what strays of every form by mean, 0.95 quantile and worst case; which forms each measure keeps; how the measures order the forms (Kendall's tau over all forms
           of a response); where on the hemisphere the worst node lies
  choice   at the floats the present rule holds: how many patches hold other numbers under q95, worst, noarea; which sizes of patch hold directions
  images   of every arm against path tracing: whole image, the pixels of patches that choose, those of the small ones (area below SMALL of the nominal area), LR3's armrest; the seeds' spread; the condition

SMALL and the armrest's patches were fixed from the areas and the patch map alone, before an image of an arm was made (results/coflo171/PROGRESS.md)."""
import itertools, json, os, sys
import numpy as np
O = "C:/Projects/ReST-GI/results/coflo171/"; SMALL = float(os.environ.get("COFLO171_SMALL", .25)); SCENES = "lr3", "pillars", "dining"; PAIR = None
BOX = (slice(200, 262), slice(64, 108))                                 # rows, columns of the image in which worklog 158A gave the armrest's light (results/spaceship/sofa_crop.py); LR3 at rest
ARMS = dict(present="stat=mean", seed1="stat=mean,seed=1", seed2="stat=mean,seed=2", q95="stat=q95,equal=1", worst="stat=worst,equal=1", noarea="stat=mean,area=0,equal=1")
EXTRA = dict(armrest="stat=mean,every=lr3_armrest", half="stat=mean,price=2e-5", all="stat=mean,price=none")
PAIRED = {f"{l}_seed{s}": f"{ARMS[l]},seed={s}" for l in ("q95", "worst", "noarea") for s in (1, 2)}         # the arms with the other seeds: an arm beside the present rule on the same random numbers, three times
name_of = lambda arm: f"{arm.replace('=', '_').replace(',', '_').replace('/', '_').replace(':', '_')}"


def tau(a, b):
    """Kendall's tau of two lists (pairs that one of them ties are left out)."""
    s = [np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]) for i, j in itertools.combinations(range(len(a)), 2) if a[i] != a[j] and b[i] != b[j]]
    return float(np.mean(s)) if s else 1.


def region(x, y, on, halves=None):
    """Of the pixels ``on``: light %, L2 % against the reference; with the reference's two halves also the L2 that their noise does not enter (the product of the differences to the two halves)."""
    if not on.any():
        return dict(pixels=0)
    d, n = (x - y)[on], np.linalg.norm(y[on])
    out = dict(pixels=int(on.sum()), light=100 * (x[on].sum() / y[on].sum() - 1), l2=100 * np.linalg.norm(d) / n)
    if halves is not None:
        out["l2_without_noise"] = 100 * np.sqrt(max(0., float(((x - halves[0])[on] * (x - halves[1])[on]).sum()))) / n
    return out


out = {}
for scene in SCENES:
    if not os.path.exists(O + f"forms_{scene}.json"):
        continue
    F, N = json.load(open(O + f"forms_{scene}.json")), np.load(O + f"forms_{scene}.npz"); NP, nominal, area, chain = F["patches"], F["nominal"], N["area"], N["chain"]
    T = out[scene] = dict(patches=NP, nominal=nominal, held=F["held"], checks=F.get("checks"), surfaces=len(F["surfaces"]), least_patch_size=float(np.sqrt(nominal)))
    # forms
    T["forms"] = {}
    for g, f in F["forms"].items():
        rows, m, ring = f["forms"], np.array(f["m"]), np.array(f["ring"])
        worst_node = [int(np.argmax(r["by_node"])) for r in rows]
        T["forms"][g] = dict(albedo=f["albedo"], whole=f["whole"], forms=[{k: r[k] for k in ("numbers", "kind", "mean", "q95", "worst")} | dict(worst_ring=int(ring[w]), worst_over_mean=r["worst"] / max(r["mean"], 1e-300)) for r, w in zip(rows, worst_node)],
                             rings=int(ring.max()) + 1, kept=f["kept"], tau_q95=tau([r["mean"] for r in rows], [r["q95"] for r in rows]), tau_worst=tau([r["mean"] for r in rows], [r["worst"] for r in rows]),
                             same_kept={k: f["kept"][k] == f["kept"]["mean"] for k in ("q95", "worst")}, albedo_by_ring=[float((np.array(f["albedo_by_node"]) * m)[ring == k].sum() / m[ring == k].sum()) for k in range(int(ring.max()) + 1)])
    # who chooses
    chooser, group = np.zeros(NP, bool), np.full(NP, -1)
    k = 0
    while f"group_mean_{k}" in N.files:
        p = N[f"group_mean_{k}"][0]; chooser[p] = True; group[p] = k; k += 1
    chooser &= ~chain; small = chooser & (area < SMALL * nominal)
    T["patches_that_choose"], T["small"], T["small_bound"], T["chain"] = int(chooser.sum()), int(small.sum()), SMALL, int(chain.sum())
    T["areas_of_choosers"] = {str(q): float(np.quantile(area[chooser] / nominal, q)) for q in (.05, .25, .5, .75, .95)} if chooser.any() else {}
    base = N["held_mean"]
    T["choice"] = {}
    for arm, a in F["arms"].items():
        key = "held_" + arm.replace(" ", "_")
        if key not in N.files:
            T["choice"][arm] = dict(failed=a.get("failed")); continue
        h = N[key]; on = chooser
        T["choice"][arm] = dict(held=a["held"], to_present=a["held"] - F["held"], lobed=a["lobed"], parts=a["parts"], budgeted=a.get("budgeted"), more=int((h > base)[on].sum()), fewer=int((h < base)[on].sum()), other=int((h != base)[on].sum()),
                                gained_directions=int(((h > 1) & (base == 1))[on].sum()), lost_directions=int(((h == 1) & (base > 1))[on].sum()),
                                small_with_directions=int((h > 1)[small].sum()), large_with_directions=int((h > 1)[chooser & ~small].sum()),
                                median_area_with_directions=float(np.median(area[on & (h > 1)] / nominal)) if (on & (h > 1)).any() else None,
                                least_area_with_directions=float(area[on & (h > 1)].min() / nominal) if (on & (h > 1)).any() else None,
                                numbers_on_small=int(h[small].sum()), numbers_on_large=int(h[chooser & ~small].sum()),
                                groups=[dict(patches=q["patches"], albedo=q["albedo"], numbers=q["numbers"], strayed=q["strayed"], picked=q["picked"]) for q in a["groups"]])
    if scene == "lr3" and os.path.exists(O + "lr3_armrest.npy"):        # what the armrest's patches hold under every measure (from the responses alone)
        arm = np.load(O + "lr3_armrest.npy")
        T["armrest_patches"] = dict(patches=len(arm), area_least=float(area[arm].min() / nominal), area_median=float(np.median(area[arm]) / nominal), area_largest=float(area[arm].max() / nominal), small=int((area[arm] < SMALL * nominal).sum()),
                                    held={k[5:].replace("_", " "): {str(int(n)): int((N[k][arm] == n).sum()) for n in np.unique(N[k][arm])} for k in N.files if k.startswith("held_")})
    # images
    if not os.path.exists(O + f"arms_{scene}.json"):
        continue
    rows = {r["arm"]: r for r in json.load(open(O + f"arms_{scene}.json")) if r.get("fits")}; maps = np.load(O + f"arms_{scene}_maps.npz")
    if scene == "lr3":
        ref = np.load(O + "arms_lr3_reference.npz"); frames = [int(k.split("_")[1]) for k in ref.files if k.startswith("halves_")]; halves = {k: ref[f"halves_{k}"].astype(np.float64) for k in frames}; truth = {k: v.mean(0) for k, v in halves.items()}
        armrest = np.zeros(NP, bool); armrest[np.load(O + "lr3_armrest.npy")] = True
        T["reference_halves"] = {str(k): 100 * np.linalg.norm(v[0] - v[1]) / np.linalg.norm(v.mean(0)) for k, v in halves.items()}
    elif scene == "pillars":
        frames = [0, 16, 32]; halves = {}; truth = {k: np.load(f"C:/Projects/NRC_Scenes/Scenes/runs/reference_pillars_{k}.npz")[f"frame_{k}"].astype(np.float64) for k in frames}
    else:
        M = np.load("C:/Projects/NRC_DiningRoom/DiningRoom/runs/mitsuba_8192.npz"); frames = [0, 16, 32]; halves = {}; truth = {k: M[f"frame_{i}"].astype(np.float64) for i, k in enumerate(frames)}
    regions = {}
    for k in frames:
        P = maps[f"patch_{k}"]; ok = P >= 0; at = np.where(ok, P, 0)
        regions[k] = {"whole image": np.ones_like(ok), "patches that choose": ok & chooser[at], "small patches that choose": ok & small[at], "patches that do not choose": ~(ok & chooser[at])}
        if scene == "lr3":
            regions[k]["the armrest"] = ok & armrest[at]; regions[k]["the armrest's patches that hold the flux alone now"] = ok & (armrest & (N["held_mean"] == 1))[at]
            regions[k]["the box of worklog 158A"] = np.zeros_like(ok); regions[k]["the box of worklog 158A"][BOX] = True
    T["frames"], T["images"], pictures = frames, {}, {}
    for label, arm in {**ARMS, **EXTRA, **PAIRED}.items():
        if arm not in rows or not os.path.exists(O + f"arms_{scene}_{name_of(arm)}.npz"):
            continue
        z, r = np.load(O + f"arms_{scene}_{name_of(arm)}.npz"), rows[arm]; pictures[label] = {k: z[f"image_{k}"].astype(np.float64) for k in frames}
        e = T["images"][label] = dict(arm=arm, held=r["held"], to_present=r["held"] - r["present"], lobed=r["lobed"], parts=r["parts"], budgeted=r.get("budgeted"), ms_4=r["ms_4"], ms_1=r["ms_1"], ms_4_runs=r["ms_4_runs"], ms_1_runs=r["ms_1_runs"],
                                      build_ms=r["build_ms"], same_as_forms=r.get("same_as_forms"), gb=r["gb"], base_gb=r["base_gb"], reserved=r["reserved"], card_peak=r["card_peak"], place=r["place"], whole={str(k): r[f"frame_{k}"] for k in frames}, regions={})
        for k in frames:
            e["regions"][str(k)] = {n: region(pictures[label][k], truth[k], on, halves.get(k)) for n, on in regions[k].items()}
        e["mean"] = {n: {q: float(np.mean([e["regions"][str(k)][n][q] for k in frames])) for q in ("l2", "light", "l2_without_noise") if all(q in e["regions"][str(k)][n] for k in frames)} for n in regions[frames[0]]}
        e["mean"]["whole image"].update(blocks=float(np.mean([r[f"frame_{k}"]["blocks"] for k in frames])), db=float(np.mean([r[f"frame_{k}"]["db"] for k in frames])))
        e["pixels"] = {n: int(np.mean([e["regions"][str(k)][n]["pixels"] for k in frames])) for n in regions[frames[0]]}
    if scene == "lr3":                                                  # without the generator the state's part of the image is the light scattered twice (worklog 158A section 4): against that light path traced
        NG = {l: a + ",gen=0,time=0" for l, a in {**ARMS, **EXTRA}.items() if l != "seed2"}
        tw = {k: ref[f"twice_{k}"].astype(np.float64) for k in frames}
        T["twice_halves"] = {str(k): 100 * np.linalg.norm(v[0] - v[1]) / np.linalg.norm(v.mean(0)) for k, v in tw.items()}
        G = T["without_generator"] = {}; states = {}
        for l, a in NG.items():
            if a not in rows or not os.path.exists(O + f"arms_lr3_{name_of(a)}.npz"):
                continue
            z = np.load(O + f"arms_lr3_{name_of(a)}.npz"); states[l] = {k: z[f"state_{k}"].astype(np.float64) for k in frames}
            G[l] = dict(arm=a, held=rows[a]["held"], same_as_forms=rows[a].get("same_as_forms"), regions={str(k): {n: region(states[l][k], tw[k].mean(0), on, tw[k]) for n, on in regions[k].items()} for k in frames})
        if "all" in states:                                             # among our own: against every direction on every patch
            for l in G:
                G[l]["to_every_direction"] = {str(k): {n: dict(l2=100 * np.linalg.norm((states[l][k] - states["all"][k])[on]) / max(np.linalg.norm(states["all"][k][on]), 1e-30), light=100 * (states[l][k][on].sum() / states["all"][k][on].sum() - 1))
                                                       for n, on in regions[k].items() if on.any()} for k in frames}
        if "seed1" in G and "present" in G:
            T["without_generator_seeds"] = {str(k): {n: {q: abs(G["present"]["regions"][str(k)][n][q] - G["seed1"]["regions"][str(k)][n][q]) for q in ("l2", "light", "l2_without_noise")} for n in regions[k] if regions[k][n].any()} for k in frames}
    I = T["images"]
    if all(k in I for k in ("present", "seed1", "seed2")):
        T["seeds"] = {n: {q: float(np.ptp([I[s]["mean"][n][q] for s in ("present", "seed1", "seed2")])) for q in I["present"]["mean"][n]} for n in I["present"]["mean"]}
        T["seeds_times"] = {q: float(np.ptp([I[s][q] for s in ("present", "seed1", "seed2")])) for q in ("ms_4", "ms_1", "gb", "build_ms")}
        T["seeds_by_frame"] = {str(k): {n: {q: float(np.ptp([I[s]["regions"][str(k)][n][q] for s in ("present", "seed1", "seed2")])) for q in ("l2", "light", "l2_without_noise") if q in I["present"]["regions"][str(k)][n]} for n in regions[k] if regions[k][n].any()} for k in frames}
        T["paired"] = {}                                                # present(seed s) less arm(seed s), s = 0, 1, 2: the same random numbers in both, so that what is left is the arm's own
        for label in ("q95", "worst", "noarea"):
            pairs = [("present", label), ("seed1", label + "_seed1"), ("seed2", label + "_seed2")]
            if all(b in I for _, b in pairs):
                T["paired"][label] = {n: (lambda g: dict(gains=g, mean=float(np.mean(g)), spread=float(np.ptp(g)), one_sign=bool(min(g) > 0 or max(g) < 0)))([I[a]["mean"][n]["l2"] - I[b]["mean"][n]["l2"] for a, b in pairs]) for n in I["present"]["mean"]}
                T["paired"][label]["times"] = {q: [I[b][q] - I[a][q] for a, b in pairs] for q in ("ms_4", "ms_1", "build_ms", "gb")}
                # how far the arm's image is from the present rule's at the same seed (whole image, L2 %): the pairs of the seeds 1 and 2 were drawn in another launch than their partners, some after the checkout's coflo/ had moved
                T["paired"][label]["distance"] = [float(np.mean([100 * np.linalg.norm(pictures[b][k] - pictures[a][k]) / np.linalg.norm(pictures[a][k]) for k in frames])) for a, b in pairs]
        T["verdict"] = {}
        for label in I:
            if label in ("present", "seed1", "seed2") or label in PAIRED:
                continue
            T["verdict"][label] = {n: dict(gain=I["present"]["mean"][n]["l2"] - I[label]["mean"][n]["l2"], seeds=T["seeds"][n]["l2"], nearer=bool(I["present"]["mean"][n]["l2"] - I[label]["mean"][n]["l2"] > T["seeds"][n]["l2"]),
                                           **({"gain_without_noise": I["present"]["mean"][n]["l2_without_noise"] - I[label]["mean"][n]["l2_without_noise"], "seeds_without_noise": T["seeds"][n]["l2_without_noise"]} if "l2_without_noise" in I[label]["mean"][n] else {}))
                                       for n in I[label]["mean"]}
        # among our own: how far an arm's image is from the present rule's (same random numbers), beside what two seeds of the present rule differ by
        T["among_our_own"] = {}
        for label in pictures:
            if label == "present":
                continue
            T["among_our_own"][label] = {n: float(np.mean([100 * np.linalg.norm((pictures[label][k] - pictures["present"][k])[regions[k][n]]) / max(np.linalg.norm(pictures["present"][k][regions[k][n]]), 1e-30) for k in frames])) for n in regions[frames[0]]}
json.dump(out, open(O + "tables.json", "w"), indent=1)
for scene, T in out.items():
    print(f"== {scene}: {T['patches']} patches, {T['patches_that_choose']} choose, {T['small']} of them below {SMALL} of the nominal area ({T['nominal']:.5f}); held {T['held']:,}; checks {T['checks']}")
    print("   areas of those that choose, in nominal areas:", {k: round(v, 3) for k, v in T["areas_of_choosers"].items()})
    for g, f in T["forms"].items():
        print(f"   response {g}: albedo {f['albedo']:.3f}; tau mean/q95 {f['tau_q95']:.2f}, mean/worst {f['tau_worst']:.2f}; kept by mean {f['kept']['mean']}, q95 {f['kept']['q95']}, worst {f['kept']['worst']}")
    for arm, c in T["choice"].items():
        if "held" in c: print(f"   {arm:16s} held {c['held']:,} ({c['to_present']:+,}); other numbers on {c['other']} patches (more {c['more']}, fewer {c['fewer']}; directions gained {c['gained_directions']}, lost {c['lost_directions']}); small with directions {c['small_with_directions']}, large {c['large_with_directions']}; least area with directions {c['least_area_with_directions']}")
    for label, e in T.get("images", {}).items():
        print(f"   {label:8s} " + " | ".join(f"{n}: L2 {v['l2']:.3f} %" + (f" ({v['l2_without_noise']:.3f})" if "l2_without_noise" in v else "") for n, v in e["mean"].items()) + f" | {e['ms_4']:.2f} / {e['ms_1']:.2f} ms, {e['gb']:.2f} GB")
    for l, e in T.get("without_generator", {}).items():
        for k, q in e["regions"].items():
            print(f"   without generator, {l:8s} frame {k}, the state's light against the light scattered twice, path traced: " + " | ".join(f"{n}: light {v['light']:+.2f} %, L2 {v['l2']:.2f} % ({v['l2_without_noise']:.2f})" for n, v in q.items() if v.get("pixels")))
    for l, q in T.get("paired", {}).items(): print(f"   paired, {l}: " + " | ".join(f"{n}: gains {[round(g, 4) for g in v['gains']]}" for n, v in q.items() if n not in ("times", "distance")) + f" | ms at 4: {[round(g, 2) for g in q['times']['ms_4']]}, at 1: {[round(g, 2) for g in q['times']['ms_1']]}")
    if "seeds" in T: print("   seeds differ by:", {n: round(v["l2"], 4) for n, v in T["seeds"].items()}); print("   nearer than seeds differ:", {l: {n: (round(v["gain"], 4), v["nearer"]) for n, v in q.items()} for l, q in T["verdict"].items()})
