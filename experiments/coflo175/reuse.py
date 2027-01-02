"""reuse.py OUT: worklog 175 (directive B3; worklog 164, 4.2): the rule by which the learned factors c and a of a patch are kept through an edit (KeptFactors: the token within ``tolerance`` = 0.1 of the one of the
making, the frame turned by no more), against ALL FOUR FACTORS MADE ANEW at the same geometry and the same source state, on the scene of REUSE_SCENE (lr3; pillars, floor). Writes OUT.json after every edit and
OUT_masks.pt (which patches each way of choosing holds, for pictures.py). This is about the selective update of the learned Global factors; no image is made and no time is taken here (pictures.py, times.py).

The making is at the rest pose (LR3: every thing at rest; the Spaceship: frame 0 of the measured motion). First the renderer gives, for the rest pose and every edit of lib175.EDITS, the generator's inputs (PatchGeometry) and
the source state's moments as a build asks them; then it is dropped (the factors of all patches at two poses do not fit the card beside it), and for every edit, with the factors of all patches made at both poses (Bank)
and the moments of the edit's pose (one source state for all arms, so no tracing noise enters), the deviation of E (the mode coefficients a P g of all patches) from E with all four factors new:

  rule        c and a kept where the change is within the tolerance (0.025, 0.05, 0.1, 0.2, 0.4), Q and P new everywhere: what KeptFactors does; and ``all_four``: Q and P kept on those patches as well
  oracle      at the number of patches that the rule makes again: those made again whose kept c and a, each alone, would leave the largest error of E over all patches (Light.singly); ``own``: those whose
              own E would be off most through a (worklog 149A's oracle); ``random``: as many patches drawn at random (5 draws); ``operator_abs`` and ``operator``: an oracle that knows no light, by how far the
              patch's operator a P is off with the kept a, absolute and relative (lib175.operator_change; added after the first numbers of LR3, beside the stated condition)
  curve       the deviation against the share of the patches made again, in the rule's order (largest change first) and in the oracle's; and the least number at which the oracle's order is as near as the rule at 0.1
  by factor   one kind of factor kept on all patches, the others new"""
import json, sys
from lib175 import *                                                    # noqa: F401,F403
out = sys.argv[1]; BUILDS, SETTLE = int(os.environ.get("REUSE_BUILDS", 4)), int(os.environ.get("REUSE_SETTLE", 30))
ONLY = [n for n in os.environ.get("REUSE_ONLY", "").split(";") if n]; SHARES = (0., .005, .01, .02, .03, .05, .07, .1, .15, .2, .3, .4, .5, .7, 1.)
t0 = now(); torch.cuda.reset_peak_memory_stats(); place(REST, mitsuba=True); r = renderer(); kf = armed(r)
geo0, src0 = inputs_now(r, SETTLE); rest, m0 = kept_geometry(geo0), moments_of(src0).cpu(); flat, directed = len(kf.split.flat_patches), len(kf.directed)
kf.geometry = None; kf.follow(geo0); snap = kf.snapshot(); del src0, geo0          # (all factors made at the rest pose as it stands now: the making that KeptFactors' own count below starts from)
asked = {}
for name, edit in EDITS.items():
    if ONLY and name not in ONLY: continue
    place(edit); geo, src = inputs_now(r, SETTLE if name in PICTURES else BUILDS); asked[name] = dict(geometry=kept_geometry(geo), moments=moments_of(src).cpu())      # (copies: the renderer writes the next pose into what it handed out)
    kf.restore(snap); kf.plan, kf.tolerance = None, .1; kf.follow(geo); asked[name]["renewed"] = int(kf.renewed); del geo, src                                       # what KeptFactors itself makes again at 0.1, from the making at rest
say(f"{SCENE}: inputs of {len(asked)} edits in {now() - t0:.0f} s; torch {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB with the renderer")
del r, kf, snap; free(); torch.cuda.reset_peak_memory_stats()
gram = gram_of_modes(); geo0 = geometry_of(rest); old = Bank(geo0); fast = Bank(geo0, fast=True); m0 = m0.cuda()
two_makings = deviation(Light(fast, fast, m0)(), Light(old, old, m0)(), gram); del fast, m0; free()
say(f"{SCENE}: {NP} patches, {int(moving.sum())} on what can move; flat {flat}, with directions {directed}; generator {GENERATOR}; two makings (tensor cores against 32 bit) {two_makings}")
rows = dict(scene=SCENE, patches=NP, movable=int(moving.sum()), flat=flat, directed=directed, generator=GENERATOR, two_makings=two_makings, tolerances=TOLERANCES, shares=SHARES, pairs=PAIRS, edits={})
ones = torch.ones(NP, dtype=torch.bool, device="cuda"); masks = {}


def top(score, n):
    """[P] bool hold: all but the n patches with the largest score."""
    hold = ones.clone()
    if n: hold[torch.topk(score, n).indices] = False
    return hold


for name, got in sorted(asked.items(), key=lambda kv: kv[0] not in PICTURES):         # (the edits whose pictures are made first: pictures.py needs their masks)
    t1 = now(); moving = moved_by(name); geo = geometry_of(got["geometry"]); new = Bank(geo); L = Light(new, old, got["moments"].cuda()); full = L(); dev = lambda x: deviation(x, full, gram)
    change, moved, turned = change_of(new, old); whole, own, through_c = L.singly(gram)
    op_rel, op_abs = operator_change(L, gram)
    lean = deviation(light_lean(geo, geo0, L.moments, hold=change <= .1), L(c=change <= .1, a=change <= .1), gram)["l2"]       # (the two ways of this folder to put E together, which must agree)
    row = dict(renewed_by_KeptFactors=got["renewed"], moved_patches=int(moving.sum()), change=dict(median=float(change.median()), ninth=float(change.quantile(.9)), largest=float(change.max()), moving=float(change[moving].median()), standing=float(change[~moving].median()),
                                                                  token_moving=float(moved[moving].median()), turn_moving=float(turned[moving].median())),
               through_c=through_c, lean_check=lean, rank=dict(whole=spearman(change, whole), own=spearman(change, own), operator=spearman(change, op_rel), operator_with_whole=spearman(op_rel, whole)), rule={}, all_four={}, oracle={}, own={}, operator={},
               operator_abs={}, oracle_field={}, random={}, curve={}, by_factor={})
    for t in TOLERANCES:
        hold = change <= t; n = int((~hold).sum())
        row["rule"][t] = dict(again=n / NP, again_moving=float((~hold)[moving].float().mean()), again_standing=float((~hold)[~moving].float().mean()), **dev(L(c=hold, a=hold)))
        row["all_four"][t] = dev(L(c=hold, Q=hold, P=hold, a=hold))
        h = top(whole, n); row["oracle"][t] = dict(same_patches=float((~h & ~hold).sum() / max(n, 1)), **dev(L(c=h, a=h)))
        h = top(own, n); row["own"][t] = dev(L(c=h, a=h))
        h = top(op_rel, n); row["operator"][t] = dict(same_patches=float((~h & ~hold).sum() / max(n, 1)), **dev(L(c=h, a=h)))            # (an oracle without the light: by what the kept a does to the patch's operator a P, relative)
        h = top(op_abs, n); row["operator_abs"][t] = dev(L(c=h, a=h))
        h = top(own / car.patch_area.double(), n); row["oracle_field"][t] = dev(L(c=h, a=h))               # (the oracle of the field's L2: a patch's own error by its area; what goes through c is nothing, see through_c)
        draws = []
        for k in range(5):
            h = top(torch.rand(NP, device="cuda", generator=torch.Generator(device="cuda").manual_seed(175 + k)), n); draws.append(dev(L(c=h, a=h)))
        row["random"][t] = {q: float(np.mean([v[q] for v in draws])) for q in draws[0]} | dict(l2_least=min(v["l2"] for v in draws), l2_most=max(v["l2"] for v in draws))
    for share in SHARES:
        n = round(share * NP); a, b = dev(L(c=(h := top(change, n)), a=h)), dev(L(c=(h := top(whole, n)), a=h))
        o = dev(L(c=(h := top(op_rel, n)), a=h)); oa = dev(L(c=(h := top(op_abs, n)), a=h))
        of = dev(L(c=(h := top(own / car.patch_area.double(), n)), a=h))
        row["curve"][share] = dict(rule=a["l2"], oracle=b["l2"], operator=o["l2"], operator_abs=oa["l2"], rule_field=a["field"], oracle_field=of["field"], rule_flux=a["flux"], oracle_flux=b["flux"], operator_flux=o["flux"], rule_median=a["median"], oracle_median=b["median"], operator_median=o["median"])
    goal, n01 = row["rule"][.1]["l2"], int((change > .1).sum()); lo, hi = 0, n01                       # the least number in the oracle's order that is as near as the rule at 0.1 (bisection; the deviation falls with the number)
    while lo < hi:
        mid = (lo + hi) // 2
        if dev(L(c=(h := top(whole, mid)), a=h))["l2"] <= goal: hi = mid
        else: lo = mid + 1
    row["oracle_needs"] = dict(patches=lo, rule=n01, share=lo / NP)
    for label, which in (("c", dict(c=ones)), ("Q", dict(Q=ones)), ("P", dict(P=ones)), ("a", dict(a=ones)), ("c and a", dict(c=ones, a=ones)), ("Q and P", dict(Q=ones, P=ones)), ("all four", dict(c=ones, Q=ones, P=ones, a=ones))):
        row["by_factor"][label] = dev(L(**which))
    held = change <= .1; picks = ~top(whole, n01); srt = whole.sort(descending=True).values; total = whole.sum().clamp_min(1e-300)                   # where the true error of kept factors lies
    row["where"] = dict(error_on_moving=float(whole[moving].sum() / total), error_on_held_by_rule=float(whole[held].sum() / total), oracle_picks_on_moving=float(picks[moving].sum() / max(n01, 1)),
                        rule_picks_on_moving=float((~held)[moving].sum() / max(n01, 1)), in_10_patches=float(srt[:10].sum() / total), in_1_percent=float(srt[:max(1, NP // 100)].sum() / total),
                        change_of_oracle_picks=float(change[picks].median()) if n01 else 0., picks_that_the_rule_holds=float((picks & held).sum() / max(n01, 1)))
    size = torch.einsum("pbcr,rs,pbcs->p", full.double(), gram, full.double()); k = int(whole.argmax())           # the patch whose kept factors, alone, leave the largest error
    row["where"]["first"] = dict(patch=k, surface=car.specs[int(car.patch_surface[k])].shape_id, area=float(car.patch_area[k]), area_share=float(car.patch_area[k] / car.patch_area.sum()), share_of_the_error=float(whole[k] / total),
                                 share_of_E_squared=float(size[k] / size.sum()), change=float(change[k]), own_relative=float((own[k] / size[k].clamp_min(1e-300)).sqrt()), moves=bool(moving[k]), held_by_the_rule=bool(held[k]))
    row["where"]["E_squared_in_10_patches"] = float(size.sort(descending=True).values[:10].sum() / size.sum())
    rows["edits"][name] = row; q = row["rule"][.1]
    say(f"{name:16s} change median {row['change']['median']:.4f} (moving {row['change']['moving']:.3f}) | 0.1: again {100 * q['again']:.1f} % ({got['renewed']} by KeptFactors), l2 {100 * q['l2']:.4f} %, flux {100 * q['flux']:.4f} %, "
        f"per patch {100 * q['median']:.4f} / {100 * q['ninth']:.3f} / {100 * q['largest']:.1f} % | oracle {100 * row['oracle'][.1]['l2']:.4f} without light {100 * row['operator'][.1]['l2']:.4f} own {100 * row['own'][.1]['l2']:.4f} random {100 * row['random'][.1]['l2']:.4f} | "
        f"all four {100 * row['all_four'][.1]['l2']:.4f} | nothing again {100 * row['by_factor']['c and a']['l2']:.3f}, no update {100 * row['by_factor']['all four']['l2']:.3f} | oracle needs {lo} of {n01} | rank {row['rank']['whole']:.2f} | {now() - t1:.1f} s")
    if name in PICTURES:
        hold = change <= .1; n = int((~hold).sum())
        masks[name] = dict(rule=hold.cpu(), oracle=top(whole, n).cpu(), operator=top(op_rel, n).cpu(), random=top(torch.rand(NP, device="cuda", generator=torch.Generator(device="cuda").manual_seed(175)), n).cpu(), change=change.cpu(), whole=whole.cpu())
        torch.save(masks, out + "_masks.pt")
    rows["gb"], rows["seconds"] = torch.cuda.max_memory_allocated() / 2 ** 30, now() - t0
    json.dump(rows, open(out + ".json", "w"), indent=1); del new, L, full, geo, whole, own, op_rel, op_abs; free()
say(f"torch {rows['gb']:.1f} GB without the renderer; {now() - t0:.0f} s"); sys.stdout.flush(); os._exit(0)
