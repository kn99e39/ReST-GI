"""probe.py OUT.json: worklog 175: a short check before the long launches, on the scene of REUSE_SCENE. What is predicted:

  1. E from this folder's own arithmetic (light_lean: the generator's heads, all factors new) is what KeptFactors itself puts into the state at the same geometry and source state: apart by the rounding of the
     tensor cores (3e-4) at most
  2. the patches that the rule makes again after one edit (change > 0.1 on tokens of 32 bit products) are as many as KeptFactors.renewed says, but for a few at the threshold
  3. ArmFactors with a plan gives the E of light_lean for the same choice of patches; without a plan it gives what KeptFactors gives; composed twice from the same source state the image is the same
and what the launches cost: the renderer, a build, a noise-free image, a path-traced sample, memory."""
import json, sys
from lib175 import *                                                    # noqa: F401,F403
out, t0 = {}, now()
torch.cuda.reset_peak_memory_stats(); place(REST, mitsuba=True); r = renderer(); kf = armed(r); out["renderer_s"] = now() - t0
say("renderer", round(out["renderer_s"], 1), "s |", NP, "patches |", f"torch {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB", "| flat", len(kf.split.flat_patches), "directed", len(kf.directed), "| K", model.K, "RHO", model.RHO, "R", model.R_out, "| zero patches", None if ZERO is None else int(ZERO.sum()))
gram = gram_of_modes(); t1 = now(); geo0, src0 = inputs_now(r, 3); wait(); out["three_builds_s"] = now() - t1; m0 = moments_of(src0)
out["rest_flat_directed"] = against_kept(kf, light_lean(geo0, geo0, m0), geo0, src0); say("1. at rest, KeptFactors against this folder's E: flat", out["rest_flat_directed"][0], "directed", out["rest_flat_directed"][1])
snap = kf.snapshot(); del src0, m0
name = "sofa -5 cm" if SCENE == "lr3" else "ship +20 cm"
place(EDITS[name]); r.update(); out["renewed"] = int(kf.renewed); geo1, src1 = inputs_now(r, 2); m1 = moments_of(src1)
t_new, t_old = model.tokens(geo1), model.tokens(geo0)
change = torch.maximum(torch.linalg.vector_norm(t_new - t_old, dim=1) / torch.linalg.vector_norm(t_old, dim=1), torch.linalg.vector_norm((geo1.x[:, AXES] - geo0.x[:, AXES]).view(NP, 2, 3), dim=2).amax(1))
hold = change <= .1; out["rule_makes_again"] = int((~hold).sum()); ones = torch.ones_like(hold)
say(f"2. {name}: KeptFactors made again {out['renewed']}, the rule on 32 bit tokens {out['rule_makes_again']} of {NP}; change median {float(change.median()):.4f}, largest {float(change.max()):.3f}; on what moves {float(change[moving].median()):.4f}")
full = light_lean(geo1, geo0, m1); rows = {}
for label, plan, masks in (("rule 0.1", None, dict(hold=hold)), ("all anew", dict(hold=~ones), {}), ("given hold", dict(hold=hold), dict(hold=hold)), ("all four kept", dict(hold=hold, small=hold), dict(hold=hold, small=hold)),
                           ("nothing again", dict(hold=ones), dict(hold=ones)), ("no update", dict(hold=ones, small=ones), dict(hold=ones, small=ones))):
    kf.restore(snap); kf.plan = plan; t1 = now(); compose(r, src1); wait(); dt = now() - t1; again = int(kf.renewed); mine = light_lean(geo1, geo0, m1, **masks)
    rows[label] = dict(against_this=against_kept(kf, mine, geo1, src1), renewed=again, compose_s=dt, deviation=deviation(mine, full, gram))
    say(f"3. {label:14s} KeptFactors against this folder's E: flat {rows[label]['against_this'][0]:.2e} directed {rows[label]['against_this'][1]:.2e} | made again {again} | composed in {dt:.2f} s | off all anew: {rows[label]['deviation']}")
    del mine
out["arms"] = rows; del full; free()
kf.restore(snap); kf.plan = dict(hold=~ones); compose(r, src1); t1 = now(); a = picture(r, images=4); wait(); out["picture_of_4_s"] = now() - t1
kf.restore(snap); kf.plan = dict(hold=~ones); compose(r, src1); b = picture(r, images=4)
kf.restore(snap); kf.plan = dict(hold=ones); compose(r, src1); c = picture(r, images=4)
out["same_twice"], out["nothing_again_image"] = apart(b, a), apart(c, a); say("   the image of all anew composed twice:", out["same_twice"], "| nothing made again against it:", out["nothing_again_image"], f"| a picture of 4: {out['picture_of_4_s']:.1f} s")
if SCENE == "lr3":
    place(EDITS[name], mitsuba=True); t1 = now(); pt = path_traced(16); out["path_traced_16x2_s"] = now() - t1; say(f"   path tracing, 2 x 16 samples: {out['path_traced_16x2_s']:.1f} s; ours against it: {apart(a, pt.mean(0))}")
out["gb"] = torch.cuda.max_memory_allocated() / 2 ** 30; out["reserved_gb"] = torch.cuda.max_memory_reserved() / 2 ** 30; out["seconds"] = now() - t0
say(f"torch {out['gb']:.1f} GB (reserved {out['reserved_gb']:.1f}); {out['seconds']:.0f} s in all")
json.dump(out, open(sys.argv[1], "w"), indent=1); sys.stdout.flush(); os._exit(0)
