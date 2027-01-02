"""pictures.py MASKS.pt OUT: worklog 175: the images of the arms of reuse.py, on the scene of REUSE_SCENE, for the edits of lib175.PICTURES. The renderer as it is by default (no Reconstructor); its KeptFactors is
told which patches hold (ArmFactors), everything else is the renderer's own. For every edit the factors are taken back to the making at the rest pose, and the state is composed from ONE source state of the edit's pose
(FirstHitRenderer._composed with that state in place of an asked one), so that two arms differ by the learned factors alone; the image is without camera noise (lib175.picture: the same numbers of the camera in every arm).

  all anew                 all four factors of all patches made at the edit's pose
  rule T                   KeptFactors' own decision at the tolerance T (0.025, 0.05, 0.1, 0.2, 0.4)
  oracle, random           at the number of patches that the rule makes again at 0.1: the patches of reuse.py's oracle (MASKS.pt), of its oracle that knows no light (by the patch's operator a P), and as many at random
  all four kept            the rule at 0.1, with Q and P kept as well where c and a are
  nothing again            c and a of the rest pose on all patches, Q and P new;   no update: all four of the rest pose
  all anew, again          the first arm once more: whether a composition repeats
  .., other asking         all anew and the rule at 0.1 from a second asking of the source state (another seed) and other numbers of the camera: what two askings differ by

Also kept: E as the state holds it (the flat patches' sums over the bins, the coefficients of the others) of every arm against that of all anew, and the path-traced reference (LR3: made here with Mitsuba on the
adapter's camera rays, REUSE_PT samples in each of two halves; the Spaceship: three.references, 32,768 samples). Writes OUT.json and OUT.npz after every edit."""
import json, sys
from lib175 import *                                                    # noqa: F401,F403
masks, out = torch.load(sys.argv[1], map_location="cuda"), sys.argv[2]; SETTLE, PT = int(os.environ.get("REUSE_SETTLE", 30)), int(os.environ.get("REUSE_PT", 512))
ONLY = [n for n in os.environ.get("REUSE_ONLY", "").split(";") if n]
t0 = now(); torch.cuda.reset_peak_memory_stats(); place(REST, mitsuba=True); r = renderer(); kf = armed(r); geo0, _ = inputs_now(r, SETTLE)
kf.geometry = None; kf.follow(geo0); snap = kf.snapshot(); rest = geometry_of(kept_geometry(geo0)); del geo0, _      # all factors made at the rest pose as it stands; a copy of its geometry (the renderer writes the next pose into its own)
ones = torch.ones(NP, dtype=torch.bool, device="cuda"); rows, kept = dict(scene=SCENE, patches=NP, edits={}), {}
rel = lambda x, y: float((x.double() - y.double()).norm() / y.double().norm().clamp_min(1e-300))
for name, frame_of in PICTURES.items():
    if name not in masks or (ONLY and name not in ONLY): continue
    t1 = now(); kf.restore(snap); kf.plan, kf.tolerance = None, .1; place(EDITS[name]); geo, src = inputs_now(r, SETTLE)
    src2 = r.points.add(r.adapter, r.states.incident(moments=True), r.seed + 1, None if r.chains is None else r.chains.patches); m = masks[name]
    arms = [("all anew", dict(hold=~ones), None, src, 1000)] + [(f"rule {t:g}", None, t, src, 1000) for t in TOLERANCES] + [
        ("oracle", dict(hold=m["oracle"]), None, src, 1000), ("oracle without light", dict(hold=m["operator"]), None, src, 1000), ("random", dict(hold=m["random"]), None, src, 1000), ("all four kept", dict(hold=m["rule"], small=m["rule"]), None, src, 1000),
        ("nothing again", dict(hold=ones), None, src, 1000), ("no update", dict(hold=ones, small=ones), None, src, 1000), ("all anew, again", dict(hold=~ones), None, src, 1000),
        ("all anew, other asking", dict(hold=~ones), None, src2, 5000), ("rule 0.1, other asking", None, .1, src2, 5000)]
    row, first = {}, {}
    for label, plan, t, source, seed in arms:
        try:
            kf.restore(snap); kf.plan, kf.tolerance = plan, (.1 if t is None else t); compose(r, source); again = int(kf.renewed); held = kf._numbers(geo, source); key = id(source)
            if key not in first: first[key] = held
            row[label] = dict(again=again, E_flat=rel(held[0], first[key][0]), E_directed=rel(held[1], first[key][1]) if len(kf.directed) else 0.)
            if plan is not None:                                        # (what KeptFactors put into the state against this folder's own arithmetic for the same choice of patches: the check of ArmFactors)
                row[label]["against_this"] = against_kept(kf, light_lean(geo, rest, moments_of(source), **plan), geo, source)
            kept[f"{name} | {label}"] = picture(r, seed); del held
        except torch.OutOfMemoryError as e:
            say(f"{name} | {label} does not fit: {str(e)[:120]}"); free()
    kf.plan, kf.tolerance = None, .1; del first, src2; free()
    if frame_of is None:
        place(EDITS[name], mitsuba=True); pt = path_traced(PT); kept[f"{name} | reference"], kept[f"{name} | reference, halves"] = pt.mean(0), pt; place(EDITS[name])
    else:
        kept[f"{name} | reference"] = reference_of(frame_of) if SCENE == "dining" else T3.references(SCENE)[frame_of].astype(np.float32)
    y, x0 = kept[f"{name} | reference"], kept[f"{name} | all anew"]
    for label, v in row.items():
        v.update(against_all_anew=apart(kept[f"{name} | {label}"], x0), against_path_tracing=apart(kept[f"{name} | {label}"], y))
        say(f"{name} | {label:24s} again {v['again']:5d} | check {v.get('against_this', ('-', '-'))} | E held, flat {100 * v['E_flat']:.4f} % directed {100 * v['E_directed']:.4f} % | against all anew: L2 {v['against_all_anew']['l2']:.4f} %, {v['against_all_anew']['psnr']:.1f} dB | against path tracing: L2 {v['against_path_tracing']['l2']:.3f} %, {v['against_path_tracing']['psnr']:.3f} dB")
    if frame_of is None: row["reference_halves"] = apart(kept[f"{name} | reference, halves"][0], kept[f"{name} | reference, halves"][1])
    rows["edits"][name] = row; rows["gb"], rows["seconds"] = torch.cuda.max_memory_allocated() / 2 ** 30, now() - t0
    np.savez_compressed(out + ".npz", **kept); json.dump(rows, open(out + ".json", "w"), indent=1); say(f"pictures of {name}: {now() - t1:.0f} s"); del src, geo
say(f"torch {rows.get('gb', 0):.1f} GB; {now() - t0:.0f} s"); sys.stdout.flush(); os._exit(0)
