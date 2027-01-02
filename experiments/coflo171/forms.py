"""forms.py OUT: worklog 171, the scene of COFLO171_SCENE (lr3 | pillars | dining): the forms of the states under other measures of what strays, from the compiled responses alone: no ray is traced for any of
them (one renderer is built for its operators, its chain surfaces and the map of the patches in the image; the arms make the responses on split states alone, SplitResponse, as the renderer does).

  checks (the probe)   lib171's forms with the mean are those of lobes.shorter to the bit; a budget of what the price 4e-5 holds, with the mean, gives the price's forms again (worklog 170)
  forms                of every response that is not diffuse: numbers of every form, what strays by mean, 0.95 quantile and worst case over the incident nodes, and by node
  arms                 mean (price 4e-5: the present rule), q95, worst, noarea (the mean, every patch counted as one nominal area), each at the floats the present rule holds (budget; split_states.within);
                       and for the size of the effect: price 2e-5, every direction
  kept                 OUT.json (forms, arms, checks), OUT.npz (numbers held per patch and arm, areas, surfaces, chain surfaces, the patch in every pixel at the scene's first frame)"""
import json, sys
import lib171 as A
from lib171 import L, SS, np, torch
out = sys.argv[1]; Z = A.load(); car, NP = Z.car, Z.car.NP
Z.place(next(iter(Z.truth)), mitsuba=True)
r = Z.make(); sp = r.states.split; H0 = int(sp.held()); dull = None if r.chains is None else r.chains.unread.clone()
medium = r.medium if isinstance(r.medium, (list, tuple)) else (r.medium,); operators, spatial = r.operators, r.spatial
kept = dict(area=car.patch_area.cpu().numpy(), surface=car.patch_surface.cpu().numpy(), chain=np.zeros(NP, bool) if dull is None else dull.cpu().numpy(), held_renderer=A.numbers_held(sp, NP))
try: kept["patch"] = A.patch_map(r, Z.adapter, Z.H, Z.W)
except Exception as e: print("no map of the patches:", repr(e)[:200], flush=True)
if Z.scene == "lr3": kept.update({f"object_{g}": on.cpu().numpy() for g, on in Z.s.objects.items()})
said = dict(scene=Z.scene, patches=int(NP), surfaces=[dict(name=s.shape_id, kind=s.kind, patch_size=float(s.patch_size)) for s in car.specs], nominal=min(float(s.patch_size) for s in car.specs) ** 2, price=SS.PRICE, holds=SS.HOLDS, held=H0,
            flat=len(sp.flat_patches), lobed=len(sp.lobed_patches), full=len(sp.full_patches), nz=int(car.nz), nphi=int(car.nphi))
del r, sp; A.free()


def states(price=SS.PRICE, budget=None):
    """The responses on split states as FirstHitRenderer makes them (coflo/rendering/first_hit.py, unread="flux")."""
    return SS.SplitResponse(car, operators, spatial, domains=medium, price=price, unseen=dull, **({} if budget is None else dict(budget=budget)))


# 1. the forms of every response that is not diffuse, and the check against lobes.shorter
rotation, forms, same = {}, {}, True
for g in [g for g in spatial.groups if g >= 0]:
    K = operators[g]; K = K if isinstance(K, SS.RotationOperator) else SS.RotationOperator(K, car.nz, car.nphi)
    if SS.diffuse_albedo(K, .02) is None: rotation[g] = K
for g, K in rotation.items():
    made, m, albedo = A.by_direction(K); theirs = L.shorter(K); mine = A.ordered(made, m, "mean")
    same &= [(op.numbers, w) for op, w in mine] == [(op.numbers, w) for op, w in theirs]
    whole = L.lobe(K, .01).numbers; ring = torch.arange(len(m), device=m.device) // (len(m) // car.nz)
    forms[int(g)] = dict(whole=int(whole), albedo=float(SS.mean_albedo(K).mean()), nodes=len(m), m=m.tolist(), ring=ring.tolist(), albedo_by_node=albedo.tolist(),
                         forms=[dict(numbers=int(op.numbers), kind=("flux" if op.numbers == 1 else "bin by bin %d" % op.shares[1] if (getattr(op, "shares", None) or ("",))[0] == "bin by bin" else "singular"),
                                     **{n: A.statistic(n, mean, s, m) for n in A.STATISTICS}, by_node=s.tolist()) for op, mean, s in made],
                         kept={n: [int(op.numbers) for op, _ in A.ordered(made, m, n)] for n in A.STATISTICS})
    print(f"group {g}: albedo {forms[int(g)]['albedo']:.3f}, whole {whole} numbers; forms (numbers: mean / q95 / worst): " + "; ".join(f"{f['numbers']}: {f['mean']:.4f} / {f['q95']:.4f} / {f['worst']:.4f}" for f in forms[int(g)]["forms"]), flush=True)
    for n in A.STATISTICS: print(f"    kept by {n}: {forms[int(g)]['kept'][n]}", flush=True)
said.update(forms=forms, same_as_lobes_shorter=bool(same)); print("lib171's forms by the mean are those of lobes.shorter to the bit:", same, flush=True)

# 2. the arms
arms = {}
for name, stat, area, how in (("mean", "mean", True, {}), ("mean by budget", "mean", True, dict(budget=H0)), ("q95", "q95", True, dict(budget=H0)), ("worst", "worst", True, dict(budget=H0)), ("noarea", "mean", False, dict(budget=H0)),
                              ("q95 noarea", "q95", False, dict(budget=H0)), ("worst noarea", "worst", False, dict(budget=H0)), ("price 2e-5", "mean", True, dict(price=2e-5)), ("every direction", "mean", True, dict(price=None))):
    try:
        with A.measure(stat, area), A.Recorder() as rec:
            st = states(**how)
        held = A.numbers_held(st.split, NP); kept["held_" + name.replace(" ", "_")] = held
        arms[name] = dict(statistic=stat, area=area, settings={k: v for k, v in how.items()}, held=int(st.split.held()), flat=len(st.split.flat_patches), lobed=len(st.split.lobed_patches), full=len(st.split.full_patches),
                          parts=[(int(p.op.numbers), len(p)) for p in st.split.parts], budgeted=rec.said,
                          groups=[dict(patches=len(p), albedo=a, strayed=s, numbers=n, picked=np.bincount(pick, minlength=len(n)).tolist()) for (p, a, s, n), pick in zip(rec.groups, rec.picks)])
        for k, ((p, a, s, n), pick) in enumerate(zip(rec.groups, rec.picks)): kept[f"group_{name.replace(' ', '_')}_{k}"] = np.stack((p, pick))
        print(f"{name}: held {arms[name]['held']:,} floats ({arms[name]['held'] - H0:+,} to the present rule), lobed {arms[name]['lobed']}, parts {arms[name]['parts']}" + (f"; price found {rec.said['price']:.4g}, at it {rec.said['at_price']:,}, dealt {rec.said['dealt']}, refused {rec.said['refused']}" if rec.said else ""), flush=True)
        del st
    except (torch.OutOfMemoryError, ValueError, RuntimeError) as e:
        print(f"{name} failed: {repr(e)[:300]}", flush=True); arms[name] = dict(failed=repr(e)[:300])
    A.free()
    said["arms"] = arms; json.dump(said, open(out + ".json", "w"), indent=1); np.savez_compressed(out + ".npz", **kept)
ok = "held_mean" in kept and "held_mean_by_budget" in kept
said["checks"] = dict(same_as_lobes_shorter=bool(same), mean_is_the_renderers=bool(ok and (kept["held_mean"] == kept["held_renderer"]).all() and arms["mean"]["held"] == H0),
                      budget_gives_the_price_again=bool(ok and (kept["held_mean"] == kept["held_mean_by_budget"]).all()))
print("checks:", said["checks"], "| held", H0, "| torch at most", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GB", flush=True)
json.dump(said, open(out + ".json", "w"), indent=1); print("done", flush=True); sys.stdout.flush(); A.os._exit(0)
