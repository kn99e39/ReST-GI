"""picks.py SCENE OUT.json: worklog 179: the representatives of a scene's material groups before and after the repair of MaterialGroups.representatives, on the carrier in force.

SCENE: lego | lr3 | bmw27 | original | pillars | floor (the three Spaceship scenes) | dining. Only the scene, its carrier and its groups are loaded (no renderer, no generator): BMW27 fits so.

  before    the function as it was at eba26ba3 (before.py, word for word)
  former    the repaired function with answering=False: must be ``before`` to the bit (patch, q, scale)
  now       the repaired function as it is by default

For the seed in force (7: every scene's own script compiles with it) and four more (0 to 3), one representative a group; for Lego also 16 a group, as experiments/coflo159/lego.py asks them and takes the first that answers.
For every pick of ``before``: whether its probe lands, and the response itself asked at 512 drawn directions (coflo.physical.response_sampling.point_response; not the 64 of the repaired function): the share that answer.
For every candidate that lands: whether ``_answers`` (64 directions of a lattice) says what the 512 drawn directions say. The kept response of the group (seed 7), where the scene keeps one: the sum of its spectrum.
The time of the function, former and now (median of five calls after one)."""
import json, math, os, sys, time
from pathlib import Path
NAME, OUT = sys.argv[1], sys.argv[2]; M = "C:/Projects/ReST-GI"
if NAME == "lr3": os.environ.update(COFLO140_LR3="C:/Projects/Baseline_Benchmark/lr3m/scene/scene_lr3_shelf.xml", COFLO140C_KEPT=f"{M}/results/coflo140d/shelf")
if NAME == "bmw27": os.environ.update(COFLO140_BMW27=f"{M}/results/coflo140a/from69/scenes_bmw27/scene_bmw27_noglass.xml", COFLO140C_KEPT=f"{M}/results/coflo140d/kept")
if NAME == "dining": os.environ.update(COFLO150_RESPONSES=f"{M}/results/coflo150/responses", COFLO153_MODEL=f"{M}/results/coflo141b/dining_nofit_1/generator.pt")
if NAME in ("original", "pillars", "floor"): os.environ.update(THREE_SCENE=NAME)
from first import ROOT, helper, device_gb                               # (first: the package coflo of this working tree)
import torch                                                            # noqa: E402
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.1f}]", *a, flush=True)


if NAME == "lego":
    helper("coflo159"); import lego as L                                # noqa: E401,E402
    s = L.Lego(512); kept = lambda g: L.KEPT / f"material_{g}_1024_7.pt"; clear = set(s.groups.of_spec[s.domains].tolist())
elif NAME in ("lr3", "bmw27"):
    helper("coflo140", "coflo140c"); import scene as LR                 # noqa: E401,E402
    s = LR.Scene(NAME); kept = lambda g: LR.KEPT / NAME / "responses" / f"{g}_1024_7.pt"; clear = set()
elif NAME == "dining":
    helper("coflo152", "coflo150b", "coflo150a", "coflo150"); import dining   # noqa: E401,E402
    from coflo.training.global_training import load                     # noqa: E402
    P = load(os.environ["COFLO153_MODEL"])[1]["settings"]; s = dining.Room(640, 360, P["patch_size"], P["budget"], log=say)
    kept = lambda g: dining.KEPT / f"{s.groups.info[g]['id']}_1024_7.pt"; clear = set()
else:
    helper("coflo158", "coflo162"); import three as T                   # noqa: E401,E402
    s = T.Three(NAME); kept = lambda g: T.O / NAME / f"glass_{g}_1024_7.pt"; clear = set(s.groups.patch_group[s.clear].tolist())
import mitsuba as mi                                                    # noqa: E402
from coflo.physical.response_sampling import point_response             # noqa: E402
from before import representatives_before                               # noqa: E402
assert Path(sys.modules["coflo.physical.mesh_scene"].__file__).resolve().is_relative_to(ROOT)
a, car, groups = s.adapter, s.carrier, s.groups
say(NAME, int(car.NP), "patches on", len(car.specs), "surfaces,", len(groups), "materials; domains (no surface response compiled):", sorted(clear))


def asked(patch, seed, count=512):
    """Share of ``count`` drawn directions at which the response at the patch's centre answers with light."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    u = torch.rand((count, 2), generator=gen, dtype=torch.float64, device="cuda")
    z, phi = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
    wi = torch.stack(((1 - z * z).sqrt() * torch.cos(phi), (1 - z * z).sqrt() * torch.sin(phi), z), 1)
    _, weight, valid = point_response(a, car, patch, [.5] * 4, [1., 1., 1.], seed=seed)(wi)
    return float((valid & (weight.sum(1) > 0)).double().mean())


def spectrum(g):
    path = kept(g)
    if not path.is_file(): return None
    d = torch.load(path, map_location="cpu", weights_only=False)
    return dict(file=str(path).replace("\\", "/"), sum=float(d["spectrum"].abs().sum()), same_material=d.get("bsdf") in (None, groups.info[g]["text"]))


out = dict(scene=NAME, patches=int(car.NP), surfaces=len(car.specs), groups=len(groups), domains=sorted(clear), coflo=str(Path(sys.modules["coflo"].__file__).resolve()), seeds={})
shares, lattice = {}, dict(candidates=0, disagree=0, patches=[])
for seed in (7, 0, 1, 2, 3):
    before, unverified, drawn = representatives_before(groups, per_group=1, seed=seed)
    former = groups.representatives(per_group=1, seed=seed, answering=False); former_unverified = list(groups.unverified)
    now = groups.representatives(per_group=1, seed=seed); rows = {}
    for g in before:
        pick, lands = drawn[g]; p = before[g][0][0]
        for q in pick[lands].tolist():                                  # every candidate that lands: the response itself, and what the repaired function says of it
            if q not in shares: shares[q] = asked(q, 7 + g)
        said = groups._answers(pick[lands], torch.full((int(lands.sum()), 4), .5, dtype=torch.float64, device="cuda")).tolist()
        for q, x in zip(pick[lands].tolist(), said):
            lattice["candidates"] += 1
            if x != (shares[q] > 0): lattice["disagree"] += 1; lattice["patches"].append(dict(seed=seed, group=g, patch=q, lattice=x, share=shares[q]))
        share = shares[p] if p in shares else asked(p, 7 + g)
        rows[g] = dict(bsdf=groups.info[g]["bsdf"], id=groups.info[g]["id"], surfaces=len(groups.info[g]["surfaces"]), domain=g in clear, candidates=len(pick), lands=int(lands.sum()),
                       answer=int(sum(said)), before=p, before_lands=bool(lands[pick == p][0]), before_share=share, former=former[g][0][0], now=now[g][0][0],
                       former_equal=former[g] == before[g], now_equal=now[g] == before[g], unverified=g in groups.unverified, silent=g in groups.silent)
        if seed == 7: rows[g]["kept"] = spectrum(g)
    changed = [g for g in rows if not rows[g]["now_equal"]]
    out["seeds"][seed] = dict(groups=rows, former_to_the_bit=all(r["former_equal"] for r in rows.values()) and former_unverified == unverified, changed=changed,
                              valid_changed=[g for g in changed if rows[g]["before_share"] > 0], silent_before=[g for g in rows if not rows[g]["before_share"] > 0],
                              silent_before_surface=[g for g in rows if not rows[g]["before_share"] > 0 and g not in clear], silent_now=sorted(groups.silent), unverified=sorted(groups.unverified))
    e = out["seeds"][seed]
    say(f"seed {seed}: {len(rows)} groups; former = before to the bit: {e['former_to_the_bit']}; picks that differ now: {e['changed']} (of them with a response before: {e['valid_changed']}); "
        f"before without a response: {e['silent_before']} (surfaces that are no domain: {e['silent_before_surface']}); silent now: {e['silent_now']}; unverified: {e['unverified']}")
    for g in changed:
        r = rows[g]; say(f"   group {g} {r['bsdf']} {r['id']}: {r['before']} (lands {r['before_lands']}, answers at {100 * r['before_share']:.1f} % of 512) -> {r['now']} (answers at {100 * asked(r['now'], 7 + g):.1f} %); kept response: {r.get('kept')}")
    for g in e["silent_before_surface"]:
        if g not in changed: r = rows[g]; say(f"   group {g} {r['bsdf']} {r['id']} stays silent: pick {r['before']}, lands {r['lands']} of {r['candidates']}, of them answer {r['answer']}; kept response: {r.get('kept')}")
out["lattice"] = lattice
say(f"the 64 directions of the lattice against 512 drawn ones, {lattice['candidates']} candidates that land: {lattice['disagree']} differ", lattice["patches"][:6])
if NAME == "lego":                                                      # as lego.py asks: 16 a group, and it takes the first that answers
    before, _, _ = representatives_before(groups, per_group=16, seed=7); now = groups.representatives(per_group=16, seed=7); rows = {}
    for g in before:
        first = next((p for p, _, _ in before[g] if shares.get(p, 0) > 0), None) if g not in clear else None
        rows[g] = dict(before=[p for p, _, _ in before[g]], now=[p for p, _, _ in now[g]], same_patches=sorted(p for p, _, _ in before[g]) == sorted(p for p, _, _ in now[g]), first_that_answers_before=first,
                       now_first=now[g][0][0], workaround_agrees=first is None or first == now[g][0][0])
    out["sixteen"] = rows
    say("16 a group: the first that answers among the former picks is the first pick now in every group that is compiled:", all(r["workaround_agrees"] for r in rows.values()), "| the same 16 patches:", all(r["same_patches"] for r in rows.values()))
t = {}
for name, how in (("former", dict(answering=False)), ("now", {})):
    groups.representatives(per_group=1, seed=7, **how); laps = []
    for _ in range(5):
        torch.cuda.synchronize(); b = time.perf_counter(); groups.representatives(per_group=1, seed=7, **how); torch.cuda.synchronize(); laps.append(1e3 * (time.perf_counter() - b))
    t[name] = sorted(laps)[2]
out["ms"] = t; out["memory"] = device_gb()
say(f"representatives(): {t['former']:.0f} ms former, {t['now']:.0f} ms now; card {out['memory'][0]:.1f} GB in use, torch at most {out['memory'][2]:.1f} GB")
json.dump(out, open(OUT, "w"), indent=1); sys.stdout.flush(); os._exit(0)
