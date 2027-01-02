"""probe.py OUT.json: worklog 179: why MaterialGroups.representatives gives Lego's sand-coloured plate (group 6, seed 7) patch 3984, whose compiled response is zero.

For every candidate of every group (16 a group, as representatives draws them): whether the probe ray of the compilation lands on the patch's own surface (``_lands``: the only thing asked until now); what that ray meets
(distance, which side of the triangle, which side of the shading frame after ``facing``); and whether the response itself answers: coflo.physical.response_sampling.point_response asked at 512 directions.
For group 6: the response compiled at patch 3984 and at the next candidate (64 directions a node), whose sums are predicted to be 0 and not 0. And for every patch of the carrier: lands, and shows its front."""
import json, math
from first import ROOT, helper, device_gb
helper("coflo159", "coflo179")
import lego as L                                                        # noqa: E402
from lego import *                                                      # noqa: E402,F401,F403
import drjit as dr                                                      # noqa: E402
from coflo.physical.interop import bool_torch, index_torch, to_dr3, to_torch3   # noqa: E402
from coflo.physical.tracing import facing, sided                        # noqa: E402
from before import representatives_before                               # noqa: E402

out = sys.argv[1]
s = L.Lego(512); a, car, groups = s.adapter, s.carrier, s.groups
clear = set(groups.of_spec[s.domains].tolist())
reps, unverified, drawn = representatives_before(groups, per_group=16, seed=7)
say("unverified", unverified, "| domains", sorted(clear))


def meets(patch):
    """What the probe ray of the compilation meets at the centres of these patches."""
    q = torch.full((len(patch), 4), .5, dtype=torch.float64, device="cuda")
    p, n, _ = car.rays(patch, torch.zeros_like(patch), q)
    _, _, _, t, b, nn = car.locate(car.patch_surface[patch], p, patch=patch)
    ray = mi.Ray3f(to_dr3(p + nn * 1e-3, mi.Point3f), to_dr3(-nn))
    si = a.scene.ray_intersect(ray)
    index = a.shape_index(si)
    own = bool_torch(si.is_valid()) & (index_torch(index) == car.patch_surface[patch])
    geometric = (to_torch3(si.n) * nn).sum(1)                           # the triangle's normal against the patch's
    if sided(a):
        si = facing(a, si, index, ray.d)
    wi = si.to_local(to_dr3(nn))
    return dict(own=own, t=si.t.torch().double(), geometric=geometric, front=wi.z.torch().double(), normals=(n * nn).sum(1), prim=index_torch(si.prim_index), hit=index_torch(index), p=p, nn=nn)


def answers(patch, scale, seed, count=512):
    """(share of the directions that get an answer, sum of the weights) of the response at the patch's centre."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    u = torch.rand((count, 2), generator=gen, dtype=torch.float64, device="cuda")
    z, phi = torch.sqrt(u[:, 0]), 2 * math.pi * u[:, 1]
    wi = torch.stack(((1 - z * z).sqrt() * torch.cos(phi), (1 - z * z).sqrt() * torch.sin(phi), z), 1)
    _, weight, valid = point_response(a, car, patch, [.5] * 4, scale, seed=seed)(wi)
    return float(valid.double().mean()), float(weight[valid].sum())


rows = {}
for g, (pick, lands) in drawn.items():
    info = groups.info[g]
    m = meets(pick)
    rows[g] = dict(bsdf=info["bsdf"], id=info["id"], surfaces=info["surfaces"], domain=g in clear, patches=int((groups.patch_group == g).sum()), candidates=[])
    for k, patch in enumerate(pick.tolist()):
        share, total = (math.nan, math.nan) if g in clear else answers(patch, [1., 1., 1.], 7 + g)
        rows[g]["candidates"].append(dict(patch=patch, surface=car.specs[int(car.patch_surface[patch])].shape_id, lands=bool(lands[k]), own=bool(m["own"][k]), t=float(m["t"][k]), geometric=float(m["geometric"][k]),
                                          front=float(m["front"][k]), normals=float(m["normals"][k]), hit=int(m["hit"][k]), prim=int(m["prim"][k]), answered=share, weights=total,
                                          area=float(car.patch_area[patch])))
    c = rows[g]["candidates"]
    say(f"group {g} {info['bsdf']} {info['surfaces']}: first pick {reps[g][0][0]}; lands {sum(x['lands'] for x in c)} of {len(c)}; answers {sum(x['answered'] > 0 for x in c)}; lands and is silent: {[x['patch'] for x in c if x['lands'] and not x['answered'] > 0]}")
    for x in c:
        if x["lands"] and not x["answered"] > 0 and g not in clear:
            say("   silent:", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in x.items()})

# the response compiled at the pick that was given, and at the first candidate that answers
g, found = 6, {}
for p, q, scale in reps[g]:
    K = AngularCompiler(car.nz, car.nphi, 7, 11).compile([point_response(a, car, p, q, scale, seed=7 + g)], 64, seed=7 + 31 * g)
    found[p] = float(RotationOperator(K, car.nz, car.nphi).spectrum.abs().sum()); del K
    say(f"group {g}, patch {p}: compiled response, sum of the spectrum {found[p]:.6g}")
    if found[p] > 0:
        break
kept = torch.load(L.KEPT / "material_6_1024_7.pt", map_location="cuda", weights_only=False)
say("kept response of group 6: sum of the spectrum", float(kept["spectrum"].abs().sum()))

# every patch of the carrier
every = torch.arange(car.NP, device="cuda"); M = {k: [] for k in ("own", "front", "geometric", "t")}
for part in every.split(2048):
    m = meets(part)
    for k in M: M[k].append(m[k])
M = {k: torch.cat(v) for k, v in M.items()}
silent = M["own"] & ~(M["front"] > 1e-7)
by = {}
for k, spec in enumerate(car.specs):
    on = car.patch_surface == k
    by[spec.shape_id] = dict(patches=int(on.sum()), lands=int((on & M["own"]).sum()), back=int((on & silent).sum()), group=int(groups.of_spec[k]), two_sided=bool(spec.two_sided), domain=bool(s.domains[k]),
                             area_back=float(car.patch_area[on & silent].sum() / car.patch_area[on].sum()))
    say(f"{spec.shape_id}: {by[spec.shape_id]}")
big = torch.zeros(car.NP, dtype=torch.bool, device="cuda")
for g, patches in groups.coverage():
    if len(patches): big[patches[car.patch_area[patches] >= .5 * car.patch_area[patches].max()]] = True
say("patches that land and show their back:", int(silent.sum()), "of", car.NP, "| among the large ones that can be drawn:", int((silent & big).sum()), "of", int(big.sum()))
at = 3984; m = meets(torch.tensor([at], device="cuda"))
say(f"patch {at}: point {m['p'][0].tolist()}, normal {m['nn'][0].tolist()}, ray meets after {float(m['t'][0]):.6g} (it starts 1e-3 above), triangle {int(m['prim'][0])} of surface {int(m['hit'][0])}, its normal against the patch's {float(m['geometric'][0]):.4f}, "
    f"front {float(m['front'][0]):.4f}, rays' normal against locate's {float(m['normals'][0]):.4f}")
json.dump(dict(groups=rows, compiled=found, kept=float(kept["spectrum"].abs().sum()), surfaces=by, silent=int(silent.sum()), silent_large=int((silent & big).sum()), large=int(big.sum()), patches=int(car.NP),
               silent_patches=torch.nonzero(silent)[:, 0].tolist(), memory=device_gb()), open(out, "w"), indent=1)
sys.stdout.flush(); os._exit(0)
