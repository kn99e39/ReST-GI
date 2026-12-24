"""WL143 (provisional number): what the canonical Global generator depends on, and what a rigid edit invalidates.

    python run_audit.py --arm P --out results/coflo143/primary --generator area_generator_final.pt

Measurement only (worklog 143, section 3). The fixture, the arms and the edits are those of WL142 (`lib142`). For
every edit the generator's inputs, tokens, factors, sender terms and its incident Global state are compared with those
of the rest pose, for the trained checkpoint and for an untrained generator. For the trained checkpoint the outgoing
Global contribution S E of the full recomputation and of every partial refresh is also read by the fixture camera.
Writes audit_<arm>.json, maps_<arm>.npz and renders_<arm>.npz.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "coflo142")]
import lib142 as L                                                              # noqa: E402
from lib142 import S, np, torch                                                 # noqa: E402
import torch.nn.functional as Fn                                                # noqa: E402
from coflo.training import global_training as GT                                # noqa: E402
from coflo.transport.compose import _source                                     # noqa: E402
from coflo.transport.field import FunctionalField                               # noqa: E402
from coflo.transport.operator import apply_response                             # noqa: E402
from coflo.transport.generator import GlobalGenerator, PatchGeometry            # noqa: E402
from coflo.transport.relations import form_factors                              # noqa: E402

FRAME = ((0.0, 0.0, 1.2), 1.5)                       # the frame of WL141's learned interface run
COLUMNS = dict(position=(0, 3), normal=(3, 6), tangent=(6, 9), log_area=(9, 10), response=(10, 26), open_fraction=(26, 27))
RELATION_RAYS = 4096                                  # the value of the checkpoint's training protocol
RELATION_SEEDS = (143001, 143002)
SOURCE = dict(packets=1 << 22, launches=8, seed=143101)
UNTRAINED_SEED = 143900
CHUNK = 64


def geometry(fx, seed):
    """The generator's source-independent inputs of the fixture's current geometry, and the seconds of its parts."""
    car = fx.carrier
    t0 = L.sync()
    F, open_fraction = form_factors(fx.adapter, car, RELATION_RAYS, seed)
    t1 = L.sync()
    response = GT.patch_response_features(car, fx.group_scale, fx.ops)
    geo = PatchGeometry(car, F, open_fraction, response, FRAME)
    return geo, dict(relation_s=t1 - t0, features_s=L.sync() - t1)


def mixed(base, other, columns=(), relation=False, directions=False):
    """``base`` with the named feature columns, the relation F and / or the world bin directions of ``other``."""
    d = dict(x=base.x.clone(), bin_world=base.bin_world.clone(), bin_local=base.bin_local, F=base.F)
    for name in columns:
        a, b = COLUMNS[name]
        d["x"][:, a:b] = other.x[:, a:b]
    if relation:
        d["F"] = other.F
    if directions:
        d["bin_world"] = other.bin_world.clone()
    return PatchGeometry.from_dict(d, device=base.x.device)


@torch.no_grad()
def trace(model, geo, means=None):
    """Tokens after the input layer and after every round, and the round means g. ``means`` replaces the round means
    (a counterfactual: the global mean held at another geometry's)."""
    t = model.inp(geo.x)
    tokens, found = [t], []
    for l in range(model.rounds):
        m = geo.F @ model.msg[l](t)
        g = model.glb[l](t).mean(0, keepdim=True)
        found.append(g)
        if means is not None:
            g = means[l]
        t = t + model.upd[l](torch.cat([t, m, g.expand_as(t)], 1))
        tokens.append(t)
    return tokens, found


@torch.no_grad()
def factors(model, geo, t):
    """The four source-independent factors of every patch, flattened per patch: c, Q, P, a."""
    P = geo.P
    a = torch.cat([Fn.softplus(model.head_a(model._tb(t, geo, torch.arange(p, min(p + CHUNK, P), device=t.device)))).reshape(-1, geo.NB * 3 * model.R_out * model.K)
                   for p in range(0, P, CHUNK)])
    return dict(c=Fn.softplus(model.head_c(model._tb(t, geo))).reshape(P, -1), Q=Fn.softplus(model.head_Q(t)).reshape(P, -1),
                P=Fn.softplus(model.head_P(t)).reshape(P, -1), a=a)


@torch.no_grad()
def sender_terms(model, geo, t, moments):
    """The terms Q_j u_j of the common Global latent, one per sender patch: [P, 3 * RHO]."""
    u = model.sender_latent(t, geo, moments)
    Q = Fn.softplus(model.head_Q(t)).view(geo.P, 3, model.RHO, model.K)
    return torch.einsum("pcrk,pck->pcr", Q, u).reshape(geo.P, -1)


@torch.no_grad()
def incident(model, geo, t, moments):
    """The incident Global state [P * NB * per, 3] from the tokens t (the generator's application with given tokens)."""
    z = model.receiver_latent(t, model.sender_latent(t, geo, moments))
    out = torch.empty((geo.P, geo.NB, model.per, 3), dtype=torch.float32, device=t.device)
    for p in range(0, geo.P, CHUNK):
        patches = torch.arange(p, min(p + CHUNK, geo.P), device=t.device)
        out[patches] = model.decode(t, geo, z, patches)
    return out.view(-1, 3)


def relative(a, b):
    """Per patch: |b - a| / |a| (L2 over the patch's entries). [P] float64 numpy."""
    x, y = a.reshape(a.shape[0], -1).double(), b.reshape(b.shape[0], -1).double()
    return ((y - x).norm(dim=1) / x.norm(dim=1).clamp_min(1e-300)).cpu().numpy()


def absolute(a, b):
    """Per patch: largest absolute difference of the patch's entries. [P] float64 numpy."""
    return (b.reshape(b.shape[0], -1).double() - a.reshape(a.shape[0], -1).double()).abs().amax(1).cpu().numpy()


def field_change(a, b, patches):
    """Per patch L1 difference of two states / mean patch L1 of a, and the total relative L1 (WL142's measure)."""
    d = (b - a).abs().view(patches, -1).sum(1, dtype=torch.float64)
    ref = a.abs().view(patches, -1).sum(1, dtype=torch.float64)
    return (d / ref.mean().clamp_min(1e-300)).cpu().numpy(), float(d.sum() / ref.sum().clamp_min(1e-300))


def summary(change, moved, total=None):
    out = L.change_summary(change, moved)
    for name, sel in (("moved", moved), ("stationary", ~moved)):
        out[name]["above_1e-06"] = float((change[sel] > 1e-6).mean()) if sel.any() else 0.0
    if total is not None:
        out["total"] = total
    return out


def inputs(rest, edit, moved):
    """Change of the generator's inputs between the rest geometry and the edited one."""
    out = {name: summary(absolute(rest.x[:, a:b], edit.x[:, a:b]), moved) for name, (a, b) in COLUMNS.items()}
    out["bin_world"] = summary(absolute(rest.bin_world, edit.bin_world), moved)
    row = (edit.F - rest.F).abs().sum(1, dtype=torch.float64).cpu().numpy()                 # L1 change of a patch's relation row
    out["relation_row_l1"] = summary(row, moved)
    differ = edit.F != rest.F
    still = ~torch.as_tensor(moved, device=differ.device)
    out["relation"] = dict(entries=int(differ.numel()), entries_changed=int(differ.sum()), rows_changed=int(differ.any(1).sum()),
                           stationary_rows_changed=int(differ[still].any(1).sum()), stationary_rows=int(still.sum()),
                           nonzero_entries_rest=int((rest.F > 0).sum()), stationary_pairs=int(still.sum()) ** 2,
                           stationary_pairs_changed=int(differ[still][:, still].sum()))
    return out, row


def render(fx, model, values, readout, spp):
    """The camera's H band [pixels, 3] of the outgoing Global contribution S E of an incident Global state E."""
    g = apply_response(FunctionalField(fx.carrier, model.s, model.a, values=values.to(L.DEV)), fx.ops, fx.spatial)
    host = g.values.cpu()
    del g
    L.release()
    band = S.read_bands(fx, host, spp=spp, seed=L.CAMERA_SEED, readouts=(readout,))[f"H_{readout}"]
    L.release()
    return band.astype(np.float32)


def audit(model, geo0, geo1, m0, m1, moved, keep=None, states=None):
    """One generator, one edit. keep: dict that receives per-patch arrays for the figures; states: dict that receives
    the incident Global states of the full recomputation and of the partial refreshes."""
    P = geo0.P
    mv = torch.as_tensor(moved, device=geo0.x.device)
    out = {}
    # tokens: the full edit, and three counterfactuals that separate the pathways
    t0, g0 = trace(model, geo0)
    t1, g1 = trace(model, geo1)
    variants = dict(
        full=t1,
        features_only=trace(model, mixed(geo0, geo1, ("position", "normal", "tangent"), directions=True))[0],
        relation_only=trace(model, mixed(geo0, geo1, ("open_fraction",), relation=True))[0],
        full_with_rest_means=trace(model, geo1, g0)[0])
    out["tokens"] = {name: [summary(relative(t0[l], ts[l]), moved) for l in range(model.rounds + 1)] for name, ts in variants.items()}
    out["round_means"] = [float((g1[l] - g0[l]).norm() / g0[l].norm()) for l in range(model.rounds)]
    # factors of the full edit
    f0, f1 = factors(model, geo0, t0[-1]), factors(model, geo1, t1[-1])
    out["factors"] = {k: summary(relative(f0[k], f1[k]), moved) for k in f0}
    del f0, f1
    # sender terms of the common Global latent: g = sum_j Q_j u_j
    s00, s11 = sender_terms(model, geo0, t0[-1], m0), sender_terms(model, geo1, t1[-1], m1)
    s10, s01 = sender_terms(model, geo1, t1[-1], m0), sender_terms(model, geo0, t0[-1], m1)
    scale = s00.double().norm(dim=1).mean().clamp_min(1e-300)
    term = lambda x: ((x - s00).double().norm(dim=1) / scale).cpu().numpy()
    latent = lambda x: float((x.sum(0) - s00.sum(0)).double().norm() / s00.sum(0).double().norm())
    out["sender_terms"] = dict(both=summary(term(s11), moved, latent(s11)), factors_only=summary(term(s10), moved, latent(s10)),
                               source_only=summary(term(s01), moved, latent(s01)))
    # incident Global state: change by cause, and the error of partial refreshes against the full recomputation
    e00 = incident(model, geo0, t0[-1], m0)
    e11 = incident(model, geo1, t1[-1], m1)
    change = {}
    change["both"] = field_change(e00, e11, P)
    change["factors_only"] = field_change(e00, incident(model, geo1, t1[-1], m0), P)
    e01 = incident(model, geo0, t0[-1], m1)
    change["source_only"] = field_change(e00, e01, P)
    out["state_change"] = {k: summary(c, moved, total) for k, (c, total) in change.items()}
    error = {}
    error["stale_state"] = field_change(e11, e00, P)                               # nothing refreshed
    error["source_refreshed"] = field_change(e11, e01, P)                          # factors of the rest geometry, edited source
    t_mix = torch.where(mv[:, None], t1[-1], t0[-1])                               # tokens of the edited patches refreshed only
    geo_mix = mixed(geo0, geo1, directions=True)                                   # (world bin directions change on edited patches only)
    e_mix = incident(model, geo_mix, t_mix, m1)
    error["source_and_edited_patches_refreshed"] = field_change(e11, e_mix, P)
    t_frozen = variants["full_with_rest_means"][-1]                                # everything refreshed except the round means
    e_frozen = incident(model, geo1, t_frozen, m1)
    error["all_but_round_means_refreshed"] = field_change(e11, e_frozen, P)
    if states is not None:
        states.update(full=e11.cpu(), stale_state=e00.cpu(), source_refreshed=e01.cpu(), source_and_edited_patches_refreshed=e_mix.cpu(),
                      all_but_round_means_refreshed=e_frozen.cpu())             # on the host: rendered one at a time
    out["refresh_error"] = {k: summary(c, moved, total) for k, (c, total) in error.items()}
    if keep is not None:
        keep.update(token_full=relative(t0[-1], t1[-1]), token_features_only=relative(t0[-1], variants["features_only"][-1]),
                    token_relation_only=relative(t0[-1], variants["relation_only"][-1]),
                    token_rest_means=relative(t0[-1], variants["full_with_rest_means"][-1]),
                    **{f"state_{k}": c for k, (c, _) in change.items()}, **{f"error_{k}": c for k, (c, _) in error.items()})
    return out


def checks(model, geo0, source0):
    """Implementation checks of this harness against the package's own application."""
    t = trace(model, geo0)[0][-1]
    mine = incident(model, geo0, t, model.moments(source0.values, geo0.P, geo0.NB))
    theirs = GT.global_incident(model, geo0, source0).values
    return dict(tokens_equal_package=bool(torch.equal(t, model.tokens(geo0))),
                state_max_abs_difference=float((mine - theirs.to(mine.dtype)).abs().max()), state_scale=float(theirs.abs().max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=tuple(L.ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--generator", required=True)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--spp", type=int, default=256, help="camera samples per pixel of the rendered Global contribution (one pass)")
    ap.add_argument("--coarse", action="store_true", help="development only: a coarse carrier")
    ap.add_argument("--seed-shift", type=int, default=0, help="development only: added to the relation and source seeds")
    args = ap.parse_args()
    relation_seeds = tuple(s + args.seed_shift for s in RELATION_SEEDS)
    source = dict(SOURCE, seed=SOURCE["seed"] + args.seed_shift)
    if args.coarse:
        S.WALL_PATCH = 1.5
        L.ARMS = {k: (kind, {n: 2 * v for n, v in sizes.items()}, base, ro) for k, (kind, sizes, base, ro) in L.ARMS.items()}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arm = args.arm
    trained, meta = GT.load(args.generator)
    torch.manual_seed(UNTRAINED_SEED)
    untrained = GlobalGenerator(**trained.config).to("cuda").eval()
    models = dict(trained=trained, untrained=untrained)
    fx0 = L.fixture(arm, "rest", args.resolution)
    car = fx0.carrier
    res = dict(arm=arm, patches=int(car.NP), bins=int(car.NB), generator=dict(path=str(args.generator), meta={k: str(v) for k, v in meta.items()},
               sha256=hashlib.sha256(Path(args.generator).read_bytes()).hexdigest(), parameters=int(sum(p.numel() for p in trained.parameters())),
               config=trained.config), relation_rays=RELATION_RAYS, relation_seeds=relation_seeds, source=source, frame=FRAME, edits={})
    geo0, seconds = geometry(fx0, relation_seeds[0])
    again, _ = geometry(fx0, relation_seeds[0])
    other, _ = geometry(fx0, relation_seeds[1])
    still = np.zeros(car.NP, bool)
    res["rest"] = dict(seconds=seconds, same_seed_repeat=dict(x_equal=bool(torch.equal(geo0.x, again.x)), F_equal=bool(torch.equal(geo0.F, again.F))),
                       relation_seed_floor=inputs(geo0, other, still)[0],
                       open_fraction=dict(mean=float(geo0.x[:, 26].mean()), max=float(geo0.x[:, 26].max())),
                       relation_density=float((geo0.F > 0).float().mean()))
    del again
    t0 = L.sync()
    source0 = _source(fx0.adapter, car, source["packets"], source["launches"], source["seed"])
    res["rest"]["source_s"] = L.sync() - t0
    res["checks"] = {name: checks(model, geo0, source0) for name, model in models.items()}
    res["rest"]["relation_seed_floor_state"] = {}
    for name, model in models.items():
        m0 = model.moments(source0.values, geo0.P, geo0.NB)
        a = incident(model, geo0, trace(model, geo0)[0][-1], m0)
        b = incident(model, other, trace(model, other)[0][-1], m0)
        c, total = field_change(a, b, car.NP)
        res["rest"]["relation_seed_floor_state"][name] = summary(c, still, total)
        t1 = L.sync()
        for _ in range(3):
            GT.global_incident(model, geo0, source0)
        res["rest"].setdefault("generator_s", {})[name] = (L.sync() - t1) / 3
        del a, b
    del other
    maps = dict(patch_rest=S.camera_maps(fx0.adapter, car)["patch"])
    readout = L.ARMS[arm][3]
    renders = {}
    for edit in L.EDITS:
        fx = L.fixture(arm, edit, args.resolution)
        fx.ops, fx.spatial = fx0.ops, fx0.spatial
        moved = L.moved_patches(fx, edit)
        geo1, seconds = geometry(fx, relation_seeds[0])
        t0 = L.sync()
        source1 = _source(fx.adapter, fx.carrier, source["packets"], source["launches"], source["seed"])
        seconds["source_s"] = L.sync() - t0
        row = dict(moved=list(L.MOVED[edit]), moved_patches=int(moved.sum()), seconds=seconds)
        row["inputs"], relation_row = inputs(geo0, geo1, moved)
        c, total = field_change(source0.values, source1.values, car.NP)
        row["source_state_change"] = summary(c, moved, total)
        maps[f"patch_{edit}"] = S.camera_maps(fx.adapter, fx.carrier)["patch"]
        maps[f"relation_row_{edit}"] = relation_row.astype(np.float32)
        maps[f"open_fraction_{edit}"] = absolute(geo0.x[:, 26:27], geo1.x[:, 26:27]).astype(np.float32)
        maps[f"source_{edit}"] = c.astype(np.float32)
        for name, model in models.items():
            keep, states = {}, ({} if name == "trained" else None)
            row[name] = audit(model, geo0, geo1, model.moments(source0.values, geo0.P, geo0.NB),
                              model.moments(source1.values, geo1.P, geo1.NB), moved, keep, states)
            for k, v in keep.items():
                maps[f"{name}_{k}_{edit}"] = v.astype(np.float32)
            if states is not None:                      # rendered: the camera reads S E at the edited pose
                L.release()
                t0 = L.sync()
                if "rest" not in renders:
                    renders["rest"] = render(fx0, model, states["stale_state"], readout, args.spp)
                for k, e in states.items():
                    renders[f"{k}_{edit}"] = render(fx, model, e, readout, args.spp)
                row["seconds"]["render_s"] = L.sync() - t0
                del states
        res["edits"][edit] = row
        t = row["trained"]
        print(arm, edit, json.dumps(dict(relation_rows_changed=row["inputs"]["relation"]["rows_changed"],
                                         tokens_stationary_above_1e_3=[r["stationary"]["above_0.001"] for r in t["tokens"]["full"]],
                                         state_change=t["state_change"]["both"]["total"], factors_only=t["state_change"]["factors_only"]["total"],
                                         source_refreshed_error=t["refresh_error"]["source_refreshed"]["total"])), flush=True)
        del geo1, source1, fx
        L.release()
    (out / f"audit_{arm}.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out / f"maps_{arm}.npz", **maps)
    np.savez_compressed(out / f"renders_{arm}.npz", readout=np.array(readout), **renders)
    print(arm, "done", flush=True)


if __name__ == "__main__":
    main()
