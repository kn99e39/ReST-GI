"""Evaluation of WL145: python evaluate145.py moments|edits|images --records DIR --models DIR --out DIR

moments  S E of every arm against the light-traced target on the held placements (E1)
edits    factors and state after rigid edits: recomputed against kept, selective against full, seconds (E2)
images   the camera's H band with every arm against path tracing at the poses of WL142 (E3)"""
import argparse, json, time
from pathlib import Path
import lib145 as B
from lib145 import L, S, np, torch, GT, Relation, LocalGeometry
from coflo.transport.records import CouplingRecords, SourceRecords

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=("moments", "edits", "images")); ap.add_argument("--records", required=True); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--carrier", default="P", choices=("P", "C"), help="edits only: analytic objects or the mesh carrier moved by set_pose")
ap.add_argument("--reference-spp", type=int, default=4096); ap.add_argument("--launches", type=int, default=32)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
room = B.Room(a.carrier)
nets = {}
for path in sorted(Path(a.models).glob("[AZL]_*.pt")):
    c = torch.load(path, map_location="cpu", weights_only=False)
    nets[path.stem] = B.model(c["arm"]).to("cuda").eval()
    nets[path.stem].load_state_dict(c["state"])
P = room.local.P
moved = {e: torch.as_tensor(L.moved_patches(room.fx, e), device="cuda") for e in L.EDITS}


def moments_():
    views = dict(node=lambda x: x, bin=lambda x: x.sum(2), space=lambda x: x.view(P, 64, 25, 121, 3).sum((1, 3)), patch=lambda x: x.sum((1, 2)))
    res = {}
    for path in sorted((Path(a.records) / "test").glob("*.pt")):
        d = torch.load(path, map_location="cpu", weights_only=False)
        u = B.Unit(room, d)
        t, again = u.target.float(), d["again"].to("cuda").float()
        mean = {k: .5 * (f(t) + f(again)) for k, f in views.items()}
        row = dict(noise={k: float((f(t) - f(again)).norm() / 2 / mean[k].norm()) for k, f in views.items()})     # noise of the mean
        del t, again
        for name, net in nets.items():
            p = B.SCALE * B.outgoing(name[0], net, room, u)
            row[name] = {k: float((f(p) - mean[k]).norm() / mean[k].norm()) for k, f in views.items()}
            row[name]["flux"] = (p.sum((0, 1, 2)) / mean["patch"].sum(0)).tolist()
            del p
        res[path.stem] = row
        print(path.stem, "noise", round(row["noise"]["space"], 4), {n: round(row[n]["space"], 4) for n in nets}, flush=True)
        torch.cuda.empty_cache()
    (out / "moments.json").write_text(json.dumps(res, indent=1))


def patch_equal(x, y):
    return (x.reshape(P, -1) == y.reshape(P, -1)).all(1)


@torch.no_grad()
def canonical_factors(net, geo):
    t = net.tokens(geo)
    tb = net._tb(t, geo)
    f = torch.nn.functional.softplus
    return {"c": f(net.head_c(tb)), "Q": f(net.head_Q(t)), "P": f(net.head_P(t)), "a": f(net.head_a(tb))}


@torch.no_grad()
def state(net, factors, relation, m, geo=room.local):
    O = net.outgoing(factors, geo, relation, m)
    return torch.cat([net.decode(factors, geo, relation, O, p) for p in torch.arange(P, device="cuda").split(48)])


def edits_():
    SEED = 145901
    rec, src = CouplingRecords(room.fx.carrier, B.PER_ADDRESS, B.RECORD_SEED), SourceRecords(room.fx.carrier, 1 << 22, 8, SEED)
    rec.build(room.fx.adapter); src.build(room.fx.adapter)
    rest = (rec.snapshot(), src.snapshot())
    seed = 145902
    canon = {}

    def geometry(fx):
        F, o = B.form_factors(fx.adapter, fx.carrier, 4096, seed)
        geo = B.PatchGeometry(fx.carrier, F, o, room.response, B.FRAME)
        blind = B.PatchGeometry.from_dict(geo.to_dict()); blind.x[:, B.OPEN] = 0.
        return dict(A=geo, Z=blind)
    mom = lambda s, car: torch.einsum("rn,pbnc->pbrc", B.bin_moment_basis(7, 7, "cuda"), s.apply(B.FunctionalField(car, 7, 7)).values.view(P, 64, -1, 3).float())
    geo0, m0 = geometry(room.fx), mom(src, room.fx.carrier)
    kept, stale = {}, {}
    for n, net in nets.items():
        with torch.no_grad():
            kept[n] = net.factors(room.local) if n[0] == "L" else canonical_factors(net, geo0[n[0]])
        if n[0] == "L":
            stale[n] = state(net, kept[n], Relation.of(room.sender, rec), m0)
    sync = L.sync
    res = {}
    for e in L.EDITS:
        fx = L.fixture(room.arm, e)
        mv, geo = moved[e], geometry(fx)
        local = LocalGeometry(fx.carrier, GT.patch_response_features(fx.carrier, fx.group_scale, room.fx.ops))
        row = dict(moved=int(mv.sum()), arms={})
        rec.restore(rest[0]); src.restore(rest[1])
        t0 = sync(); u1 = rec.update(fx.adapter, fx.carrier); t1 = sync(); u2 = src.update(fx.adapter, fx.carrier); t2 = sync()
        row["records"] = dict(update=u1, seconds=t1 - t0); row["source"] = dict(update=u2, seconds=t2 - t1)
        r_sel, m_sel, table = Relation.of(room.sender, rec), mom(src, fx.carrier), rec.snapshot()
        t0 = sync(); rec.build(fx.adapter, fx.carrier); t1 = sync(); src.build(fx.adapter, fx.carrier); t2 = sync()
        row["records"]["full_seconds"], row["source"]["full_seconds"] = t1 - t0, t2 - t1
        r_full, m_full = Relation.of(room.sender, rec), mom(src, fx.carrier)
        row["records"]["compare"] = {k: v for k, v in L.compare(table, rec.snapshot(), fx.carrier).items() if k != "rows"}
        change = (rest[0]["patch"].to("cuda") != rec.patch) | (rest[0]["bin"].to("cuda") != rec.bin)
        row["records"]["changed_address"] = float(change.double().mean())
        for n, net in nets.items():
            with torch.no_grad():
                new = net.factors(local) if n[0] == "L" else canonical_factors(net, geo[n[0]])
            q = {}
            for k in new:
                x, y = kept[n][k], new[k]
                eq = patch_equal(x, y)
                rel = ((x - y).reshape(P, -1).norm(dim=1) / x.reshape(P, -1).norm(dim=1))
                q[k] = dict(moved_equal=float(eq[mv].double().mean()), still_equal=float(eq[~mv].double().mean()),
                            still_median=float(rel[~mv].median()), still_max=float(rel[~mv].max()), moved_median=float(rel[mv].median()), moved_max=float(rel[mv].max()))
            row["arms"][n] = dict(factors=q)
            if n[0] == "L":
                full = state(net, new, r_full, m_full, local)
                sel = state(net, kept[n], r_sel, m_sel)
                d = lambda x: float((x - full).double().norm() / full.double().norm())
                t0 = sync(); net.factors(local); t1 = sync(); net.outgoing(kept[n], room.local, r_sel, m_sel); t2 = sync()
                row["arms"][n].update(selective=d(sel), stale_state=d(stale[n]), stale_relation=d(state(net, kept[n], Relation(room.sender, rest[0]["patch"], rest[0]["bin"], rest[0]["q"]), m_full)),
                                      seconds=dict(factors=t1 - t0, propagate=t2 - t1))
                t0 = sync(); state(net, kept[n], r_sel, m_sel); row["arms"][n]["seconds"]["state"] = sync() - t0
                del full, sel
            else:
                t0 = sync(); net(geo[n[0]], m_full, torch.arange(P, device="cuda").split(48)[0]); row["arms"][n]["seconds"] = dict(tokens_and_first_chunk=sync() - t0)
            del new
        res[e] = row
        print(e, "traced", round(u1["traced"] / u1["records"], 4), "changed", round(row["records"]["changed_address"], 4),
              {n: (min(v["still_equal"] for v in r["factors"].values()), min(v["moved_equal"] for v in r["factors"].values()), r.get("selective"), r.get("stale_state")) for n, r in row["arms"].items()}, flush=True)
        L.release()
    (out / f"edits_{a.carrier}.json").write_text(json.dumps(res, indent=1))


def images_():
    """H = b_2 + b_3 + S C S E of coflo.transport.compose with each arm as the generator, read by the fixture camera."""
    current = {}

    def incident(net, geometry, source):
        fx, u = current["fx"], current["unit"]
        E = B.FunctionalField(fx.carrier, 7, 7)
        m = net.moments(source.values, P, 64)
        u.moments = m
        arm = "L" if hasattr(net, "node_modes") and hasattr(net, "head_d") else ("A" if net.rounds else "Z")
        v = E.values.view(P, 64, -1, 3)
        with torch.no_grad():
            for p in torch.arange(P, device="cuda").split(48):
                v[p] = B.incident(arm, net, u, p)
        return E
    GT.global_incident = incident
    first = {n: net for n, net in nets.items()}
    names = list(first)
    for i, pose in enumerate(("rest", *L.EDITS)):
        path = out / f"images_{pose}.npz"
        if path.exists():
            continue
        t0 = time.time()
        fx = L.fixture(room.arm, pose)
        fx.ops, fx.spatial = room.fx.ops, room.fx.spatial
        d = torch.load(Path(a.records) / "test" / f"{pose}.pt", map_location="cpu", weights_only=False); d.pop("target"); d.pop("again")
        current.update(fx=fx, unit=B.Unit(room, d))
        kept = {}
        S.coflo_response(fx.adapter, fx.carrier, fx.ops, fx.spatial, lambda n, f: kept.__setitem__(n, f.values.cpu()), launches=a.launches, packets=1 << 22,
                         seed=145801 + 1000 * i, generator=first[names[0]], geometry=True, arms={n: first[n] for n in names[1:]})
        kept[f"learned_{names[0]}"] = kept.pop("learned")
        L.release()
        bands = {}
        base = kept["single"] + kept["explicit"]
        for n in names:
            b = S.read_bands(fx, base + kept[f"learned_{n}"], spp=256, seed=L.CAMERA_SEED, readouts=("A",))
            bands[f"H_{n}"] = b["H_A"].astype(np.float32); L.release()
        bands["H_none"] = S.read_bands(fx, base, spp=256, seed=L.CAMERA_SEED, readouts=("A",))["H_A"].astype(np.float32)
        bands.update({k: b[k].astype(np.float32) for k in ("EMIT", "L1", "L2")}); L.release()
        refs = [S.reference_bands(fx, B.DEPTH, a.reference_spp, 145700 + 10 * i + k) for k in range(2)]
        bands["reference"], bands["reference_b"] = (r.astype(np.float32) for r in refs)
        masks = {f"mask_{k}": v.astype(np.float32) for k, v in S.object_masks(fx, spp=16).items()}
        np.savez_compressed(path, **bands, **masks)
        r = .5 * (bands["reference"][3] + bands["reference_b"][3])
        print(pose, {n: round(float(bands[f"H_{n}"].mean() / r.mean()), 4) for n in (*names, "none")}, round(time.time() - t0, 1), "s", flush=True)
        del kept, base; L.release()


dict(moments=moments_, edits=edits_, images=images_)[a.what]()
