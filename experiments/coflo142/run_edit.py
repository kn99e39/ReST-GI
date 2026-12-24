"""WL142 E1-E4: joint endpoint records under rigid edits on the WL141 transport fixture (protocol: worklog 142, section 4).

    python run_edit.py --arm P --out results/coflo142/primary

Per record seed: records are traced at rest; for every edit the tables are updated selectively and, separately, rebuilt
in full at the edited state; tables and states are compared, the return to rest and a chain of consecutive edits are
checked. The first seed also writes camera images and the canonical coupling's same-seed rebuild for comparison.
Outputs: <out>/edits_<arm>_<seed>.json, <out>/images_<arm>.npz, <out>/units/state_R<arm>_<pose>_<seed>.npz (WL141 format).
"""
import argparse
import json
import time
from pathlib import Path

import lib142 as L
from lib142 import S, np, torch

SEEDS = (142001, 142002)
CANONICAL_SEEDS = (141001, 141002)


def write_unit(folder, name, bands, info):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{name}.tmp.npz"
    np.savez_compressed(tmp, info=np.array(json.dumps(info)), **bands)
    tmp.replace(folder / f"{name}.npz")


def unit_info(arm, pose, seed, fx, args, orders, state_s, read_s, records):
    car = fx.carrier
    return dict(arm="R" + arm, pose=pose, seed=seed, patches=int(car.NP), identity=car.identity, build_s=0.0, operators_s=0.0,
                per_surface={s.shape_id: int((car.patch_surface == i).sum()) for i, s in enumerate(car.specs)},
                launches=args.source_launches, packets=1 << args.source_packets, depth=args.depth, spp=args.spp, passes=args.passes,
                orders={str(k): v for k, v in orders.items() if k >= 2}, state=state_s, read=read_s,
                state_bytes=int(car.NP * car.NB * 25 * 121 * 3 * 4), records=records)


def run_seed(arm, seed, first, args, out, images, carry):
    readouts = ("A", "R") if L.ARMS[arm][0] != "primitive" else ("A",)
    units = Path(out) / "units"
    t_start = time.time()
    fx0 = L.fixture(arm, "rest", args.resolution)
    fxs = {}
    car = fx0.carrier
    park = L.Park(Path(out) / f"park_{arm}_{seed}")            # host copies of tables and states, as mapped files
    src = L.SourceRecords(car, 1 << args.source_packets, args.source_launches, seed)
    cpl = L.CouplingRecords(car, args.per_address, seed + 7)
    res = dict(arm=arm, seed=seed, patches=int(car.NP), bins=int(car.NB), identity=car.identity,
               records=dict(source=src.count, coupling=cpl.count, per_patch=cpl.block, per_bin=cpl.per_bin.tolist(),
                            source_bytes=src.nbytes(), coupling_bytes=cpl.nbytes()),
               per_surface={s.shape_id: int((car.patch_surface == i).sum()) for i, s in enumerate(car.specs)}, edits={})
    build = dict(source_s=src.build(fx0.adapter), coupling_s=cpl.build(fx0.adapter))
    L.release()
    snap0 = (park.table("rest_source", src), park.table("rest_coupling", cpl))
    rest = {}
    _, orders, apply_s = L.stages(fx0, src, cpl, args.depth, park.sink("rest", rest))
    build.update(apply_s=apply_s, valid_source=int((src.patch >= 0).sum()), valid_coupling=int((cpl.patch >= 0).sum()))
    res["rest"] = dict(build=build, orders=orders)
    t0 = L.sync()
    bands = L.read(fx0, rest["R"], args.spp, args.passes, readouts)
    write_unit(units, f"state_R{arm}_rest_{seed}", bands,
               unit_info(arm, "rest", seed, fx0, args, orders, build["source_s"] + build["coupling_s"] + apply_s, L.sync() - t0, res["records"]))
    if first:
        images["rest"] = bands
        images["patch_rest"] = S.camera_maps(fx0.adapter, car)["patch"]
        carry["b2"] = rest["b2"].clone()
        can = {"rest": L.canonical_single(fx0, args.launches, 1 << args.packets, CANONICAL_SEEDS[0])}
        other, _ = L.canonical_single(fx0, args.launches, 1 << args.packets, CANONICAL_SEEDS[1])
        change, total = L.patch_change(can["rest"][0], other, car.NP)
        res["canonical_seed_floor"] = dict(total=total, all=L.change_summary(change, np.zeros(car.NP, bool))["stationary"], seconds=can["rest"][1])
        del other
    elif "b2" in carry:                         # the records' own seed-to-seed difference at rest
        change, total = L.patch_change(carry["b2"], rest["b2"], car.NP)
        res["record_seed_floor"] = dict(total=total, all=L.change_summary(change, np.zeros(car.NP, bool))["stationary"])
    full_both = None                            # only the full tables of "both" outlive their edit (the chain is compared with them)
    for edit in L.EDITS:
        fx = fxs[edit] = L.fixture(arm, edit, args.resolution)
        row = dict(moved=list(L.MOVED[edit]), pose_update_s=fx.pose_update_s, operator_difference=L.operator_difference(fx0, fx))
        fx.ops, fx.spatial = fx0.ops, fx0.spatial          # the intrinsic response compiled at rest is used at every pose
        moved = L.moved_patches(fx, edit)
        # selective update from the rest tables
        src.restore(snap0[0]); cpl.restore(snap0[1])
        row["selective"] = dict(source=src.update(fx.adapter, fx.carrier), coupling=cpl.update(fx.adapter, fx.carrier))
        traced = L.per_patch_share(cpl.version == cpl.revision, cpl.block, car.NP)
        L.release()
        sel_snap = (park.table(f"{edit}_selective_source", src), park.table(f"{edit}_selective_coupling", cpl))
        sel = {}
        _, sel_orders, sel_s = L.stages(fx, src, cpl, args.depth, park.sink(f"{edit}_selective", sel))
        row["selective"]["apply_s"] = sel_s
        # full rebuild at the edited state
        row["full"] = dict(source_s=src.build(fx.adapter, fx.carrier), coupling_s=cpl.build(fx.adapter, fx.carrier))
        L.release()
        full_snap = (park.table(f"{edit}_full_source", src), park.table(f"{edit}_full_coupling", cpl))
        state, change = {}, {}

        def sink(name, host):
            state[name] = L.relative_l2(sel[name], host)
            c, total = L.patch_change(rest[name], host, car.NP)
            change[name] = dict(total=total, **L.change_summary(c, moved))
            if first and name in ("s", "b2", "R"):
                images[f"change_{name}_{edit}"] = c.astype(np.float32)
            if name == "R":
                sink.R = host
            if name == "b2":
                sink.b2 = host
        _, full_orders, full_s = L.stages(fx, src, cpl, args.depth, sink)
        row["full"]["apply_s"] = full_s
        row["orders"] = dict(selective=sel_orders, full=full_orders)
        row["state_relative_l2"] = state
        row["value_change"] = change
        # tables: selective against full (all records, and the records the selective update kept)
        row["tables"] = {}
        for k, name in enumerate(("source", "coupling")):
            cmp = L.compare(sel_snap[k], full_snap[k], fx.carrier)
            kept = (sel_snap[k]["version"] == snap0[k]["revision"]).to(L.DEV)
            bad = torch.zeros(len(kept), dtype=torch.bool, device=L.DEV)
            bad[cmp["rows"]] = True
            actual = L.compare(snap0[k], full_snap[k], fx.carrier)
            row["tables"][name] = dict(L.table_counts(cmp), kept=int(kept.sum()), kept_different=int((bad & kept).sum()),
                                       traced_different=int((bad & ~kept).sum()),
                                       changed_address=int(actual["records"] - actual["identical"]), changed_point=int(actual["different"]))
            if first and name == "coupling":
                changed = torch.zeros(len(kept), dtype=torch.bool, device=L.DEV)
                changed[actual["rows"]] = True
                images[f"traced_{edit}"] = traced.astype(np.float32)
                images[f"changed_{edit}"] = L.per_patch_share(changed, cpl.block, car.NP).astype(np.float32)
            del kept, bad, cmp, actual
        # return to rest from the selectively updated tables
        src.restore(sel_snap[0]); cpl.restore(sel_snap[1])
        back = dict(source=src.update(fx0.adapter, fx0.carrier), coupling=cpl.update(fx0.adapter, fx0.carrier))
        row["return"] = dict(update=back, source=L.table_counts(L.compare(src.snapshot(), snap0[0], car)),
                             coupling=L.table_counts(L.compare(cpl.snapshot(), snap0[1], car)))
        if first:
            images[f"patch_{edit}"] = S.camera_maps(fx.adapter, fx.carrier)["patch"]
            images[f"full_{edit}"] = L.read(fx, sink.R, args.spp, 1, readouts)
            images[f"selective_{edit}"] = L.read(fx, sel["R"], args.spp, 1, readouts)
            images[f"stale_{edit}"] = L.read(fx, rest["R"], args.spp, 1, readouts)
            can[edit] = L.canonical_single(fx, args.launches, 1 << args.packets, CANONICAL_SEEDS[0])
            c, total = L.patch_change(can["rest"][0], can[edit][0], car.NP)
            images[f"canonical_change_b2_{edit}"] = c.astype(np.float32)
            row["canonical_b2_change"] = dict(total=total, seconds=can[edit][1], **L.change_summary(c, moved))
            del can[edit]
        if edit == "both":
            t0 = L.sync()
            bands = L.read(fx, sink.R, args.spp, args.passes, readouts)
            write_unit(units, f"state_R{arm}_edit_{seed}", bands,
                       unit_info(arm, "edit", seed, fx, args, full_orders, row["full"]["source_s"] + row["full"]["coupling_s"] + full_s,
                                 L.sync() - t0, res["records"]))
        if edit == "both":
            full_both = full_snap
        del sel, state, change, sel_snap, full_snap
        sink.R = sink.b2 = None
        park.clear()
        L.release()
        res["edits"][edit] = row
        print(arm, seed, edit, json.dumps(dict(traced=row["selective"]["coupling"]["traced"], changed=row["selective"]["coupling"]["changed"],
                                               kept_different=row["tables"]["coupling"]["kept_different"],
                                               source_kept_different=row["tables"]["source"]["kept_different"],
                                               R_l2=row["state_relative_l2"]["R"])), flush=True)
    # consecutive edits: rest -> nudge -> sphere_far -> both, each update from the previous tables, against the full "both" tables
    src.restore(snap0[0]); cpl.restore(snap0[1])
    chain = []
    for edit in ("nudge", "sphere_far", "both"):
        chain.append(dict(edit=edit, source=src.update(fxs[edit].adapter, fxs[edit].carrier), coupling=cpl.update(fxs[edit].adapter, fxs[edit].carrier)))
    res["chain"] = dict(steps=chain, source=L.table_counts(L.compare(src.snapshot(), full_both[0], fxs["both"].carrier)),
                        coupling=L.table_counts(L.compare(cpl.snapshot(), full_both[1], fxs["both"].carrier)))
    # an edit that changes no pose
    src.restore(snap0[0]); cpl.restore(snap0[1])
    res["no_edit"] = dict(source=src.update(fx0.adapter, fx0.carrier), coupling=cpl.update(fx0.adapter, fx0.carrier))
    res["seconds"] = time.time() - t_start
    (Path(out) / f"edits_{arm}_{seed}.json").write_text(json.dumps(res, indent=1))
    print(arm, seed, "done", round(res["seconds"], 1), "s", flush=True)
    del snap0, rest, full_both
    park.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=tuple(L.ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-address", type=int, default=1024, help="mean coupling records per (patch, bin)")
    ap.add_argument("--source-launches", type=int, default=8)
    ap.add_argument("--source-packets", type=int, default=22, help="log2 of the source records per launch")
    ap.add_argument("--launches", type=int, default=32, help="canonical coupling: launches")
    ap.add_argument("--packets", type=int, default=22, help="canonical coupling: log2 of the packets per launch")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--coarse", action="store_true", help="development only: a coarse carrier (wall patches 1.5, object patches doubled)")
    args = ap.parse_args()
    if args.coarse:
        S.WALL_PATCH = 1.5
        L.ARMS = {k: (v[0], {n: 2 * x for n, x in v[1].items()}, v[2], v[3]) for k, v in L.ARMS.items()}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    images, carry = {}, {}
    for k, seed in enumerate(int(s) for s in args.seeds.split(",")):
        if (Path(args.out) / f"edits_{args.arm}_{seed}.json").exists():
            continue
        run_seed(args.arm, seed, k == 0, args, args.out, images, carry)
        if k == 0:
            flat = {}
            for name, value in images.items():
                if isinstance(value, dict):
                    flat.update({f"{name}|{b}": v for b, v in value.items()})
                else:
                    flat[name] = value
            np.savez_compressed(Path(args.out) / f"images_{args.arm}.npz", **flat)


if __name__ == "__main__":
    main()
