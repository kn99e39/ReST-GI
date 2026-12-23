"""WL142B E1: joint endpoint records on the cushion room, grid partition and UV atlas (protocol: worklog 142B, section 3).

    python run_edit_b.py --arm U --out results/coflo142b/primary

Per record seed: source records and two coupling tables with the same addresses (sender rays evaluated from the
addresses, and kept in the object frames) are traced at rest. For every edit each table is updated selectively and,
separately, traced again in full at the edited state; tables and states are compared; the return to rest and a chain of
consecutive edits are checked. Outputs: <out>/edits_<arm>_<seed>.json, <out>/images_<arm>.npz,
<out>/units/state_S<arm>_<pose>_<seed>.npz (WL141 format; the edit unit is built from the selectively updated tables).
"""
import argparse
import json
import time
from pathlib import Path

import lib142b as B
from lib142b import L, S, np, torch

SEEDS = (142001, 142002)
SHIFT = 7                                                            # coupling seed = record seed + 7, as in WL142


def write_unit(folder, name, bands, info):
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f"{name}.tmp.npz"
    np.savez_compressed(tmp, info=np.array(json.dumps(info)), **bands)
    tmp.replace(folder / f"{name}.npz")


def unit_info(arm, pose, seed, fx, args, orders, state_s, read_s, records):
    car = fx.carrier
    return dict(arm="S" + arm, pose=pose, seed=seed, patches=int(car.NP), identity=car.identity, build_s=0.0, operators_s=0.0,
                per_surface={s.shape_id: int((car.patch_surface == i).sum()) for i, s in enumerate(car.specs)},
                launches=args.source_launches, packets=1 << args.source_packets, depth=args.depth, spp=args.spp, passes=args.passes,
                orders={str(k): v for k, v in orders.items() if k >= 2}, state=state_s, read=read_s,
                state_bytes=int(car.NP * car.NB * 25 * 121 * 3 * 4), records=records)


def ray_difference(sto, adr, carrier):
    worst = [0.0, 0.0]
    for s in range(0, sto.count, 1 << 21):
        index = torch.arange(s, min(s + (1 << 21), sto.count), device=carrier.device)
        (p, w), (pe, we) = sto._rays(carrier, index), adr._rays(carrier, index)
        worst = [max(worst[0], float((p - pe).abs().max())), max(worst[1], float((w - we).abs().max()))]
    return dict(origin=worst[0], direction=worst[1])


def against(selective, full, rest_revision, carrier):
    """Counts of a selectively updated table against the fully traced one, with the kept records that differ."""
    cmp = L.compare(selective, full, carrier)
    kept = (selective["version"] == rest_revision).to(L.DEV)
    bad = torch.zeros(len(kept), dtype=torch.bool, device=L.DEV)
    bad[cmp["rows"]] = True
    return dict(L.table_counts(cmp), kept=int(kept.sum()), kept_different=int((bad & kept).sum()), traced_different=int((bad & ~kept).sum()))


def run_seed(arm, seed, first, args, out, images):
    units = Path(out) / "units"
    t_start = time.time()
    fx0 = B.fixture(arm, "rest", args.resolution)
    car = fx0.carrier
    park = L.Park(Path(out) / f"park_{arm}_{seed}")
    src = L.SourceRecords(car, 1 << args.source_packets, args.source_launches, seed)
    adr = L.CouplingRecords(car, args.per_address, seed + SHIFT)
    sto = L.CouplingRecords(car, args.per_address, seed + SHIFT, rays="stored")
    res = dict(arm=arm, seed=seed, patches=int(car.NP), bins=int(car.NB), identity=car.identity,
               records=dict(source=src.count, coupling=adr.count, per_patch=adr.block, source_bytes=src.nbytes(), address_bytes=adr.nbytes(), stored_bytes=sto.nbytes()),
               per_surface={s.shape_id: int((car.patch_surface == i).sum()) for i, s in enumerate(car.specs)}, edits={})
    build = dict(source_s=src.build(fx0.adapter), address_s=adr.build(fx0.adapter), stored_first_s=sto.build(fx0.adapter), hold_s=sto.hold_s)
    build["stored_again_s"] = sto.build(fx0.adapter)
    build["address_again_s"] = adr.build(fx0.adapter)
    build.update(valid_source=int((src.patch >= 0).sum()), valid_coupling=int((adr.patch >= 0).sum()))
    L.release()
    src0, adr0, sto0 = park.table("rest_source", src), park.table("rest_address", adr), park.table("rest_stored", sto)
    rest = {}
    _, orders, apply_s = L.stages(fx0, src, sto, args.depth, park.sink("rest", rest))
    state = {}
    L.stages(fx0, src, adr, args.depth, lambda name, host: state.__setitem__(name, L.relative_l2(rest[name], host)))
    res["rest"] = dict(build=build, orders=orders, apply_s=apply_s, rays=ray_difference(sto, adr, car),
                       stored_against_address=dict(L.table_counts(L.compare(sto0, adr0, car)), state_relative_l2=state))
    t0 = L.sync()
    bands = L.read(fx0, rest["R"], args.spp, args.passes, B.READOUTS)
    write_unit(units, f"state_S{arm}_rest_{seed}", bands,
               unit_info(arm, "rest", seed, fx0, args, orders, build["source_s"] + build["stored_first_s"] + apply_s, L.sync() - t0, res["records"]))
    if first:
        images["rest"] = bands
        images["patch_rest"] = dict(map=S.camera_maps(fx0.adapter, car)["patch"])
    print(arm, seed, "rest", json.dumps(dict(build=build, table=res["rest"]["stored_against_address"])), flush=True)
    fxs, full_both = {}, None
    for edit in B.EDITS:
        fx = fxs[edit] = B.fixture(arm, edit, args.resolution)
        row = dict(moved=list(B.MOVED[edit]), pose_update_s=fx.pose_update_s, operator_difference=L.operator_difference(fx0, fx))
        fx.ops, fx.spatial = fx0.ops, fx0.spatial                  # the response compiled at rest is used at every pose (WL142)
        moved = B.moved_patches(fx, edit)
        # selective updates from the rest tables: source, coupling with kept rays
        src.restore(src0)
        row["source"] = dict(selective=src.update(fx.adapter, fx.carrier))
        src_sel = park.table(f"{edit}_source_selective", src)
        sto.restore(sto0)
        row["stored"] = dict(selective=sto.update(fx.adapter, fx.carrier))
        traced = L.per_patch_share(sto.version == sto.revision, sto.block, car.NP)
        L.release()
        sel_snap = park.table(f"{edit}_stored_selective", sto)
        sel = {}
        _, sel_orders, sel_s = L.stages(fx, src, sto, args.depth, park.sink(f"{edit}_selective", sel))
        row["stored"]["apply_s"] = sel_s
        # every record again at the edited state
        row["source"]["full_s"] = src.build(fx.adapter, fx.carrier)
        src_full = park.table(f"{edit}_source_full", src)
        row["source"]["tables"] = against(src_sel, src_full, src0["revision"], fx.carrier)
        row["stored"]["full_s"] = sto.build(fx.adapter, fx.carrier)
        L.release()
        full_snap = park.table(f"{edit}_stored_full", sto)
        row["stored"]["tables"] = against(sel_snap, full_snap, sto0["revision"], fx.carrier)
        state, change = {}, {}

        def sink(name, host):
            state[name] = L.relative_l2(sel[name], host)
            c, total = L.patch_change(rest[name], host, car.NP)
            change[name] = dict(total=total, **L.change_summary(c, moved))
        L.stages(fx, src, sto, args.depth, sink)
        row["stored"]["state_relative_l2"] = state
        row["value_change"] = change
        # evaluated rays (the table of WL142), with the fully traced source table
        adr.restore(adr0)
        row["address"] = dict(selective=adr.update(fx.adapter, fx.carrier))
        a_sel = park.table(f"{edit}_address_selective", adr)
        row["address"]["full_s"] = adr.build(fx.adapter, fx.carrier)
        L.release()
        a_full = park.table(f"{edit}_address_full", adr)
        row["address"]["tables"] = against(a_sel, a_full, adr0["revision"], fx.carrier)
        row["stored_against_address"] = L.table_counts(L.compare(sel_snap, a_full, fx.carrier))
        state, keep = {}, {}

        def sink(name, host):
            state[name] = L.relative_l2(sel[name], host)
            if name == "R":
                keep["R"] = host
        _, adr_orders, _ = L.stages(fx, src, adr, args.depth, sink)
        row["stored_against_address"]["state_relative_l2"] = state
        row["orders"] = dict(stored=sel_orders, address=adr_orders)
        # return to rest from the selectively updated tables
        sto.restore(sel_snap)
        src.restore(src_sel)
        back = dict(source=src.update(fx0.adapter, fx0.carrier), coupling=sto.update(fx0.adapter, fx0.carrier))
        row["return"] = dict(update=back, source=L.table_counts(L.compare(src.snapshot(), src0, car)), coupling=L.table_counts(L.compare(sto.snapshot(), sto0, car)))
        if first:
            images[f"stored_{edit}"] = L.read(fx, sel["R"], args.spp, 1, B.READOUTS)
            images[f"address_{edit}"] = L.read(fx, keep["R"], args.spp, 1, B.READOUTS)
            images[f"stale_{edit}"] = L.read(fx, rest["R"], args.spp, 1, B.READOUTS)
            images[f"patch_{edit}"] = dict(map=S.camera_maps(fx.adapter, fx.carrier)["patch"], traced=traced.astype(np.float32))
        if edit == "both":
            row["rays"] = ray_difference(sto, adr, fx.carrier)
            t0 = L.sync()
            bands = L.read(fx, sel["R"], args.spp, args.passes, B.READOUTS)
            u = row["source"]["selective"], row["stored"]["selective"]
            write_unit(units, f"state_S{arm}_edit_{seed}", bands,
                       unit_info(arm, "edit", seed, fx, args, sel_orders, sum(x["test_s"] + x["trace_s"] for x in u) + sel_s, L.sync() - t0, res["records"]))
            full_both = (src_full, full_snap)
            fresh = L.CouplingRecords(fx.carrier, args.per_address, seed + SHIFT, rays="stored")
            seconds = fresh.build(fx.adapter)
            row["fresh"] = dict(build_s=seconds, hold_s=fresh.hold_s, against_selective=L.table_counts(L.compare(fresh.snapshot(), sel_snap, fx.carrier)))
            del fresh
        del sel, state, keep, change, sel_snap, full_snap, a_sel, a_full, src_sel, src_full
        park.clear()
        L.release()
        res["edits"][edit] = row
        print(arm, seed, edit, json.dumps(dict(
            source=[row["source"]["selective"][k] for k in ("traced", "test_s", "trace_s")] + [row["source"]["full_s"], row["source"]["tables"]["different"]],
            stored=[row["stored"]["selective"][k] for k in ("traced", "test_s", "trace_s")] + [row["stored"]["full_s"], row["stored"]["tables"]["different"]],
            address=[row["address"]["selective"][k] for k in ("traced", "test_s", "trace_s")] + [row["address"]["full_s"], row["address"]["tables"]["different"]],
            kept_different=[row[k]["tables"]["kept_different"] for k in ("source", "stored", "address")],
            against_address=row["stored_against_address"]["different"], R_l2=row["stored"]["state_relative_l2"]["R"],
            R_l2_address=row["stored_against_address"]["state_relative_l2"]["R"])), flush=True)
    # consecutive edits, each update from the previous tables, against the full tables of "both"
    src.restore(src0); sto.restore(sto0)
    chain = [dict(edit=e, source=src.update(fxs[e].adapter, fxs[e].carrier), coupling=sto.update(fxs[e].adapter, fxs[e].carrier)) for e in B.CHAIN]
    res["chain"] = dict(steps=chain, source=L.table_counts(L.compare(src.snapshot(), full_both[0], fxs["both"].carrier)),
                        coupling=L.table_counts(L.compare(sto.snapshot(), full_both[1], fxs["both"].carrier)))
    src.restore(src0); sto.restore(sto0); adr.restore(adr0)
    res["no_edit"] = dict(source=src.update(fx0.adapter, fx0.carrier), coupling=sto.update(fx0.adapter, fx0.carrier), address=adr.update(fx0.adapter, fx0.carrier))
    res["seconds"] = time.time() - t_start
    (Path(out) / f"edits_{arm}_{seed}.json").write_text(json.dumps(res, indent=1))
    print(arm, seed, "done", round(res["seconds"], 1), "s", flush=True)
    del src0, adr0, sto0, rest, full_both
    park.clear()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=tuple(B.ARMS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-address", type=int, default=1024, help="mean coupling records per (patch, bin)")
    ap.add_argument("--source-launches", type=int, default=8)
    ap.add_argument("--source-packets", type=int, default=22, help="log2 of the source records per launch")
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--spp", type=int, default=256)
    ap.add_argument("--passes", type=int, default=4)
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    images = {}
    for k, seed in enumerate(int(s) for s in args.seeds.split(",")):
        if (Path(args.out) / f"edits_{args.arm}_{seed}.json").exists():
            continue
        run_seed(args.arm, seed, k == 0, args, args.out, images)
        if k == 0:
            flat = {}
            for name, value in images.items():
                flat.update({f"{name}|{b}": v for b, v in value.items()})
            np.savez_compressed(Path(args.out) / f"images_{args.arm}.npz", **flat)


if __name__ == "__main__":
    main()
