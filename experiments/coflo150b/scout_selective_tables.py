"""scout_selective_tables.py file.npz [out.json]: the tables of scout_selective.py's file (no device is used): for every comparison and quantity, on how many patches its rows
differ at all and by more than 1e-6, 1e-4, 1e-2 of the patch's own level and of the scene's level, and where these patches lie; the link entries that are kept, new and gone
and whose sender has changed; what E1' - E1 consists of; what the generator's latent does."""

import json
import sys

import numpy as np

QUANTITIES = ("s", "moments", "q", "E1", "E", "c", "G", "CG", "X", "Y", "R")
LIMITS = (1e-6, 1e-4, 1e-3, 1e-2, 1e-1)
NEAR = 1.0                              # a patch whose centre lies this near a patch of a moved surface is around what moved


def where(d, tag):
    """[4, NP] bool: on a moved surface; around it (not on it); elsewhere with another source state; the rest."""
    moved_surface = np.abs(d[f"{tag}/pose"] - d["reference/pose"]).max((1, 2)) > 0
    on = moved_surface[d["surface"]]
    centre, there = d["reference/centre"], d[f"{tag}/centre"]
    near = np.zeros(len(on), bool)
    if on.any():
        for at in (centre[on], there[on]):                              # where it was, where it is
            for k in range(0, len(centre), 512):
                near[k:k + 512] |= (np.linalg.norm(centre[k:k + 512, None] - at[None], axis=2).min(1) < NEAR)
    near &= ~on
    lit = (d[f"{tag}/s/sums"][3] > 0) & ~on & ~near
    return np.stack((on, near, lit, ~on & ~near & ~lit)), int(moved_surface.sum())


def main():
    d = np.load(sys.argv[1], allow_pickle=False)
    tags = [t for t in ("twice", "next", "back", "far", "one_next", "one_far") if f"{t}/v" in d]
    NP, area, out = len(d["area"]), d["area"], {}
    P = json.loads(str(d["settings"]))
    print(f"{sys.argv[1]}: small={P['small']}, base frame {P['base']}, {NP} patches, {int(d['reference/entries']):,} entries at the reference; flat {int(d['flat'].sum())}, chain surfaces {int(d['unread'].sum())}")
    a, b, dd, n = d["production/R_against"]
    print(f"this composition against coflo_total's at the reference: R differs by {np.sqrt(dd.sum() / b.sum()):.2e} (L2 of all numbers), on {int((n > 0).sum())} patches")
    for tag in tags:
        (on, near, lit, rest), surfaces = where(d, tag)
        kinds = dict(moved=on, around=near, lit=lit, rest=rest)
        o = out[tag] = dict(moved_surfaces=surfaces, patches={k: int(v.sum()) for k, v in kinds.items()}, quantities={})
        print(f"\n== {tag}: {surfaces} surfaces moved; patches on them {on.sum()}, within {NEAR:g} of them {near.sum()}, elsewhere with another source state {lit.sum()}, the rest {rest.sum()}")
        print(f"   {'':8s} {'L2 of all':>9s} | patches whose rows differ: at all, then by more than 1e-6 1e-4 1e-3 1e-2 1e-1 of their own level | .. of the scene's level 1e-6 1e-4 1e-3 1e-2 1e-1 | at all, by place: moved around lit rest | > 1e-2 own: moved around lit rest")
        for name in QUANTITIES:
            new, old, dif, cnt = d[f"{tag}/{name}/sums"]
            own = np.sqrt(dif / np.maximum(np.maximum(new, old), 1e-300))
            scene = np.sqrt(dif / np.maximum(d[f"reference/{name}/scene2"], 1e-300))
            holds = (new > 0) | (old > 0)
            row = dict(l2=float(np.sqrt(dif.sum() / max(old.sum(), 1e-300))), holds=int(holds.sum()), any=int((cnt > 0).sum()), own=[int((own > t).sum()) for t in LIMITS], scene=[int((scene > t).sum()) for t in LIMITS],
                       any_by_place={k: int(((cnt > 0) & v).sum()) for k, v in kinds.items()}, own_1e2_by_place={k: int(((own > 1e-2) & v).sum()) for k, v in kinds.items()},
                       scene_1e2_by_place={k: int(((scene > 1e-2) & v).sum()) for k, v in kinds.items()},
                       area_any=float(area[cnt > 0].sum() / area.sum()), area_own_1e2=float(area[own > 1e-2].sum() / area.sum()),
                       own_median=float(np.median(own[holds])) if holds.any() else 0., own_p90=float(np.percentile(own[holds], 90)) if holds.any() else 0., own_max=float(own.max()))
            o["quantities"][name] = row
            print(f"   {name:8s} {row['l2']:9.2e} | {row['any']:5d}  " + " ".join(f"{x:5d}" for x in row["own"]) + " | " + " ".join(f"{x:5d}" for x in row["scene"]) + " | "
                  + " ".join(f"{x:5d}" for x in row["any_by_place"].values()) + " | " + " ".join(f"{x:5d}" for x in row["own_1e2_by_place"].values())
                  + f" | median {row['own_median']:.1e} p90 {row['own_p90']:.1e}")
        # the entries
        kept, new, gone = (int(x) for x in d[f"{tag}/entry_counts"])
        rk, rn, rg = d[f"{tag}/as_receiver"]
        sk, sn, sg = d[f"{tag}/as_sender"]
        e = o["entries"] = dict(kept=kept, new=new, gone=gone, kept_share=kept / (kept + new), receivers_with_new_or_gone=int(((rn + rg) > 0).sum()), senders_with_new_or_gone=int(((sn + sg) > 0).sum()), by_sender={})
        print(f"   entries: {kept:,} kept ({100 * e['kept_share']:.1f} %), {new:,} new, {gone:,} gone; patches with new or gone entries: {e['receivers_with_new_or_gone']} as receivers, {e['senders_with_new_or_gone']} as senders")
        for name in ("q", "X"):
            for limit in ("-1", "1e-06", "0.0001", "0.001", "0.01", "0.1"):
                key = f"{tag}/touched/{name}/{limit}"
                if key not in d:
                    continue
                mask, reach, structure = d[key]
                e["by_sender"][f"{name}/{limit}"] = dict(senders=int(mask.sum()), kept_entries=int(sk[mask].sum()), share=float(sk[mask].sum() / max(kept, 1)), receivers_reached=int(reach.sum()), receivers_any=int((reach | structure).sum()),
                                                        receivers_structure=int(structure.sum()))
                x = e["by_sender"][f"{name}/{limit}"]
                print(f"   senders whose {name} differs {'at all' if limit == '-1' else 'by more than ' + limit}: {x['senders']:5d}; kept entries that leave them {x['kept_entries']:>10,} ({100 * x['share']:5.1f} %);"
                      f" receivers they reach {x['receivers_reached']:5d}, with new or gone ones {x['receivers_any']:5d}")
        whole, pk, pn, pg, left = d[f"{tag}/E1/parts"]
        t = whole.sum()
        o["E1_parts"] = dict(kept=float(pk.sum() / t), new=float(pn.sum() / t), gone=float(pg.sum() / t), left=float(left.sum() / t), left_l2=float(np.sqrt(left.sum() / t)), patches_left=int((np.sqrt(left / np.maximum(d[f'{tag}/E1/sums'][0], 1e-300)) > 1e-4).sum()),
                             change_l2=float(np.sqrt(t / d[f"{tag}/E1/sums"][1].sum())))
        x = o["E1_parts"]
        print(f"   E1' - E1 ({100 * x['change_l2']:.2f} % of E1, L2): squares of C_kept (q' - q) {100 * x['kept']:.1f} %, C_new q' {100 * x['new']:.1f} %, C_gone q {100 * x['gone']:.1f} % of its square; what the three leave: {x['left_l2']:.2e} of it (L2),"
              f" above 1e-4 of the patch's E1 on {x['patches_left']} patches")
        cover = (d[f"{tag}/cover_count"] != d["reference/cover_count"]) | (d[f"{tag}/cover_code"] != d["reference/cover_code"])
        o["cover_changed"] = int(cover.sum())
        # the generator
        g0, gw, gm, gc, gq = d[f"{tag}/g_change"]
        z0, zw, zl, zr = d[f"{tag}/z_change"]
        rel = zw / np.maximum(z0, 1e-300)
        o["generator"] = dict(renewed=int(d[f"{tag}/renewed"].sum()), latent=float(gw / g0), by_moments=float(gm / g0), by_c=float(gc / g0), by_Q=float(gq / g0), z_median=float(np.median(rel)), z_p90=float(np.percentile(rel, 90)), z_max=float(rel.max()),
                              z_by_latent_median=float(np.median(zl / np.maximum(z0, 1e-300))), z_by_receive_median=float(np.median(zr / np.maximum(z0, 1e-300))), z_above=[int((rel > t).sum()) for t in LIMITS])
        x = o["generator"]
        print(f"   generator: covered parts changed on {o['cover_changed']} patches; c, a made anew on {x['renewed']} patches; latent g moves by {x['latent']:.2e} of itself (by the moments {x['by_moments']:.2e}, by c {x['by_c']:.2e}, by Q {x['by_Q']:.2e});"
              f" z of a patch by {x['z_median']:.2e} (median; p90 {x['z_p90']:.2e}, largest {x['z_max']:.2e}), of it by the latent {x['z_by_latent_median']:.2e}, by P {x['z_by_receive_median']:.2e}; patches above 1e-6 .. 1e-1: {x['z_above']}")
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf8") as f:
            json.dump(dict(settings=P, patches=NP, tables=out), f, indent=1)


if __name__ == "__main__":
    main()
