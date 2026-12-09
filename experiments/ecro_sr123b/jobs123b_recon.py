"""WL123B paired GPU jobs; geometry and old Stage A evidence are inputs."""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from tracer123b_recon import TA, TB, Ctx
import jobs123a as PREV

J = PREV.J
ARMS = ("B", "S", "A", "SA", "R", "SAR")
C2_OF = dict(zip(ARMS, ("B", "S", "A", "SA", "B", "SA")))
SEEDS = (0, 1)
ANCHORS = {"c1_ref": "c1_pt_x", "c1_B": "c1_R1_SA1m1", "c2_ref": "c2_pt", "c2_B": "c2_SA1m1"}


def probe(root, source, wl, view, replica, spp, reuse):
    output = root / f"recon_{wl}_{view}_s{replica}.npz"
    if output.exists():
        return
    start = time.perf_counter()
    cfg = J.wl_cfg(source, wl)
    # Lens PLY cache is prepared in the new batch and kept distinct from frozen inputs.
    lens = root / "lens_cache"
    lens.mkdir(exist_ok=True)
    ctx = Ctx(cfg, J.view_cam(cfg, view), J.RES, root=str(lens))
    cam_seed = PREV.seed_of("cam", f"{wl}|{view}", replica)
    probe_seed = PREV.seed_of("probe", f"{wl}|{view}", replica)
    buckets = [TB.B_TOTAL, TB.B_ADDR + 3, TB.B_ADDR + 4, TB.B_ADDR + 5]
    saved = ctx.camera_b(spp, cam_seed, record="c12", launch_blocks=buckets)
    reads = saved["reads"]
    counts = [int((reads["cls"] == c).sum()) for c in (1, 2)]
    camera_s = time.perf_counter() - start
    dec = saved["dec"][..., buckets, :].astype(np.float32)
    probes, timing = {}, {}
    variants = [(1, a) for a in (("ref",) + ARMS if ctx.obj_diel else ("ref", "B", "R"))]
    if ctx.obj_diel:
        variants += [(2, a) for a in ("ref", "B", "S", "A", "SA")]
    if reuse:
        anchor = source / "A" / f"prA_{wl}_{view}_s{replica}.npz"
        with np.load(anchor) as prior:
            assert int(prior["spp"]) == spp and int(prior["seed_cam"]) == cam_seed and int(prior["seed_probe"]) == probe_seed
            assert list(prior["dec_keep"]) == buckets
            matching = (list(prior["n_reads"]) == counts and np.allclose(prior["dec"], dec, rtol=2e-5, atol=1e-7))
            matching &= np.allclose(prior["launch_blk"], saved["launch_blk"], rtol=2e-5, atol=1e-5)
            names = list(prior["probe_names"])
            images, blocks = prior["probe_img"], prior["probe_blk"]
            ex, en, ee, ts = (prior[key] for key in ("probe_exhausted", "probe_entries", "probe_entry_exhausted", "probe_s"))
            for cls, arm in variants:
                name = f"c{cls}_{arm}"
                if not matching or name not in ANCHORS:
                    continue
                i = names.index(ANCHORS[name])
                probes[name] = dict(img=images[i].copy(), blk=blocks[i].copy(), exhausted=ex[i],
                                    entries=en[i], entry_exhausted=ee[i])
                timing[name] = float(ts[i])
            del images, blocks
            if not matching:
                print("Camera replay did not match WL123A. Recompute exact and PC anchors on these paths.", flush=True)
            reuse = matching
    for cls, arm in variants:
        name = f"c{cls}_{arm}"
        if name in probes:
            continue
        probe_start = time.perf_counter()
        probes[name] = ctx.probe_arm(reads, cls, arm, probe_seed, J.K_PROBE, exact=arm == "ref")
        TA.dr.sync_thread()
        timing[name] = time.perf_counter() - probe_start
        print(name, round(timing[name], 2), "read exhaustion", probes[name]["exhausted"],
              "entries", probes[name]["entries"], "entry exhausted", probes[name]["entry_exhausted"], flush=True)
    if not ctx.obj_diel:
        for arm, control in (("S", "B"), ("A", "B"), ("SA", "B"), ("SAR", "R")):
            probes[f"c1_{arm}"] = probes[f"c1_{control}"]
            timing[f"c1_{arm}"] = 0.0
    cls, p = ctx.masks()
    through = ctx.through_floor() if ctx.obj_lens else np.full((J.RES, J.RES, 3), np.nan, np.float32)
    J.savez(output, dec=dec, dec_keep=np.array(buckets), launch_blk=saved["launch_blk"].astype(np.float32),
            launch_blk_buckets=np.array(buckets), probe_img=np.stack([v["img"] for v in probes.values()]).astype(np.float32),
            probe_blk=np.stack([v["blk"] for v in probes.values()]).astype(np.float32), probe_names=np.array(list(probes)),
            probe_exhausted=np.array([v["exhausted"] for v in probes.values()]),
            probe_entries=np.array([v["entries"] for v in probes.values()]),
            probe_entry_exhausted=np.array([v["entry_exhausted"] for v in probes.values()]),
            probe_s=np.array([timing[n] for n in probes]), n_reads=np.array(counts), cls=cls, P=p, through=through,
            n_room_patches=ctx.L.NRECT, n_slots1=ctx.n_slots1() if ctx.obj_diel else 0,
            cfg=json.dumps(cfg), view=view, spp=spp, seed_cam=cam_seed, seed_probe=probe_seed,
            reused_wl123a_anchors=reuse, s_camera=camera_s, s=time.perf_counter() - start)
    print(f"{wl} {view} {replica} {spp} done in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    root, source = map(Path, sys.argv[1:3])
    wl, view, replica, spp = sys.argv[3:7]
    root.mkdir(parents=True, exist_ok=True)
    probe(root, source, wl, view, int(replica), int(spp), reuse="--reuse-wl123a" in sys.argv[7:])
