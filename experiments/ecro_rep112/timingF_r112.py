"""WL112 final timing (protocol/rep112.json "timing"): one guarded process on the RTX 3080 Ti, no other WL112 process.

Every arm runs its complete ONLINE path; nothing is read from files:
  R0      frozen frame
  R3      frozen frame + 8 x 8 guides + R3 CUDA graph
  S111A   frozen frame + sub-4 guides + S-mode graph (historical)
  A       frozen frame + sub-4 guides + matched graph (descriptor slots zero)
  B       frame WITH the G1 tap + sub-4 guides + matched graph
  C       frame WITH the G1 tap + sub-4 guide pass WITH the readout tap (B, and Bq for the C2 variant) + matched graph;
          edited frames additionally form Bq in the transport update (keep_bq) when the candidate reads Rq
  (D has C's cost by construction and is not timed.)

  static      per spp, 30 interleaved shuffled rounds after warm-up: frame + guides / readout (cached while camera and
              transport revision are unchanged, as in WL111) + reconstruction, synchronized wall time
  edit        per spp: each timed frame first applies cfg0 <-> cfg1 (set_state; keep_bq for C2) -> guides / readout
              recomputed -> frame -> reconstruction
  components  4 spp, interleaved rounds of synchronized spans: update, frame, guide / readout acquisition, reconstruction;
              plus direct tap overheads: frame_inst vs frame, readout(+q) vs guides, keep_bq vs plain update
  conditions  nvidia-smi clocks / power / temperature / throttle reasons and load1 before and after every block

python timingF_r112.py [--smoke]     -> OUT/final/timing/<block>.json
"""
import argparse
import random
import time

import numpy as np

import common_r112 as K
import engine_r111 as E
import inst_r112 as I
import r3_r111
import recon_r111 as RC
import recon_r111a as RA
import recon_r112 as RP
import arms_r111 as AR
import seq_r111 as SQ
import stageA_r111a as SA
import timingF_r111a as TF

torch = E.torch
C, A = K.C, K.A
W = C.RES
P = C.read(K.HERE / "protocol" / "rep112.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main(smoke, tag_override=None, out_override=None):
    out = out_override or (K.OUT / ("final_smoke" if smoke else "final") / "timing")
    out.mkdir(parents=True, exist_ok=True)
    eng0, audit = SA.setup()
    eng = I.InstEngine(eng0.rt, eng0.Bd, eng0.B)
    eng.state, eng.revision = None, eng0.revision
    cand = P["arms"]["candidate"]                        # "C1" or "C2"
    reads_q = cand == "C2"
    rows = SQ.rows()
    s0 = (rows[0]["geom"], rows[0]["lights"][0])
    s1 = (rows[1]["geom"], rows[0]["lights"][0])
    eng.set_state(*s0, keep_bq=True)
    C.write(out / "admission_timing.json", audit)
    tag = tag_override or P["training"]["tags"][0]
    r3g = AR.R3Graph(r3_r111.load_r3())
    s111a = RC.GraphCandidate(RA.load_candidate(A.OUT / "models" / "S111A_r0.pt", "fullres"), W * W, False)
    rep = {a: RP.GraphRep(RP.load(K.OUT / "models" / f"{tag}_{a}.pt", a), W * W) for a in ("A", "B", cand)}
    use = ("R0", "R3", "S111A", "A", "B", cand)
    v0 = E.cam_dict(C.P["views"]["V0"])
    warm, rounds = (1, 3) if smoke else ((3, 12) if tag_override else (5, 30))
    grid = [1, 4] if smoke else ([4] if tag_override else P["quality"]["spp_grid"])
    sd = lambda reg, slot, i: K.seed("smoke" if smoke else "timing", reg, slot, i % 1000)
    sync = E.sync

    def acquire(a, cache, edited):
        """Guides / readout of arm `a` for the current camera and transport revision (cached unless edited)."""
        key = (a, eng.revision)
        if edited or key not in cache:
            cache.clear()
            if a == "R3":
                cache[key] = eng.guides(v0, 8)
            elif a == cand:
                cache[key] = eng.readout(v0, 4, table_q=eng.Bqd if reads_q else None)
            elif a in ("S111A", "A", "B"):
                cache[key] = eng.guides(v0, 4)
            else:
                cache[key] = None
        return cache[key]

    def frame_of(a, spp, seed):
        if a in ("B", cand):
            return eng.frame_inst(v0, spp, seed)
        return eng.frame(v0, spp, seed), None

    def recon(a, comps, m2, spp, g):
        if a == "R0":
            return comps[0:3] + comps[3:6] + comps[6:9]
        if a == "R3":
            return r3g(comps[None], r3_r111.aux14(g, spp))[0]
        low, high = RC.raw_low_high(comps)
        if a == "S111A":
            return s111a.run(low, high, spp, g, v0, eng.revision, E.R.PT.cam_basis)
        return rep[a].run(low, high, spp, g, m2, g.get("R1"), g.get("Rq"))

    def one(a, spp, seed, cache, edit_to=None):
        if edit_to is not None:
            eng.set_state(*edit_to, keep_bq=(a == cand and reads_q))
        g = acquire(a, cache, edit_to is not None)
        comps, m2 = frame_of(a, spp, seed)
        return recon(a, comps, m2, spp, g)

    def static_block():
        rs = random.Random(K.seed("timing", 9, 0, 0))
        res = {}
        eng.set_state(*s0, keep_bq=True)
        for si, spp in enumerate(grid):
            caches = {a: {} for a in use}
            times = {a: [] for a in use}
            for i in range(warm + rounds):
                order = list(use)
                rs.shuffle(order)
                for a in order:
                    sync()
                    t0 = time.perf_counter()
                    one(a, spp, sd(0, si, i), caches[a])
                    sync()
                    if i >= warm:
                        times[a].append(1e3 * (time.perf_counter() - t0))
            for a in use:
                res[f"{a}_{spp}"] = times[a]
            res[f"load1_after_{spp}"] = E.load1()
            log("static", spp, {a: round(float(np.median(times[a])), 2) for a in use})
        return res

    def edit_block():
        rs = random.Random(K.seed("timing", 9, 1, 0))
        res = {}
        flip = 0
        for si, spp in enumerate(grid):
            times = {a: [] for a in use}
            for i in range(warm + rounds):
                order = list(use)
                rs.shuffle(order)
                for a in order:
                    flip ^= 1
                    sync()
                    t0 = time.perf_counter()
                    one(a, spp, sd(1, si, i), {}, s1 if flip else s0)
                    sync()
                    if i >= warm:
                        times[a].append(1e3 * (time.perf_counter() - t0))
            for a in use:
                res[f"{a}_{spp}"] = times[a]
            res[f"load1_after_{spp}"] = E.load1()
            log("edit", spp, {a: round(float(np.median(times[a])), 2) for a in use})
        eng.set_state(*s0, keep_bq=True)
        return res

    def components_block():
        rs = random.Random(K.seed("timing", 9, 2, 0))
        spp = 4
        spans = {a: {"update": [], "frame": [], "acquire": [], "recon": []} for a in use}
        taps = {"frame": [], "frame_inst": [], "guides4": [], "readout": [], "update_plain": [], "update_keep_bq": []}
        flip = 0
        for i in range(warm + rounds):
            order = list(use)
            rs.shuffle(order)
            for a in order:
                flip ^= 1
                sync(); t0 = time.perf_counter()
                eng.set_state(*(s1 if flip else s0), keep_bq=(a == cand and reads_q))
                sync(); t1 = time.perf_counter()
                comps, m2 = frame_of(a, spp, sd(2, 0, i))
                sync(); t2 = time.perf_counter()
                g = acquire(a, {}, True)
                sync(); t3 = time.perf_counter()
                recon(a, comps, m2, spp, g)
                sync(); t4 = time.perf_counter()
                if i >= warm:
                    for k, x in (("update", t1 - t0), ("frame", t2 - t1), ("acquire", t3 - t2), ("recon", t4 - t3)):
                        spans[a][k].append(1e3 * x)
            # direct tap overheads (same round, interleaved)
            ops = [("frame", lambda: eng.frame(v0, spp, sd(3, 0, i))), ("frame_inst", lambda: eng.frame_inst(v0, spp, sd(3, 0, i))),
                   ("guides4", lambda: eng.guides(v0, 4)), ("readout", lambda: eng.readout(v0, 4, table_q=eng.Bqd if reads_q else None)),
                   ("update_plain", lambda: eng.set_state(*(s1 if i % 2 else s0))), ("update_keep_bq", lambda: eng.set_state(*(s0 if i % 2 else s1), keep_bq=True))]
            rs.shuffle(ops)
            for k, fn in ops:
                sync(); t0 = time.perf_counter()
                fn()
                sync()
                if i >= warm:
                    taps[k].append(1e3 * (time.perf_counter() - t0))
        eng.set_state(*s0, keep_bq=True)
        peak = {}
        for a in use:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            for i in range(3):
                one(a, spp, sd(2, 1, i), {})
            torch.cuda.synchronize()
            peak[a] = {"peak_allocated_mb": torch.cuda.max_memory_allocated() / 2 ** 20, "resident_mb": base / 2 ** 20}
        med = {a: {k: float(np.median(v)) for k, v in s.items()} for a, s in spans.items()}
        return {"spans_ms": spans, "median_ms": med, "taps_ms": taps, "taps_median_ms": {k: float(np.median(v)) for k, v in taps.items()},
                "torch_memory": peak, "params": {a: RC.n_params(rep[a].cand.net) for a in rep}}

    blocks = {"static": static_block, "edit": edit_block, "components": components_block}
    for name, fn in blocks.items():
        f = out / f"{name}.json"
        if f.exists():
            continue
        pre = TF.conditions()
        r, ex = (fn(), []) if smoke else E.timed_block(fn, name, log)
        post = TF.conditions()
        C.write(f, {"times_ms" if name != "components" else "components": r, "exclusivity": ex, "conditions": {"pre": pre, "post": post},
                    "environment": E.versions(), "device": torch.cuda.get_device_name(0), "candidate": cand})
        log("timing", name, "done", pre["nvidia_smi"], "|", post["nvidia_smi"])
    if tag_override is None:
        fu = P["decision"]["cost_futility"]["stop_if_any"]
        st = C.read(out / "static.json")["times_ms"]
        cj = C.read(out / "components.json")["components"]
        tp, md = cj["taps_median_ms"], cj["median_ms"][cand]
        vals = {"static_overhead_ms": float(np.median(st[f"{cand}_4"]) - np.median(st["R0_4"])),
                "changing_subsystem_ms": md["acquire"] + md["recon"],
                "descriptor_increment_ms": (tp["readout"] - tp["guides4"]) + (tp["update_keep_bq"] - tp["update_plain"])
                + max(tp["frame_inst"] - tp["frame"], 0.0)}
        stop = {k: bool(v > fu[k]["max"]) for k, v in vals.items()}
        C.write(out / "futility.json", {"values": vals, "limits": {k: fu[k]["max"] for k in fu}, "stop": any(stop.values()), "by": stop})
        log("FUTILITY", vals, stop)
        if any(stop.values()) and not smoke:
            print("FUTILITY_STOP", flush=True)
            raise SystemExit(3)
    print("TIMINGF112_COMPLETE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dev-probe", default=None, help="Stage C cost probe with development weights <tag> (4 spp, 12 rounds) -> OUT/stageB/timing_<tag>")
    a = ap.parse_args()
    main(a.smoke, a.dev_probe, (K.OUT / "stageB" / f"timing_{a.dev_probe}") if a.dev_probe else None)
