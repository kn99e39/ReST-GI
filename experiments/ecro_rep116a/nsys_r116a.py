"""WL116A device-time attribution from an Nsight Systems export (sqlite): every GPU kernel / memcpy / memset is attributed to
the innermost NVTX push-pop range ('A:<component>/<phase>') that contains the host API call which launched it (CUDA runtime or
driver API; CUDA-graph nodes carry the cudaGraphLaunch correlation id). Device busy time per range = sum of the attributed
activity durations (no idle gaps), per range instance = total / number of instances of that range.
GPU metrics (when the export has them; nsys --gpu-metrics-devices): the samples of DRAM read / write bandwidth [% of peak],
SM issue [%], SMs active [%] and compute warps in flight [%] that fall inside each attributed kernel interval are averaged per
range (time-weighted by sample count) and converted to an estimate of DRAM bytes (mean % x peak bandwidth x busy time).

python nsys_r116a.py <export.sqlite> <out.json>
"""
import bisect
import json
import sqlite3
import sys
from collections import defaultdict


PEAK_DRAM_GBS = 960.0          # RTX 5080: 30 Gbps GDDR7 x 256 bit
GM = {"DRAM Read Bandwidth [Throughput %]": "dram_read_pct", "DRAM Write Bandwidth [Throughput %]": "dram_write_pct",
      "SM Issue [Throughput %]": "sm_issue_pct", "SMs Active [Throughput %]": "sms_active_pct",
      "Compute Warps in Flight [Throughput %]": "warps_in_flight_pct"}


def gpu_metrics(con, tb):
    import numpy as np
    if "GPU_METRICS" not in tb:
        return None
    ids = {mid: GM[name] for _, _, _, mid, name in con.execute("select * from TARGET_INFO_GPU_METRICS") if name in GM}
    out = {}
    for mid, key in ids.items():
        rows = np.array(list(con.execute("select timestamp, value from GPU_METRICS where metricId = ? and timestamp > 0 order by timestamp", (mid,))), dtype=np.float64)
        if len(rows):
            out[key] = (rows[:, 0], np.cumsum(np.concatenate([[0.0], rows[:, 1]])))
    return out


def tables(con):
    return {r[0] for r in con.execute("select name from sqlite_master where type='table'")}


def main(db, outp):
    con = sqlite3.connect(db)
    tb = tables(con)
    strings = dict(con.execute("select id, value from StringIds"))
    # NVTX push-pop ranges (eventType 59) with text either inline or through textId
    nv = defaultdict(list)
    for start, end, text, textId, tid in con.execute(
            "select start, end, text, textId, globalTid from NVTX_EVENTS where eventType = 59 and end is not null"):
        name = text if text is not None else strings.get(textId, "")
        if name.startswith("A:"):
            nv[tid].append((start, end, name))
    for tid in nv:
        nv[tid].sort()
    starts = {tid: [r[0] for r in v] for tid, v in nv.items()}
    # API calls (runtime + driver) by correlation id
    api = {}
    for t in ("CUPTI_ACTIVITY_KIND_RUNTIME",):
        if t in tb:
            for start, tid, corr in con.execute(f"select start, globalTid, correlationId from {t}"):
                api[corr] = (start, tid)

    def owner(t, tid):
        rs = nv.get(tid)
        if not rs:
            return None
        i = bisect.bisect_right(starts[tid], t) - 1
        lim = max(i - 16, -1)                          # WL116A ranges are flat phase ranges (nesting depth <= 2)
        while i > lim:
            s, e, name = rs[i]
            if s <= t <= e:
                return name, s                          # latest-starting containing range = innermost (and its instance)
            i -= 1
        return None
    acts = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in tb:
        for start, end, corr, nm in con.execute("select start, end, correlationId, shortName from CUPTI_ACTIVITY_KIND_KERNEL"):
            acts.append((start, end, corr, "K:" + strings.get(nm, str(nm))))
    for t, lab in (("CUPTI_ACTIVITY_KIND_MEMCPY", "memcpy"), ("CUPTI_ACTIVITY_KIND_MEMSET", "memset")):
        if t in tb:
            for start, end, corr in con.execute(f"select start, end, correlationId from {t}"):
                acts.append((start, end, corr, lab))
    gm = gpu_metrics(con, tb)
    per = defaultdict(lambda: {"busy_ns": 0, "n_act": 0, "kernels": defaultdict(int), "gm_sum": defaultdict(float), "gm_n": 0})
    inst_busy = defaultdict(lambda: defaultdict(int))     # range name -> instance start -> busy ns
    unowned = 0
    for start, end, corr, nm in acts:
        a = api.get(corr)
        own = owner(a[0], a[1]) if a else None
        if own is None:
            unowned += end - start
            continue
        name, inst_start = own
        inst_busy[name][inst_start] += end - start
        p = per[name]
        p["busy_ns"] += end - start
        p["n_act"] += 1
        p["kernels"][nm] += end - start
        if gm:
            import numpy as np
            for key, (ts, cs) in gm.items():
                i0, i1 = np.searchsorted(ts, start), np.searchsorted(ts, end)
                p["gm_sum"][key] += cs[i1] - cs[i0]
                if key == "dram_read_pct":
                    p["gm_n"] += i1 - i0
    inst = defaultdict(int)
    host = defaultdict(list)
    for tid, rs in nv.items():
        for s, e, name in rs:
            inst[name] += 1
            host[name].append(e - s)
    out = {}
    for name in sorted(set(inst) | set(per)):
        n = max(inst.get(name, 1), 1)
        p = per.get(name, {"busy_ns": 0, "n_act": 0, "kernels": {}})
        hs = sorted(host.get(name, [0]))
        gmr = {}
        if gm and p.get("gm_n", 0) > 0:
            gmr = {k: v / p["gm_n"] for k, v in p["gm_sum"].items()}
            gmr["samples"] = int(p["gm_n"])
            gmr["dram_gb_est_total"] = (gmr.get("dram_read_pct", 0) + gmr.get("dram_write_pct", 0)) / 100.0 * PEAK_DRAM_GBS * p["busy_ns"] / 1e9
        ib = sorted(inst_busy.get(name, {}).values()) + [0] * max(inst.get(name, 0) - len(inst_busy.get(name, {})), 0)
        ib = sorted(ib) or [0]
        out[name] = {"instances": inst.get(name, 0), "device_busy_ms_total": p["busy_ns"] / 1e6, "gpu_metrics": gmr,
                     "device_busy_ms_median": ib[len(ib) // 2] / 1e6,
                     "device_busy_ms_per_instance": p["busy_ns"] / n / 1e6, "host_ms_total": sum(hs) / 1e6,
                     "activities_per_instance": p["n_act"] / n, "host_ms_median": hs[len(hs) // 2] / 1e6,
                     "top_total_ms": sorted(((k, v / 1e6) for k, v in p["kernels"].items()), key=lambda kv: -kv[1])[:12]}
    # per call of a component 'A:<scene><res>/<component>/<phase>': calls = instances of its first phase
    first = ("trace", "features", "all")
    comps = defaultdict(dict)
    for name, r in out.items():
        comp, ph = name.rsplit("/", 1)
        comps[comp][ph] = r
    per_call = {}
    for comp, phs in comps.items():
        calls = next((phs[f]["instances"] for f in first if f in phs), None) or max(r["instances"] for r in phs.values())
        per_call[comp] = {"calls": calls, "device_busy_ms": sum(r["device_busy_ms_total"] for r in phs.values()) / calls,
                          "device_busy_ms_median_sum": sum(r["device_busy_ms_median"] * max(round(r["instances"] / calls), 1)
                                                           for r in phs.values()),
                          "host_ms": sum(r["host_ms_total"] for r in phs.values()) / calls,
                          "dram_gb_est": sum(r["gpu_metrics"].get("dram_gb_est_total", 0.0) for r in phs.values()) / calls,
                          "phases": {ph: {"device_busy_ms": r["device_busy_ms_total"] / calls, "host_ms": r["host_ms_total"] / calls,
                                          "device_busy_ms_median": r["device_busy_ms_median"] * max(round(r["instances"] / calls), 1),
                                          "dram_read_pct": r["gpu_metrics"].get("dram_read_pct"),
                                          "dram_write_pct": r["gpu_metrics"].get("dram_write_pct"),
                                          "sm_issue_pct": r["gpu_metrics"].get("sm_issue_pct"),
                                          "warps_in_flight_pct": r["gpu_metrics"].get("warps_in_flight_pct"),
                                          "gm_samples": r["gpu_metrics"].get("samples", 0),
                                          "dram_gb_est": r["gpu_metrics"].get("dram_gb_est_total", 0.0) / calls,
                                          "top": [(k, v / calls) for k, v in r["top_total_ms"][:6]]} for ph, r in phs.items()}}
    res = {"ranges": out, "per_call": per_call, "unowned_ms_total": unowned / 1e6, "n_activities": len(acts)}
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    print("NSYS_PARSED", len(out), "ranges;", len(acts), "activities; unowned ms", round(unowned / 1e6, 3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
