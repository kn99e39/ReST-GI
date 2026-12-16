"""Correlate Nsight Systems API and GPU activity to exclusive annotated call-sites."""

import argparse
import heapq
import json
import sqlite3
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

NS = 1_000_000


def union(intervals):
    merged = []
    for lo, hi in sorted(intervals):
        if hi <= lo:
            continue
        if not merged or lo > merged[-1][1]:
            merged.append((lo, hi))
        else:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
    return merged


def duration(intervals):
    return sum(hi - lo for lo, hi in intervals)


def intersection(left, right):
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) < min(b, d):
            yield max(a, c), min(b, d)
        if b < d:
            i += 1
        else:
            j += 1


def exclusive(ranges, lo, hi):
    points = [(lo, 0, "unmarked", "—", 0)]
    for start, end, label in ranges:
        _, phase, site, order = label.split("/")
        points.append((start, -end, phase, site, int(order)))
        points.append((end, 0, "", "", 0))
    points.sort()
    result, active = [], []
    for ((at, end, phase, site, order), following) in zip(points, points[1:] + [(hi, 0, "", "", 0)]):
        while active and active[0][1] <= at:
            heapq.heappop(active)
        if phase and end:
            heapq.heappush(active, (-at, -end, phase, site, order))
        if following[0] > at:
            result.append((at, following[0], active[0][2:] if active else ("unmarked", "—", 0)))
    return result


def is_wait(name):
    return ("synchronize" in name.lower() or name in ("cudaMemcpy", "cuMemcpyDtoH_v2", "cuMemcpyHtoD_v2",
                                                       "cuMemcpyDtoH", "cuMemcpyHtoD"))


def kind_of(name):
    word = name.lower()
    for find, bucket in (("nonzero", "nonzero"), ("selectsweep", "nonzero/select"), ("indexadd", "index_add"),
                         ("scatter", "scatter/gather"), ("gather", "scatter/gather"), ("index_kernel", "index"),
                         ("index_elementwise", "index"), ("gemm", "GEMM"), ("reduce", "reduction"),
                         ("fill", "initialization"), ("copy", "copy/conversion"), ("silu", "SiLU"),
                         ("elementwise", "elementwise"), ("element_wise", "elementwise")):
        if find in word:
            return bucket
    return "other"


def row():
    return {"cpu_exclusive_ns": 0, "calls": 0, "api_count": 0, "api_ns": 0, "wait_count": 0, "wait_ns": 0,
            "launch_api_count": 0, "launch_api_ns": 0, "kernel_count": 0, "kernel_ns": 0,
            "copy_count": 0, "copy_bytes": 0, "copy_ns": 0, "allocator_api_count": 0, "allocator_api_ns": 0}


def read_trace(path):
    with sqlite3.connect(path) as db:
        tables = {name for (name,) in db.execute("select name from sqlite_master where type='table'")}
        strings = dict(db.execute("SELECT id,value FROM StringIds"))
        ranges = [(lo, hi, text or strings.get(text_id), tid) for lo, hi, text, text_id, tid in db.execute(
            "SELECT start,end,text,textId,globalTid FROM NVTX_EVENTS WHERE end IS NOT NULL")]
        trials = [(lo, hi, name, tid) for lo, hi, name, tid in ranges if name and name.startswith("trial/")]
        assert trials, f"No WL134A NVTX ranges in {path}"
        start, end = min(t[0] for t in trials), max(t[1] for t in trials)

        def activity(suffix, fields):
            table = f"CUPTI_ACTIVITY_KIND_{suffix}"
            if table not in tables:
                return []
            return list(db.execute(f"SELECT {fields} FROM {table} WHERE start < ? AND end > ? ORDER BY start", (end, start)))

        api = [(lo, hi, tid, corr, strings.get(name_id, str(name_id)))
               for lo, hi, tid, corr, name_id in activity("RUNTIME", "start,end,globalTid,correlationId,nameId")]
        kernels = [(lo, hi, corr, strings.get(name_id, str(name_id)), 0)
                   for lo, hi, corr, name_id in activity("KERNEL", "start,end,correlationId,demangledName")]
        copies = activity("MEMCPY", "start,end,correlationId,copyKind,bytes")
        setmem = activity("MEMSET", "start,end,correlationId,0,bytes")
        memory = []
        if "CUDA_GPU_MEMORY_USAGE_EVENTS" in tables:
            memory = list(db.execute("SELECT start, memoryOperationType, bytes, correlationId FROM CUDA_GPU_MEMORY_USAGE_EVENTS "
                                     "WHERE start >= ? AND start < ?", (start, end)))
        mem_ops = dict(db.execute("SELECT id,label FROM ENUM_CUDA_DEV_MEM_EVENT_OPER")) if "ENUM_CUDA_DEV_MEM_EVENT_OPER" in tables else {}
        return trials, ranges, api, kernels, copies, setmem, memory, mem_ops, sorted(tables)


def summarize(data, label, trial, emit_timeline):
    _, ranges, api, kernels, copies, setmem, memory, memory_operations, _ = data
    lo, hi, _, tid = trial
    annotations = [(a, b, name) for a, b, name, t in ranges if t == tid and lo <= a < b <= hi and name and name.startswith("phase/")]
    spans = exclusive(annotations, lo, hi)
    starts = [a for a, _, _ in spans]
    result = defaultdict(row)
    for a, b, key in spans:
        result[key]["cpu_exclusive_ns"] += b - a
    for a, _, name in annotations:
        _, phase, site, order = name.split("/")
        result[phase, site, int(order)]["calls"] += 1

    def at(time, thread):
        if thread != tid:
            return ("other_host_thread", "—", 0)
        return spans[max(0, bisect_right(starts, time) - 1)][2]

    matched_api, waits, wait_main, launches, copies_cpu, allocator_cpu, api_rows, api_main = {}, [], [], [], [], [], [], []
    by_api = Counter()
    for a, b, thread, corr, name in api:
        if a < lo or a >= hi:
            continue
        key = at(a, thread)
        b = min(b, hi)
        ar = result[key]
        ar["api_count"] += 1
        ar["api_ns"] += b - a
        by_api[name] += 1
        entry = (a, b, thread, name, key)
        if corr is not None:
            matched_api[corr] = entry
        wait = is_wait(name)
        if wait:
            waits.append((a, b))
            if thread == tid:
                wait_main.append((a, b))
            ar["wait_count"] += 1
            ar["wait_ns"] += b - a
        if "Launch" in name:
            launches.append((a, b))
            ar["launch_api_count"] += 1
            ar["launch_api_ns"] += b - a
        if "Memcpy" in name:
            copies_cpu.append((a, b))
        if "Alloc" in name or "Free" in name:
            allocator_cpu.append((a, b))
            ar["allocator_api_count"] += 1
            ar["allocator_api_ns"] += b - a
        api_rows.append((a, b))
        if thread == tid:
            api_main.append((a, b))

    busy, labels, submitted_latency, missing, transfer_types = [], defaultdict(list), [], Counter(), Counter()
    device = []
    kernel_groups = defaultdict(list)
    for family, values in (("kernel", kernels), ("copy", copies), ("memset", setmem)):
        for a, b, corr, name, size in values:
            if b <= lo or a >= hi:
                continue
            source = matched_api.get(corr)
            key = source[4] if source else ("uncorrelated_gpu", "—", 0)
            work = max(0, min(hi, b) - max(lo, a))
            busy.append((max(a, lo), min(b, hi)))
            device.append((max(a, lo), min(b, hi), family))
            ar = result[key]
            if not source:
                missing[family] += 1
            if family == "kernel":
                ar["kernel_count"] += 1
                ar["kernel_ns"] += work
                labels[key[:2]].append(work)
                kernel_groups[key[:2] + (kind_of(name),)].append(work)
                if source:
                    submitted_latency.append(a - source[0])
            if family == "copy":
                ar["copy_count"] += 1
                ar["copy_bytes"] += size
                ar["copy_ns"] += work
                transfer_types[str(name)] += size

    gpu = union(busy)
    wait = union(waits)
    launch = union(launches)
    wait_on_gpu = duration(intersection(gpu, wait))
    launch_on_gpu = duration(intersection(gpu, launch))
    host_main_api = duration(union(api_main))
    host_main_wait = duration(union(wait_main))
    window = hi - lo
    per_order, callsites = defaultdict(lambda: defaultdict(row)), defaultdict(row)
    for (phase, site, order), vals in result.items():
        for key, value in vals.items():
            callsites[phase, site][key] += value
            per_order[order][phase][key] += value

    def group_stats(samples):
        if not samples:
            return {}
        values = sorted(samples)
        return {"mean_us": sum(values) / len(values) / 1000, "p50_us": median(values) / 1000,
                "p95_us": values[int(.95 * (len(values) - 1))] / 1000}

    rows = [{"phase": phase, "site": site, **item, **group_stats(labels[phase, site])}
            for (phase, site), item in callsites.items()]
    allocation = defaultdict(Counter)
    for t, op, nbytes, corr in memory:
        if lo <= t < hi:
            operation = memory_operations.get(op, str(op))
            source = matched_api.get(corr)
            key = "/".join(source[4][:2]) if source else "uncorrelated"
            allocation[operation]["events"] += 1
            allocation[operation]["bytes"] += nbytes
            allocation[operation][f"site {key}"] += 1
            allocation[operation][f"size {nbytes} bytes"] += 1
    statistics = {"label": label, "wall_ms": window / NS, "gpu_busy_ms": duration(gpu) / NS,
                  "gpu_idle_ms": (window - duration(gpu)) / NS,
                  "gpu_wait_overlap_ms": wait_on_gpu / NS, "gpu_exclusive_of_api_wait_ms": (duration(gpu) - wait_on_gpu) / NS,
                  "api_wait_exclusive_of_gpu_ms": (duration(wait) - wait_on_gpu) / NS,
                  "neither_gpu_nor_api_wait_ms": (window - duration(gpu) - duration(wait) + wait_on_gpu) / NS,
                  "api_wait_union_ms": duration(wait) / NS, "launch_api_union_ms": duration(launch) / NS,
                  "gpu_idle_during_launch_api_ms": (duration(launch) - launch_on_gpu) / NS,
                  "copy_api_union_ms": duration(union(copies_cpu)) / NS, "allocator_api_union_ms": duration(union(allocator_cpu)) / NS,
                  "main_thread_api_union_ms": host_main_api / NS, "main_thread_api_wait_ms": host_main_wait / NS,
                  "main_thread_outside_api_ms": (window - host_main_api) / NS,
                  "api_count": len(api_rows), "api_calls": by_api, "kernel_count": sum(x["kernel_count"] for x in rows),
                  "kernel_sum_ms": sum(x["kernel_ns"] for x in rows) / NS,
                  "copy_count": sum(x["copy_count"] for x in rows), "copy_bytes": sum(x["copy_bytes"] for x in rows),
                  "copy_bytes_by_kind": transfer_types, "uncorrelated_gpu": missing, "device_memory_usage_events": allocation,
                  "api_start_to_kernel_start": group_stats(submitted_latency), "per_order": per_order,
                  "source_call_sites": sorted(rows, key=lambda x: x["cpu_exclusive_ns"], reverse=True),
                  "kernel_groups": [{"phase": phase, "site": site, "operator": op, "count": len(times),
                                     "gpu_ms": sum(times) / NS, **group_stats(times)}
                                    for (phase, site, op), times in sorted(kernel_groups.items(), key=lambda kv: -len(kv[1]))]}
    if emit_timeline:
        # Keep actual intervals around two early interior orders, without exceeding review artifact limits.
        order_ends = [b for a, b, (_, _, order) in spans if order == 2]
        stop = max(order_ends) if order_ends else min(hi, lo + 35 * NS)
        start = min((a for a, _, (_, _, order) in spans if order == 1), default=lo)

        def section(intervals):
            return [[(max(a, start) - start) / NS, (min(b, stop) - start) / NS, group]
                    for a, b, group in intervals if a < stop and b > start]

        statistics["timeline_excerpt"] = {"t0_ms_in_trial": (start - lo) / NS, "width_ms": (stop - start) / NS,
                                          "main_thread_nvtx": section((a, b, key[0]) for a, b, key in spans),
                                          "device": section(device), "api_wait": section((a, b, "CUDA wait") for a, b in wait),
                                          "launch_api": section((a, b, "launch API") for a, b in union(launches))}
    return statistics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    for path in sorted(args.directory.glob("trace_*.sqlite")):
        data = read_trace(path)
        cases = {}
        for trial in data[0]:
            label = trial[2]
            cases[label] = summarize(data, label, trial, label == "trial/sphere_bounce/16384/annotated")
        output = path.with_suffix(".attribution.json")
        output.write_text(json.dumps({"source": path.name, "tables": data[-1], "cases": cases}, indent=2) + "\n", encoding="utf-8")
        print(path.name, len(cases), "ranges", flush=True)


if __name__ == "__main__":
    main()
