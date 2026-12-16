"""Summarize GPU activity and CUDA barriers inside Stage D NVTX ranges."""

import argparse
import json
import sqlite3
import statistics
from pathlib import Path


def union(intervals):
    duration, last = 0, 0
    for start, end in sorted(intervals):
        duration += max(0, end - max(last, start))
        last = max(last, end)
    return duration


def summarize(path):
    by_arm = {}
    with sqlite3.connect(path) as db:
        ranges = db.execute("SELECT text, start, end FROM NVTX_EVENTS WHERE text LIKE 'D/%' AND end IS NOT NULL")
        for label, lo, hi in ranges:
            intervals = []
            row = {"wall_ms": (hi - lo) / 1e6}
            for activity in ("KERNEL", "MEMCPY", "MEMSET"):
                cols = "start, end, bytes" if activity in ("MEMCPY", "MEMSET") else "start, end, 0"
                sql = f"SELECT {cols} FROM CUPTI_ACTIVITY_KIND_{activity} WHERE start < ? AND end > ?"
                values = list(db.execute(sql, (hi, lo)))
                time_ns = sum(min(hi, end) - max(lo, start) for start, end, _ in values)
                row[f"{activity.lower()}_count"] = len(values)
                row[f"{activity.lower()}_ms"] = time_ns / 1e6
                if activity != "KERNEL":
                    row[f"{activity.lower()}_bytes"] = sum(size for _, _, size in values)
                intervals.extend((max(lo, start), min(hi, end)) for start, end, _ in values)
            sql = ("SELECT s.value, r.start, r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
                   "JOIN StringIds s ON s.id = r.nameId WHERE r.start >= ? AND r.start < ?")
            api = list(db.execute(sql, (lo, hi)))
            sync = [(start, end) for name, start, end in api if "Synchronize" in name]
            row["synchronization_calls"] = len(sync)
            row["synchronization_ms"] = sum(end - start for start, end in sync) / 1e6
            row["runtime_api_calls"] = len(api)
            row["gpu_busy_ms"] = union(intervals) / 1e6
            by_arm.setdefault(label.split("/")[1], []).append(row)
    return {
        arm: {"ranges": samples, "medians": {key: statistics.median(r[key] for r in samples) for key in samples[0]}}
        for arm, samples in by_arm.items()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(summarize(args.trace), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
