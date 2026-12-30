"""gaps.py work.json: of every stage: from its beginning to its end on the device, how long the device works, how long it stands (rays of OptiX count as standing: the profiler does not see them), and the longest gaps with what comes before and after"""
import json, sys, bisect, collections
e = json.load(open(sys.argv[1]))["traceEvents"]
F = sorted((x["ts"], x["ts"] + x["dur"]) for x in e if x.get("name") == "FRAME" and x.get("cat") == "user_annotation")[1:]
marks = sorted((x["ts"], x["name"][6:]) for x in e if str(x.get("name", "")).startswith("STAGE ") and x.get("cat") == "user_annotation"); at = [m[0] for m in marks]
sent = {x["args"]["correlation"]: x["ts"] for x in e if x.get("cat") in ("cuda_runtime", "cuda_driver") and "correlation" in x.get("args", {})}
K = sorted((x["ts"], x["ts"] + x["dur"], x["name"][:40], sent.get(x["args"].get("correlation"))) for x in e if x.get("ph") == "X" and x.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"))
work, stand, gaps = collections.Counter(), collections.Counter(), collections.defaultdict(list)
for a, b in F:
    end, last = None, ""
    for t0, t1, name, s in K:
        if s is None or not a <= s < b: continue
        k = bisect.bisect_right(at, s); stage = marks[k][1] if k < len(marks) else "?"
        if end is not None and t0 > end: stand[stage] += t0 - end; gaps[stage].append((t0 - end, last, name))
        work[stage] += t1 - max(t0, end or t0) if t1 > (end or t0) else 0; end, last = max(t1, end or t1), name
n = len(F) * 1e3
print("a frame %.1f ms" % (sum(b - a for a, b in F) / n))
for s in sorted(work, key=lambda s: -work[s] - stand[s]):
    print(f"{s:10s} works {work[s] / n:.2f} ms, stands {stand[s] / n:.2f} ms in {len(gaps[s]) / len(F):.0f} gaps; the longest: " + "; ".join(f"{g / 1e3:.2f} {x[:22]} > {y[:22]}" for g, x, y in sorted(gaps[s], reverse=True)[:12:3]))
