"""check175.py: worklog 175's two conditions once more from the raw files of results/coflo175, without report175.py (CPU only; nothing is written). R1: the oracle's gap at the number of 0.1 against the noise of two
placements; R2: another tolerance whose image path tracing does not tell apart from that of 0.1, at a lower frame time. Run: PYTHONUTF8=1 python results/coflo150a/capped.py 12 experiments/coflo175/check175.py"""
import collections, json, statistics as st
from pathlib import Path
O = Path("C:/Projects/ReST-GI/results/coflo175"); SCENES = ("lr3", "dining", "pillars", "floor"); OTHER = ("0.025", "0.05", "0.2", "0.4")
load = lambda name: json.loads((O / name).read_text(encoding="utf-8"))
print("R1: at the number of patches that the rule makes again at 0.1 (L2 of E against all four factors made anew)")
met = {}
for s in SCENES:
    r = load(f"reuse_{s}.json"); E = r["edits"]
    counted = [k for k, e in E.items() if 0 < e["rule"]["0.1"]["again"] < 1]
    rule, oracle = [E[k]["rule"]["0.1"]["l2"] for k in counted], [E[k]["oracle"]["0.1"]["l2"] for k in counted]
    gap = [1 - o / x for o, x in zip(oracle, rule)]; rel = lambda a, b: abs(a - b) / ((a + b) / 2)
    noise = [rel(E[a]["rule"]["0.1"]["l2"], E[b]["rule"]["0.1"]["l2"]) for a, b in r["pairs"]]
    field = [1 - E[k]["oracle_field"]["0.1"]["field"] / E[k]["rule"]["0.1"]["field"] for k in counted]
    noise_field = [rel(E[a]["rule"]["0.1"]["field"], E[b]["rule"]["0.1"]["field"]) for a, b in r["pairs"]]
    difference, makings = st.median(x - o for x, o in zip(rule, oracle)), r["two_makings"]["l2"]
    met[s] = st.median(gap) > st.median(noise) and difference > makings
    first = collections.Counter(E[k]["where"]["first"]["surface"] for k in counted).most_common()
    print(f"  {s}: edits {len(E)}, counted {len(counted)}, mirrored pairs {len(noise)} | gap median {100 * st.median(gap):.1f} %, least {100 * min(gap):.1f}, largest {100 * max(gap):.1f} | noise of two placements "
          f"median {100 * st.median(noise):.1f} %, largest {100 * max(noise):.1f} | edits whose gap is above the noise's median {sum(g > st.median(noise) for g in gap)}, above its largest {sum(g > max(noise) for g in gap)} "
          f"| rule - oracle median {100 * difference:.3f} points, two makings {100 * makings:.3f} | as a field: gap {100 * st.median(field):.1f} %, noise {100 * st.median(noise_field):.1f} % | random below the rule in "
          f"{sum(E[k]['random']['0.1']['l2'] < E[k]['rule']['0.1']['l2'] for k in counted)} edits | R1 met: {met[s]}")
    print(f"     surface of the patch whose kept factors leave most: {first}")
print("R1 met in at least one scene:", any(met.values()), "| in all:", all(met.values()))
print("R2: the image against path tracing (L2 %, arm less 0.1; beside it what two askings of 0.1 differ by) and the frame in motion at 4 samples (ms, arm less 0.1; beside it what two measurements of 0.1 differ by)")
apart, faster, slower = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
for s in SCENES:
    p, t = load(f"pictures_{s}.json"), load(f"times_{s}.json")
    for name, e in p["edits"].items():
        at = e["rule 0.1"]["against_path_tracing"]["l2"]; ask = abs(e["rule 0.1, other asking"]["against_path_tracing"]["l2"] - at); anew = e["all anew"]["against_path_tracing"]["l2"]
        d = {k: e[f"rule {k}"]["against_path_tracing"]["l2"] - at for k in OTHER}
        for k in OTHER:
            if abs(d[k]) > ask: apart[k].append(f"{s} {name} ({d[k]:+.4f})")
        print(f"  {s}, {name}: all anew {anew:.4f}, 0.1 adds {at - anew:+.4f}, two askings {ask:.4f} | " + ", ".join(f"{k}: {d[k]:+.4f}" for k in OTHER) + f" | oracle {e['oracle']['against_path_tracing']['l2'] - at:+.4f}")
    ms = collections.defaultdict(list)
    for a in t["arms"]: ms[f"{a['tolerance']:g}"].append(a["ms_4"])
    twice = abs(ms["0.1"][0] - ms["0.1"][1]); base = st.mean(ms["0.1"])
    for k in OTHER:
        if ms[k][0] < min(ms["0.1"]) - twice: faster[k].append(s)
        if ms[k][0] > max(ms["0.1"]) + twice: slower[k].append(s)
    print(f"  {s}, frame at 4 samples: 0.1 {ms['0.1'][0]:.2f} and {ms['0.1'][1]:.2f} (differ by {twice:.2f}) | " + ", ".join(f"{k}: {ms[k][0]:.2f} ({ms[k][0] - base:+.2f})" for k in OTHER))
r2 = False
for k in OTHER:
    ok = not apart[k] and bool(faster[k]) and not slower[k]; r2 = r2 or ok
    print(f"  tolerance {k}: told apart from 0.1 by path tracing in {apart[k] or 'no edit'}; faster than 0.1 beyond the noise in {faster[k] or 'no scene'}; slower in {slower[k] or 'no scene'} -> meets R2: {ok}")
print("R2 met:", r2)
