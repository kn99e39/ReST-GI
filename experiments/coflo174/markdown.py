"""markdown.py: worklog 174: the tables of the worklog as markdown, from results/coflo174/table_*.json and times_*.json (so that no number is copied by hand). No device is used."""
import json
from pathlib import Path
O = Path("C:/Projects/ReST-GI/results/coflo174")
STATES = (("lr3", "rest", "LR3, rest"), ("lr3", "sofa", "LR3, sofa moved"), ("pillars", "0", "pillars, frame 0"), ("pillars", "16", "pillars, frame 16"))
NAME = {"16,16": "16, 16 (**the default**)", "16,16,s1": "the default, seed 1 (renderer and camera)", "16,16,r1": "the default, seed 1 (renderer alone)", "64,16": "64 segments", "256,16": "256 segments", "256,16,p": "256 segments, partial",
        "16,64": "64 rays", "16,256": "256 rays", "256,256": "256 segments, 256 rays"}
T = {(s, k): json.loads((O / f"table_{s}_{k}.json").read_text()) for s, k, _ in STATES if (O / f"table_{s}_{k}.json").is_file()}
LAUNCH = {"lr3": "11.9 GB of the device allowed", "lr3_b": "13.5 GB allowed", "pillars": "11.9 GB of the device allowed"}


def times_rows(O, s):
    """Every row of times.py for a scene, launch by launch (times_S.json, times_S_b.json), each with the name of its launch; an arm asked twice in a launch says so."""
    rows = []
    for key in (s, s + "_b"):
        p = O / f"times_{key}.json"
        if not p.is_file(): continue
        seen = {}
        for r in json.loads(p.read_text()):
            seen[r["arm"]] = seen.get(r["arm"], 0) + 1
            rows.append(dict(r, launch=LAUNCH.get(key, key) + (", asked again at the end" if seen[r["arm"]] > 1 else ""), file=p.name))
    return rows


head = lambda cells: "| " + " | ".join(cells) + " |\n| " + " | ".join("---" for _ in cells) + " |"
line = lambda cells: "| " + " | ".join(str(c) for c in cells) + " |"
cols = [(k, n) for (s, q, n) in STATES for k in [(s, q)] if k in T]

print("\n### images against path tracing, whole image: error of blocks of 8 x 8, % (light, %)\n"); print(head(["segments, rays", *(n for _, n in cols)]))
for a, name in NAME.items():
    print(line([name, *(f"{T[k]['against_path_tracing'][a]['whole']['blocks']:.3f} ({T[k]['against_path_tracing'][a]['whole']['light']:+.2f})" if a in T[k]["against_path_tracing"] else "does not fit" for k, _ in cols)]))
print(line(["the two halves of the reference against each other", *(f"{T[k]['reference_halves']['whole']['blocks']:.3f}" if T[k]["reference_halves"] else "one image" for k, _ in cols)]))

for region, title in (("whole", "whole image"), ("half", "region (a): at least half through links seen in part"), ("tenth", "region (b): the tenth most through links seen in part"),
                      ("narrow", "beside the rule: the tenth most through narrow ways"), ("unseen", "beside the rule: the tenth most through links that 16 do not see")):
    print(f"\n### gain over the default, {title}: percentage points of the block error (noise of the stated rule; noise of the state alone); **bold**: above the stated noise\n"); print(head(["segments, rays", *(n for _, n in cols)]))
    for a, name in NAME.items():
        if a.startswith("16,16"): continue
        cells = []
        for k, _ in cols:
            v = T[k]["gain"].get(a, {}).get(region)
            if v is None: cells.append("does not fit" if a not in T[k]["against_path_tracing"] else "-"); continue
            g = f"{v['gain']:+.4f}"; cells.append(f"{'**' + g + '**' if v['nearer'] else g} ({v['noise']:.4f}; {max(v['noise_of_state'], v['noise_of_reference']):.4f})")
        print(line([name, *cells]))
    print(line(["pixels of the region", *(f"{T[k]['regions'][region]:,}" for k, _ in cols)]))

print("\n### our own arms against the default, whole image: blocks, % / pixels, % / the largest difference of a block of the shown pictures (0 to 1)\n"); print(head(["segments, rays", *(n for _, n in cols)]))
for a, name in NAME.items():
    if a == "16,16": continue
    print(line([name, *(f"{v['blocks']:.3f} / {v['pixels']:.3f} / {v['largest']:.4f}" if v else "does not fit" for v in (T[k]["among_arms"].get(a, {}).get("16,16", {}).get("whole") for k, _ in cols))]))

print("\n### incident light of the receivers against the default: sum, % / L2 over the patches, % / patches off by more than 5 % / by more than 20 %\n"); print(head(["segments, rays", *(n for _, n in cols)]))
for a, name in NAME.items():
    if a == "16,16": continue
    print(line([name, *(f"{v['sum']:+.3f} / {v['l2']:.3f} / {v['over_5']} / {v['over_20']}" if v else "does not fit" for v in (T[k]["incident"].get(a) for k, _ in cols))]))
print(line(["patches with light among those that hold the flux", *(str(T[k]["incident"]["16,16"]["patches"]) for k, _ in cols)]))

print("\n### the links of the relation with 256 segments\n"); print(head(["", *(n for _, n in cols)]))
L = {k: T[k]["rows"]["256,16"]["links"] for k, _ in cols}; pc = lambda a, b: f"{100 * a / b:.2f} %"
rows = [("links", lambda l: f"{l['links']:,}"), ("of them seen by the 256 (a share above zero)", lambda l: f"{l['links'] - l['seen_256']['none']:,}"),
        ("seen in part by 256", lambda l: f"{l['part']['links']:,} ({pc(l['part']['links'], l['links'])})"), (".. they fill, of all that the links fill", lambda l: pc(l['part']['filled'], l['seen_256']['filled'])),
        ("all 16 stopped, a way open by 256", lambda l: f"{l['unseen_by_16']['links']:,} ({pc(l['unseen_by_16']['links'], l['links'])})"), (".. they fill", lambda l: f"{100 * l['unseen_by_16']['filled'] / l['seen_256']['filled']:.3f} %"),
        (".. by the light on the senders", lambda l: f"{100 * l['unseen_by_16']['lit'] / l['seen_256']['lit']:.3f} %"),
        ("all 16 pass, not all 256", lambda l: f"{l['whole_by_16_not_fine']['links']:,} ({pc(l['whole_by_16_not_fine']['links'], l['links'])})"), (".. they fill", lambda l: pc(l['whole_by_16_not_fine']['filled'], l['seen_256']['filled'])),
        ("narrow ways: a visible share of at most 1/16 by 256", lambda l: f"{l['narrow']['links']:,} ({pc(l['narrow']['links'], l['links'])})"), (".. they fill", lambda l: f"{100 * l['narrow']['filled'] / l['seen_256']['filled']:.3f} %"),
        (".. of them read as 0 by 16", lambda l: f"{l['narrow_unseen_by_16']['links']:,} ({pc(l['narrow_unseen_by_16']['links'], l['narrow']['links'])})"),
        ("share by 16 against share by 256, link by link: mean / rms", lambda l: f"{l['share_16_against_fine']['mean']:.4f} / {l['share_16_against_fine']['rms']:.4f}"),
        (".. links off by more than 1/16 / 2/16 / 4/16", lambda l: f"{l['share_16_against_fine']['over_1_16']:,} / {l['share_16_against_fine']['over_2_16']:,} / {l['share_16_against_fine']['over_4_16']:,}"),
        ("all that the links fill: 16 against 256", lambda l: f"{100 * (l['seen_16']['filled'] / l['seen_256']['filled'] - 1):+.3f} %"), (".. 64 against 256", lambda l: f"{100 * (l['seen_64']['filled'] / l['seen_256']['filled'] - 1):+.3f} %"),
        (".. by the light on the senders: 16 / 64 against 256", lambda l: f"{100 * (l['seen_16']['lit'] / l['seen_256']['lit'] - 1):+.3f} % / {100 * (l['seen_64']['lit'] / l['seen_256']['lit'] - 1):+.3f} %"),
        (".. the partial rule against 256: filled / by the light", lambda l: f"{100 * (l['partial_rule']['filled'] / l['seen_256']['filled'] - 1):+.3f} % / {100 * (l['partial_rule']['lit'] / l['seen_256']['lit'] - 1):+.3f} %"),
        ("links whose share by the first 16 (64) was taken from the arm with 16 (64) and differs from the kept bits", lambda l: f"{l['taken_from_arms']['16']['differ']:,} ({l['taken_from_arms']['64']['differ']:,})")]
for name, f in rows: print(line([name, *(f(L[k]) for k, _ in cols)]))
R = {k: T[k]["per_receiver"] for k, _ in cols}
for name, f in (("far light of a receiver, 16 against 256 (by the light on the senders): L2 over the patches", lambda r: f"{r['lit_l2']:.3f} %"), (".. median / 90th / 99th hundredth of the patches", lambda r: f"{r['median']:.2f} % / {r['p90']:.2f} % / {r['p99']:.1f} %"),
                (".. patches off by more than 5 % / 20 %, of", lambda r: f"{r['over_5']} / {r['over_20']}, of {r['patches']}")):
    print(line([name, *(f(R[k]) for k, _ in cols)]))

print("\n### what the relation holds, and memory, every order composed (arms.py)\n"); print(head(["segments, rays", *(f"{n}: links / entries / relation GB / torch GB" for _, n in cols if _[1] in ("rest", "0"))]))
for a, name in NAME.items():
    if a in ("16,16,s1", "16,16,r1"): continue
    cells = []
    for k, _ in cols:
        if k[1] not in ("rest", "0"): continue
        r = T[k]["rows"].get(a)
        cells.append(f"{r['stats']['links']:,} / {r['stats']['entries']:,} / {r['relation_gb'] + r['masks_gb'] + r['spots_gb']:.2f} / {r['gb']:.1f}" if r and r.get("fits") else "does not fit")
    print(line([name, *cells]))

for s, title in (("lr3", "LR3, the sofa moving"), ("pillars", "pillars, the measured motion")):
    rows = times_rows(O, s)
    if not rows: continue
    print(f"\n### a frame in motion, {title}: with the scene's generator, no Reconstructor, from the edit to the idle device, medians of 40 frames\n")
    print(head(["segments, rays (the launch)", "4 samples, ms", "1 sample, ms", "of it the step update, ms", "first build, s", "torch at most, GB", "relation with bits and segment ends, GB", "links asked an update", "rays asked an update"]))
    for r in rows:
        name = NAME.get(r["arm"], r["arm"]) + f" ({r['launch']})"
        if not r.get("fits"): print(line([name, "does not fit", "", "", "", "", "", "", ""])); continue
        step = f"{r['steps_4'].get('update', 0.):.1f}"
        print(line([name, f"{r['ms_4']:.1f}", f"{r['ms_1']:.1f}", step, f"{r['built']:.1f}", f"{r['gb']:.1f}", f"{r['relation_gb'] + r['masks_gb'] + r['spots_gb']:.2f}", f"{r['stats']['links_asked']:,}", f"{r['stats']['rays_asked']:,}"]))
    base = [r for r in rows if r["arm"] == "16,16" and r.get("fits")]
    print("\nsteps of the default at 4 samples, ms:", base[0].get("steps_4"))
    if len(base) > 1: print(f"\nthe default asked {len(base)} times: {', '.join(format(r['ms_4'], '.2f') for r in base)} ms at 4 samples, {', '.join(format(r['ms_1'], '.2f') for r in base)} ms at 1 sample")
