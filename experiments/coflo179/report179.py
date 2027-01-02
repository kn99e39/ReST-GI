"""report179.py --out evaluation/179 --commit abc: worklog 179: the figures and the reviewer package: MaterialGroups.representatives picked a patch whose response is zero; the repair, and that every pick that answered is the
same pick on the carriers in force. Reads results/coflo179: picks_SCENE.json (picks.py), plate.npz / plate.json (plate.py), doubled.json (doubled.py), probe.json (probe.py), tests_after.log, tests_before.log (tests.sh)."""
import argparse, hashlib, json, re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
LOG = "docs/worklogs/179_WORKLOG_A_REPRESENTATIVE_UNDER_A_FACE_OF_ITS_OWN_SURFACE_ANSWERED_NOTHING.md"
SCENES = dict(lr3="Living Room 3 (shelf off the wall)", original="Spaceship", pillars="Spaceship among pillars", floor="Spaceship among pillars, floor of 0.5", dining="Dining Room", bmw27="BMW27 (no glass)", lego="Lego")
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, figs, src = Path("C:/Projects/ReST-GI/results/coflo179"), [], []


def read(name):
    src.append(O / name)
    return json.loads((O / name).read_text(encoding="utf8"))


P = {s: read(f"picks_{s}.json") for s in SCENES if (O / f"picks_{s}.json").is_file()}
rows, summary = [], dict(scenes={})
for s, d in P.items():
    seven, others = d["seeds"]["7"], [d["seeds"][k] for k in d["seeds"] if k != "7"]
    why = []
    for g in seven["silent_before"]:
        r = seven["groups"][str(g)]
        why.append(f"{g} ({'a domain' if r['domain'] else 'gave way: the defect' if g in seven['changed'] else 'reflects nothing: ' + r['id']})")
    kept = [r["kept"] for r in seven["groups"].values() if r.get("kept")]
    e = dict(patches=d["patches"], groups=d["groups"], changed=seven["changed"], valid_changed=seven["valid_changed"], silent_before=seven["silent_before"], silent_now=seven["silent_now"], unverified=seven["unverified"],
             former_to_the_bit=all(x["former_to_the_bit"] for x in d["seeds"].values()), other_seeds=dict(picks=sum(len(x["groups"]) for x in others), changed=sum(len(x["changed"]) for x in others), valid_changed=sum(len(x["valid_changed"]) for x in others)),
             lattice=d["lattice"], ms=d["ms"], kept_responses=len(kept), kept_zero=[Path(k["file"]).name for k in kept if not k["sum"] > 0], picks={g: (r["before"], r["now"]) for g, r in seven["groups"].items()})
    summary["scenes"][s] = e
    rows.append([SCENES[s], f"{d['patches']:,}", d["groups"], ", ".join(f"{g}: {seven['groups'][str(g)]['before']} &rarr; {seven['groups'][str(g)]['now']}" for g in seven["changed"]) or "none", len(seven["valid_changed"]),
                 "; ".join(why) or "none", "yes" if e["former_to_the_bit"] else "NO", f"{e['other_seeds']['changed']} of {e['other_seeds']['picks']} ({e['other_seeds']['valid_changed']})",
                 f"{d['lattice']['disagree']} of {d['lattice']['candidates']}", f"{e['kept_responses']} ({len(e['kept_zero'])})", f"{d['ms']['former']:.0f} &rarr; {d['ms']['now']:.0f}"])
tb = "<h2>The picks on the carriers in force, before and after</h2>" + table(["carrier", "patches", "materials", "picks that differ, seed 7 (group: patch)", "of them with a response before", "picks without a response before, and why", "answering=False is the former function to the bit",
                                                                              "seeds 0 to 3: picks that differ (with a response before)", "64 lattice directions against 512 drawn: candidates that differ", "kept responses (of them zero)", "the function, ms"], rows)
if "lego" in P:
    six, sixteen = P["lego"]["seeds"]["7"]["groups"]["6"], P["lego"].get("sixteen", {}).get("6")
    pr = read("probe.json"); c = pr["groups"]["6"]["candidates"]; now = sixteen["now"] if sixteen else []
    tb += "<h2>Lego, the sand-coloured material (group 6), seed 7: the 16 candidates in the order they are drawn</h2>" + table(
        ["drawn as", "patch", "area", "probe lands on the surface", "the hit shows its front", "share of 512 directions that answer", "place before", "place now"],
        [[k + 1, x["patch"], f"{x['area']:.4f}", "yes" if x["lands"] else "no", "yes" if x["front"] > 1e-7 else "no", f"{100 * x['answered']:.0f} %", sixteen["before"].index(x["patch"]) + 1 if sixteen else "", now.index(x["patch"]) + 1 if sixteen else ""] for k, x in enumerate(c)])
    summary["lego_group_6"] = dict(candidates=c, before=sixteen and sixteen["before"], now=sixteen and sixteen["now"], compiled=pr["compiled"], kept=pr["kept"])
    dd = read("doubled.json"); summary["under"] = dd["under"]; summary["twins"] = dd["surfaces"]
if (O / "plate.npz").is_file():
    z, pj = np.load(O / "plate.npz"), read("plate.json"); src.append(O / "plate.npz"); summary["lego_patches"] = pj
    c, n, big, lands, ans, place, patch = z["centre"], z["normal"], z["big"], z["lands"], z["answers"], z["place"], z["patch"]
    fig, axes = plt.subplots(1, 2, figsize=(17, 8.2), gridspec_kw=dict(wspace=.08))
    for ax, (title, on) in zip(axes, (("patches whose normal points up (the plate's top and what lies on it)", n[:, 2] > .7), ("all other patches of the surface", n[:, 2] <= .7))):
        for name, m, colour, size in (("answers", on & lands & ans, "#3b6fb6", 9), ("lands on its own surface and answers nothing", on & lands & ~ans, "#c0392b", 14), ("does not land", on & ~lands, "#999999", 9)):
            ax.scatter(c[m & ~big, 0], c[m & ~big, 1], s=size, c=colour, alpha=.35, linewidths=0)
            ax.scatter(c[m & big, 0], c[m & big, 1], s=4 * size, c=colour, edgecolors="black", linewidths=.6, label=f"{name}: {int(m.sum())} ({int((m & big).sum())} large)")
        for k in np.flatnonzero(on & (place >= 0)):
            ax.annotate(f"{place[k] + 1}: {patch[k]}", c[k, :2], xytext=(5, 5), textcoords="offset points", fontsize=9)
        ax.set_title(title, loc="left", fontsize=11.5); ax.set_aspect("equal"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.07), fontsize=9, title="patch centres; outlined: large enough to be drawn"); ax.set_xlabel("x"); ax.set_ylabel("y")
    f = "01_lego_sand_patches_that_answer_nothing.png"; fig.savefig(out / f, dpi=80, bbox_inches="tight"); plt.close(fig)
    figs.append((f, "Lego, the sand-coloured surface (958 patches), seen from above: the centre of every patch. Red: the probe ray of a compilation lands on the surface and the response gives no light there. Numbered: the 16 candidates of seed 7 "
                    "in the order they are drawn (1: patch 3984, the representative before; 2: patch 4041, the representative now)."))
if "lego" in P:
    u = dd["under"].get("3984")
    if u:
        fig, ax = plt.subplots(figsize=(11, 4.2)); plate = next(x for x in u["triangles"] if x["normal"][2] > 0); gap = plate["below_by"]
        ax.plot([0, 10], [0, 0], color="#3b6fb6", lw=3); ax.annotate(f"the plate: triangle {plate['triangle']} of the mesh 'sand', faces up: the patch's own", (.2, -.45), color="#3b6fb6", fontsize=10)
        ax.plot([3, 7], [.9, .9], color="#c0392b", lw=3); ax.annotate(f"triangle {u['hit']} of the same mesh, faces down, {gap:.1e} above the plate (scene units)\n(the underside of a part that rests on it)", (3.55, 1.1), color="#c0392b", fontsize=10)
        ax.annotate("", (3.4, .95), (3.4, 3.2), arrowprops=dict(arrowstyle="->", lw=1.6)); ax.annotate("probe ray of the compilation:\nfrom 1e-3 above the patch's centre, along -n", (3.55, 2.4), fontsize=10)
        for x0 in (4.2, 5.2, 6.2): ax.annotate("", (x0, .3), (x0, .85), arrowprops=dict(arrowstyle="->", color="#c0392b"))
        ax.annotate("its front", (6.35, .45), color="#c0392b", fontsize=9); ax.annotate("", (1.2, .75), (1.2, .05), arrowprops=dict(arrowstyle="->", color="#3b6fb6")); ax.annotate("the patch's normal n", (1.35, .4), color="#3b6fb6", fontsize=9)
        ax.set_xlim(0, 10); ax.set_ylim(-.8, 3.4); ax.axis("off"); ax.set_title("Patch 3984, from the side (a drawing, not to scale; the numbers are measured)", loc="left", fontsize=11.5)
        f = "02_lego_patch_3984_under_a_face_of_its_own_surface.png"; fig.savefig(out / f, dpi=80, bbox_inches="tight"); plt.close(fig)
        figs.append((f, "Why the response at patch 3984 is zero. The ray meets the face that lies on the plate, from behind. It belongs to the patch's own surface, so the former check held; a one-sided material answers no direction on its back."))
tests = {}
for name in ("tests_after.log", "tests_before.log"):
    if (O / name).is_file():
        src.append(O / name); lines = (O / name).read_text(encoding="utf8").splitlines()
        tests[name] = dict(files=[dict(zip(("file", "tests", "failures", "errors", "skipped"), (m.group(1), *map(int, m.groups()[1:])))) for m in (re.match(r"(\w+): (\d+) tests, (\d+) failures, (\d+) errors, (\d+) skipped", x) for x in lines) if m],
                           not_passed=[x.strip() for x in lines if "not passed" in x or "without a result" in x or "not loaded" in x])
summary["tests"] = tests
if "tests_after.log" in tests:
    t = tests["tests_after.log"]
    tb += "<h2>Test files that touch mesh_scene, each in a process of its own, on the repaired code</h2>" + table(["file", "tests", "failures", "errors", "skipped"], [[x["file"], x["tests"], x["failures"], x["errors"], x["skipped"]] for x in t["files"]]
                                                                                                                   + [["all", sum(x["tests"] for x in t["files"]), sum(x["failures"] for x in t["files"]), sum(x["errors"] for x in t["files"]), sum(x["skipped"] for x in t["files"])]])
if "tests_before.log" in tests:
    t = tests["tests_before.log"]
    tb += "<h2>The new test file on the code before the repair (eba26ba3)</h2>" + table(["file", "tests", "failures", "errors"], [[x["file"], x["tests"], x["failures"], x["errors"]] for x in t["files"]]) + "<p>" + "<br>".join(t["not_passed"]) + "</p>"
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL179: a representative that answered nothing</title><style>{STYLE}</style></head><body><h1>WL179: a representative under a face of its own surface answered nothing</h1>'
    f'<p>2027-01-02, local RTX 5080, canonical code {a.commit}. <code>MaterialGroups.representatives</code> (coflo/physical/mesh_scene.py) chooses the patch at which the response of a material is compiled. It took the first candidate whose probe ray lands on the '
    f'patch\'s own surface. Where a face of the same surface lies on the patch and faces it, the ray lands on that face from behind, and a one-sided material answers nothing there. Now the response itself is asked at the candidates that land, and those that answer '
    f'go first, in the order they had. No image is compared and no patch changes in this record; the figures show where the defect lies. Numbers, conditions and limits: {LOG}.</p>{tb}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2027-01-02", machine="local RTX 5080", **summary), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
