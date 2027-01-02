"""report166a.py --out evaluation/166A --commit abc: worklog 166A: the figures and the reviewer package: Lego under the lamp light kept by default, and LR3's first frames when a thing that stood begins to move.
Reads results/coflo166a: lego_ARM.json / .npz (lego_light.py), lr3_time_ARM_ORDER_SPP.json, lr3_look_ARM.json / .npz / _states.npz (first_frame.py)."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "coflo156"), str(HERE.parent / "coflo158")]
from report156 import STYLE, plt, print_pdf, table                      # noqa: E402
from measures import shown                                              # noqa: E402
LOG = "docs/worklogs/166A_WORKLOG_LEGO_AND_THE_FIRST_MOVING_FRAME_UNDER_THE_LAMP_LIGHT_KEPT_BY_DEFAULT.md"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--commit", required=True); a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
O, figs, src, SCALE, LARGE = Path("C:/Projects/ReST-GI/results/coflo166a"), [], [], .03, 100.
f64 = lambda v: np.asarray(v, np.float64); summary, tb = {}, ""
ARMS = dict(kept="the lamp's light kept (the default)", anew="every point anew (sky=None)", anew1="every point anew, seed 1 of the renderer")
MORE = dict(every="the lamp's light kept, at every point of every patch", kept_75="the lamp's light kept, torch at most 75 % of the card (lego.py by itself)", anew_75="every point anew, torch at most 75 % of the card, 12 frames",
            kept_75b="the lamp's light kept, torch at most 75 % of the card, 12 frames (a second run)")


def read(name):
    src.append(O / name)
    return json.loads((O / name).read_text(encoding="utf8"))


def block(v, n=8):
    h, w = v.shape[0] // n * n, v.shape[1] // n * n
    return v[:h, :w].reshape(h // n, n, w // n, n, 3).mean((1, 3))


def apart(x, y, ok=None):
    """x against y: light, pixels %, blocks of 8 x 8 %, shown dB, largest block (shown range). ok: the pixels that count for the numbers that do not clip."""
    x, y = f64(x), f64(y); ok = np.ones(x.shape[:2], bool) if ok is None else ok; xs, ys = np.where(ok[..., None], x, 0), np.where(ok[..., None], y, 0)
    return dict(light=float(xs.sum() / ys.sum()), pixels=float(100 * np.linalg.norm(xs - ys) / np.linalg.norm(ys)), blocks=float(100 * np.linalg.norm(block(xs) - block(ys)) / np.linalg.norm(block(ys))),
                shown=float(-10 * np.log10(max(((shown(x) - shown(y)) ** 2).mean(), 1e-30))), largest=float(np.abs(shown(block(xs)) - shown(block(ys))).mean(2).max()), left_out=int((~ok).sum()))


cells = lambda e: [f"{e['light']:.4f}", f"{e['pixels']:.2f}", f"{e['blocks']:.2f}", f"{e['shown']:.1f}", f"{e['largest']:.4f}"]


def panels(name, items, caption, size=(17, 15.5), shape=(3, 2)):
    fig, axes = plt.subplots(*shape, figsize=size, gridspec_kw=dict(wspace=.02, hspace=.1))
    for ax, (n, v, e) in zip(axes.ravel(), items):
        h = ax.imshow(v if e is None else v.mean(2), interpolation="nearest", **({} if e is None else dict(cmap="RdBu_r", vmin=-SCALE, vmax=SCALE))); ax.set_title(n, loc="left", fontsize=11.5); ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(h, ax=axes, orientation="horizontal", fraction=.02, pad=.02, aspect=80, extend="both").set_label("difference of the shown images, 0 to 1 (sRGB), mean of the colours; one scale in all panels")
    fig.savefig(out / name, dpi=75, bbox_inches="tight"); plt.close(fig); figs.append((name, caption))


# Lego
L = {arm: read(f"lego_{arm}.json") for arm in ARMS if (O / f"lego_{arm}.json").is_file()}
GIB = 2 ** 30 / 1e9
if L:
    for q in MORE:
        if (O / f"lego_{q}.json").is_file(): L[q] = read(f"lego_{q}.json")
    NAMES = {**ARMS, **MORE}
    Z = {arm: np.load(O / f"lego_{arm}.npz") for arm in L if "75" not in arm and (O / f"lego_{arm}.npz").is_file()}; src += [O / f"lego_{arm}.npz" for arm in Z]
    ref = {k: np.load(f"C:/Projects/NRC_Scenes/Scenes/runs/reference_lego_{k}.npz")[f"frame_{k}"].astype(np.float64) for k in (0, 16, 32)}
    rows = []
    for arm, r in L.items():
        t, m = r.get("times", {}), r["memory"]; mo = [e["ms"] for e in r.get("motion", [])]
        rows.append([NAMES[arm], ("yes" if r["fits"] else "NO: " + "; ".join(r.get("where", [])[-2:])) + f" ({m['bound'] / GIB:.2f})", "yes" if r.get("two_parts") else "no", f"{r.get('points_a_build' if r.get('two_parts') else 'points', 0):,} of {r.get('points', 0):,}", *(f"{t[k]['ms']:.1f} ({t[k]['quartiles'][0]:.1f} to {t[k]['quartiles'][1]:.1f}; {t[k]['halves'][0]:.1f}, {t[k]['halves'][1]:.1f})" if k in t else "-" for k in ("4", "1")),
                     f"{r['as159_ms']['state']:.1f} + {r['as159_ms']['camera']:.1f}" if "as159_ms" in r else "-", f"{r['steps'].get('source', 0):.1f}" if "steps" in r else "-", f"{mo[0]:.0f}; {np.median(mo[1:56]):.1f}; {np.median(mo[60:]):.1f}" if len(mo) > 60 else f"{np.median(mo):.1f} (12 frames)" if mo else "-",
                     f"{m['torch_allocated'] / GIB:.2f} / {m['torch_reserved'] / GIB:.2f}", f"{r.get('kept_mb', 0):.0f}" if r.get("standing") else "-"])
    tb += "<h2>Lego: time and memory (512 x 512, no generator, no Reconstructor; the model moving, its base standing)</h2>" + table(
        ["arm", "fits (the bound on torch, GiB)", "light in two parts", "points a build", "frame in motion, 4 samples, ms (quartiles; the two halves)", "1 sample", "as worklog 159B times it: state + camera, 4 samples", "source state, ms",
         "80 frames from the first build on: first; 2 to 56; 61 to 80, ms", "torch allocated / reserved at most, GiB", "kept light and rays, MB"], rows)
    summary["lego"] = dict(runs=L, image={}, reference={})
    if all(k in Z for k in ("kept", "anew", "anew1")):
        rows, every = [], []
        for key in ("first_0", "early_0", "early_16", "early_32", "settled_0", "settled_16", "settled_32"):
            ok = np.all([np.isfinite(f64(Z[q][key])).all(2) & (f64(Z[q][key]).max(2) < LARGE) for q in Z], 0)
            e, n = apart(Z["kept"][key], Z["anew"][key], ok), apart(Z["anew1"][key], Z["anew"][key], ok); summary["lego"]["image"][key] = dict(kept=e, noise=n)
            if "every" in Z: summary["lego"]["image"][key]["every"] = apart(Z["every"][key], Z["anew"][key], ok); every.append([f"{key.replace('_', ', frame ')}", *cells(summary["lego"]["image"][key]["every"]), *cells(e), *cells(n)])
            when, f = key.split("_"); passes = L["kept"]["first_passes"] if when == "first" else L["kept"]["early_passes"][f] if when == "early" else L["kept"].get("passes", 64)
            rows.append([f"{dict(first='the first build', early='build 2 to 4', settled='after 80 frames')[when]}, frame {f}", passes, *cells(e), *cells(n), e["left_out"]])
        tb += "<h2>Lego: the image with the light kept against every point anew, beside what two askings differ by (256 samples, the same numbers of the camera)</h2>" + table(
            ["", "passes of the light that stands", "kept / anew: light", "pixels, %", "blocks of 8 x 8, %", "shown, dB", "largest block, shown range", "anew seed 1 / anew: light", "pixels, %", "blocks, %", "shown, dB", "largest block", "pixels left out (a value over 100 or not finite)"], rows)
        if every:
            tb += "<h2>Lego: which part of that is the share of the points: the light kept at every point, against every point anew</h2>" + table(
                ["", "kept at every point / anew: light", "pixels, %", "blocks, %", "shown, dB", "largest block", "kept, a build's share (the default) / anew: light", "pixels, %", "blocks, %", "shown, dB", "largest block",
                 "anew seed 1 / anew: light", "pixels, %", "blocks, %", "shown, dB", "largest block"], every)
        rows = []
        for key, f in (("as159_first_0", 0), ("as159_0", 0), ("as159_16", 16), ("as159_32", 32), ("first_0", 0), ("settled_0", 0), ("settled_16", 16), ("settled_32", 32)):
            y = ref[f]; on = y.sum(-1) > 1e-6; e = {}
            for arm in Z:
                d = (shown(f64(Z[arm][key])) - shown(y)) ** 2; e[arm] = dict(model=float(-10 * np.log10(d[on].mean())), frame=float(-10 * np.log10(d.mean())))
            summary["lego"]["reference"][key] = e
            rows.append([("8 x 4 samples as worklog 159B" if key.startswith("as159") else "256 samples") + (", the first build" if "first" in key else ", after 80 frames") + f", frame {f}", *(f"{e[arm]['model']:.2f} / {e[arm]['frame']:.2f}" for arm in Z)])
        tb += "<h2>Lego against path tracing (Mitsuba, the reference of worklog 159B): PSNR of the shown image, pixels of the model / whole frame, dB</h2>" + table(["", *(NAMES[q] for q in Z)], rows)
        for i, (key, f, title) in enumerate((("first_0", 0, "the first build"), ("settled_16", 16, "after 80 frames in motion"))):
            y, k, n, n1 = ref[f], f64(Z["kept"][key]), f64(Z["anew"][key]), f64(Z["anew1"][key])
            panels(f"0{i + 1}_lego_frame_{f}_{key.split('_')[0]}.png", [(f"path traced (the reference of worklog 159B), frame {f}", shown(y), None), (f"ours, the lamp's light kept (the default), {title}, 256 samples", shown(k), None),
                   ("kept - path traced", shown(k) - shown(y), 1), ("kept - every point anew", shown(k) - shown(n), 1), ("kept - every point anew, ten times enlarged", 10 * (shown(k) - shown(n)), 1),
                   ("every point anew with seed 1 - every point anew, ten times enlarged (what two askings differ by)", 10 * (shown(n1) - shown(n)), 1)], f"Lego, frame {f}, {title}, 512 x 512.", size=(15, 22))
# LR3
T = {p.stem[len("lr3_time_"):]: read(p.name) for p in sorted(O.glob("lr3_time_*.json"))}
if T:
    rows, S, stops = [], {}, []
    ARMS["guarded"] = "kept, with a guard patched in from outside (a trial)"
    for name, r in T.items():
        for place_, (thing, e) in enumerate(r["phases"].items()):
            if "error" in e: stops.append([thing, r["spp"], ARMS[r["arm"]], name, f"frame {e['error']['frame']}: {e['error']['kind']}: {e['error']['text']} ({'; '.join(e['error']['where'][-2:])})"])
            if "first" not in e: continue
            S.setdefault((thing, r["spp"], r["arm"]), []).append(dict(run=name, begins_as=place_ + 1, first=e["first"], second=e["ms"][1], gathering=e["gathering"], settled=e["settled"], passes_first=e["passes"][0], passes_last=e["passes"][-1], steps_first=e.get("steps_1"), steps_last=e.get("steps_80"), rest=r["rest"]["ms"]))
    for name, r in T.items():
        for thing in r["order"]:
            if thing not in r["phases"] and not any("error" in e for e in r["phases"].values()):
                stops.append([thing, r["spp"], ARMS[r["arm"]], name, "the process ended at this thing's first frame with the same error (the trace is in the run's log; this run was made before the script caught the stop)"])
    for q in ("kept", "kept_B"):
        if (O / f"lr3_look_{q}.json").is_file():
            for thing, e in json.loads((O / f"lr3_look_{q}.json").read_text(encoding="utf8"))["phases"].items():
                if "error" in e: stops.append([thing, "-", ARMS["kept"], f"look_{q}", f"frame {e['error']['frame']}: {e['error']['kind']}: {e['error']['text']} ({'; '.join(e['error']['where'][-2:])})"])
    for (thing, spp, arm), runs in sorted(S.items(), key=lambda x: (x[0][1] != 4, ("sofa", "table", "lamp").index(x[0][0]), x[0][2] != "kept")):
        for q in runs:
            rows.append([thing, spp, ARMS[arm], f"{q['begins_as']}.", f"{q['first']:.1f}", f"{q['second']:.1f}", f"{q['gathering']:.1f}", f"{q['settled']:.1f}", f"{q['passes_first']} .. {q['passes_last']}" if q["passes_first"] is not None else "-",
                         f"{(q['steps_first'] or {}).get('source', 0):.1f} / {(q['steps_last'] or {}).get('source', 0):.1f}", f"{(q['steps_first'] or {}).get('update', 0):.1f} / {(q['steps_last'] or {}).get('update', 0):.1f}"])
    tb += "<h2>Living Room 3: the frames after a thing that stood begins to move (640 x 360, the generator, no Reconstructor; from the edit to the idle device)</h2>" + table(
        ["thing", "samples", "arm", "begins as the .. thing of its run", "first frame, ms", "second", "frames 2 to 56, median", "frames 61 to 80, median", "passes of the light that stands: after frame 1 .. at the end", "source state: first / 80th build, ms", "relation: first / 80th, ms"], rows)
    rows, even = [], {}
    for name, r in T.items():                                           # the first frame against the frame of the arm that asks anew at the same moment, and from which frame on the light kept is ahead in sum
        other = T.get(name.replace("kept", "anew"))
        if r["arm"] != "kept" or other is None: continue
        for thing, e in r["phases"].items():
            o = other["phases"].get(thing, {})
            if "first" not in e or "first" not in o: continue
            ck, ca = np.cumsum(e["ms"]), np.cumsum(o["ms"]); ahead = np.flatnonzero(ck <= ca)
            even[f"{thing}, {name}"] = q = dict(first_kept=e["first"], first_anew=o["first"], more=e["first"] - o["first"], anew_in_motion=float(np.median(o["ms"][1:])), ahead_from=int(ahead[0]) + 1 if len(ahead) else None,
                                                sum_kept=float(ck[-1]), sum_anew=float(ca[-1]), source_first_kept=e["steps_1"].get("source"), source_first_anew=o["steps_1"].get("source"))
            rows.append([thing, r["spp"], name.split("_")[1], f"{q['first_kept']:.1f}", f"{q['first_anew']:.1f}", f"{q['more']:+.1f}", f"{q['source_first_kept']:.1f} / {q['source_first_anew']:.1f}", f"{q['anew_in_motion']:.1f}",
                         f"{q['first_kept'] / q['anew_in_motion']:.1f}", q["ahead_from"] or "never in 80", f"{q['sum_kept'] / 1e3:.2f} / {q['sum_anew'] / 1e3:.2f}"])
    if rows:
        tb += "<h2>Living Room 3: the first frame with the light kept against the frame that asks every point anew at the same moment (runs of the same order and samples)</h2>" + table(
            ["thing", "samples", "order (A: sofa, table, lamp; B: table, sofa, lamp)", "first frame, kept, ms", "first frame, anew, ms", "kept costs more by, ms", "of it the source state: kept / anew, ms", "anew, a frame in motion (median of frames 2 to 80), ms",
             "kept's first frame in frames of anew in motion", "kept is ahead in the sum of all frames from frame", "80 frames in sum, s: kept / anew"], rows)
        summary["lr3_first_frame"] = even
    if stops:
        tb += "<h2>Living Room 3: where the renderer stops</h2>" + table(["thing that begins to move", "samples", "arm", "run", "what happens"], stops); summary["lr3_stops"] = stops
    summary["lr3_times"] = {f"{thing}, {spp} sample(s), {arm}": runs for (thing, spp, arm), runs in S.items()}; summary["lr3_runs"] = {k: dict(rest=r["rest"], memory=r.get("memory"), points_a_build=r["points_a_build"], points=r["points"]) for k, r in T.items()}
    four = {r["arm"]: r for k, r in T.items() if r["spp"] == 4 and r["order"][0] == "sofa"}
    if "kept" in four and "anew" in four:
        things = list(four["anew"]["phases"]); fig, axes = plt.subplots(1, len(things), figsize=(17, 5.2), sharey=True, gridspec_kw=dict(wspace=.05))
        for ax, thing in zip(np.atleast_1d(axes), things):
            for arm, colour in (("anew", "#c0392b"), ("kept", "#3b6fb6")):
                ms = four[arm]["phases"].get(thing, {}).get("ms", []); ax.plot(range(1, len(ms) + 1), ms, color=colour, lw=1.4, marker="o", ms=2.5, label=ARMS[arm])
                if arm == "kept" and ("error" in four[arm]["phases"].get(thing, {}) or thing not in four[arm]["phases"]): ax.annotate(f"{ARMS[arm]}:\nthe renderer stops at the first frame", (.35, .55), xycoords="axes fraction", color=colour, fontsize=10)
            if "guarded" in four and thing == "lamp" and "ms" in four["guarded"]["phases"].get(thing, {}):
                ms = four["guarded"]["phases"][thing]["ms"]; ax.plot(range(1, len(ms) + 1), ms, color="#3b6fb6", lw=1.2, ls="--", label="kept, with a guard patched in from outside (a trial)"); ax.legend(fontsize=8, loc="upper right")
            ax.axvline(57, color="#999999", lw=.8, ls=":"); ax.set_yscale("log"); ax.set_title(f"the {thing} begins to move", loc="left", fontsize=11.5); ax.set_xlabel("frame after it began (dotted: 64 passes gathered)"); ax.grid(alpha=.25, which="both")
        np.atleast_1d(axes)[0].set_ylabel("ms a frame, 4 samples (logarithmic)"); np.atleast_1d(axes)[0].legend(fontsize=9)
        f = "03_lr3_frame_times_after_a_thing_begins_to_move.png"; fig.savefig(out / f, dpi=80, bbox_inches="tight"); plt.close(fig)
        figs.append((f, "Living Room 3: the time of every frame after the sofa, then the table, then the lamp begins to move (one run of each arm, order sofa, table, lamp; 4 samples)."))
THREE = ("kept", "anew", "anew1")
K = {arm: read(f"lr3_look_{arm}.json") for arm in THREE if (O / f"lr3_look_{arm}.npz").is_file()}
if all(q in K for q in THREE):
    Z = {arm: np.load(O / f"lr3_look_{arm}.npz") for arm in K}; src += [O / f"lr3_look_{arm}.npz" for arm in K]; rows = []; summary["lr3_image"] = {}
    if (O / "lr3_look_guarded.npz").is_file(): K["guarded"], Z["guarded"] = read("lr3_look_guarded.json"), np.load(O / "lr3_look_guarded.npz"); src.append(O / "lr3_look_guarded.npz")
    for arm in ("kept", "guarded"):
        for key in Z.get(arm, {"files": []}).files if arm in Z else []:
            thing, k = key.split("_")
            if arm == "guarded" and key in Z["kept"].files: continue        # (the guard changes nothing while a lamp stands: only what the default cannot do is shown of it)
            e, n = apart(Z[arm][key], Z["anew"][key]), apart(Z["anew1"][key], Z["anew"][key]); summary["lr3_image"][f"{key}, {arm}"] = dict(kept=e, noise=n, passes=K[arm]["phases"][thing]["passes"][int(k) - 1])
            rows.append([thing + (" (the trial with a guard)" if arm == "guarded" else ""), k, summary["lr3_image"][f"{key}, {arm}"]["passes"], *cells(e), *cells(n)])
    if (O / "lr3_look_kept_B.npz").is_file():                          # the other order: the placements of a thing's frames are the same, so the arm that asks anew of the first order is what it is held against
        KB, ZB = read("lr3_look_kept_B.json"), np.load(O / "lr3_look_kept_B.npz"); src.append(O / "lr3_look_kept_B.npz")
        for key in ZB.files:
            thing, k = key.split("_"); e, n = apart(ZB[key], Z["anew"][key]), apart(Z["anew1"][key], Z["anew"][key]); summary["lr3_image"][f"{key}, kept, order table, sofa, lamp"] = dict(kept=e, noise=n, passes=KB["phases"][thing]["passes"][int(k) - 1])
            rows.append([thing + " (order table, sofa, lamp)", k, KB["phases"][thing]["passes"][int(k) - 1], *cells(e), *cells(n)])
    tb += "<h2>Living Room 3: the image of these frames, the light kept against every point anew, beside what two askings differ by (256 samples, the same numbers of the camera)</h2>" + table(
        ["thing that began to move", "frame after it began", "passes of the light that stands", "kept / anew: light", "pixels, %", "blocks of 8 x 8, %", "shown, dB", "largest block, shown range", "anew seed 1 / anew: light", "pixels, %", "blocks, %", "shown, dB", "largest block"], rows)
    for i, key in enumerate(("sofa_1", "table_1", "lamp_1")):
        arm = "kept" if key in Z["kept"].files else "guarded" if "guarded" in Z and key in Z["guarded"].files else None
        if arm is None: continue
        k, n, n1 = f64(Z[arm][key]), f64(Z["anew"][key]), f64(Z["anew1"][key]); thing = key.split("_")[0]; what = "the lamp's light kept (the default)" if arm == "kept" else "kept, with a guard patched in from outside (a trial; the default stops here)"
        panels(f"0{4 + i}_lr3_first_frame_of_the_{thing}{'' if arm == 'kept' else '_trial_with_a_guard'}.png", [("every point anew (sky=None), 256 samples", shown(n), None), (f"{what}: the first frame after the {thing} began to move", shown(k), None),
               ("kept - every point anew", shown(k) - shown(n), 1), ("every point anew with seed 1 - every point anew (what two askings differ by)", shown(n1) - shown(n), 1),
               ("kept - every point anew, ten times enlarged", 10 * (shown(k) - shown(n)), 1), ("seed 1 - every point anew, ten times enlarged", 10 * (shown(n1) - shown(n)), 1)], f"Living Room 3, the first frame after the {thing} began to move, 640 x 360. No path-traced image of these placements was made.", size=(17, 15.5))
    if (O / "lr3_look_kept_B.npz").is_file():                          # the first frame of the thing that begins SECOND in the other order (another thing goes back to its place in that frame)
        key = f"{KB['order'][1]}_1"; thing = key.split("_")[0]; k, n, n1 = f64(ZB[key]), f64(Z["anew"][key]), f64(Z["anew1"][key])
        panels(f"07_lr3_first_frame_of_the_{thing}_when_it_begins_second.png", [("every point anew (sky=None), 256 samples", shown(n), None), (f"the lamp's light kept (the default): the first frame after the {thing} began to move, as the second thing", shown(k), None),
               ("kept - every point anew", shown(k) - shown(n), 1), ("every point anew with seed 1 - every point anew (what two askings differ by)", shown(n1) - shown(n), 1),
               ("kept - every point anew, ten times enlarged", 10 * (shown(k) - shown(n)), 1), ("seed 1 - every point anew, ten times enlarged", 10 * (shown(n1) - shown(n)), 1)],
               f"Living Room 3, order {', '.join(KB['order'])}: the first frame after the {thing} began to move; in this frame the {KB['order'][0]} goes back to where the scene has it. 640 x 360. No path-traced image of these placements was made.", size=(17, 15.5))
    if all((O / f"lr3_look_{arm}_stay.npz").is_file() for arm in THREE):     # "stay": the thing that moved before stays where its last frame left it, so only the new thing changes its place in its first frame
        KS = {arm: read(f"lr3_look_{arm}_stay.json") for arm in THREE}; ZS = {arm: np.load(O / f"lr3_look_{arm}_stay.npz") for arm in THREE}; src += [O / f"lr3_look_{arm}_stay.npz" for arm in THREE]; rows = []; summary["lr3_stay"] = dict(order=KS["kept"]["order"])
        first = KS["kept"]["order"][0]
        if (O / "lr3_look_kept_B.npz").is_file():                       # a check of the run: the first thing's frames are those of the other order's first thing (the same placements, the same run up to there)
            summary["lr3_stay"]["first thing against list h"] = {key: apart(ZS["kept"][key], ZB[key]) for key in ZS["kept"].files if key.startswith(first) and key in ZB.files}
        for key in ZS["kept"].files:
            thing, k = key.split("_"); e, n = apart(ZS["kept"][key], ZS["anew"][key]), apart(ZS["anew1"][key], ZS["anew"][key]); summary["lr3_stay"][key] = dict(kept=e, noise=n, passes=KS["kept"]["phases"][thing]["passes"][int(k) - 1])
            rows.append([thing, "1st" if thing == first else "2nd", k, summary["lr3_stay"][key]["passes"], *cells(e), *cells(n)])
        tb += (f"<h2>Living Room 3, order {', '.join(KS['kept']['order'])}, the thing that moved before stays where its last frame left it: the image, the light kept against every point anew, beside what two askings differ by</h2>" + table(
            ["thing that began to move", "begins as", "frame after it began", "passes of the light that stands", "kept / anew: light", "pixels, %", "blocks of 8 x 8, %", "shown, dB", "largest block, shown range", "anew seed 1 / anew: light", "pixels, %", "blocks, %", "shown, dB", "largest block"], rows))
        key = f"{KS['kept']['order'][1]}_1"; thing = key.split("_")[0]; k, n, n1 = f64(ZS["kept"][key]), f64(ZS["anew"][key]), f64(ZS["anew1"][key])
        panels(f"08_lr3_first_frame_of_the_{thing}_as_the_second_thing_while_the_{first}_stays.png", [("every point anew (sky=None), 256 samples", shown(n), None), (f"the lamp's light kept (the default): the first frame after the {thing} began to move, as the second thing", shown(k), None),
               ("kept - every point anew", shown(k) - shown(n), 1), ("every point anew with seed 1 - every point anew (what two askings differ by)", shown(n1) - shown(n), 1),
               ("kept - every point anew, ten times enlarged", 10 * (shown(k) - shown(n)), 1), ("seed 1 - every point anew, ten times enlarged", 10 * (shown(n1) - shown(n)), 1)],
               f"Living Room 3, order {', '.join(KS['kept']['order'])}: the first frame after the {thing} began to move, while the {first} stays where its last frame left it (nothing but the {thing} changes its place in this frame). 640 x 360. No path-traced image of these placements was made.", size=(17, 15.5))
    if (O / "lr3_look_kept_states.npz").is_file() and (O / "lr3_look_anew_states.npz").is_file():
        A, B = dict(np.load(O / "lr3_look_kept_states.npz")), np.load(O / "lr3_look_anew_states.npz"); src += [O / "lr3_look_kept_states.npz", O / "lr3_look_anew_states.npz"]; rows = []; summary["lr3_state"] = {}; trial = set()
        if (O / "lr3_look_guarded_states.npz").is_file():
            G = np.load(O / "lr3_look_guarded_states.npz"); src.append(O / "lr3_look_guarded_states.npz"); trial = {q for q in G.files if q not in A}; A.update({q: G[q] for q in G.files if q in trial})
        off = lambda x, y, on: float(100 * np.linalg.norm((x - y)[on]) / max(np.linalg.norm(y[on]), 1e-30))
        for key in [q for q in A if q not in ("stands", "sofa", "table")]:
            thing, k = key.split("_"); x, ys = f64(A[key]).sum(1), f64(B[key]); mean = ys.mean(0); lit = mean > 1e-4 * mean.max(); e = dict(passes=K["guarded" if key in trial else "kept"]["phases"][thing]["look"][k]["state_passes"], trial=key in trial)
            for name, on in (("what stands", lit & A["stands"]), ("the thing" if thing != "lamp" else "the sofa and the table", lit & (A[thing] if thing != "lamp" else ~A["stands"]))):
                single = [off(ys[j], (ys.sum(0) - ys[j]) / (len(ys) - 1), on) for j in range(len(ys))]
                e[name] = dict(patches=int(on.sum()), light=float(x[on].sum() / mean[on].sum()), kept=off(x, mean, on), kept_by_bin=off(f64(A[key]), f64(B[key + "|bins"]), on), one_anew=float(np.median(single)), one_anew_most=float(np.max(single)), mean_noise=float(np.median(single) / np.sqrt(len(ys))))
            summary["lr3_state"][key] = e; w, m = e["what stands"], e["the thing" if thing != "lamp" else "the sofa and the table"]
            rows.append([thing + (" (the trial with a guard)" if key in trial else ""), k, e["passes"], w["patches"], f"{w['light']:.4f}", f"{w['kept']:.2f}", f"{w['one_anew']:.2f} ({w['one_anew_most']:.2f})", m["patches"], f"{m['light']:.4f}", f"{m['kept']:.2f}", f"{m['one_anew']:.2f} ({m['one_anew_most']:.2f})"])
        if (O / "lr3_look_kept_B_states.npz").is_file():                # the other order, held against the same askings anew (the placements of a thing's frames are the same)
            AB = np.load(O / "lr3_look_kept_B_states.npz"); src.append(O / "lr3_look_kept_B_states.npz")
            for key in [q for q in AB.files if q not in ("stands", "sofa", "table")]:
                thing, k = key.split("_"); x, ys = f64(AB[key]).sum(1), f64(B[key]); mean = ys.mean(0); lit = mean > 1e-4 * mean.max(); e = dict(passes=KB["phases"][thing]["look"][k]["state_passes"], trial=False, order=KB["order"])
                for name, on in (("what stands", lit & AB["stands"]), ("the thing", lit & AB[thing]), ("the other thing", lit & AB["table" if thing == "sofa" else "sofa"])):
                    single = [off(ys[j], (ys.sum(0) - ys[j]) / (len(ys) - 1), on) for j in range(len(ys))]
                    e[name] = dict(patches=int(on.sum()), light=float(x[on].sum() / mean[on].sum()), kept=off(x, mean, on), kept_by_bin=off(f64(AB[key]), f64(B[key + "|bins"]), on), one_anew=float(np.median(single)), one_anew_most=float(np.max(single)), mean_noise=float(np.median(single) / np.sqrt(len(ys))))
                summary["lr3_state"][f"{key}, order table, sofa, lamp"] = e; w, m = e["what stands"], e["the thing"]
                rows.append([thing + " (order table, sofa, lamp)", k, e["passes"], w["patches"], f"{w['light']:.4f}", f"{w['kept']:.2f}", f"{w['one_anew']:.2f} ({w['one_anew_most']:.2f})", m["patches"], f"{m['light']:.4f}", f"{m['kept']:.2f}", f"{m['one_anew']:.2f} ({m['one_anew_most']:.2f})"])
            for key in [q for q in A if q not in ("stands", "sofa", "table") and q not in trial]:           # (the first order: the other of the two things, which the table above does not have)
                thing, k = key.split("_"); x, ys = f64(A[key]).sum(1), f64(B[key]); mean = ys.mean(0); on = (mean > 1e-4 * mean.max()) & A["table" if thing == "sofa" else "sofa"]
                single = [off(ys[j], (ys.sum(0) - ys[j]) / (len(ys) - 1), on) for j in range(len(ys))]
                summary["lr3_state"][key]["the other thing"] = dict(patches=int(on.sum()), light=float(x[on].sum() / mean[on].sum()), kept=off(x, mean, on), one_anew=float(np.median(single)), one_anew_most=float(np.max(single)))
        tb += "<h2>Living Room 3: the source state of these frames, flux a patch: one asking with the light kept against the mean of 24 askings anew, beside what one asking anew is off from the mean of the other 23</h2>" + table(
            ["thing that began to move", "frame", "passes at this asking", "what stands: lit patches", "light", "kept, one asking, %", "one asking anew, %: median (most)", "the thing (lamp: sofa and table): lit patches", "light", "kept, one asking, %", "one asking anew, %: median (most)"], rows)
pics = "".join(f'<figure><img src="{p}" alt="{q}"><figcaption>{q}</figcaption></figure>' for p, q in figs)
(out / "index.html").write_text(f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>WL166A: Lego and the first moving frame</title><style>{STYLE}</style></head><body><h1>WL166A: Lego and the first moving frame under the lamp light kept by default</h1>'
    f'<p>2027-01-02 and 01-03, local RTX 5080, canonical code {a.commit}. Since worklog 166 a scene without an environment keeps the light of its lamps (<code>FirstHitRenderer(sky="auto")</code>); <code>sky=None</code> asks every point anew at every build. '
    f'Two things that worklog 166 left unmeasured: Lego, which got the default too, and the frames of Living Room 3 right after a thing that stood begins to move, when the light past the standing shapes is gathered again. '
    f'Images are compared without a Reconstructor, with the same numbers of the camera in every arm. Numbers, conditions and limits: {LOG}.</p>{tb}{pics}</body></html>', encoding="utf-8")
print_pdf(out / "index.html", out / "index.pdf")
(out / "summary.json").write_text(json.dumps(dict(worklog=LOG, commit=a.commit, date="2027-01-02 and 01-03", machine="local RTX 5080", **summary), indent=1)); sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
(out / "manifest.json").write_text(json.dumps(dict(worklog=LOG, files={p.name: sha(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}, made_from={str(p).replace("\\", "/"): sha(p) for p in src}), indent=1)); print("OK")
