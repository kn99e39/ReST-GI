"""Rows and verdicts of the WL140A training protocol (protocol_training.json) from the outputs of its runs.

    python training_summary.py [protocol_training.json]

Reads the files that training_run.py names as the results of the protocol's steps; writes <out>/summary.json and prints the verdicts.
Every threshold and every comparison is read from the protocol ("verdicts"); nothing is chosen here. A run that is missing makes its
verdict INCOMPLETE, never a pass. Rows on scenes of WL140 come from training_eval.py (the generator's own output against the light it is
trained to give, fresh packets) and view_score.py (pictures against path-traced ones); those of Lego from its training log and lego_run.py.

Verdict kinds (protocol "verdicts": {name: {"kind", "says", ...}}):
  cause    {"pairs": {scene: [original, corrected]}, "step": number or {scene: number}, "dark": the same, "alive": [lo, hi]}
           light of both trainings (predicted / traced, mean of the channels) at the validation of `step`: SUPPORTED on a scene when the
           original one is under `dark` and the corrected one inside `alive`
  learned  {"runs": {scene: [labels]}, "patch_error": number or {scene: number}, "light": [lo, hi]}
           every run's noise-free patch error + 2 SE at most the bound and every channel's light inside `light`
           (this and the next two kinds: over all patches, and again without the few that hold 5 % or more of the squared light by
           themselves, the row's "rest", training_eval.py; both have to meet the bound)
  no_worse {"runs": {scene: [labels]}, "than": label, "margin"}     the patch error of every run at most that of `than` + margin (a negative
           margin asks for a gain)
  placed   {"runs": {scene: [labels]}, "share": number}     every run knows where on a patch the light lies: the error of its light per place, each patch
           with its traced flux, + 2 SE is at most `share` of that of light spread evenly over the patch ("profile_share" of global_training.evaluate_nodes)
  better   {"runs": {scene: [labels]}, "than": label, "band"}       every run's row of the band below that of `than`. Band "tail" is the generator's part alone
           against the light it stands for (b_4 + ..., four events and more up to the point where the state is read), so "without Global" is 1 there; "n3p" adds the physical parts of three events and more
  image    {"runs": {scene: [labels]}, "band", "kinds": [kind]}     the three-state verdict of the rows of every kind (readout) is ADEQUATE
  A row of the last two kinds whose light lies on too few pixels (NOT_EVALUABLE, n_eff under 20) is reported and leaves its scene NOT JUDGED.
The scenes of WL140 are compared with path-traced pictures; Lego, whose reference has no orders, with light-traced states read by the same camera, its total
image with the path-traced one and in the second-hit readout alone."""

import json
import math
import sys
from pathlib import Path

import training_run as RUN

HERE, ROOT = RUN.HERE, RUN.ROOT
LEGO_ROWS = {"n>=3 orders": ("state", "n3p"), "without the learned part, n>=3 orders": ("state", "n3p, without Global"), "camera total": ("camera", "total"),
             "the learned part alone, n>=4": ("state", "tail"), "no learned part, n>=4": ("state", "tail, without Global")}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8")) if Path(path).exists() else None


def darkest(history, width=50):
    """The smallest predicted over traced light of `width` steps in turn: a training that went dark and came back shows here."""
    q = [h for h in history if h.get("traced")]
    parts = [q[i:i + width] for i in range(0, len(q) - width + 1, width)]
    return min((sum(h["predicted"] for h in p) / sum(h["traced"] for h in p) for p in parts), default=None)


def training(P, name):
    """{validation: [{step, light, flux_ratio, ...}], steps, seconds, ...} of a finished training, or None."""
    s = P["steps"][name]
    if s["kind"] == "lego_train":
        log = RUN.folder(P, name) / "train.log"
        if not log.exists():
            return None
        rows = [json.loads(x) for x in log.read_text(encoding="utf8").splitlines() if x.startswith("{")]
        entries, history, facts = [r for r in rows if r.get("event") == "validation"], [r for r in rows if "event" not in r], {}
        done = [r for r in rows if r.get("event") == "done"]
        if done:
            facts = dict(seconds=done[-1]["seconds"], selected=done[-1]["selected"])
    else:
        d = read(RUN.result_of(P, name))
        if d is None:
            return None
        entries, history = d["validation"], d["history"]
        facts = dict(seconds=d.get("seconds", d.get("seconds_this_process")), peak_gb=d.get("peak_gb"), parameters=d.get("parameters"),
                     selected=d.get("selected", d.get("best")), controls=d.get("controls"),
                     step_seconds=(history[-1]["seconds"] - sum(h["load_seconds"] for h in history)) / max(len(history), 1))
    curve = [dict(e.get("record", e), step=e["step"], light=sum(e.get("record", e)["flux_ratio"]) / 3) for e in entries]
    return dict(facts, validation=curve, steps=history[-1]["step"] + 1 if history else None, darkest=darkest(history),
                largest_gradient=max((h["grad_norm"] for h in history), default=None))


def lego_rows(scores):
    """The rows of lego_run.py score in the form of view_score.py's: "learned: production@NAME: <what>" is the generator NAME in the
    composition with learned boundaries; the rows without a generator keep the name of their boundaries as the arm."""
    rows = []
    for name, r in scores.items():
        boundaries, _, what = name.partition(": ")
        arm, what = (boundaries, what) if not what.startswith("production") else what.split("@", 1)[-1].split(": ", 1)
        kind, band = LEGO_ROWS.get(what, ("state" if what.startswith("state") else "camera", what))
        rows.append(dict(kind=kind, arm=arm, band=band, against=None, eps=r["eps"], se=r["se"], n_eff=r["n_eff"], energy=sum(r["flux_ratio"]) / 3,
                         verdict=r["verdict"]))
        if band.endswith(", without Global"):
            rows[-1].update(band=band.split(",")[0], arm="without Global")
    return rows


def tables(P):
    """(trainings {step: ...}, evaluations {scene: {label: row}}, composed rows {scene: [row]})."""
    runs, evals, composed = {}, {}, {}
    for name, s in P["steps"].items():
        if s["kind"] in ("canonical", "relation", "lego_train"):
            runs[name] = training(P, name)
        elif s["kind"] == "evaluate" and (d := read(RUN.result_of(P, name))):
            evals[s["scene"]] = d["rows"]
            glass = {label: r["boundary"] for label, r in d["rows"].items() if "boundary" in r}         # what arrives at the glass, the output of the generator there
            if glass:
                evals[s["scene"] + ", glass"] = glass
        elif s["kind"] == "lego_evaluate" and (d := read(RUN.result_of(P, name))):
            for key, r in d["rows"].items():                    # "lego, surfaces", "lego, medium and glass", "lego, <part>"
                label, _, part = key.partition(": ")
                evals.setdefault(f"lego, {part}", {})[label] = r
        elif s["kind"] == "score" and (d := read(RUN.result_of(P, name))):
            composed[s["scene"]] = d["rows"]
        elif s["kind"] == "lego_score" and (d := read(RUN.result_of(P, name))):
            composed["lego"] = lego_rows(d)
    return runs, evals, composed


def judge_cause(v, scene, arms, runs):
    step, dark = (v[k][scene] if isinstance(v[k], dict) else v[k] for k in ("step", "dark"))
    old, new = (next((e["light"] for e in (runs.get(name) or {}).get("validation", []) if e["step"] == step), None) for name in arms)
    if old is None or new is None:
        return dict(verdict="INCOMPLETE", original=old, corrected=new)
    good = old < dark and v["alive"][0] <= new <= v["alive"][1]
    return dict(verdict="SUPPORTED" if good else "NOT SUPPORTED", step=step, original=old, corrected=new)


def judge_error(v, scene, arms, evals):
    rows, other = {arm: evals.get(scene, {}).get(arm) for arm in arms}, None
    if v["kind"] == "no_worse":
        other = evals.get(scene, {}).get(v["than"])
    if any(r is None or "rest" not in r for r in rows.values()) or (v["kind"] == "no_worse" and other is None):
        return dict(verdict="INCOMPLETE")
    sets = (lambda r: r), (lambda r: r["rest"])
    if other is None:
        bound = v["patch_error"][scene] if isinstance(v["patch_error"], dict) else v["patch_error"]
        meets = lambda r, of: of(r)["patch"] + 2 * of(r)["patch_se"] <= bound and all(v["light"][0] <= x <= v["light"][1] for x in of(r)["flux_ratio"])
    else:
        bound = [of(other)["patch"] + v["margin"] for of in sets]
        meets = lambda r, of: of(r)["patch"] <= of(other)["patch"] + v["margin"]
    good = {arm: all(meets(r, of) for of in sets) for arm, r in rows.items()}
    return dict(verdict="SUPPORTED" if all(good.values()) else "NOT SUPPORTED", bound=bound,
                **{arm: dict(patch=r["patch"], se=r["patch_se"], light=r["flux_ratio"], rest=r["rest"]["patch"], rest_se=r["rest"]["patch_se"], rest_light=r["rest"]["flux_ratio"],
                             left_out=len(r["bright"]), good=good[arm]) for arm, r in rows.items()})


def judge_placed(v, scene, arms, evals):
    rows = {arm: evals.get(scene, {}).get(arm) for arm in arms}
    if any(r is None or "profile_share" not in r.get("rest", {}) for r in rows.values()):
        return dict(verdict="INCOMPLETE")
    good = {arm: all(x["profile_share"] + 2 * x["profile_share_se"] <= v["share"] for x in (r, r["rest"])) for arm, r in rows.items()}
    return dict(verdict="SUPPORTED" if all(good.values()) else "NOT SUPPORTED",
                **{arm: dict(share=r["profile_share"], se=r["profile_share_se"], profile=r["profile"], flat=r["flat"], rest=r["rest"]["profile_share"],
                             rest_se=r["rest"]["profile_share_se"], good=good[arm]) for arm, r in rows.items()})


def judge_composed(v, scene, arms, composed):
    if v["kind"] == "image" and len(kinds := [k for k in v["kinds"] if scene != "lego" or k == "camera"]) > 1:
        each = {k: judge_composed(dict(v, kinds=[k]), scene, arms, composed) for k in kinds}
        states = [e["verdict"] for e in each.values()]
        return dict(verdict=next((s for s in ("INCOMPLETE", "NOT SUPPORTED", "NOT JUDGED") if s in states), "SUPPORTED"), than=None,
                    **{f"{arm}, {k}": e[arm] for k, e in each.items() for arm in arms if arm in e})
    kind = "state" if scene == "lego" and v["kind"] == "better" else (v.get("kinds") or ["camera"])[0]
    pick = lambda arm: next((r for r in composed.get(scene, []) if r["kind"] == kind and r["arm"] == arm and r["band"] == v["band"]), None)
    rows, other = {arm: pick(arm) for arm in arms}, pick(v["than"]) if v["kind"] == "better" else None
    if any(r is None or not math.isfinite(r["eps"]) for r in rows.values()) or (v["kind"] == "better" and other is None):
        return dict(verdict="INCOMPLETE")
    good = {arm: r["eps"] < other["eps"] if other else r["verdict"] == "ADEQUATE" for arm, r in rows.items()}
    few = any(r["verdict"] == "NOT_EVALUABLE" for r in rows.values())
    return dict(verdict="NOT JUDGED" if few else "SUPPORTED" if all(good.values()) else "NOT SUPPORTED", than=other["eps"] if other else None,
                **{arm: dict(eps=r["eps"], se=r["se"], energy=r["energy"], row=r["verdict"], good=good[arm]) for arm, r in rows.items()})


def verdict(v, runs, evals, composed):
    if v["kind"] == "cause":
        out = {scene: judge_cause(v, scene, arms, runs) for scene, arms in v["pairs"].items()}
    elif v["kind"] in ("learned", "no_worse"):
        out = {scene: judge_error(v, scene, arms, evals) for scene, arms in v["runs"].items()}
    elif v["kind"] == "placed":
        out = {scene: judge_placed(v, scene, arms, evals) for scene, arms in v["runs"].items()}
    else:
        out = {scene: judge_composed(v, scene, arms, composed) for scene, arms in v["runs"].items()}
    states, on = [e["verdict"] for e in out.values()], lambda s: "; ".join(k for k, e in out.items() if e["verdict"] == s)
    overall = "INCOMPLETE" if "INCOMPLETE" in states else "NOT SUPPORTED on " + on("NOT SUPPORTED") if "NOT SUPPORTED" in states else \
        "SUPPORTED" if "SUPPORTED" in states else "NOT JUDGED"
    if "NOT JUDGED" in states and set(states) != {"NOT JUDGED"}:
        overall += f" (not judged on {on('NOT JUDGED')})"
    return dict(kind=v["kind"], overall=overall, says=v["says"], scenes=out)


def main():
    P = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else HERE / "protocol_training.json").read_text(encoding="utf8"))
    runs, evals, composed = tables(P)
    verdicts = {name: verdict(v, runs, evals, composed) for name, v in P["verdicts"].items()}
    out = ROOT / P["out"] / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(protocol=P["name"], verdicts=verdicts, trainings=runs, evaluations=evals, composed=composed), indent=1, default=str),
                   encoding="utf8")
    for name, v in verdicts.items():
        print(name, v["overall"])
        for scene, e in v["scenes"].items():
            print("   ", scene, json.dumps(e, default=str)[:400])


if __name__ == "__main__":
    main()
