"""Runs the WL140A training protocol (protocol_training.json): every training and every evaluation, in two lanes on one GPU.

    python training_run.py <protocol_training.json> --lane A|B [--list]

A lane is the ordered list of steps the protocol gives it. A step whose result exists is left alone, so an interrupted lane is started
again with the same command; a training continues from its last checkpoint. A step that fails is tried again (protocol "tries"); when
it still fails the lane goes on with the steps that do not need it, and training_summary.py reports the missing run as INCOMPLETE.
A step waits for the results it needs, also from the other lane. --list prints the steps, their commands and their state.

Step kinds (protocol "steps": {name: {"kind", ...}}), <out> being the protocol's folder:
  canonical   scene_train.py     {"scene", "seed", "set": {...}, "stop"}          -> <out>/<scene>/<name>/
  relation    relation_train.py  {"scene", "seed", "set": {...}}                  -> <out>/<scene>/<name>/
  evaluate    training_eval.py   {"scene", "arms": {label: step or compiled:K:START}, "launches", "seed"}  -> <out>/<scene>/<scene>_training_eval.*
  view        view_run.py        {"scene", "half", "arms": {...}, "launches", "spp", "passes", "light", "focus"}  -> <out>/<scene>/<scene>_view_h<half>.*
  score       view_score.py      {"scene", "labels": [...], "reference", "parts"}  -> <out>/<scene>/<scene>_view_scores.json
  lego_records   lego_run.py records   {"protocol"}                               -> the folder that protocol names as "records", under COFLO144_DATA
  lego_train     lego_run.py train     {"protocol"}                               -> the folder that protocol names as "out"
  lego_evaluate  lego_run.py evaluate  {"protocol", "arms": {label: step or checkpoint}}
  lego_state     lego_run.py state     {"protocol", "half", "arm", "arms": {...}}  "arm": learned or physical boundaries
  lego_score     lego_run.py score     {"protocol"}
"needs": [...] names steps besides those of "arms". "weights": "final" on a training step hands on its last weights instead of the
selected ones. "alone": true runs a step without the other lane beside it (most of the GPU memory); "gb" limits torch's memory.

"records": true on a canonical training (or "keep_records": true for all of them) keeps its traced records in <out>/<scene>/records:
trainings with the same record seed and all validations read the same files (BMW27: 9 GB a record); on an evaluation it keeps what was traced in
<out>/<scene>/evaluation_records.

Status lines go to <out>/lane_<lane>.status, the output of a step to <out>/log/<name>.log."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGO = HERE.parent / "coflo144"


def folder(P, name):
    s = P["steps"][name]
    if s["kind"].startswith("lego"):
        named = json.loads((LEGO / s["protocol"]).read_text(encoding="utf8"))
        return Path(os.environ.get("COFLO144_DATA", ROOT)) / named["records" if s["kind"] == "lego_records" else "out"]
    return ROOT / P["out"] / s["scene"] / (name if s["kind"] in ("canonical", "relation") else "")


def result_of(P, name):
    """The file that a finished step writes last."""
    s = P["steps"][name]
    scene = s.get("scene")
    return folder(P, name) / dict(canonical=f"{scene}_family_history.json", relation=f"{name}_history.json", evaluate=f"{scene}_training_eval.json",
                                  view=f"{scene}_view_h{s.get('half')}.json", score=f"{scene}_view_scores.json", lego_records="validation.pt", lego_train="generator_final.pt",
                                  lego_evaluate="training_eval.json", lego_state=f"{s.get('arm')}_h{s.get('half')}.json", lego_score="scores.json")[s["kind"]]


def finished(P, name):
    """Whether the result of a step is there. view_run.py writes what it has after every generator."""
    file, s = result_of(P, name), P["steps"][name]
    return file.exists() and (s["kind"] != "view" or set(s["arms"]) <= set(json.loads(file.read_text(encoding="utf8"))["generators"]))


def generator_of(P, what):
    """Checkpoint behind an arm: of a training step, or a compiled response as it is named."""
    if what not in P["steps"]:
        return os.path.expandvars(what)
    s = P["steps"][what]
    final = s.get("weights") == "final"
    if s["kind"] == "lego_train":
        return str(folder(P, what) / f"generator{'_final' if final else ''}.pt")
    return str(folder(P, what) / (f"{s['scene']}_family_generator{'_final' if final else ''}.pt" if s["kind"] == "canonical" else
                                  f"{what}_generator{'' if final else '_best'}.pt"))


def command(P, name):
    s = P["steps"][name]
    kind, out, protocol = s["kind"], str(folder(P, name)), P["scenes"].get(s.get("scene"))
    settings = [f"{k}={json.dumps(v)}" for k, v in s.get("set", {}).items()]
    arms = [f"{k}={generator_of(P, v)}" for k, v in s.get("arms", {}).items()]
    if kind == "canonical":
        return ["scene_train.py", protocol, "--arm", "family", "--out", out] + (["--stop", str(s["stop"])] if "stop" in s else []) + \
               (["--records", str(Path(out).parent / "records")] if s.get("records", P.get("keep_records")) else []) + ["--set", f"seed={s['seed']}", *settings]
    if kind == "relation":
        return ["relation_train.py", protocol, "--out", out, "--tag", name, "--seed", str(s["seed"])] + (["--set", *settings] if settings else [])
    if kind == "evaluate":
        return ["training_eval.py", protocol, "--out", out, "--launches", str(s["launches"]), "--seed", str(s["seed"])] + \
               (["--keep", str(Path(out) / "evaluation_records")] if s.get("records") else []) + ["--arm", *arms]
    if kind == "view":
        return ["view_run.py", protocol, "--half", str(s["half"]), "--out", out, *(x for k in ("launches", "spp", "passes", "light", "focus") if k in s for x in (f"--{k}", str(s[k]))),
                "--generator", *arms]
    if kind == "score":
        return ["view_score.py", protocol, "--out", out, "--reference", str(ROOT / s["reference"]), "--parts", str(ROOT / s["parts"]), "--arm", *s["labels"]]
    c = [str(LEGO / "lego_run.py"), kind.split("_")[1], str(LEGO / s["protocol"])]
    return c + (["--half", str(s["half"]), "--arm", s["arm"]] if kind == "lego_state" else []) + (["--generators", *arms] if arms else [])


def needs(P, name):
    s = P["steps"][name]
    return list(dict.fromkeys([*s.get("needs", []), *(v for v in s.get("arms", {}).values() if v in P["steps"])]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--lane", choices=("A", "B"), required=True)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    P = json.loads((HERE / a.protocol).read_text(encoding="utf8"))
    out, lane = ROOT / P["out"], P["lanes"][a.lane]
    if a.list:
        for name in lane:
            print("done" if finished(P, name) else "open", name, "| needs", *needs(P, name), "|", " ".join(command(P, name)))
        return
    import fcntl
    (out / "log").mkdir(parents=True, exist_ok=True)
    running = out / f"lane_{a.lane}.pid"
    failed = lambda name: out / "log" / f"{name}.failed"
    done = lambda name: finished(P, name)

    def say(*what):
        with open(out / f"lane_{a.lane}.status", "a", encoding="utf8") as f:
            f.write(time.strftime("%F_%T ") + " ".join(str(w) for w in what if w != "") + "\n")

    def living():
        try:
            os.kill(int(running.read_text()), 0)
            return True
        except (OSError, ValueError):
            return False

    if living():                                                # a step that outlived the call that started it
        say("WAIT for the running step", running.read_text())
        while living():
            time.sleep(5)
    for name in lane:
        s, told = P["steps"][name], False
        if done(name):
            say("SKIP", name)
            continue
        failed(name).unlink(missing_ok=True)
        while open_ := [n for n in needs(P, name) if not done(n) and not failed(n).exists()]:
            if not told:
                say("WAIT", name, "for", *open_)
                told = True
            time.sleep(5)
        lost = [n for n in needs(P, name) if not done(n)]
        for attempt in range(1, P["tries"] + 1) if not lost else ():
            # both lanes hold the GPU lock shared; an "alone" step holds it alone; who waits for it keeps the turn, so neither lane starves
            with open(out / "turn.lock", "w") as turn, open(out / "gpu.lock", "w") as gpu:
                fcntl.flock(turn, fcntl.LOCK_EX)
                fcntl.flock(gpu, fcntl.LOCK_EX if s.get("alone") else fcntl.LOCK_SH)
                fcntl.flock(turn, fcntl.LOCK_UN)
                say("START", name)
                t = time.time()
                with open(out / "log" / f"{name}.log", "a", encoding="utf8") as f:
                    child = subprocess.Popen([sys.executable, "-u", "-B", "training_cap.py", str(s.get("gb", P["gb"])), *command(P, name)], cwd=HERE,
                                             stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
                    running.write_text(str(child.pid))
                    code = child.wait()
                    running.unlink(missing_ok=True)
            if done(name):                                      # Dr.Jit's shutdown can fault after the results are written
                say("OK", name, f"exit {code}, {time.time() - t:.0f} s")
                break
            say("FAIL", name, f"try {attempt}, exit {code}, {time.time() - t:.0f} s")
            time.sleep(15)
        else:
            failed(name).touch()
            if lost:
                say("FAIL", name, "needs", *lost)
    say("DONE")


if __name__ == "__main__":
    main()
