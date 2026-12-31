"""bench.py: runs what a plan lists, one program at a time and alone on the card, and writes down how it went.

    python bench.py plan.jsonl [kind ..]        (kinds: only these entries, in the order of the plan)

Every entry is a run of DiningBench (a fixed copy: C:/Projects/Baseline_Benchmark/bin/<nrc|ddgi>, media/<camera>/<scene>, hashes in PROGRAMS_AND_SCENES.sha256). It goes through the lock that the sessions of this PC share (gpu.sh). Before and after
each run the programs that compute on the card are listed: a run beside another one is marked ``alone: false`` and is not used. runs/<id>/: images, frames.csv, meta.json (command, seed, clocks, temperature, power, memory, times of day), log."""
import json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(os.environ.get("BENCH_ROOT", "C:/Projects/Baseline_Benchmark")); LOCK = "/c/Projects/ReST-GI/results/coflo150a/gpu.sh"; BASH = "C:/Program Files/Git/bin/bash.exe"
FIELDS = "clocks.sm,clocks.mem,temperature.gpu,power.draw,pstate,memory.used,utilization.gpu"
OURS = ("DiningBench.exe",)


def smi(what, fields): return subprocess.run(["nvidia-smi", f"--query-{what}={fields}", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
def card(): return dict(zip(FIELDS.split(","), [x.strip() for x in smi("gpu", FIELDS).split(",")]), at=time.strftime("%F %T"))
def others(): return [l.strip() for l in smi("compute-apps", "pid,process_name").splitlines() if any(w in l.lower() for w in ("python", "mitsuba", "mogwai", "diningbench", "falcor", "blender"))]


def run(e):
    out = ROOT / "runs" / e["id"]; done = out / "meta.json"
    if done.exists() and json.loads(done.read_text())["exit"] == 0: return "kept"
    out.mkdir(parents=True, exist_ok=True); w, h = e["size"]; there = others()
    for _ in range(60):          # (a program that has just ended can still be listed)
        if not there: break
        time.sleep(2); there = others()
    before = card()
    if there: raise SystemExit(f"another program computes on the card: {there}; nothing is started")
    args = ["./DiningBench.exe", "--scene", str(ROOT / "media" / e["camera"] / e["media"]).replace("\\", "/"), "--poses", str(ROOT / "poses" / e["poses"]).replace("\\", "/"), "--out", str(out).replace("\\", "/"), "--width", str(w), "--height", str(h),
            "--mode", e["mode"], "--spp", str(e["spp"]), "--seed", str(e["seed"]), "--vertices", str(e["depth"] - 1), *e["args"], *(["--save", e["save"]] if e["save"] else ["--save", "0"] if e["mode"] == "ref" else [])]          # (path tracing without --save writes every frame; frame 0 is far before those that count)
    cwd = ROOT / "bin" / e["program"]
    if e["program"] == "falcor":          # ReSTIR PT Enhanced (../restirpt_enhanced): the entry as a file for its runner
        x = dict(root=ROOT.as_posix(), scene=e["scene"], camera=e["camera"], poses=(ROOT / "poses" / e["poses"]).as_posix(), out=out.as_posix(), save=[int(k) for k in e["save"].split(",")] if e["save"] else [], mode="restir", spp=1 if e.get("sub") else e["spp"], sub=e["spp"] if e.get("sub") else 1, bounces=e["depth"] - 1, seed=e["seed"], box=e["scene"] == "lr3", **e["falcor"])
        (out / "spec.json").write_text(json.dumps(x, indent=1)); cwd = Path(__file__).resolve().parents[1] / "restirpt_enhanced"; args = [BASH, "falcor_run.sh", (out / "spec.json").as_posix()]
    t = time.time()
    with open(out / "log.txt", "w") as log: code = subprocess.run([BASH, LOCK, "-t", str(e.get("limit", 170)), *args], cwd=cwd, stdout=log, stderr=subprocess.STDOUT).returncode
    after, there = card(), others(); done.write_text(json.dumps(dict(entry=e, command=args, exit=code, seconds=round(time.time() - t, 2), before=before, after=after, alone=not there, beside=there), indent=1)); return f"exit {code}, {time.time() - t:.1f} s" + ("" if not there else f", NOT ALONE: {there}")


if __name__ == "__main__":
    plan, kinds = [json.loads(l) for l in open(sys.argv[1], encoding="utf8") if l.strip()], sys.argv[2:]; plan = [e for e in plan if not kinds or e["kind"] in kinds]; t0 = time.time(); bad = 0
    def transgi(e):          # its own runner makes the open entries of a kind (of a repetition, where times are taken) in one process: kernels are recorded once a process
        python = Path.home() / "venvs/transgi_fast/Scripts/python.exe"; log = ROOT / f"transgi_{e['kind']}.log"
        with open(log, "a") as f: code = subprocess.run([BASH, LOCK, "-t", "3000", str(python).replace("\\", "/"), str(Path(__file__).with_name("transgi_run.py")).replace("\\", "/"), str(ROOT).replace("\\", "/"), str(Path(sys.argv[1]).resolve()).replace("\\", "/"), e["kind"], *([f"--seed={e['seed']}"] if e["kind"] == "time" else [])], stdout=f, stderr=subprocess.STDOUT).returncode
        done = ROOT / "runs" / e["id"] / "meta.json"; return "exit 0" if done.exists() and json.loads(done.read_text())["exit"] == 0 else f"exit {code or 1}, see {log}"

    for i, e in enumerate(plan):
        if e["program"] == "transgi" and not (ROOT / "runs" / e["id"] / "meta.json").exists(): r = transgi(e)
        else: r = run(e)
        bad += r.startswith("exit") and not r.startswith("exit 0")
        if r != "kept": print(f"{time.strftime('%T')} {i + 1}/{len(plan)} {e['id']}: {r}", flush=True)
    print(f"{len(plan)} entries, {bad} failed, {time.time() - t0:.0f} s", flush=True)
