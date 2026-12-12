"""Run the WL127 stages after qualification: pilot, probe datasets, bounded unchanged-OWN training, the frozen continuation
gate, full datasets, full training and held-out rendering.

Execution layout (no scientific content): pilots run one scene at a time so their target-generation timings are uncontended;
datasets use dataset127's process pool one scene at a time; training runs as two concurrent queues, one per scene (a BMW27
trainer peaks at ~14 GB and an LR3 trainer at ~5 GB on the 24 GB RTX 3090); every run is evaluated independently as soon as it
ends, inside its queue; each scene's held-out rendering starts when its full queue ends. Every stage is resumable from its files.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE=Path(__file__).resolve().parent
SCENES=("bmw","lr3")
ARMS=("nee","mis")
SEEDS=(10202,10203)
PROBE_STEPS, FULL_STEPS = 3000, 24000


def read(path):
    return json.loads(path.read_text())


def finite(value):
    """JSON-safe copy: a non-finite float (a run that stopped with STOP_NONFINITE_*) is stored as its string."""
    if isinstance(value,float) and not math.isfinite(value):
        return str(value)
    if isinstance(value,dict):
        return {k:finite(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        return [finite(v) for v in value]
    return value


def save(path, value):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(finite(value),indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def parsed(path):
    """Contents of a JSON file, or None when it is missing or cut off (then it is recomputed)."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def progress(root, text):
    line=f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {text}\n"
    with open(root/"progress.log","a") as f:
        f.write(line)
    print(line,end="",flush=True)


def run(log, script, *args, keep=()):
    """Run one step as a subprocess; its output goes to its own log; any failure raises. `keep`: inherited lock fds."""
    log.parent.mkdir(parents=True,exist_ok=True)
    with open(log,"a") as f:
        subprocess.run([sys.executable,"-B",str(script),*[str(v) for v in args]],check=True,stdout=f,stderr=subprocess.STDOUT,
                       pass_fds=keep)


def lock(job):
    """Exclusive per-job lock, inherited by the trainer: a restarted chain cannot start a second writer of a run whose
    trainer survived the death of its parent."""
    fd=os.open(job/".lock",os.O_CREAT|os.O_RDWR)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RuntimeError(f"{job} is locked by a live trainer")
    return fd


def train(root, kind, arm, seed, full=False):
    dataset=root/kind/("full" if full else "probe")
    job=dataset/"runs"/f"{arm}_{seed}"
    job.mkdir(parents=True,exist_ok=True)
    result=job/"result.json"
    logs=root/"logs"/"train"
    tag=f"{kind}_{'full' if full else 'probe'}_{arm}_{seed}"
    if parsed(result) is None:
        fd=lock(job)
        ck=sorted(job.glob("ckpt_*.pt"))
        steps=FULL_STEPS if full else PROBE_STEPS
        args=["--scene",kind,"--data",dataset/arm,"--out",job,"--seed",seed,
              "--items","all","--kunit",1,"--arm","base","--loss-arm","own","--steps",steps,
              "--stop-dead",1000,"--ckpt-every",500,"--val-every",500,
              "--val-items","0:16" if full else "0:4","--no-term-grads"]
        if ck:
            args.extend(("--resume",ck[-1]))
        progress(root,f"TRAIN_START {tag}"+(f" resume={ck[-1].name}" if ck else ""))
        try:
            run(logs/f"{tag}.log",HERE/"train_resume127.py",*args,keep=(fd,))
        finally:
            os.close(fd)
    values=read(result)
    assert values["params"]==735664
    evaluation=parsed(job/"independent.json")
    if evaluation is None or "final" not in evaluation:
        (job/"independent.json").unlink(missing_ok=True)
        try:
            run(logs/f"{tag}_eval.log",HERE.parent/"ecro_learn118d/eval118d.py",dataset/"validation",job/"independent.json",f"final={job}")
        except subprocess.CalledProcessError:
            if not values["status"].startswith("STOP_NONFINITE"):
                raise
            # A non-finite model cannot be scored; it fails every gate clause through NaN metrics.
            nan=float("nan")
            (job/"independent.json").write_text(json.dumps(dict(final={c:dict(rel_l1=nan,pred_over_target=nan,nc_rel_rmse=nan,floor=nan)
                                                    for c in ("whole","single","global")},note="evaluation failed: non-finite model")))
    progress(root,f"TRAIN_DONE {tag} status={values['status']} last_step={values['last_step']}")
    return values


def average(dataset, arm):
    """Arithmetic per-slot average training field (over every training light instance) scored on the validation targets."""
    files=sorted((dataset/arm/"train").glob("*.npz"))
    total=None
    count=0
    for path in files:
        with np.load(path) as d:
            values=(d["f2"].astype(np.float64)+d["fhF"]).sum(0)
            total=values if total is None else total+values
            count+=len(d["f2"])
    total/=count
    error,den=0.,0.
    for p in sorted((dataset/"validation"/"val").glob("*.npz")):
        with np.load(p) as d:
            target=.5*(d["f2"].astype(np.float64)+d["fhF"]+d["f2b"]+d["fhFb"])
            for light in target:
                error+=float(np.abs(total-light).sum())
                den+=float(light.sum())
    return error/den


def window_means(path):
    """Mean summed OWN loss per 500-step block, from the equally spaced records (every 25th step; train118c logs every step
    <= 1000 and every 25th after, so steps 25, 50, ... are present throughout)."""
    windows={}
    for line in path.read_text().splitlines():
        record=json.loads(line)
        if record["step"]%25==0 and "losses" in record:
            windows.setdefault((record["step"]-1)//500,[]).append(sum(record["losses"]))
    return [float(np.mean(windows[k])) for k in sorted(windows)]


def gate(root):
    """Frozen WL127 continuation rule (protocol.json training.continue)."""
    result={}
    for scene in SCENES:
        data=root/scene/"probe"
        result[scene]={}
        for mode in ARMS:
            mean=average(data,mode)
            outcomes={}
            for seed in SEEDS:
                job=data/"runs"/f"{mode}_{seed}"
                score=read(job/"independent.json")["final"]
                payload=read(job/"result.json")
                hist={x["step"]:x["rel_l1_whole_single_global"][0] for x in payload["val_history"]}
                last=score["whole"]
                means=window_means(job/"steps.jsonl")
                checks=dict(completed=payload["last_step"]==PROBE_STEPS and payload["status"]=="completed",
                            independent_error=last["rel_l1"]<.95 and last["rel_l1"]<mean,
                            scale=.1<=last["pred_over_target"]<=2,
                            progress=2000 in hist and 3000 in hist and hist[2000]-hist[3000]>=.02,
                            objective_progress=bool(means and means[-1]<=1.25*min(means)))
                outcomes[str(seed)]=dict(passed=all(checks.values()),checks=checks,metrics=score,
                                         run={k:payload[k] for k in ("status","last_step","init_sha256","item_files","seconds","peak_mib","val_history")},
                                         average_field_l1=mean,training_block_losses=means)
            result[scene][mode]=outcomes
        for seed in SEEDS:
            a,b=[result[scene][arm][str(seed)] for arm in ARMS]
            assert a["run"]["init_sha256"]==b["run"]["init_sha256"],(scene,seed)
            assert a["run"]["item_files"]==b["run"]["item_files"]
    # LR3 non-regression (definition fixed before evidence, implementation freeze): each LR3 A1 seed lies within 0.05
    # independent whole rel L1 of its matched A0 seed when that A0 seed is viable. Viable = completed all 3,000 steps,
    # finite independent whole metrics and independent prediction / target in [0.1, 2.0] (alive, not necessarily improving).
    # Without a viable matched A0 seed the comparison is not applicable for that seed (recorded); A1 must still pass its gate.
    nonreg={}
    for s in SEEDS:
        a0,a1=result["lr3"]["nee"][str(s)],result["lr3"]["mis"][str(s)]
        w0,w1=a0["metrics"]["whole"],a1["metrics"]["whole"]
        viable=(a0["checks"]["completed"] and all(math.isfinite(w0[k]) for k in ("rel_l1","pred_over_target"))
                and .1<=w0["pred_over_target"]<=2)
        within=bool(viable and math.isfinite(w1["rel_l1"]) and w1["rel_l1"]<=w0["rel_l1"]+.05)
        nonreg[str(s)]=dict(a0_viable=bool(viable),applicable=bool(viable),within_0p05=within if viable else None)
    lr3_nonreg=all(v["within_0p05"] for v in nonreg.values() if v["applicable"])
    eligible=all(result[scene]["mis"][str(seed)]["passed"] for scene in SCENES for seed in SEEDS) and lr3_nonreg
    return dict(passed=eligible,criteria="frozen WL127 protocol.json training.continue",lr3_nonreg=lr3_nonreg,
                lr3_nonreg_per_seed=nonreg,results=result)


def full_runs(probe_gate, scene):
    """Full continuation runs: every (arm, seed) except an A0 seed whose probe reached the prospective dead stop
    (STOP_DEAD_1000), which is not continued for nominal step counts."""
    return [(arm,seed) for seed in SEEDS for arm in ARMS
            if not (arm=="nee" and probe_gate["results"][scene][arm][str(seed)]["run"]["status"]=="STOP_DEAD_1000")]


def queue(root, scene, full, runs):
    return [train(root,scene,arm,seed,full) for arm,seed in runs]


def concurrent(*jobs):
    with ThreadPoolExecutor(len(jobs)) as pool:
        futures=[pool.submit(fn,*args) for fn,*args in jobs]
        return [f.result() for f in futures]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    args=ap.parse_args()
    root=args.root
    logs=root/"logs"
    for scene in SCENES:
        assert read(root/f"qualification_{scene}.json")["passed"]
    for scene in SCENES:
        if not (root/scene/"pilot.json").exists():
            progress(root,f"PILOT_START {scene}")
            run(logs/f"pilot_{scene}.log",HERE/"pilot127.py",root,scene)
        progress(root,f"PILOT_DONE {scene} passed={read(root/scene/'pilot.json')['passed']}")
    obj={scene:read(root/scene/"pilot.json") for scene in SCENES}
    if not all(x["passed"] for x in obj.values()):
        save(root/"decision.json",dict(stage="qualification",outcome="TRAINING_INELIGIBLE",
                                        tests={k:x["stage"] for k,x in obj.items() if not x["passed"]}))
        progress(root,"DECISION TRAINING_INELIGIBLE")
        return
    for scene in SCENES:
        progress(root,f"DATASET_START {scene} probe")
        run(logs/f"dataset_{scene}_probe.log",HERE/"dataset127.py",root,scene)
    progress(root,"PROBE_TRAINING_START")
    concurrent(*[(queue,root,scene,False,[(arm,seed) for seed in SEEDS for arm in ARMS]) for scene in SCENES])
    result=gate(root)
    save(root/"training_gate.json",result)
    progress(root,f"GATE passed={result['passed']}")
    if not result["passed"]:
        save(root/"decision.json",dict(stage="short probes",outcome="FULL_TRAINING_INELIGIBLE"))
        progress(root,"DECISION FULL_TRAINING_INELIGIBLE")
        return
    plan={scene:full_runs(result,scene) for scene in SCENES}
    save(root/"full_plan.json",plan)
    for scene in SCENES:
        arms=[a for a in ARMS if any(a==x for x,_ in plan[scene])]
        progress(root,f"DATASET_START {scene} full arms={','.join(arms)}")
        run(logs/f"dataset_{scene}_full.log",HERE/"dataset127.py",root,scene,"--full","--arms",",".join(arms))

    concurrent(*[(queue,root,scene,True,plan[scene]) for scene in SCENES])
    # Rendering after both queues, one scene at a time: its inference cost timings are uncontended.
    for scene in SCENES:
        progress(root,f"RENDER_START {scene}")
        run(logs/f"render_{scene}.log",HERE/"render127.py",root,scene)
        progress(root,f"RENDER_DONE {scene}")
    save(root/"decision.json",dict(stage="held-out evaluation",outcome="FULL_TRAINING_EVALUATED",plan=plan))
    progress(root,"DECISION FULL_TRAINING_EVALUATED")


if __name__=="__main__":
    main()
