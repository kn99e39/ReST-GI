
"""Fail-fast, resumable sequence. Durable stage markers and one append-only log."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from backend124 import C,D114,D115,RP,mi,dr,checkpoint

from render124 import OWN_CASE,views

HERE=Path(__file__).resolve().parent
PROTOCOL=HERE/"protocol124.json"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def preflight(root,p):
    training=p["training"]
    files=[checkpoint(i) for i in training["seeds"]]
    for split in ("train","val"):
        for i in range(training[split]):
            n=f"g{i:05d}.npz"
            files.extend((D114/"stageC"/"data"/split/n,D115/"stageC"/"d115"/split/n))
    all_views=views()
    for tag,v in all_views.items():
        is_held=v["cls"]=="HELD_SEEN"
        d=D114/"stageB" if is_held else D115/"refs"
        files.append(d/f"gbuffer_{tag}.npz")
        for i in range(2):
            prefix="stream" if is_held else "ref"
            files.extend((d/f"{prefix}_{tag}_{i}.npz",D115/"stageB"/"streams"/f"stream_{tag}_{i}.npz"))
        if v["key"] in p["physical"]["fixtures"]:
            files.append(D115/"stageB"/"con"/f"car_{C.gdigest(v['g'])}.npz")
    import eval114 as ev
    for key in ("F4",):
        for i in range(len(ev.states()[key][3])):
            files.append(ev.table_path(D114,key,i))
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=HERE,text=True).strip()
    assert p["render"]["resolution"]==C.RES and OWN_CASE in all_views
    result=dict(protocol=p["id"],commit=head,protocol_sha256=digest(PROTOCOL),
                hardware=RP.torch.cuda.get_device_name(0),driver=subprocess.check_output(
                    ["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
                platform=platform.platform(),python=sys.version,torch=RP.torch.__version__,cuda=RP.torch.version.cuda,
                mitsuba=mi.__version__,drjit=dr.__version__,
                inputs={str(f):digest(f) for f in sorted(set(files))},views=all_views)
    dst=root/"environment.json"
    if dst.exists():
        old=json.loads(dst.read_text(encoding="utf-8"))
        if any(old[k]!=result[k] for k in ("protocol_sha256","inputs","hardware")):
            raise RuntimeError("The frozen inputs/environment changed during resume")
    serial=lambda x:x.tolist() if hasattr(x,"tolist") else str(x)
    dst.write_text(json.dumps(result,indent=1,default=serial),encoding="utf-8")


def run(root,skip_before=None):
    p=json.loads(PROTOCOL.read_text())
    root=root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    (root/"targets").mkdir(exist_ok=True)
    (root/"oracle").mkdir(exist_ok=True)
    timings=root/"stages.jsonl"
    started=time.perf_counter()

    def record(tag,status,**values):
        obj=dict(stage=tag,status=status,elapsed_s=time.perf_counter()-started,**values)
        with timings.open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(obj)+"\n")
        print(json.dumps(obj),flush=True)

    def stage(tag,script,*args):
        marker=root/f".done-{tag}"
        if marker.exists():
            return
        record(tag,"started")
        t=time.perf_counter()
        command=[sys.executable,"-u",str(HERE/script),*map(str,args)]
        proc=subprocess.run(command,cwd=HERE)
        if proc.returncode:
            record(tag,"failed",returncode=proc.returncode,command=command)
            raise SystemExit(proc.returncode)
        marker.touch()
        record(tag,"completed",seconds=time.perf_counter()-t)

    record("inputs","started")
    preflight(root,p)
    record("inputs","completed")
    stage("contracts","contracts124.py",root/"contracts.json")
    for key in p["physical"]["fixtures"]:
        k=p["physical"]
        stage("point-"+key,"probe124.py",root/"oracle","oracle",key,
              "--domains",k["domains"],"--spatial",k["spatial"],"--draws",k["draws_per_half"])
        stage("fit-"+key,"oracle124.py",root/"oracle",key)
    t=p["training"]
    for split,draws in (("train",t["train_draws"]),("val",t["validation_draws_per_half"])):
        stage("targets-"+split,"probe124.py",root/"targets",split,
              ",".join(map(str,range(t[split]))),"--rows",t["rows_per_geometry"],"--draws",draws)
    for i in t["seeds"]:
        stage(f"train-{i}","train124.py",root,i,"--train",t["train"],"--val",t["val"],
              "--min-steps",t["min_steps"],"--max-steps",t["max_steps"],"--interval",t["interval"],
              "--batch",t["batch"],"--lr",t["learning_rate"])
    for i in t["seeds"]:
        k=p["runtime"]
        stage(f"benchmark-{i}","bench124.py",root,i,"--repeats",k["repeats_per_seed_and_arm"],
              "--res",k["resolution"],"--spp",k["spp"])
    for i in t["seeds"]:
        k=p["render"]
        stage(f"render-{i}","render124.py",root,i,"--spp",k["spp"],"--res",k["resolution"])
    stage("component-reference","evaluate124.py",root,"components")
    stage("quality","evaluate124.py",root,"quality")
    record("experiment","completed")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("output",type=Path)
    run(ap.parse_args().output)
