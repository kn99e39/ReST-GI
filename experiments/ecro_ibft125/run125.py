
"""Resumable frozen WL125 sequence. Each stage records a durable marker."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

from backend125 import ASSETS, HERE, configure, environment, json_write
from backend124 import C,D114,D115,checkpoint
from learn125 import archive_case
from render125 import registry

PROTOCOL=HERE/"protocol125.json"


def inputs(root,cfg):
    local=environment()
    local["protocol_sha256"]=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    files=[checkpoint(i) for i in cfg["learning"]["seeds"]]
    for split in ("train","val"):
        for i in range(cfg["learning"][split]):
            files.append(archive_case(split,i))
    for k,v in registry().items():
        p=D114/"stageB" if v["cls"]=="HELD_SEEN" else D115/"refs"
        base="stream" if v["cls"]=="HELD_SEEN" else "ref"
        files.append(p/f"gbuffer_{k}.npz")
        for i in range(2):
            files.extend((p/f"{base}_{k}_{i}.npz",D115/"stageD"/f"stream_{k}_{i}.npz"))
    g=ASSETS/".claude"/"worktrees"/"d01"/"results"/"if123c"/"primary"/"physical_E2_T1_d256.npz"
    if g.is_file():
        files.append(g)
    def digest(f):
        with f.open("rb") as ff:
            return hashlib.file_digest(ff,"sha256").hexdigest()
    local["inputs"]={str(f):digest(f) for f in files}
    from backend124 import mi,dr
    local.update(mitsuba=mi.__version__,drjit=dr.__version__,
                 driver=subprocess.check_output(["nvidia-smi","--query-gpu=driver_version","--format=csv,noheader"],text=True).strip())
    target=root/"input_manifest.json"
    if target.exists():
        old=json.loads(target.read_text())
        if any(old[k]!=local[k] for k in ("inputs","protocol_sha256","gpu")):
            raise RuntimeError("Frozen input manifest differs on resume")
    else:
        json_write(target,local)


def run(root):
    root=root.resolve()
    root.mkdir(parents=True,exist_ok=True)
    cfg=json.loads(PROTOCOL.read_text())
    times=root/"stages.jsonl"
    t0=time.perf_counter()
    def event(k,s,**kwargs):
        d=dict(stage=k,status=s,elapsed_s=time.perf_counter()-t0,**kwargs)
        with times.open("a",encoding="utf-8") as f:
            f.write(json.dumps(d)+"\n")
        print(json.dumps(d),flush=True)
    def stage(k,script,*args):
        tag=root/f".done-{k}"
        if tag.exists():
            return
        event(k,"started")
        t=time.perf_counter()
        cmd=[sys.executable,"-u",str(HERE/script),*map(str,args)]
        result=subprocess.run(cmd,cwd=HERE)
        if result.returncode:
            event(k,"failed",command=cmd,code=result.returncode)
            raise SystemExit(result.returncode)
        tag.touch()
        event(k,"completed",seconds=time.perf_counter()-t)
    event("inputs","started")
    inputs(root,cfg)
    event("inputs","completed")
    stage("synthetic","contracts125.py",root/"contracts.json")
    stage("compatibility","render125.py",root,"contracts")
    p=cfg["physics"]
    for i in p["workloads"]:
        stage("optical-"+i,"optics125.py",root,i.removesuffix("_edit"),
              *(("--edit",) if i.endswith("_edit") else ()),
              "--res",p["res"],"--reference",p["reference"],"--source",p["source"],"--object",p["object"],"--room",p["room"])
    for i in p["glossy"]:
        stage("glossy-"+i,"glossy125.py",root,i)
    l=cfg["learning"]
    for s in ("train","val"):
        stage("acquire-"+s,"learn125.py",root,"acq","--split",s,"--cases",l[s],
              "--draws",l[s+"_draws"],"--rays",l["sample_sender_rays"])
    for i in l["seeds"]:
        stage(f"learn-{i}","learn125.py",root,"train","--cases",l["train"],"--validation",l["val"],
              "--seed",i,"--min",l["min_steps"],"--max",l["max_steps"],
              "--block",l["block"],"--interval",l["interval"])
    k=cfg["camera"]
    b=cfg["execution"]
    assert k["views"]==list(registry()) and k["res"]==C.RES
    for i in l["seeds"]:
        stage(f"bench-{i}","render125.py",root,"bench","--seed",i,"--res",b["res"],"--spp",b["spp"],"--n",b["repetitions"])
    for i in l["seeds"]:
        stage(f"render-{i}","render125.py",root,"render","--seed",i,"--res",k["res"],"--spp",k["spp"])
    stage("image-quality","render125.py",root,"quality")
    event("experiment","completed")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    configure()
    run(a.root)
