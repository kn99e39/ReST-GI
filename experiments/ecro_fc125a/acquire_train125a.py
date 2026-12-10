"""Frozen sequential target acquisition and matched training, with resumable stages."""
import argparse
from pathlib import Path
import time

from block125a import configure, json_write
from backend125 import environment
from contracts125a import test
from data125a import physical_glossy, sss_probe
from train125a import train


def stage(root,key,fn):
    path=root/f".done-{key}"
    if path.exists():
        return
    print("Started",key,flush=True)
    t=time.perf_counter()
    fn()
    json_write(path,dict(stage=key,seconds=time.perf_counter()-t))
    print("Completed",key,round(time.perf_counter()-t,2),flush=True)


def run(root):
    configure()
    stage(root,"environment",lambda:json_write(root/"environment.json",environment()))
    stage(root,"numerics",lambda:json_write(root/"contracts.json",test()))
    stage(root,"physical-ER",lambda:physical_glossy(root,256))
    for tag in ("N5","N7"):
        stage(root,"physical-"+tag,lambda:sss_probe(root,tag,64,16))
    for work,nt,nv in (("sss",32,8),("er",12,4)):
        for seed in (1,2):
            stage(root,f"train-{work}-{seed}",lambda:train(root,work,seed,nt,nv,1400,200))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    run(p.parse_args().root)
