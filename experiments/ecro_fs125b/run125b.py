"""Resumable runner for WL125B physics, learning, render, and runtime protocols."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def run(root,modern,stage):
    root.mkdir(parents=True,exist_ok=True)
    def step(name,script,options=(),python=sys.executable):
        mark=root/f".done-{name}"
        if mark.exists():
            return
        cmd=[str(python),"-u",str(HERE/f"{script}125b.py"),str(root),*options]
        t=time.perf_counter()
        print("Start",name,flush=True)
        subprocess.run(cmd,check=True)
        row=dict(name=name,argv=cmd,seconds=time.perf_counter()-t,complete=True)
        tmp=mark.with_suffix(".tmp")
        tmp.write_text(json.dumps(row)+"\n",encoding="utf-8",newline="\n")
        tmp.replace(mark)
        print("Complete",name,row["seconds"],flush=True)
    if stage in ("all","train"):
        step("physical","physics")
        for scene,k in (("sss","16"),("er","12")):
            for seed in ("1","2"):
                step(f"train-{scene}-{seed}","learn",(scene,"--seed",seed,"--train",k))
    if stage in ("all","cameras"):
        for seed in ("1","2"):
            step("camera-sss-"+seed,"render",("sss","--seed",seed))
        step("camera-sss-quality","render",("quality",))
        for seed in ("1","2"):
            step("camera-er-"+seed,"render",("er","--seed",seed))
    if stage in ("all","diagnostics"):
        step("optics","optical")
        step("learned-equal-bin","witness")
        step("native-projection-limits","bottleneck")
        step("execution","bench")
    if stage in ("all","lr3"):
        step("lr3-acquire","lr3_assets",("acquire",),python=modern)
        step("lr3-transfer","lr3_apply")
        step("lr3-camera","lr3_assets",("camera",),python=modern)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--modern-python",type=Path,default=Path(r"C:\Users\dna10\rest_rt117_venv\Scripts\python.exe"))
    p.add_argument("--stage",choices=("all","train","cameras","diagnostics","lr3"),default="all")
    a=p.parse_args()
    run(a.root,a.modern_python,a.stage)
