"""Resume frozen WL125A stages on the local GPU in a single sequential job."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import time

from block125a import ASSETS,HERE,json_write
from data125a import BANK,D114,GLOSSY
from backend124 import checkpoint


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def manifest(root):
    files=[HERE/"protocol125a.json",checkpoint(1),checkpoint(2)]
    files.extend(GLOSSY/f"ecro_s860{k}.pt" for k in (1,2))
    for split,n in (("train",32),("val",8)):
        for i in range(n):
            k=f"g{i:05d}.npz"
            files.extend((BANK/split/k,D114/"stageC"/"data"/split/k))
    json_write(root/"manifest.json",dict(commit=subprocess.check_output(
               ["git","rev-parse","HEAD"],text=True).strip(),python=sys.executable,
               sha256={str(p.relative_to(ASSETS)):sha(p) for p in files}))


def run(root,phase):
    root.mkdir(parents=True,exist_ok=True)
    def stage(key,script,args=()):
        p=root/f".done-{key}"
        if p.exists():
            return
        t=time.perf_counter()
        print("Started",key,flush=True)
        subprocess.run([sys.executable,"-u",str(HERE/script),str(root),*args],check=True)
        json_write(p,dict(stage=key,seconds=time.perf_counter()-t))
        print("Completed",key,round(time.perf_counter()-t,2),flush=True)
    if not (root/"manifest.json").exists():
        manifest(root)
    if phase in ("all","train"):
        stage("targets-and-training","acquire_train125a.py")
    if phase in ("all","evaluate"):
        stage("capacity","oracle125a.py")
        stage("source-alias","source_probe125a.py")
        for seed in ("1","2"):
            stage("runtime-"+seed,"bench125a.py",("--seed",seed))
        for seed in ("1","2"):
            stage("camera-sss-"+seed,"render125a.py",("sss","--seed",seed))
        stage("camera-sss-evaluation","render125a.py",("quality",))
        for seed in ("1","2"):
            stage("camera-er-"+seed,"render125a.py",("er","--seed",seed))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--phase",choices=("all","train","evaluate"),default="all")
    a=p.parse_args()
    run(a.root,a.phase)
