"""Reproduce the frozen cube, matched refits, paired images and scores."""
import argparse
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent


def call(file,root,opts=(),python=sys.executable):
    subprocess.run([str(python),"-u",str(HERE/file),str(root),*opts],check=True)


def run(root,modern,stage):
    if stage in ("all","refit"):
        for work in ("sss","er"):
            for seed in ("1","2"):
                q=root/"training"/work/seed/"summary.json"
                if not q.exists():
                    call("refit125b.py",root,(work,"--seed",seed))
    if stage in ("all","cameras"):
        for work in ("sss","er"):
            for seed in ("1","2"):
                call("camera_ablation125b.py",root,(work,"--seed",seed))
        if not (root/"lr3_modular_tables.npz").exists():
            call("lr3_ablation_tables125b.py",root)
        call("lr3_ablation_camera125b.py",root,python=modern)
    if stage in ("all","score"):
        call("score_ablation125b.py",root)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--modern-python",type=Path,default=Path("C:/Users/dna10/rest_rt117_venv/Scripts/python.exe"))
    p.add_argument("--stage",choices=("all","refit","cameras","score"),default="all")
    a=p.parse_args()
    run(a.root,a.modern_python,a.stage)
