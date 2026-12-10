
"""Use LR3 code and the local WL114/WL115 reference asset store."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
ASSETS=Path(os.environ.get("IBFT125_ASSETS",r"C:\Projects\ReST-GI"))
OUT=ASSETS/"results"/"ibft125"
for d in ("ecro_rc121","ecro_cl122","ecro_fsr124"):
    sys.path.insert(0,str(REPO/"experiments"/d))

DEV=torch.device("cuda")


def json_write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=1,allow_nan=False),encoding="utf-8",newline="\n")
    tmp.replace(path)


def npz_write(path,**arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,**arrays)
    tmp.replace(path)


def sync():
    torch.cuda.synchronize()


def environment():
    return dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=REPO,text=True).strip(),
                gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
                python=sys.version,assets=str(ASSETS))


def configure():
    assert torch.cuda.is_available() and "5080" in torch.cuda.get_device_name(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
