"""Versioned access to the historical WL115 scene, model and reference stack."""
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LEGACY = Path(os.environ.get("FSR124_ASSETS",r"C:\Projects\ReST-GI"))
D114 = LEGACY/"results/ecro_fd114/primary"
D115 = LEGACY/"results/ecro_sr115/primary"
for folder in ("ecro_rt117","ecro_sr115","ecro_fd114","ecro86","ecro_sss113","ecro_sss112"):
    sys.path.insert(0,str(REPO/"experiments"/folder))
os.environ["RT117_REP_STACK"]="orig"
import rt117_rep as RP

C, T, CA, G = RP.C, RP.T, RP.CA, RP.G
C.C112.REPO=LEGACY
C.WL114_ROOT=D114
PT, S, dr, mi, F, U = T.PT, T.S, T.dr, T.mi, T.F, T.U
NB, K, KA = S.NB, S.K, S.KAPPA


def fixture(name):
    return C.fixture(name)


def checkpoint(seed):
    return D115/"stageC"/f"CAR{seed}"/"model.pt"


def deflate(path,data):
    import numpy as np
    tmp=path.with_suffix(".tmp.npz")
    np.savez(tmp,**data)
    tmp.replace(path)
