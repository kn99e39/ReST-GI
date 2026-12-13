"""Verify metadata rebuild on a rigid translation of the WL115 F0 sphere."""
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from run123c import C, ORIGINAL, RP, T
from relation123c import flight, verify_discrete


def main(root):
    C.C112.REPO=ORIGINAL
    g,l=C.fixture("F0")
    from copy import deepcopy
    moved=deepcopy(g)
    moved["S"]["c"][2]+=0.02
    result={}
    addresses=[]
    for tag, geom in (("initial",g),("lift_20mm",moved),("rebuild",moved)):
        start=time.perf_counter()
        rep=SimpleNamespace(ctx=T.Ctx115(geom,"C"),module=T,kind="car",light=RP.PT.Lights(l))
        data=flight(rep)
        duration=1000*(time.perf_counter()-start)
        row=verify_discrete(rep,data)
        row["cold_ctx_and_capture_ms"]=duration
        row["geometric_query_bytes"]=data["local"].nbytes + data["sub"].nbytes + data["child"].nbytes
        result[tag]=row
        addresses.append(data)
    a,b,c=addresses
    result["relation_slots_changed"]=int(np.count_nonzero(a["hit"]!=b["hit"]))
    result["rebuild_equal"]={k:bool(np.array_equal(b[k],c[k])) for k in ("hit","bn","loc","local","position","sub","child")}
    if not all(result["rebuild_equal"].values()) or result["relation_slots_changed"]==0:
        raise RuntimeError(f"Rigid metadata rebuild contract failed: {result}")
    (root/"rigid.json").write_text(json.dumps(result,indent=1),encoding="utf-8")
    print(result,flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
