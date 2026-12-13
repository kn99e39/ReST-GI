"""Supplemental source scale and zero-input check, after the frozen run."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run123c import GG, NPHI, NZ, CHUNK, loads, to_gpu, rel
from relation123c import flight
from factors123c import native_response, pre_queries, refined_table, refined_lookup


@torch.no_grad()
def checks():
    cases={}
    for scene, ck in (("F0","CAR1"),("E1_T0","8601")):
        rep=loads(scene,ck,{})
        model, gs = rep.model, rep.gs
        gen=GG.Gen117(model, rep.kind)
        cache=gen.prepare(gs)
        f=gen.factors(gs,cache)
        tok=gen.tokens(gs,cache)
        q=flight(rep)
        rays=q["loc"][:32768]
        p,b=to_gpu(q["hit"][rays],torch.long),to_gpu(q["bn"][rays],torch.long)
        w=to_gpu(q["local"][:len(rays)])
        u=native_response(f,gs,rep.src)[0]
        fn={"H1":lambda x:pre_queries(model,tok,f,x,p,b,w,NZ,NPHI,CHUNK)}
        if rep.kind=="car":
            sub,ch=(to_gpu(q[k][:len(rays)],torch.long) for k in ("sub","child"))
            weights=to_gpu(rep.extra["w"])
            active=torch.full((gs.N,16),-1,device=u.device,dtype=torch.long)
            active[gs.act_pid,gs.act_sub]=torch.arange(len(gs.act_pid),device=u.device)
            dense=torch.full((gs.N,),-1,device=u.device,dtype=torch.long)
            dense[gs.sup]=torch.arange(len(gs.sup),device=u.device)
            fn["H2"]=lambda x:refined_lookup(f,x,p,b,sub,ch,weights,active,dense,refined_table(f,model,gs,x))
        out={}
        for arm,run in fn.items():
            response=run(u)
            amplified=native_response(f,gs,1.75*rep.src)[0]
            out[arm]={"scale_rel_l1":rel(run(amplified),1.75*response),"zero_max_abs":float(run(torch.zeros_like(u)).abs().max())}
        cases[f"{scene}_{ck}"]=out
    return cases


if __name__=="__main__":
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    data=checks()
    assert all(d["scale_rel_l1"]<1e-5 and d["zero_max_abs"]==0 for r in data.values() for d in r.values())
    Path(sys.argv[1]).write_text(json.dumps(data,indent=1),encoding="utf-8")
    print(data)
