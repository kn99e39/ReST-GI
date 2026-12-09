
"""Matched synchronized single-arm benchmark on the original renderer."""
import argparse
import copy
import gc
import json
from pathlib import Path
from threading import Event, Thread
import time

import numpy as np
import torch

from backend124 import T, RP, dr, U, mi
from render124 import State, configure, load_heads, measured, views
from train124 import load_base


def footprint():
    import ctypes
    from ctypes import wintypes

    class Memory(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (key, ctypes.c_ulonglong) for key in
            ("total", "avail", "page_total", "page_avail", "virtual_total", "virtual_avail", "extended")]
    m=Memory()
    m.size=ctypes.sizeof(Memory)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    free,total=torch.cuda.mem_get_info()
    return dict(device_used=total-free,device_total=total,system_used=m.total-m.avail,
                torch_allocated=torch.cuda.memory_allocated(),torch_reserved=torch.cuda.memory_reserved())


class Sample:
    """10 Hz driver-usage samples alongside the exact PyTorch allocator peak."""
    def __enter__(self):
        self.samples=[footprint()]
        self.stop=Event()
        self.thread=Thread(target=self.collect,daemon=True)
        self.thread.start()
        return self

    def collect(self):
        while not self.stop.wait(.1):
            self.samples.append(footprint())

    def __exit__(self,*exc):
        self.stop.set()
        self.thread.join()
        self.samples.append(footprint())

    def report(self):
        return dict(start=self.samples[0],end=self.samples[-1],
                    sampled_device_peak=max(r["device_used"] for r in self.samples),
                    torch_peak=torch.cuda.max_memory_allocated(),samples=len(self.samples))


def quiet():
    gc.collect()
    dr.flush_malloc_cache()
    torch.cuda.empty_cache()
    RP.sync()


def make(state,head,stats,new_cfg=None):
    y=state.activate(stats,new_cfg)["combined"]
    d,_=state.baseline(y,stats,include_coarse=False)
    return d,state.compact(head,y,d,stats)


def cap_for(state,v,res,spp):
    rng=mi.PCG32(size=res*res*spp,initstate=mi.UInt64(v["seeds"][0]*1000003),initseq=mi.UInt64(0))
    ray,_=T.PT.gen_rays(dict(v["cam"],res=res),res,spp,rng)
    _,cap=state.ctx.prefix2(ray,rng,state.light)
    dr.eval(list(cap.values()))
    RP.sync()
    # Volatile inputs with distinct addresses force an actual isolated launch.
    cap["pid"]=dr.gather(U,cap["pid"],dr.arange(U,len(cap["pid"])))
    dr.eval(cap["pid"])
    return cap


@torch.no_grad()
def bench(root,out,seed,repeats,res,spp):
    model=load_base(seed)
    heads=load_heads(root,seed,model)
    registry=views()
    origin=registry["SEQ_E_fresh_0_W0"]
    edited=registry["SEQ_E_fresh_1_W0"]
    altered=copy.deepcopy(origin["l"])
    for i,l in enumerate(altered):
        l["rgb"]=[float(x)*(.65 if i%2==0 else 1.35) for x in l["rgb"]]
    state=State(origin,model)
    cap=cap_for(state,origin,res,min(spp,16))
    names=list(heads)
    rng=np.random.default_rng(1247500+seed)
    samples={key:{"frames":[],"lookup":[],"light_updates":[],"geometry_edits":[]} for key in names}
    for order in range(repeats+1):
        for arm in rng.permutation(names):
            h=heads[arm]
            state.light=T.PT.Lights(origin["l"])
            state.source=state.rep.src
            d,rep=make(state,h,{})
            frame=lambda s,v,r: s.ctx.readout_multi(s.light,dict(v["cam"],res=res),res,spp,v["seeds"][0],
                                                    {"arm":r},b=min(spp,64))
            p=samples[arm]
            p["state"]=state.state_bytes(d,rep,h)
            quiet()
            t={}
            measured(t,"frame",lambda: frame(state,origin,rep))
            if order:
                p["frames"].append(t["frame"])
            for _ in range(3):
                # Fresh indices avoid a previous lazy Dr.Jit evaluation being reused.
                cap["bin"]=cap["bin"]+dr.opaque(U,0)
                dr.eval(cap["bin"])
                k={}
                measured(k,"HIGH_lookup",lambda: dr.eval(state.ctx.lookup(rep,cap)))
                if order:
                    p["lookup"].append(k["HIGH_lookup"])
            del d,rep
            quiet()
            torch.cuda.reset_peak_memory_stats()
            light_tim={}
            with Sample() as m:
                t0=time.perf_counter()
                d,rep=make(state,h,light_tim,altered)
                measured(light_tim,"frame",lambda: frame(state,origin,rep))
                light_tim["total"]=time.perf_counter()-t0
            light_tim["memory"]=m.report()
            if order:
                p["light_updates"].append(light_tim)
            del d,rep
            quiet()
            torch.cuda.reset_peak_memory_stats()
            edit_tim={}
            with Sample() as m:
                t0=time.perf_counter()
                edited_state=State(edited,model)
                d,rep=make(edited_state,h,edit_tim)
                measured(edit_tim,"frame",lambda: frame(edited_state,edited,rep))
                edit_tim["total"]=time.perf_counter()-t0
            edit_tim["geometry_stages"]=edited_state.timing
            edit_tim["memory"]=m.report()
            if order:
                p["geometry_edits"].append(edit_tim)
            del edited_state,d,rep
            print(f"benchmark {seed} {order}/{repeats} {arm} {light_tim['total']:.3f}s {edit_tim['total']:.3f}s",flush=True)
    return dict(seed=seed,res=res,spp=spp,lookup_spp=min(spp,16),replicates=repeats,arms=samples)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int)
    p.add_argument("--repeats",type=int,default=7)
    p.add_argument("--res",type=int,default=256)
    p.add_argument("--spp",type=int,default=64)
    a=p.parse_args()
    configure()
    output=a.root/f"bench_{a.seed}.json"
    if not output.exists():
        result=bench(a.root,output,a.seed,a.repeats,a.res,a.spp)
        output.write_text(json.dumps(result,indent=2),encoding="utf-8")
