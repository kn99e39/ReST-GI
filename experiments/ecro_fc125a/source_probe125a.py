"""Post-freeze diagnostic: two distinct incident fields with identical native source."""
import argparse
from pathlib import Path

import numpy as np

from block125a import configure,json_write,npz_write
from data125a import F,U,PT,dr,mi,load_glossy


def probe(root,samples=1024):
    configure()
    mats=load_glossy(1).mat_states.cpu().numpy()
    rng=np.random.default_rng(125608)
    rng2=np.random.default_rng(125913)
    # This bin sits on ring 2, azimuth 3. Both directions carry unit irradiance.
    zi=.625
    ip=3
    m=len(mats)
    def evaluate(generator):
        z=(np.arange(64)//16+generator.random((samples,64)))/4
        az=(np.arange(64)%16+generator.random((samples,64)))*(2*np.pi)/16-np.pi
        w=np.sqrt(1-z*z)
        take=lambda x:F(np.ascontiguousarray(np.tile(x.flatten(),m).astype(np.float32)))
        o=mi.Vector3f(take(w*np.cos(az)),take(w*np.sin(az)),take(z))
        cl=PT.CD.DrClosure83("ER",mats,U(np.repeat(np.arange(m,dtype=np.uint32),samples*64)))
        rs=[]
        for u in (.1,.9):
            p=(ip+u)*2*np.pi/16-np.pi
            r=np.sqrt(1-zi*zi)
            d=mi.Vector3f(float(r*np.cos(p)),float(r*np.sin(p)),zi)
            value=cl.eval(o,d)/zi
            dr.eval(value)
            dr.sync_thread()
            rs.append(np.column_stack([np.asarray(value[k]) for k in range(3)]).reshape(m,samples,64,3).mean(1))
        return np.stack(rs)
    a,b=evaluate(rng),evaluate(rng2)
    z=(a+b)*.5
    rel=lambda x,y:float(np.abs(x-y).sum()/max(np.abs(y).sum(),1e-20))
    records={str(i):dict(equal_input_address=35,relative_output_difference=rel(z[0,i],z[1,i]),
                         independent_error=max(rel(a[k,i],b[k,i]) for k in (0,1)),
                         directional_peaks=[int(z[k,i].sum(1).argmax()) for k in (0,1)],
                         minimum_joint_L1=float(np.abs(z[0,i]-z[1,i]).sum()/max(np.abs(z[:,i]).sum(),1e-20)))
             for i in range(m)}
    json_write(root/"source_probe.json",dict(draws_per_half=samples,material=records,
        scope="Local planar ER at fixed incident irradiance; azimuth offsets 0.1 and 0.9 inside the same existing bin."))
    npz_write(root/"plots"/"source_alias.npz",response=z,half0=a,half1=b)


def peak_precision(root,n=65536):
    mats=load_glossy(1).mat_states.cpu().numpy()
    with np.load(root/"physical"/"glossy_er.npz") as d:
        before=[d[k] for k in ("held0","held1")]
    a,b=before
    e=(a+b)*.5
    out={}
    for mid in (1,2):
        row,col=np.unravel_index(e[mid].mean(-1).argmax(),(64,64))
        y=[]
        for rep in (0,1):
            seed=1254057+113*mid+827*rep
            r=np.random.default_rng(seed).random((4,n),dtype=np.float32)
            lo=lambda i:(i//16)/4
            zi=np.sqrt((1-r[0])*lo(col)**2+r[0]*(lo(col)+.25)**2)
            zo=lo(row)+r[2]*.25
            pi=(col%16+r[1])*(2*np.pi)/16-np.pi
            po=(row%16+r[3])*(2*np.pi)/16-np.pi
            def direction(z,p):
                t=np.sqrt(1-z*z)
                return mi.Vector3f(F(t*np.cos(p)),F(t*np.sin(p)),F(z))
            cl=PT.CD.DrClosure83("ER",mats,U(np.full(n,mid,np.uint32)))
            f=cl.eval(direction(zo,po),direction(zi,pi))/F(zi)
            dr.eval(f)
            dr.sync_thread()
            y.append([float(np.mean(np.asarray(f[k]),dtype=np.float64)) for k in range(3)])
        out[str(mid)]=dict(input=int(col),output=int(row),independent=y,
                           original=[z[mid,row,col].tolist() for z in before])
    json_write(root/"peak_precision.json",dict(draws_per_half=n,
               note="Post-freeze precision check of the largest primary cell per sharp material. No fits were rerun.",
               material=out))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    a=p.parse_args()
    probe(a.root)
    peak_precision(a.root)
