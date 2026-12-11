"""Generate the reviewer figures from the saved held physical queries."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm, SymLogNorm
import numpy as np


RGB_LUMINANCE=np.array([.2126,.7152,.0722],dtype=np.float32)
ARMS=("A0_scalar","A3_xy3_SH5","A4_local441")
LABELS=("Native scalar","Joint XY × SH","Bin-local joint")


def field_grid(coords, value, weights, axes, bounds):
    count,*_=np.histogram2d(*coords[:,axes].T,bins=32,range=bounds,weights=weights)
    total,*_=np.histogram2d(*coords[:,axes].T,bins=32,range=bounds,weights=weights*value)
    return np.divide(total,count,out=np.full_like(total,np.nan),where=count>0).T


def outgoing(root,out,tag,group,name,axes,bounds,labels):
    with np.load(root/"plots"/f"{tag}.npz") as data:
        group_ids=json.loads(str(data["meta"]))["groups"][group]
        pid=group_ids[0] if group=="boxB" else group_ids[len(group_ids)//2]
        k=int(np.flatnonzero(data["pids"]==pid)[0])
        q=data["held_q"][k]
        w=data["held_w"][k]
        reference=data["held_ref"][:,k].mean(0)
        pairs=((reference,"Physical reference"),*((data[f"{arm}_held"][k],label)
                  for arm,label in zip(ARMS,LABELS)))
        values=[field_grid(q,rgb@RGB_LUMINANCE,w,axes,bounds) for rgb,_ in pairs]
        difference=[val-values[0] for val in values[1:]]
        first_diff=(data["held_ref"][0,k]-data["held_ref"][1,k])@RGB_LUMINANCE
        halves=field_grid(q,first_diff,w,axes,bounds)
    extent=(*bounds[0],*bounds[1])
    vmax=float(np.nanpercentile(values[0],99.7))
    resid=max(vmax*.55,float(np.nanmax(np.abs(halves))))
    color=plt.get_cmap("magma").with_extremes(bad="#d9dee6")
    cmap=plt.get_cmap("RdBu_r").with_extremes(bad="#d9dee6")
    fig,ax=plt.subplots(3,4,figsize=(11,5.85),layout="constrained")
    for j,(value,(_,label)) in enumerate(zip(values,pairs)):
        image=ax[0,j].imshow(value,origin="lower",extent=extent,norm=PowerNorm(.58,vmin=0,vmax=vmax),
                              cmap=color,interpolation="nearest",aspect="auto")
        ax[0,j].set_title(label,loc="left")
    for j,value in enumerate([halves,*difference]):
        delta=ax[1,j].imshow(value,origin="lower",extent=extent,vmin=-resid,vmax=resid,
                              cmap=cmap,interpolation="nearest",aspect="auto")
        ax[1,j].set_title("Reference half A − B" if j==0 else "Estimate − reference",loc="left",fontsize=10)
        magnitude=ax[2,j].imshow(np.abs(value),origin="lower",extent=extent,vmin=0,vmax=resid,
                                 cmap=color,interpolation="nearest",aspect="auto")
        ax[2,j].set_xlabel(labels[0])
    for axs in ax:
        axs[0].set_ylabel(labels[1])
        for a in axs[1:]:
            a.set_yticklabels([])
    fig.colorbar(image,ax=ax[0,:],shrink=.86,label="Mean luminance")
    fig.colorbar(delta,ax=ax[1,:],shrink=.86,label="Signed luminance")
    fig.colorbar(magnitude,ax=ax[2,:],shrink=.86,label="Absolute residual")
    fig.suptitle(f"{tag}  |  parent patch {pid}  |  independent held queries",x=.045,ha="left")
    fig.savefig(out/f"{name}.png",dpi=158)
    plt.close(fig)
    return int(pid)


def footprint(root,out):
    with np.load(root/"plots"/"footprint.npz") as data:
        fields=[(title,data[f"{name}_{j}_ref"],data[f"{name}_{j}_A0_scalar"],
                 data[f"{name}_{j}_A4_local441"],data[f"{name}_{j}_A2_spatial8"])
                for name,label in (("S","Sphere"),("LZ","Lens"))
                for j in range(2) for title in (f"{label} · field {j+1}",)]
    fig,ax=plt.subplots(4,5,figsize=(10.3,5.7),layout="constrained")
    for i,(label,ref,scalar,local,spatial) in enumerate(fields):
        h,w=ref.shape
        vmax=float(np.quantile(ref[ref>0],.98))
        vmin=max(vmax*4e-4,1e-13)
        row,col=np.nonzero((ref>vmin)|(scalar>vmin))
        y0,y1=max(0,row.min()-4),min(h,row.max()+5)
        x0,x1=max(0,col.min()-4),min(w,col.max()+5)
        extent=(x0/64,x1/64,y0/64,y1/64)
        for j,value in enumerate((ref,scalar,local,spatial,spatial-ref)):
            kwargs=dict(vmin=0,vmax=vmax,cmap="magma")
            if j==4:
                kwargs=dict(cmap="RdBu_r",vmin=-vmax,vmax=vmax)
            norm=SymLogNorm(linthresh=vmin,vmin=kwargs.pop("vmin"),vmax=kwargs.pop("vmax"))
            ax[i,j].imshow(value[y0:y1,x0:x1],origin="lower",extent=extent,norm=norm,
                           interpolation="nearest",**kwargs)
            ax[i,j].set_xticks([])
            ax[i,j].set_yticks([])
        ax[i,0].set_ylabel(label,fontsize=10)
    for a,label in zip(ax[0],("Physical reference","Native scalar","A4 spatial quotient",
                              "8 × 8 spatial hats","8 × 8 − reference")):
        a.set_title(label,loc="center",fontsize=11)
    fig.savefig(out/"optical_footprints.png",dpi=158)
    plt.close(fig)


def composition(root,out):
    cases=("N5","N7","E2_T0","E2_T1")
    colors={"scalar":"#7a8799","B1":"#a9652b","B2":"#087965","B3":"#2e50a7"}
    fig,axes=plt.subplots(4,2,figsize=(10.5,5.4),layout="constrained",
                         gridspec_kw={"width_ratios":[1.15,1]})
    for i,tag in enumerate(cases):
        with np.load(root/"plots"/f"composition_{tag}_stress.npz") as data:
            ref=(data["ref"]@RGB_LUMINANCE).sum(1)
            order=ref.argsort()[::-1]
            scale=max(ref.max(),1e-12)
            x=np.arange(1,len(ref)+1)
            axes[i,0].plot(x,ref[order]/scale,color="#171e32",
                           lw=2.5,label="B0 · Physical, dense")
            for key in colors:
                value=(data[key]@RGB_LUMINANCE).sum(1)
                label={"scalar":"Scalar · Native","B1":"B1 · Physical, native",
                       "B2":"B2 · Functional, dense","B3":"B3 · Functional, native"}[key]
                marker="o" if key=="B3" else ""
                if key!="scalar":
                    axes[i,0].plot(x,value[order]/scale,color=colors[key],
                                   marker=marker,ms=3,lw=1.25,label=label)
                axes[i,1].plot(x,(value-ref)[order]/scale,color=colors[key],
                               marker=marker,ms=3,lw=1.25,label=label)
        axes[i,0].set_ylabel(tag,rotation=0,ha="right",va="center",labelpad=10)
        axes[i,1].axhline(0,color="#8995a5",lw=.65,zorder=0)
        for ax in axes[i]:
            ax.set_xlim(.6,16.4)
            ax.set_xticks([1,4,8,12,16])
            ax.grid(axis="y",alpha=.16)
            if i<3:
                ax.set_xticklabels([])
    axes[0,0].set_title("Lambertian action per receiver",loc="left")
    axes[0,1].set_title("Signed residual vs. B0",loc="left")
    for a in axes[-1]:
        a.set_xlabel("Receiver patch rank by reference action")
    ll=axes[0,0].get_legend_handles_labels()
    sl=axes[0,1].get_legend_handles_labels()
    fig.legend([*ll[0],sl[0][0]],[*ll[1],sl[1][0]],loc="outside lower center",
               ncol=5,frameon=False,fontsize=8)
    fig.savefig(out/"composition.png",dpi=158)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                         "axes.spines.right":False})
    outgoing(a.root,a.out,"N5","sphere","near_contact",(0,1),((0,1),(0,1)),
             ("Surface u","Surface v"))
    outgoing(a.root,a.out,"N5","boxB","box_b",(0,1),((0,1),(0,1)),
             ("Surface u","Surface v"))
    outgoing(a.root,a.out,"E2_T1","panel","sharp_reflection",(3,2),((0,1),(0,1)),
             ("Azimuth / revolution","Patch-frame cosine"))
    footprint(a.root,a.out)
    composition(a.root,a.out)
