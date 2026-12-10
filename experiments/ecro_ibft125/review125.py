
"""Portable reviewer package from the immutable WL125 stage outputs."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from backend125 import HERE

MODES=("coarse","native","refined","fixed","ibft2","ibft4")
LEARN=("historical","native","fixed","ibft2","ibft4")
DISPLAY={"historical":"Historical CAR-16","native":"Native scalar","coarse":"Coarse scalar",
         "refined":"Refined scalar","fixed":"Fixed plane","ibft2":"IBFT2","ibft4":"IBFT4"}
PALETTE=dict(zip((*MODES,"historical"),("#aebac8","#465775","#8292aa","#7e607e","#cb6128","#087b71","#312c3b")))
LUM=np.array([.2126,.7152,.0722])
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
                     "axes.spines.right":False,"figure.facecolor":"white","text.color":"#222a36"})


def obj(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load(path):
    with np.load(path) as x:
        return {k:x[k] for k in x.files}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(fig,p,title,subtitle,top=.84):
    fig.suptitle(title,x=.025,y=.98,ha="left",fontsize=17,fontweight="bold")
    fig.text(.025,.88 if fig.get_figheight()<6 else .925,subtitle,ha="left",fontsize=9,color="#505e73")
    fig.subplots_adjust(left=.07,right=.97,top=top,bottom=.13,wspace=.3,hspace=.42)
    fig.savefig(p,dpi=155,bbox_inches="tight")
    plt.close(fig)


def optical_summary(opt):
    result={}
    for k,case in opt.items():
        roi={"S":"floor_caustic","LZ":"focal","O":"floor_near","S_edit":"floor_caustic"}[k]
        result[k]={}
        for mode,record in case["results"].items():
            first=[x["metrics"][0]["represented_response"][roi] for x in record["results"]
                   if x["metrics"][0]["represented_response"].get(roi)]
            second=[x["metrics"][1]["represented_response"]["all"] for x in record["results"]]
            exact=[x["metrics"][0]["exact_transport_after_encoding"][roi] for x in record["results"]
                    if x["metrics"][0]["exact_transport_after_encoding"].get(roi)]
            assert first and second and exact
            rd=lambda s,key:float(np.median([p[key] for p in s]))
            result[k][mode]=dict(roi=roi,first_l1=rd(first,"l1"),second_l1=rd(second,"l1"),
                  first_reference_split=rd(first,"split"),second_reference_split=rd(second,"split"),
                  exact_after_encoding_l1=rd(exact,"l1"),bytes=record["resident_bytes"],
                  apply_ms=float(np.median(record["compose_seconds"])*1000))
    return result


def physical_plot(s,out):
    names=list(s)
    fig,ax=plt.subplots(2,len(names),figsize=(13,7.5),sharey="row")
    for col,case in enumerate(names):
        for row,keys in enumerate((("exact_after_encoding_l1","first_l1"),("second_l1",))):
            a=ax[row,col]
            for i,mode in enumerate(MODES):
                p=s[case][mode]
                a.bar(i,p[keys[-1]],color=PALETTE[mode],width=.73)
                if row==0:
                    a.plot(i,p[keys[0]],"o",color="#171e27",markersize=3)
            a.axhline(.05,color="#697580",lw=.8,ls=":")
            a.set_title(case+" · "+("first receiver" if row==0 else "composed"),fontsize=9)
            a.set_xticks(range(len(MODES)),MODES,rotation=28,ha="right",fontsize=8)
            a.grid(alpha=.18,axis="y")
        ax[0,col].text(.03,.97,s[case]["native"]["roi"],transform=ax[0,col].transAxes,va="top",fontsize=8)
    ax[0,0].set_ylabel("Relative L1 · focused ROI")
    ax[1,0].set_ylabel("Relative L1 · all surfaces")
    save(fig,out/"optical_stage_errors.png","Physical error before and after composition",
         "Dots use the encoded field with independent exact transport · bars include receiving projection · dotted 0.05 screen",.85)


def optical_images(p,out,key):
    z=load(p/f"{key}_views.npz")
    modes=("ref","native","fixed","ibft2","ibft4")
    fig,grid=plt.subplots(2,5,figsize=(11.8,5.75))
    is_camera=z.get("VTL_ref0") is not None
    prepend="VTL_" if is_camera else ""
    for t in range(2):
        limit=np.quantile(z[prepend+"ref"+str(t)],.997)
        for j,k in enumerate(modes):
            a=grid[t,j]
            x=z[prepend+k+str(t)]
            a.imshow(np.sqrt(np.clip(x/max(limit,1e-20),0,1)),cmap="inferno",vmin=0,vmax=1)
            if t==0:
                a.set_title(DISPLAY.get(k,"Physical split mean"))
            a.set_axis_off()
            if j==0:
                a.text(-.10,.5,("First receiver","Second receiver")[t],rotation=90,
                       ha="center",va="center",transform=a.transAxes)
    save(fig,out/f"{key}_physical.png",f"{key} · {'registered VTL camera' if is_camera else 'floor irradiance'}",
         "Same exposure for all fields in each row · independent exact split reference · physical component paths",.82)


def boundaries(root,out):
    raw=root/"optical"
    a=load(raw/"boundary_S.npz")
    b=load(raw/"boundary_S_edit.npz")
    fig,ax=plt.subplots(1,3,figsize=(11.2,4.9))
    k=len(a["obj"])//16
    first=a["obj"].reshape(k,16)
    second=b["obj"].reshape(k,16)
    delta=(first!=second)|(a["obj_cut"].reshape(k,16)!=b["obj_cut"].reshape(k,16))
    for p,z,title in zip(ax,(first,second,delta),("Sphere pose T0","Sphere pose T1","Changed plane or offset")):
        p.imshow(z,interpolation="nearest",aspect="auto",cmap="tab20" if z.dtype!=bool else "Greys")
        p.set_title(title)
        p.set_xlabel("Coarse direction")
        p.set_ylabel("Object patch")
    save(fig,out/"object_boundaries.png","Geometry-conditioned boundary state",
         "Colors identify normal-dictionary indices · edit translates the sphere (9 cm, 0, −6 cm)",.81)


def occluder_map(out):
    """Visualize the analytic blocked/unblocked scene on one angular slice."""
    import torch
    from contracts125 import shadow
    from state125 import decode,fit_boundary,moment,reconstruct,stencil

    rng=torch.Generator().manual_seed(1255520)
    q=torch.rand((32768,4),generator=rng,dtype=torch.float64)
    line=(torch.arange(160,dtype=torch.float64)+.5)/160
    v,u=torch.meshgrid(line,line,indexing="ij")
    test=torch.stack((u.flatten(),v.flatten(),torch.full((len(u.flatten()),),.42),
                      torch.full((len(v.flatten()),),.52)),1).double()
    z=torch.zeros(len(q),dtype=torch.long)
    zh=torch.zeros(len(test),dtype=torch.long)
    w=.25+.75*q[:,2]
    f,ax=plt.subplots(2,3,figsize=(8.7,6.9))
    for i,x in enumerate((0.,.19)):
        blocked=shadow(q,x)
        boundary=fit_boundary(q[None],blocked.double()[None,:,None])
        ids,a=stencil("ibft4",z,q,boundary)
        beta=decode(moment(ids,a,(~blocked).double()*w,4),moment(ids,a,w,4))
        h,b=stencil("ibft4",zh,test,boundary)
        truth=~shadow(test,x)
        pred=reconstruct(h,b,beta)
        for j,(v_,color,limits) in enumerate(((truth,"Greys_r",(0,1)),(pred,"Greys_r",(0,1)),
                                               (pred-truth.double(),"RdBu_r",(-1,1)))):
            p=ax[i,j]
            p.imshow(v_.reshape(160,160).numpy(),origin="lower",cmap=color,vmin=limits[0],vmax=limits[1])
            p.set_axis_off()
            if not i:
                p.set_title(("Exact visibility","IBFT4 visibility","Signed error")[j])
        ax[i,0].text(-.12,.5,("Original","Shifted")[i],rotation=90,ha="center",va="center",
                     transform=ax[i,0].transAxes)
    save(f,out/"controlled_occluder.png","Controlled sphere occlusion",
         "One fixed direction · exact ray-sphere visibility against one geometry-fit plane per state",.86)

def glossy_plot(root,out,glo):
    fig,ax=plt.subplots(1,2,figsize=(11,4.65),sharey=True)
    for a,key in zip(ax,glo):
        z=load(root/"glossy"/f"{key}.npz")
        q=z["local"][:,3]
        bins=np.minimum((q*12).astype(int),11)
        for mode in ("ref","native","fixed","ibft2","ibft4"):
            count=np.bincount(bins,minlength=12)
            v=np.bincount(bins,weights=z[mode]@LUM,minlength=12)
            y=np.divide(v,count,out=np.zeros(12),where=count>0)
            a.plot((np.arange(12)+.5)/12,y,marker=".",lw=1.45,color=PALETTE.get(mode,"#171e27"),
                   label=DISPLAY.get(mode,"Held physical"))
        a.set_title(key)
        a.set_xlabel("Local azimuth within the parent angular domain")
        a.set_ylabel("Mean held-panel radiance")
        a.grid(alpha=.16)
    ax[-1].legend(frameon=False,fontsize=8)
    save(fig,out/"glossy_sender_profile.png","Held sharp-panel response",
         "Original E2 panel with material-local ER labels · held rays were excluded from field fitting",.78)


def training_plot(tr,out):
    f,ax=plt.subplots(1,3,figsize=(12,4.7))
    for i,m in enumerate(("direct","receiver","event3")):
        for sd,v in tr.items():
            xx=[0,*[h["step"] for h in v["history"]]]
            for arm in v["best"]:
                yy=[v["initial"][arm][m],*[h["validation_rows"][arm][m] for h in v["history"]]]
                ax[i].plot(xx,yy,color=PALETTE[arm],ls="-" if sd=="1" else "--",label=DISPLAY[arm] if sd=="1" else None)
        ax[i].set_title(("Physical sender rays","Receiver moments","Physical event 3")[i])
        ax[i].set_ylabel("Relative held L1")
        ax[i].set_xlabel("Optimizer updates per arm")
        ax[i].grid(alpha=.15)
    ax[-1].legend(frameon=False,fontsize=7)
    save(f,out/"learned_training.png","Matched training across the transport interface",
         "Solid lines use CAR1 and dashed lines use CAR2 · conditions, initial rank and three supervision terms are shared",.79)


def images(root,out,tag):
    z=load(root/"fig_data"/f"{tag}.npz")
    modes=("reference","historical","native","ibft2","ibft4")
    fine=z["near"]
    yy,xx=np.nonzero(fine)
    cut=np.s_[max(0,yy.min()-12):yy.max()+13,max(0,xx.min()-12):xx.max()+13]
    f,a=plt.subplots(4,5,figsize=(12.65,9.5))
    lh=max(np.quantile(z["high_reference"],.995),1e-15)
    lf=max(np.quantile(z["full_reference"],.995),1e-15)
    residual={k:(z["high_"+k]-z["high_reference"])@LUM for k in modes[1:]}
    cap=max(np.quantile(np.abs(np.stack(list(residual.values()))),.985),1e-6)
    cmap=TwoSlopeNorm(vmin=-cap,vcenter=0,vmax=cap)
    bar=None
    for i,k in enumerate(modes):
        c=a[:,i]
        for p in c:
            p.set_axis_off()
        c[0].set_title(DISPLAY.get(k,"Physical split mean"))
        for p,z_,s in ((c[0],z["full_"+k],lf),(c[1],z["high_"+k],lh),(c[2],z["high_"+k][cut],lh)):
            p.imshow(np.clip(z_/s,0,1)**(1/2.2))
        if i:
            bar=c[3].imshow(residual[k][cut],norm=cmap,cmap="RdBu_r")
        else:
            c[3].imshow(fine[cut],cmap="Greys")
    for b,txt in zip(a[:,0],("LOW + HIGH","HIGH","Contact HIGH","Residual / mask")):
        b.text(-.055,.5,txt,rotation=90,ha="right",va="center",transform=b.transAxes)
    f.colorbar(bar,cax=f.add_axes([.975,.135,.012,.14]),extend="both")
    save(f,out/f"{tag}_learned.png",f"{tag} · Integrated 4,096 spp image pairs",
         "Existing CAR decoder and physical LOW · shared exposure by row and common signed HIGH residual scale",.88)


def floor_profile(root,out):
    f,ax=plt.subplots(1,3,figsize=(12,4.55))
    for a,key in zip(ax,("N5_W0","N8_W0","F4_W0")):
        z=load(root/"fig_data"/f"{key}.npz")
        q=z["r_m"][z["floor"]]
        edges=np.array([0,.04,.07,.10,.14,.18,.22,.26,.34,.44,.54])
        ii=np.digitize(q,edges)-1
        keep=(ii>=0)&(ii<len(edges)-1)
        count=np.bincount(ii[keep],minlength=len(edges)-1)
        for mode in ("reference","historical","native","ibft2","ibft4"):
            v=(z["high_"+mode][z["floor"]]@LUM)[keep]
            hit=np.bincount(ii[keep],weights=v,minlength=len(edges)-1)
            a.plot((edges[:-1]+edges[1:])*.5,np.divide(hit,count,out=np.full_like(hit,np.nan),where=count>0),
                   label=DISPLAY.get(mode,"Physical split mean"),color=PALETTE.get(mode,"#1b2029"),lw=1.5)
        a.set_title(key)
        a.set_xlabel("Floor radius (m)")
        a.set_ylabel("Mean HIGH luminance")
        a.grid(alpha=.17)
    ax[-1].legend(frameon=False,fontsize=7)
    save(f,out/"near_floor_profile.png","Spatial HIGH profiles",
         "Same registered floor masks and radius bands for each decoder",.78)


def summaries(q,run):
    rows={}
    for sd in (1,2):
        y=[r for r in q["rows"] if r["seed"]==sd]
        rows[str(sd)]={}
        for key in LEARN:
            arm=[v["arms"][key] for v in y]
            warm=run[str(sd)]["arms"][key]
            t=warm["trials"]
            stats={k:[float(p) for p in np.quantile([x[k]*1000 for x in t],[.1,.5,.9])]
                   for k in ("isolated_HIGH_lookup","warm_frame","light_to_frame","edit_to_frame")}
            mm={k:{m:int(np.median([x[k][m] for x in t])) for m in ("sampled_device_peak","torch_peak")}
                for k in ("light_memory","edit_memory")}
            checks={}
            for control in ("historical","native"):
                if key in ("historical","native"):
                    continue
                failures={}
                for r in y:
                    o,p=r["arms"][key],r["arms"][control]
                    near=all(a<=1.05*b+.002 for a,b in zip(o["near_high"]["l1"],p["near_high"]["l1"]))
                    far=all(a<=1.10*b+.002 for a,b in zip(o["opaque_high"]["l1"],p["opaque_high"]["l1"]))
                    window=o["R1L"]["failing"]<=p["R1L"]["failing"]+max(5,.05*p["R1L"]["failing"])
                    if not all((near,far,window)):
                        failures[r["view"]]=dict(near=near,opaque=far,R1L=window)
                checks[control]=failures
            rows[str(sd)][key]=dict(near_l1=float(np.median([np.mean(v["near_high"]["l1"]) for v in arm])),
                        all_gate_pass=int(sum(v["all_pass"] for v in arm)),views=len(arm),
                        r1l_failing=sum(v["R1L"]["failing"] for v in arm),checks=checks,
                        time_ms_p10_median_p90=stats,logical_bytes=warm["state"]["logical_payload_bytes"],
                        peaks=mm,edit=warm["edit"])
    return rows


def html_index(out,opt,rows):
    def tbl(title,head,rows_):
        cells=lambda v,t:"".join(f"<{t}>{escape(str(x))}</{t}>" for x in v)
        h="<tr>"+cells(head,"th")+"</tr>"
        b="".join("<tr>"+cells(r,"td")+"</tr>" for r in rows_)
        return f"<section><h2>{title}</h2><table><thead>{h}</thead><tbody>{b}</tbody></table></section>"
    ph=[]
    for k,a in opt.items():
        for arm,v in a.items():
            ph.append((k,DISPLAY[arm],f'{v["exact_after_encoding_l1"]:.3%}',f'{v["first_l1"]:.3%}',
                       f'{v["second_l1"]:.3%}',f'{v["bytes"]/2**20:.2f}'))
    qq=[]
    bb=[]
    for i,a in rows.items():
        for arm,v in a.items():
            qq.append((i,DISPLAY[arm],f'{v["near_l1"]:.3%}',v["r1l_failing"],f'{v["all_gate_pass"]}/{v["views"]}'))
            ts=[f'{v["time_ms_p10_median_p90"][k][1]:.2f}' for k in ("isolated_HIGH_lookup","warm_frame","light_to_frame","edit_to_frame")]
            bb.append((i,DISPLAY[arm],f'{v["logical_bytes"]/2**20:.2f}',*ts))
    tables=tbl("Physical component chains",("Fixture","Arm","Source + exact L1","First state L1","Composed L1","MiB"),ph)
    tables+=tbl("Integrated quality",("Seed","Arm","Near HIGH L1","R1L failures","WL115 gates"),qq)
    tables+=tbl("Synchronized execution",("Seed","Arm","State MiB","HIGH ms","Frame ms","Light update ms","Edit ms"),bb)
    names=("optical_stage_errors.png","LZ_physical.png","S_physical.png","O_physical.png","S_edit_physical.png",
           "object_boundaries.png","controlled_occluder.png","glossy_sender_profile.png","learned_training.png","N5_W0_learned.png",
           "N8_W0_learned.png","F4_W0_learned.png","near_floor_profile.png")
    figs="".join(f'<figure><img src="{k}" alt="{escape(k[:-4].replace("_"," "))}"></figure>' for k in names)
    links=" · ".join(f'<a href="{p.name}">{escape(p.stem)}</a>' for p in sorted(out.glob("*.json"))
                      if p.name!="manifest.json")
    styles="""
body{margin:0;background:#f6f8fa;color:#202936;font:15px/1.55 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:2.4rem 1.2rem}
h1{font-size:clamp(1.7rem,4.5vw,2.9rem);line-height:1.12}
h2{font-size:1.25rem;margin-top:1.75rem}
section{overflow-x:auto}
table{background:#fff;border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}
th,td{border-bottom:1px solid #d4dce9;padding:.35rem .5rem;text-align:left;font-size:.88rem}
th{background:#e7edf5}
a{color:#185d59}
figure{margin:1rem 0;background:#fff;border:1px solid #d4dce9;padding:.55rem}
img{display:block;width:100%;height:auto}
@media print{body{background:white}main{padding:0}figure{break-inside:avoid}}
"""
    html=f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>WL125 · Implicit Boundary-based Functional Transport</title><style>{styles}</style></head>
<body><main><header><h1>WL125 · Implicit Boundary-based Functional Transport</h1>
<p>LR3 experimental comparison · Local NVIDIA RTX 5080 · 16 parent angular domains</p>
<p>{links} · <a href="manifest.json">manifest</a></p></header>
<p>First and composed optical components are separate from the learned SSS evaluation. The 0.05 optical screen applies only to those isolated components. Cost rows use medians from the synchronized trials.</p>
{tables}<h2>Figures</h2>{figs}</main></body></html>
"""
    (out/"index.html").write_text(html,encoding="utf-8",newline="\n")


def package(root,out):
    out.mkdir(parents=True,exist_ok=True)
    opt={k:obj(root/"optical"/f"{k}.json") for k in ("S","LZ","O","S_edit")}
    glo={k:obj(root/"glossy"/f"{k}.json") for k in ("E2_T0","E2_T1")}
    tr={str(i):obj(root/"learn"/str(i)/"summary.json") for i in (1,2)}
    run={str(i):obj(root/f"runtime_{i}.json") for i in (1,2)}
    quality=obj(root/"quality.json")
    precision_root=root/"precision"
    dense_opt={k:obj(precision_root/"optical"/f"{k}.json") for k in ("S","LZ")
                if (precision_root/"optical"/f"{k}.json").exists()}
    c=optical_summary(opt)
    r=summaries(quality,run)
    physical_plot(c,out)
    for k in opt:
        optical_images((precision_root if k=="LZ" and k in dense_opt else root)/"optical",out,k)
    boundaries(root,out)
    occluder_map(out)
    glossy_plot(root,out,glo)
    training_plot(tr,out)
    for k in ("N5_W0","N8_W0","F4_W0"):
        images(root,out,k)
    floor_profile(root,out)
    extra={str(i):obj(root/"render"/str(i)/"N5_W0_transport.json") for i in (1,2)}
    files={"summary.json":{"optical":c,"learned_cost_quality":r},"optical.json":opt,"glossy.json":glo,
           "training.json":tr,"runtime_trials.json":run,"paired_quality.json":quality,"substitutions.json":extra,
           "contracts.json":obj(root/"contracts.json"),"native_contracts.json":obj(root/"native_contracts.json"),
           "input_manifest.json":obj(root/"input_manifest.json"),"protocol125.json":obj(HERE/"protocol125.json")}
    stage_log=[json.loads(x) for x in (root/"stages.jsonl").read_text(encoding="utf-8").splitlines()]
    checkpoints={str(p):sha(p) for p in sorted((root/"learn").glob("*/*.pt"))}
    files["provenance.json"]=dict(stage_log=stage_log,checkpoints=checkpoints,
                                   archive_root=str(root),frozen_input_record="input_manifest.json")
    fit_diagnostic=root/"precision"/"glossy"
    if all((fit_diagnostic/f"{k}.json").is_file() for k in glo):
        files["glossy_fit_diagnostic.json"]={k:obj(fit_diagnostic/f"{k}.json") for k in glo}
    learn_diag=root/"optimization_sensitivity"
    if (learn_diag/"quality.json").is_file():
        files["optimization_sensitivity.json"]={
            "training":obj(learn_diag/"learn/2/summary.json"),"quality":obj(learn_diag/"quality.json"),
            "checkpoint_sha256":{str(p):sha(p) for p in (learn_diag/"learn/2").glob("*.pt")}}
    if dense_opt:
        files["optical_quadrature_diagnostic.json"]={"detail":dense_opt,
              "summary":optical_summary(dense_opt)}
    for n,v in files.items():
        (out/n).write_text(json.dumps(v,indent=1,allow_nan=False),encoding="utf-8",newline="\n")
    html_index(out,c,r)
    (out/".gitattributes").write_text("*.json text eol=lf\n*.html text eol=lf\n.gitattributes text eol=lf\n",
                                      encoding="utf-8",newline="\n")
    (out/"manifest.json").write_text(json.dumps({p.name:sha(p) for p in sorted(out.iterdir())
            if p.name!="manifest.json" and p.is_file()},indent=1),encoding="utf-8",newline="\n")
    print("WL125 reviewer package",out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    package(a.root,a.out)
