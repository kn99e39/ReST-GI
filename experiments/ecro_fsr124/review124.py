
"""Build the WL124 reviewer packet from read-only primary evidence."""
import argparse
import hashlib
from html import escape
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

COLORS={"pc16":"#445268","car_historical":"#805f46","fsr9":"#be551a","fsr16":"#13756d","ref":"#181b20"}
NAMES={"pc16":"Matched CAR-16","car_historical":"Historical CAR-16","fsr9":"FSR9","fsr16":"FSR16","ref":"Physical"}
ARMS=("pc16","fsr9","fsr16")
MODEL_ARMS=("car_historical",*ARMS)
FIXTURES=("N5_W0","N6_W0","N7_W0","N8_W0","F4_W0")
SEQUENCE=(0,1,2,3,4,5,6,7)
LUM=np.array([.2126,.7152,.0722])

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
    "axes.spines.right":False,"axes.titleweight":"bold","axes.labelcolor":"#242a35",
    "xtick.color":"#495368","ytick.color":"#495368","figure.facecolor":"white",
    "axes.edgecolor":"#adb5c2","savefig.facecolor":"white"})


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def npz(p):
    with np.load(p) as z:
        return {k:z[k] for k in z.files}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(fig,path):
    fig.savefig(path,dpi=160,bbox_inches="tight",pad_inches=.22)
    plt.close(fig)


def caption(fig,title,description):
    fig.suptitle(title,ha="left",x=.015,y=.98,fontsize=17,fontweight="bold",color="#19202a")
    desc_y = .925 if fig.get_figheight() >= 6 else .865
    fig.text(.015,desc_y,description,ha="left",fontsize=9,color="#495368")


def tone(x,limit):
    return np.power(np.maximum(x,0)/max(limit,1e-12),1/2.2).clip(0,1)


def crop(mask,pad=12):
    yy,xx=np.where(mask)
    h,w=mask.shape
    return slice(max(0,yy.min()-pad),min(h,yy.max()+pad+1)),slice(max(0,xx.min()-pad),min(w,xx.max()+pad+1))


def profile(a,x,mask,edges):
    q=np.digitize(x[mask],edges)-1
    s=np.bincount(q,weights=(a[mask]@LUM),minlength=len(edges))[:len(edges)-1]
    n=np.bincount(q,minlength=len(edges))[:len(edges)-1]
    return np.divide(s,n,out=np.full(len(n),np.nan),where=n>0)


def comparison(data,tag,out):
    fig,axes=plt.subplots(4,5,figsize=(12.8,10.3),layout="none")
    crop_box=crop(data["near"])
    cols=("ref",*MODEL_ARMS)
    limH=np.quantile(data["high_reference"],.995)
    limF=np.quantile(data["full_reference"],.995)
    common=np.concatenate([np.abs((data["high_"+k]-data["high_reference"])@LUM).ravel()
                           for k in MODEL_ARMS])
    residual=max(np.quantile(common,.985),1e-6)
    norm=TwoSlopeNorm(vmin=-residual,vcenter=0,vmax=residual)
    cb=None
    for i,k in enumerate(cols):
        key=k if k!="ref" else "reference"
        h,f=data["high_"+key],data["full_"+key]
        for ax in axes[:,i]:
            ax.set_axis_off()
        axes[0,i].set_title(NAMES[k],fontsize=10)
        axes[0,i].imshow(tone(f,limF))
        axes[1,i].imshow(tone(h,limH))
        axes[2,i].imshow(tone(h[crop_box],limH))
        if k!="ref":
            cb=axes[3,i].imshow(((h-data["high_reference"])@LUM)[crop_box],
                                     cmap="RdBu_r",norm=norm)
        else:
            axes[3,i].imshow(data["near"][crop_box],cmap="Greys",vmin=0,vmax=1)
    for i,txt in enumerate(("LOW + HIGH","HIGH","Near crop · HIGH","Signed residual / mask")):
        axes[i,0].text(-.035,.5,txt,rotation=90,va="center",ha="right",color="#495368",fontsize=10,
                       transform=axes[i,0].transAxes)
    fig.subplots_adjust(left=.07,right=.94,top=.88,bottom=.055,wspace=.05,hspace=.13)
    bar=fig.colorbar(cb,cax=fig.add_axes([.948,.07,.012,.14]),extend="both")
    bar.set_label("Luminance",fontsize=8)
    caption(fig,f"{tag} · Paired physical and learned images",
            "Seed 1 · 4096 spp × two streams · one display exposure per row · a common signed HIGH residual scale")
    save(fig,out/f"{tag}_comparison.png")
    return dict(display_high=float(limH),display_full=float(limF),signed_residual_limit=float(residual),
                crop=[int(x) for box in crop_box for x in (box.start,box.stop)])


def profile_fig(examples,out):
    fig,ax=plt.subplots(2,2,figsize=(10,7))
    edges=np.array([0,.04,.07,.10,.14,.18,.22,.26,.30,.35,.40,.50])
    r=(edges[:-1]+edges[1:])*.5
    for ((tag,z),a) in zip(examples.items(),ax.flatten()):
        for k in ("ref",*MODEL_ARMS):
            m=z["high_reference" if k=="ref" else f"high_{k}"]
            a.plot(r,profile(m,z["r_m"],z["floor"],edges),label=NAMES[k],color=COLORS[k],lw=1.5,
                   ls="--" if k=="car_historical" else "-",marker=".",markersize=4)
        a.set_title(tag)
        a.set_xlabel("Floor radius from sphere centre (m)")
        a.set_ylabel("Mean HIGH luminance")
        a.grid(alpha=.15)
    handles,labels=ax.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=5,loc="lower center",fontsize=8,frameon=False)
    caption(fig,"Spatial response around the sphere",
            "Common radial bins from the archived g-buffer · averages include the same floor pixels for every arm")
    fig.subplots_adjust(left=.1,right=.96,top=.86,bottom=.13,wspace=.32,hspace=.46)
    save(fig,out/"near_floor_profiles.png")


def components(data,out):
    fig,axes=plt.subplots(3,4,figsize=(11,7.3))
    box=crop(data["near"])
    for i,kind in enumerate(("single","global","high")):
        gt=data[f"{kind}_reference"]
        lim=np.quantile(gt[box],.99)
        for j,k in enumerate(("ref",*ARMS)):
            key="reference" if k=="ref" else k
            a=axes[i,j]
            a.imshow(tone(data[f"{kind}_{key}"][box],lim))
            a.set_axis_off()
            if not i:
                a.set_title(NAMES[k],fontsize=10)
        axes[i,0].text(-.10,.5,{"single":"Camera event 3","global":"Events 4–24","high":"Combined HIGH"}[kind],
            transform=axes[i,0].transAxes,va="center",ha="right",rotation=90,color="#495368")
    caption(fig,"N5 W0 · HIGH transport ownership",
            "Independent paired depth-3 split · reference physical event ranges and matched learned outputs")
    fig.subplots_adjust(left=.11,right=.98,top=.86,bottom=.035,wspace=.04,hspace=.12)
    save(fig,out/"own_components_near.png")


def training_plot(trains,out):
    fig,ax=plt.subplots(1,2,figsize=(11,4.75))
    for seed,t in trains.items():
        steps=[h["step"] for h in t["hist"]]
        for arm in ARMS:
            for a,d,type_ in zip(ax,("train_loss","validation"),("OWN loss","Held relative HIGH L1")):
                yy=[h[d][arm] if d=="train_loss" else h[d][arm]["rel_l1"] for h in t["hist"]]
                a.plot(steps,yy,label=f"{NAMES[arm]} · CAR{seed}",color=COLORS[arm],
                       marker=".",linestyle="-" if seed==1 else "--",linewidth=1.7)
                a.set_ylabel(type_)
                a.set_xlabel("Optimizer steps per arm")
                a.grid(alpha=.15)
    ax[0].set_yscale("log")
    h,l=ax[0].get_legend_handles_labels()
    fig.legend(h,l,loc="lower center",ncol=3,frameon=False,fontsize=8)
    caption(fig,"Matched training and independent validation",
            "Frozen backbone, common target coordinates and optimizer exposure · checkpoint chosen on validation")
    fig.subplots_adjust(left=.09,right=.97,top=.80,bottom=.25,wspace=.27)
    save(fig,out/"training_curves.png")


def runtime(b,o):
    f,ax=plt.subplots(1,2,figsize=(11.5,4.8))
    kinds=("lookup","frames","light_updates","geometry_edits")
    labels=("HIGH lookup","Frame","Light update","Geometry edit")
    data={}
    for si,(seed,s) in enumerate(b.items()):
        data[seed]={}
        for j,arm in enumerate(ARMS):
            a=s["arms"][arm]
            times={}
            for k in kinds:
                u=a[k]
                u=[x["total"] for x in u] if k.endswith(("updates","edits")) else u
                times[k]=[float(x) for x in np.quantile(np.array(u)*1000,[.1,.5,.9])]
            data[seed][arm]={"state":a["state"],"timing_ms_q10_p50_q90":times,
                "peak":{k:{v:int(np.median([r["memory"][v] for r in a[k]]))
                    for v in ("sampled_device_peak","torch_peak")} for k in kinds[-2:]}}
            x=np.arange(len(kinds))+j*.24-.24
            m=np.array([times[k] for k in kinds])
            ax[si].bar(x,m[:,1],.22,yerr=np.stack((m[:,1]-m[:,0],m[:,2]-m[:,1])),
                       label=NAMES[arm],color=COLORS[arm],alpha=.9,capsize=2)
        ax[si].set_yscale("log")
        ax[si].set_xticks(range(len(kinds)),labels,fontsize=8)
        ax[si].set_title(f"Frozen CAR seed {seed}")
        ax[si].set_ylabel("Milliseconds (log scale)")
        ax[si].grid(alpha=.15,axis="y")
    h,l=ax[0].get_legend_handles_labels()
    f.legend(h,l,loc="lower center",ncol=3,frameon=False,fontsize=9)
    caption(f,"Synchronized execution on the RTX 5080",
            "Matched single-arm workloads · medians and 10th–90th percentiles · frame is 256² / 64 spp")
    f.subplots_adjust(left=.085,right=.98,top=.78,bottom=.18,wspace=.25)
    save(f,o/"runtime.png")
    return data


def points(root,rows,out):
    tags=list(rows)
    f,ax=plt.subplots(1,len(rows),figsize=(12,4.6))
    for a,tag in zip(ax,tags):
        d=npz(root/"oracle"/f"oracle_profile_{tag}.npz")
        x=d["position"]
        labels=("ref","pc16","fsr9","fsr16")
        for k in labels:
            a.scatter(x[:,0],d[k],s=9,alpha=.45,color=COLORS[k],label=NAMES[k])
        a.set_title(tag)
        a.set_xlabel("Local x")
        a.grid(alpha=.15)
    ax[0].set_ylabel("Projected HIGH luminance")
    h,l=ax[0].get_legend_handles_labels()
    f.legend(h,l,ncol=4,loc="lower center",frameon=False,fontsize=8)
    caption(f,"Physical HIGH at independent positions",
            "Highest-energy measured domain/bin in each fixture · all y strata appear in the point cloud")
    f.subplots_adjust(left=.085,right=.98,top=.79,bottom=.22,wspace=.39)
    save(f,out/"independent_physical_points.png")


def quality_plot(quality,out):
    f,a=plt.subplots(2,1,figsize=(11,7))
    for seed,val in enumerate(a,1):
        rows=[r for r in quality["rows"] if r["seed"]==seed and "_W0" in r["tag"]]
        tags=[r["tag"].replace("SEQ_E_fresh_","Edit ").replace("_W0","") for r in rows]
        for k in MODEL_ARMS:
            yy=[np.mean(r["arms"][k]["near_HIGH"]["rel_l1"]) for r in rows]
            val.plot(range(len(tags)),yy,label=NAMES[k],color=COLORS[k],marker="o",lw=1.5,ms=3)
        val.set_xticks(range(len(tags)),tags,rotation=22,ha="right",fontsize=8)
        val.set_ylabel("Near HIGH relative L1")
        val.set_title(f"Frozen CAR seed {seed}",loc="right",fontsize=10)
        val.grid(alpha=.15)
    h,l=a[0].get_legend_handles_labels()
    f.legend(h,l,loc="lower center",ncol=4,frameon=False,fontsize=9)
    caption(f,"Near-contact HIGH error over fixtures and edits",
            "Original paired physical reference · omission of LOW keeps HIGH differences visible")
    f.subplots_adjust(left=.09,right=.98,top=.85,bottom=.13,hspace=.55)
    save(f,out/"near_high_all_states.png")


def verdict(root,env,oracles,quality,runtimes):
    result={}
    for arm in ("fsr9","fsr16"):
        oracle=[]
        for tag,r in oracles.items():
            ref,o=r["summary"]["pc16"],r["summary"][arm]
            oracle.append(dict(tag=tag,
               precision_resolved=ref["signed_sq_ratio"]>0,
               signed_sq_improvement=ref["signed_sq_ratio"]-o["signed_sq_ratio"],
               l1_ratio=o["sample_relative_l1"]/max(ref["sample_relative_l1"],1e-18),
               criterion=o["sample_relative_l1"]<=1.05*ref["sample_relative_l1"]+.002 and
                   abs(o["flux_ratio"]-1)<=abs(ref["flux_ratio"]-1)+.02 and r["held_energy_supported"]>=.99))
        learned={}
        for seed in (1,2):
            rows=[r for r in quality["rows"] if r["seed"]==seed]
            z=[r["arms"][arm] for r in rows]
            match={k:[] for k in z[0]["matched_noninferior"]}
            for r,y in zip(rows,z):
                for k,v in y["matched_noninferior"].items():
                    if not v and (r["contact_valid"] or k not in ("near_high","window")):
                        match[k].append(r["tag"])
            learned[seed]=dict(near_high_delta=[float(np.mean(r["arms"][arm]["near_HIGH"]["rel_l1"])-
                                                   np.mean(r["arms"]["pc16"]["near_HIGH"]["rel_l1"])) for r in rows],
                    noninferiority_failures=match,contact_valid=sum(r["contact_valid"] for r in rows),
                    absolute_pass=sum(y["all_pass"] and r["contact_valid"] for r,y in zip(rows,z)),
                    maximum_LOW_pair_error=max(r["low_pairing_rel_l1"] for r in rows))
        costs={}
        for seed,b in runtimes.items():
            c,a=b["pc16"],b[arm]
            t={k:a["timing_ms_q10_p50_q90"][k][1]/c["timing_ms_q10_p50_q90"][k][1]
                 for k in a["timing_ms_q10_p50_q90"]}
            costs[seed]=dict(time_ratio=t,readout_bytes_ratio=a["state"]["readout_representation_bytes"]/
                      c["state"]["readout_representation_bytes"],
                      transport_payload_ratio=a["state"]["transport_payload_lower_bound_bytes"]/
                      c["state"]["transport_payload_lower_bound_bytes"],peak_ratios={
                      k:{t:x/c["peak"][k][t] for t,x in st.items()} for k,st in a["peak"].items()})
        result[arm]=dict(oracle=oracle,learned=learned,cost=costs)
    return result


def index(out,env,oracles,trains,perf,quality,result):
    def row(*values):
        return "<tr>"+"".join(f"<td>{escape(str(x))}</td>" for x in values)+"</tr>"

    def table(title,head,rows):
        headers="".join(f"<th scope='col'>{escape(h)}</th>" for h in head)
        return f"<section><h2>{title}</h2><table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table></section>"

    parts=[]
    rows=[]
    for k,o in oracles.items():
        for a in ARMS:
            v=o["summary"][a]
            rows.append(row(k,NAMES[a],f'{v["sample_relative_l1"]:.3%}',f'{v["signed_sq_ratio"]:+.6g}',
                            f'{v["ref_noise"]:.3%}',f'{v["flux_ratio"]-1:+.2%}'))
    parts.append(table("Independent spatial probes",("Fixture","Decoder","Held relative L1","Signed cross MSE / energy",
                                        "Reference split noise","Flux bias"),rows))
    rows=[]
    for seed,t in trains.items():
        for arm in ARMS:
            rows.append(row(seed,NAMES[arm],t["parameters"][arm],t["trained_steps"],f'{t["best"][arm]:.3%}',
                       f'{t["training_seconds"]:.1f}',f'{t["max_allocated_mib"]:.1f}'))
    parts.append(table("Matched training",("Seed","Decoder","Parameters","Steps","Best held L1","Train seconds",
                                          "Peak Torch MiB"),rows))
    rows=[]
    for seed,b in perf.items():
        for arm in ARMS:
            d=b[arm]
            t=d["timing_ms_q10_p50_q90"]
            z=d["state"]
            rows.append(row(seed,NAMES[arm],f'{z["contracted_bytes"]/2**20:.2f}',
                f'{z["readout_representation_bytes"]/2**20:.2f}',f'{z["transport_payload_lower_bound_bytes"]/2**20:.2f}',
                *(f'{t[k][1]:.3f}' for k in ("lookup","frames","light_updates","geometry_edits"))))
    parts.append(table("Execution on RTX 5080",("Seed","Decoder","Active RGB MiB","Readout MiB","State payload MiB",
                                            "Lookup ms","Frame ms","Light update ms","Geometry edit ms"),rows))
    rows=[]
    for seed in (1,2):
        rr=[r for r in quality["rows"] if r["seed"]==seed]
        for arm in MODEL_ARMS:
            e=quality["counts"][str(seed)]["ALL"][arm]
            n=[np.mean(x["arms"][arm]["near_HIGH"]["rel_l1"]) for x in rr]
            a=str(e["all_pass"])+"/"+str(e["n"])
            rows.append(row(seed,NAMES[arm],f"{np.median(n):.3%}",e["R1L_failing_total"],a))
    parts.append(table("Integrated paired image quality",("Seed","Decoder","Median near HIGH L1",
                         "R1L failing windows","All historical gates / valid views"),rows))
    include=("training_curves.png","near_high_all_states.png","runtime.png",
             "near_floor_profiles.png","own_components_near.png","independent_physical_points.png")
    images=[*include,*sorted(p.name for p in out.glob("*_comparison.png"))]
    figures="".join(f'<figure><img src="{name}" alt="{escape(name.removesuffix(".png").replace("_"," "))}"></figure>'
                    for name in images)
    downloads=" · ".join(f'<a href="{k.name}">{escape(k.stem.replace("_"," "))}</a>'
                          for k in sorted(out.glob("*.json")) if k.name!="manifest.json")
    styles="""body{margin:0;background:#f6f8fa;color:#19202a;font:15px/1.55 system-ui,sans-serif}
main{max-width:1150px;margin:auto;padding:2.5rem 1.25rem}
header{padding:0 0 1.25rem;border-bottom:1px solid #b4bcc9}
h1{font-size:clamp(1.8rem,4.6vw,3rem);line-height:1.11;margin:0 0 .75rem}
h2{font-size:1.3rem;margin-top:1.8rem}
table{border-collapse:collapse;background:#fff;font-variant-numeric:tabular-nums;width:100%;font-size:.87rem}
th,td{text-align:left;padding:.4rem .58rem;border-bottom:1px solid #d9dfeb}
th{background:#e9eff5}
figure{margin:1rem 0;padding:.5rem;background:white;border:1px solid #d9dfeb}
img{width:100%;height:auto;display:block}
section{overflow-x:auto}
a{color:#205d61}
@media print {body{background:white}main{padding:0}figure{break-inside:avoid}}"""
    prose=("<p>Historical physical images use the original regions and 3% gate. "
           "Relative HIGH error, signed cross-error, and absolute gates answer separate questions. "
           "A negative signed cross-error indicates limited precision at the tested sample budget. "
           "Execution state payload is an itemized lower bound with driver and allocator peaks in the trial data.</p>")
    path=out/"index.html"
    path.write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>WL124 · Functional Spatial Refinement</title><style>{styles}</style></head><body><main>
<header><h1>WL124 · Functional Spatial Refinement</h1>
<p>Protocol {escape(env["protocol"])} · primary freeze <code>{escape(env["commit"][:12])}</code> · RTX 5080</p>
<p>{downloads} · <a href="manifest.json">manifest</a></p></header>
{prose}{''.join(parts)}<h2>Figures</h2>{figures}
</main></body></html>
""",encoding="utf-8",newline="\n")

def portable(data):
    if isinstance(data, dict):
        return {k:portable(v) for k,v in data.items()}
    if isinstance(data, (list,tuple)):
        return [portable(v) for v in data]
    if isinstance(data, float) and not np.isfinite(data):
        return None
    return data

def package(primary,stage_a,out):
    out.mkdir(parents=True,exist_ok=True)
    env=load(primary/"environment.json")
    quality=load(primary/"quality_historical.json")
    oracles={k.stem.removeprefix("oracle_"):load(k) for k in sorted((primary/"oracle").glob("oracle_*.json"))}
    train={seed:load(primary/"training"/str(seed)/"summary.json") for seed in (1,2)}
    bench={seed:load(primary/f"bench_{seed}.json") for seed in (1,2)}
    scene={}
    for k in FIXTURES:
        src=primary/"image_arrays"/f"{k}_seed1.npz"
        if src.exists():
            scene[k]=npz(src)
    display={k:comparison(z,k,out) for k,z in scene.items()}
    profile_fig({k:z for k,z in scene.items() if k.startswith("N")},out)
    components(scene["N5_W0"],out)
    training_plot(train,out)
    runtime_summary=runtime(bench,out)
    points(primary,oracles,out)
    quality_plot(quality,out)
    stage_d=Path(next(p for p in env["inputs"] if "/refs/ref_N5_W0_0.npz" in p.replace("\\","/"))).parent.parent/"stageD"
    evidence_archive_paths=[stage_d/f"stream_{tag}_{j}.npz" for tag in env["views"] for j in range(2)]
    supplemental=dict(archived_learned_streams={str(p):digest(p) for p in evidence_archive_paths},
                      analysis_head=subprocess.check_output(
                          ["git","rev-parse","HEAD"],cwd=Path(__file__).parent,text=True).strip())
    result=verdict(primary,env,oracles,quality,runtime_summary)
    evidence={"qualified_training_and_render_binary":{"commit":env["commit"],"protocol":env["protocol"],
            "protocol_sha256":env["protocol_sha256"]},"decisions":result,
            "contrasts":quality["counts"],"display":display,"supplemental_provenance":supplemental}
    files={"summary.json":evidence,"runtime.json":runtime_summary,"environment.json":env,
           "paired_quality.json":quality,
           "execution_trials.json":bench,
           "preblend_contracts.json":load((primary/"contracts_preblend.json")
                                           if (primary/"contracts_preblend.json").exists() else (primary/"contracts.json")),
           "decoded_source_contracts.json":load((primary/"contracts_source.json")
                                                if (primary/"contracts_source.json").exists() else (primary/"contracts.json")),
           "same_coordinate_audit.json":load(primary/"same_coordinate_audit.json"),
           "physical.json":oracles,"training.json":train,"contracts.json":load(primary/"contracts.json"),
           "stageA.json":load(stage_a)}
    for k,content in files.items():
        (out/k).write_text(json.dumps(portable(content),indent=1,allow_nan=False),encoding="utf-8",newline="\n")
    index(out,env,oracles,train,runtime_summary,quality,result)
    (out/".gitattributes").write_text("*.json text eol=lf\n*.html text eol=lf\n.gitattributes text eol=lf\n",
                                     encoding="utf-8",newline="\n")
    (out/"manifest.json").write_text(json.dumps({p.name:digest(p) for p in sorted(out.iterdir())
         if p.is_file() and p.name!="manifest.json"},indent=1),encoding="utf-8",newline="\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("primary",type=Path)
    p.add_argument("stage_a",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    package(a.primary,a.stage_a,a.out)
