"""Build the review package from frozen numerical and image evidence."""
import argparse
import html
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS=("historical","rank16","B4","B7","smooth7")
LUMA=np.array([.2126,.7152,.0722])


def obj(path):
    return json.loads(path.read_text(encoding="utf-8"))


def get(path):
    with np.load(path) as x:
        return dict(x)


def save(fig,path):
    fig.savefig(path,dpi=145,bbox_inches="tight",facecolor="white",pad_inches=.12)
    plt.close(fig)


def matrix_viz(root,out):
    d=get(root/"plots"/"matrices.npz")
    fig,axes=plt.subplots(2,4,figsize=(10.7,5.9),layout="constrained")
    for row,work in zip(axes,("sss","er")):
        ref=d[work+"_native"]@LUMA
        vmax=np.percentile(ref,99.3)
        for col,k in zip(row,("native","B4","B7","rank14")):
            plot=col.imshow(d[work+"_"+k]@LUMA,cmap="magma",vmin=0,vmax=vmax)
            col.set_title(work.upper()+" "+k)
            col.set_xticks([0,31,63])
            col.set_yticks([0,31,63])
        fig.colorbar(plot,ax=row,shrink=.78,label="directional response")
    fig.supxlabel("Original incoming address")
    fig.supylabel("Original outgoing address")
    save(fig,out/"native_matrices.png")

    z=get(root/"plots"/"er_matrices.npz")
    ref=z["ref"]
    # Independent choice from the qualified reference, highest peak/mean.
    mat=int((ref.max((1,2,3))/ref.mean((1,2,3))).argmax())
    original=ref[mat]@LUMA
    i=int(np.argmax(original.max(0)))
    q=np.unravel_index(original.argmax(),original.shape)[0]
    slot=lambda g,v:int(np.where(g==v)[0][0])
    mapping=np.array([16*(2*r+a)+2*t+b for r in range(2) for t in range(8) for a in range(2) for b in range(2)])
    oi,ii=slot(mapping,q)//4,slot(mapping,i)//4
    outs,ins=mapping[oi*4:(oi+1)*4],mapping[ii*4:(ii+1)*4]
    fig=plt.figure(figsize=(10.7,6.1),layout="constrained")
    gs=fig.add_gridspec(2,4,height_ratios=(1.1,1))
    for j,k in enumerate(("ref","B4","B7","smooth7")):
        ax=fig.add_subplot(gs[0,j])
        a=z[k][mat][np.ix_(outs,ins)]@LUMA
        im=ax.imshow(a,vmin=0,vmax=original.max(),cmap="magma")
        ax.set_title(k)
        ax.set_xticks(range(4),ins)
        ax.set_yticks(range(4),outs)
        for r,c in np.ndindex(a.shape):
            ax.text(c,r,f"{a[r,c]:.2f}",ha="center",va="center",fontsize=7,color="#152939" if a[r,c]>.58*original.max() else "white")
        if j==3:
            fig.colorbar(im,ax=ax,shrink=.72)
    ax=fig.add_subplot(gs[1,:])
    x=np.arange(64)
    ax.fill_between(x,z["half0"][mat,:,i]@LUMA,z["half1"][mat,:,i]@LUMA,color=".82",label="independent reference halves")
    for k,color in zip(("ref","rank14","B4","B7","smooth7"),("black","#4569A1","#E59C32","#B74363","#669451")):
        ax.plot(x,z[k][mat,:,i]@LUMA,label=k,color=color,lw=1.6)
    check=obj(root/"peak_precision.json")["material"].get(str(mat))
    if check and check["input"]==i:
        high_precision=np.asarray(check["independent"])@LUMA
        ax.errorbar(check["output"],high_precision.mean(),
                    yerr=np.ptp(high_precision)/2,fmt="o",color="#258395",ms=6,
                    label="65,536-draw halves at the selected cell")
    ax.set(xlabel="Native outgoing address, one-hot incident address "+str(i),ylabel="Directional response",
           title=f"ER material {mat} • sharpest measured response in the material bank")
    ax.legend(ncol=3,fontsize=8)
    save(fig,out/"physical_blocks.png")


def source_viz(root,out):
    d=get(root/"plots"/"source_alias.npz")
    fig,axes=plt.subplots(1,2,figsize=(10.6,3.25),layout="constrained")
    for i,ax in zip((1,2),axes):
        for j,color in zip((0,1),("#3878a4","#b64965")):
            mean=d["response"][j,i]@LUMA
            a=d["half0"][j,i]@LUMA
            b=d["half1"][j,i]@LUMA
            ax.fill_between(np.arange(64),a,b,color=color,alpha=.19)
            ax.plot(mean,color=color,label=f"Azimuth fraction {(.10,.90)[j]:.2f}")
        ax.set(title=f"ER material {i} • one-hot input address 35",xlabel="Original outgoing address",
               ylabel="Planar return, unit irradiance")
        ax.legend(fontsize=8)
    save(fig,out/"source_alias.png")

def training_viz(root,out):
    fig,axes=plt.subplots(2,2,figsize=(10.7,5.8),layout="constrained")
    for row,w in zip(axes,("sss","er")):
        for ax,i in zip(row,(1,2)):
            data=obj(root/"training"/w/str(i)/"curves.json")
            x=data["traces"]
            for k in ARMS:
                ax.plot([j["step"] for j in x],[j["held"][k]["pooled"] for j in x],label=k,lw=1.8)
            ax.grid(alpha=.22)
            ax.set(title=f"{w.upper()} • checkpoint {i}",xlabel="Matched optimizer steps",ylabel="Held action relative L1")
    axes[0,1].legend(fontsize=8,ncol=2)
    save(fig,out/"training.png")


def communicate_viz(root,out):
    fig,axes=plt.subplots(2,2,figsize=(10.6,5.65),layout="constrained")
    for row,tag in zip(axes,("N5_W0","E2_T1")):
        d=get(root/"plots"/f"{tag}_1_communication.npz")
        a=d["reference"].mean(0)@LUMA
        pe=np.argsort(a)
        ix=pe[np.linspace(0,len(pe)-1,180,dtype=int)]
        for k in ("reference","historical","rank16","B4","B7"):
            v=d[k].mean(0) if k=="reference" else d[k]
            row[0].plot(v[ix]@LUMA,label=k,alpha=.8,lw=1.15)
        ref=d["receiver_reference"].mean(0).sum((0,2))
        for k in ("historical","rank16","B4","B7"):
            row[1].plot(np.arange(64),d["receiver_"+k].sum((0,2)),label=k,alpha=.8,lw=1.5)
        row[1].plot(np.arange(64),ref,label="reference",color="black",lw=2,alpha=.68)
        row[0].set(title=tag+" • pinned stress rays",xlabel="Rays ranked by reference",ylabel="Outgoing luminance")
        row[1].set(title=tag+" • all original E1 addresses",xlabel="Receiver angular address",
                   ylabel="Receiver energy proxy (RGB sum)")
    axes[0,0].legend(fontsize=7,ncol=2)
    save(fig,out/"communication.png")


def render_viz(root,out,tag):
    d=get(root/"plots"/f"{tag}_image.npz")
    fig,axes=plt.subplots(4,4,figsize=(9.5,8.3),layout="constrained",gridspec_kw={"hspace":.033})
    order=("ref","historical","rank16","B7")
    mask=d["near"]
    yy,xx=np.where(mask)
    pad=8
    cy,cx=(slice(max(0,min(a)-pad),min(n,max(a)+pad+1)) for a,n in zip((yy,xx),mask.shape))
    vmax=max(np.percentile(d["high_ref"]@LUMA,99.4),1e-8)
    full=max(np.percentile(d["full_ref"]@LUMA,98.5),1e-8)
    delta=max(np.percentile(np.abs((d["high_historical"]-d["high_ref"])@LUMA),98.5),1e-8)
    tonemap=lambda x,b:np.clip(x/b,0,1)**(1/2.2)
    for col,k in enumerate(order):
        h,f=d["high_"+k],d["full_"+k]
        axes[0,col].imshow(tonemap(h,vmax))
        axes[1,col].imshow(tonemap(f,full))
        res=(h-d["high_ref"])@LUMA
        im=axes[2,col].imshow(res,cmap="coolwarm",vmin=-delta,vmax=delta)
        axes[3,col].imshow(tonemap(h[cy,cx],vmax))
        axes[0,col].set_title(k)
        for ax in axes[:,col]:
            ax.set_xticks([])
            ax.set_yticks([])
    for ax,name in zip(axes[:,0],("HIGH","LOW + HIGH","HIGH residual","HIGH ROI")):
        ax.set_ylabel(name,fontsize=10)
    fig.colorbar(im,ax=axes[2,:],shrink=.8,location="bottom",aspect=33,label="Prediction minus reference, linear luminance")
    save(fig,out/f"{tag}.png")


def components_viz(root,out):
    d=get(root/"plots"/"N5_W0_image.npz")
    fig,axes=plt.subplots(2,3,figsize=(9.5,5.5),layout="constrained")
    for row,keys in zip(axes,(("event3_ref","event3_historical","event3_B7"),("global_ref","global_high","high_physical_sender"))):
        scale=np.percentile(d[keys[0]]@LUMA,99.5)
        for i,(k,ax) in enumerate(zip(keys,row)):
            vmax=np.percentile(d["high_ref"]@LUMA,99.5) if k=="high_physical_sender" else scale
            ax.imshow(np.clip(d[k]/max(vmax,1e-8),0,1)**(1/2.2))
            ax.set_title(k.replace("_"," "))
            ax.set_xticks([])
            ax.set_yticks([])
    save(fig,out/"event3_and_tail.png")


def md_table(headers,rows):
    h="".join(f"<th>{html.escape(str(x))}</th>" for x in headers)
    d="".join("<tr>"+"".join(f"<td>{html.escape(str(x))}</td>" for x in row)+"</tr>" for row in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{d}</tbody></table>"


def summary(root):
    nc=obj(root/"native_capacity.json")
    er=obj(root/"er_capacity.json")
    ss={k:obj(root/"physical"/f"sss_{k}_fit.json")["scores"] for k in ("N5","N7")}
    q=obj(root/"sss_quality.json")
    g={i:obj(root/f"er_quality_{i}.json") for i in (1,2)}
    d={k:obj(root/"diagnostic"/f"{k}.json") for k in ("N5_W0_1","N5_W0_2","E2_T0_1","E2_T0_2","E2_T1_1","E2_T1_2")}
    r={i:obj(root/f"runtime_{i}.json")["arms"] for i in (1,2)}
    fit_modes=("rank8","rank14","B4","B7","smooth7")
    average=lambda x:float(np.mean(list(x)))
    data={
        "compression":{w:{k:dict(frobenius=average(c["matrix"][k]["frobenius"] for t,c in nc.items() if t.startswith(w)),
            action=np.mean([c["matrix"][k]["action_l1"] for t,c in nc.items() if t.startswith(w)],axis=0).tolist())
            for k in fit_modes} for w in ("sss","er")},
        "matrix_ER":{j:{k:dict(frob=n["frobenius"],onehot=n["one_hot_relative_median"],peak=n["angular_peak_absolute_match_fraction"],
                    active=n["action_l1"],integrated=n["integrated_response_l1"]) for k,n in arms.items()}
                    for j,arms in er.items()},
        "physical_SSS":ss,
        "learned":{w:{i:obj(root/"training"/w/str(i)/"curves.json")["best"] for i in (1,2)} for w in ("sss","er")},
        "communication":{tag:{k:dict(Bq=average(x["ray_l1"]),Bq_stress=average(x["stress_ray_l1"]),
                             E1=average(x["receiver_l1"]),activation=average(x["activation_l1"]))
                             for k,x in group["cases"].items() if k!="split"} for tag,group in d.items()},
        "communication_split":{tag:group["cases"]["split"] for tag,group in d.items()},
        "images_sss":{k:dict(
            views=sum(k in row["arms"] for row in q),
            all_pass=sum(row["arms"].get(k,{}).get("all_pass",False) for row in q),
            R1L_windows=sum(row["arms"][k]["R1L"]["failing"] for row in q if k in row["arms"] and row["contact_valid"]),
            high_near=average(average(row["arms"][k]["near_high"]["l1"]) for row in q if k in row["arms"]),
            high_opaque=average(average(row["arms"][k]["opaque_high"]["l1"]) for row in q if k in row["arms"]),
            full=average(average(row["arms"][k]["full"]["l1"]) for row in q if k in row["arms"]))
            for k in (*ARMS,"physical_sender")},
        "sss_event_split":[dict(seed=x["seed"],split=x["split"],low_pair=x["low_pairing_rel_l1"]) for x in q if "split" in x],
        "images_ER":{k:{tag:{str(i):dict(high=average(g[i][tag][k]["C"]["high"]["l1"]),
                   full=average(g[i][tag][k]["frame"]["full"]["l1"])) for i in (1,2)} for tag in ("E2_T0","E2_T1")}
                   for k in (*ARMS,"physical_sender")},
        "runtime":{i:{k:dict(state=x["storage"]["logical_payload_bytes"],operator=x["storage"]["isolated_operator_bytes"],
                         apply_ms=x["light"]["operator_apply"]["median_s"]*1000,
                         light_ms=x["light"]["light_update_to_frame"]["median_s"]*1000,
                         edit_ms=x["edit"]["geometry_edit_to_frame"]["median_s"]*1000,
                         peak_MiB=max(v["torch_peak"] for v in x["runs"])/2**20,
                         dense_expand_ms=x["dense_control"]["dense_expansion"]["median_s"]*1000 if x["dense_control"] else None)
                         for k,x in values.items()} for i,values in r.items()}
    }
    return data


def index(root,out,s):
    fmt=lambda x:f"{100*x:.2f}%"
    ms=lambda x:f"{x:.2f}"
    b=lambda x:f"{x/2**20:.2f}"
    comp=md_table(("Workload","Method","Matrix relative L2","Actual source L1","Independent light L1","One-hot L1"),
        [(tag,k,fmt(x["frobenius"]),fmt(x["action"][0]),fmt(x["action"][1]),fmt(x["action"][2]))
         for tag,p in s["compression"].items() for k,x in p.items()])
    fit=md_table(("Case","Method","Held SSS L1","Held opaque L1"),
        [(tag,k,fmt(x["sss"]["held"]),fmt(x["opaque"]["held"])) for tag,p in s["physical_SSS"].items() for k,x in p.items()])
    c=md_table(("Fixture / seed","Method","All Bq rays","Stress Bq rays","E1","Receiver activation"),
        [(tag,k,fmt(x["Bq"]),fmt(x["Bq_stress"]),fmt(x["E1"]),fmt(x["activation"]))
         for tag,p in s["communication"].items() if tag in ("N5_W0_1","E2_T1_1") for k,x in p.items()])
    imgs=md_table(("Method","SSS gate","SSS R1L windows","Near HIGH","Opaque HIGH","Complete"),
        [(k,f'{x["all_pass"]}/{x["views"]}',x["R1L_windows"],fmt(x["high_near"]),fmt(x["high_opaque"]),fmt(x["full"]))
         for k,x in s["images_sss"].items()])
    gloss=md_table(("Method","T0 HIGH in C","T1 HIGH in C","T1 complete frame"),
        [(k," / ".join(fmt(a["high"]) for a in x["E2_T0"].values()),
           " / ".join(fmt(a["high"]) for a in x["E2_T1"].values()),
           " / ".join(fmt(a["full"]) for a in x["E2_T1"].values())) for k,x in s["images_ER"].items()])
    rt=md_table(("Seed","Method","Operator MiB","Resident MiB","Apply ms","Light→frame ms","Edit→frame ms"),
        [(i,k,b(x["operator"]),b(x["state"]),ms(x["apply_ms"]),ms(x["light_ms"]),ms(x["edit_ms"]))
         for i,p in s["runtime"].items() for k,x in p.items()])
    q=s["images_sss"]
    line=(f"<p>Near-region SSS HIGH error averaged {fmt(q['historical']['high_near'])} for historical CAR, "
          f"{fmt(q['rank16']['high_near'])} for matched rank16, and {fmt(q['B4']['high_near'])} / "
          f"{fmt(q['B7']['high_near'])} for B4 / B7. See the paired image and diagnostic pages for support "
          "and reference splits.</p>"
          "<p>In the glossy T1 reflection-change region, B7 decreased HIGH L1 on both checkpoints. "
          "Its pinned panel responses remain less accurate than matched rank16. The paired resolution and "
          "reference uncertainty bound this result to the registered camera comparison.</p>")
    sections=[
        ("Contract and decision","<p>The original 64 directional inputs and outputs stay independently addressed. A 16×16 array stores functions evaluated at the original 4×4 logical entries. The CUDA kernel contracts the stored functions directly with the original source.</p>"
          "<div class='flow'>Native source [64] → functional sender [64] → native C<sub>G</sub> → native receiver [64] → cᵀ<br>Native source [64] → cᵀs → native Q/P → sum → native CAR or ER decoder</div>"
          "<p>B4 uses 12,544 bytes per patch and B7 uses 21,760 including the selector. Rank16 uses 24,576 bytes per patch. Retaining c alone makes the B4 sender-only payload exceed the native factor pair by 256 bytes per patch before shared metadata.</p>"
          "<p><b>Decision.</b> The implemented 64-address contract and direct CUDA execution pass. The complete-state compression criterion is unmet. Physical, learned and rendered evidence is compared against the independently refitted factorized controls below.</p>"+line),
        ("Native matrix compression",comp+"<img src='native_matrices.png'><p>Each row shares a display scale. Matrix fitting here measures fidelity to the historical approximation.</p>"),
        ("Physical capacity and boundary behavior","<img src='physical_blocks.png'><p>Independent ER quadrature halves bracket the plotted curve. A higher-precision follow-up at the selected peak exposes the uncertainty of the initial amplitude estimate. Each block labels four original input and output addresses. SSS optimization learns from light actions on existing bins. The SSS references supply a vector per light and a coverage mask.</p>"),
        ("Identical native source, distinct physical response","<img src='source_alias.png'><p>Two unit-irradiance directions lie within the same original source address. Low and high azimuth fractions give the same native one-hot but produce distinct ER distributions. Two independent quadrature estimates bracket each curve.</p>"),
        ("Held SSS source actions",fit+"<p>The split row measures disagreement between independent physical halves. Fits use twelve lights per geometry, with four different lights reserved. Functional selectors come from the native-matrix fit and stay fixed during this diagnostic.</p>"),
        ("Learned geometry-conditioned sender","<img src='training.png'><p>Plots show the held common-support physical-action error at fixed training checkpoints. A separate rank16 control adjusts both original sender factors.</p>"),
        ("Physical sender and receiver",c+"<img src='communication.png'>"),
        ("SSS paired camera metrics",imgs+"<p>Relative L1 values are means of the independent stream comparisons. Historical WL115 masks and gate apply at the original resolution. Physical sender substitution is scoped to N5_W0 for both CAR seeds.</p>"),
        ("SSS contact • N5_W0","<img class='frame' src='N5_W0.png'>"),
        ("SSS held and fresh views","<div class='twocol'><img src='F4_W0.png'><img src='N8_W0.png'></div><p>F4 W0 at left, N8 W0 at right. Within each panel, all arms share exposure, residual scale and region crop.</p>"),
        ("Event 3 and global tail","<img src='event3_and_tail.png'><p>N5_W0 native readout. The global branch is identical across arms. The physical-sender HIGH panel retains the inherited receiver and global branch.</p>"),
        ("Glossy paired camera metrics",gloss+"<p>Each value pair is ordered by seed. Evaluation uses the WL86 E2 region definitions at 256×256, with 1024 spp per independent physical half.</p>"),
        ("Glossy edit • E2_T1","<img class='frame' src='E2_T1.png'>"),
        ("Glossy initial pose • E2_T0","<img class='frame' src='E2_T0.png'>"),
        ("Synchronized RTX 5080 execution",rt+"<p>Resident payload enumerates all shared and private transport tensors and camera representations. Peak allocations, factor and function generation, dense expansion, coupling, receiver and look-up trials are in the runtime JSON.</p>"),
        ("Reproducibility","<p>Run the experiment, verify its data, and generate this package using run125a.py, verify125a.py, and review125a.py in experiments/ecro_fc125a. The verified record counts 48 camera streams and 16 learned heads. For exact commands and design details, consult the Worklog.</p><ul><li><a href='protocol125a.json'>Frozen protocol</a></li><li><a href='summary.json'>Numerical summary</a></li><li><a href='verified_provenance.json'>Output and camera reference hashes</a></li><li><a href='manifest.json'>Package manifest</a></li></ul>")]
    sec="\n".join(f"<section><header>ReST-GI / WL125A · {i+1:02}</header><h{'1' if i==0 else '2'}>{html.escape(title)}</h{'1' if i==0 else '2'}>{body}</section>"
                  for i,(title,body) in enumerate(sections))
    page="""<!doctype html><html lang="en"><meta charset="utf-8"><title>WL125A — Functional transport compression</title>
<style>
@page{size:A4;margin:12mm 13mm}*{box-sizing:border-box}body{margin:auto;max-width:1000px;color:#14283b;font:15px/1.43 Inter,"Segoe UI",sans-serif}section{padding:30px 22px;break-after:page}section:last-child{break-after:auto}header{border-top:2px solid #2a80a1;padding-top:8px;letter-spacing:.12em;font-size:11px;color:#476072}h1,h2{line-height:1.12;margin:14px 0 17px;font-size:26px}h1{font-size:32px}p{margin:10px 0}table{width:100%;border-collapse:collapse;margin:10px 0 14px;font-size:12px}th,td{text-align:left;border-bottom:1px solid #dbe5ed;padding:5px 7px}th{background:#e9f2f7}img{width:100%;max-height:168mm;object-fit:contain;display:block;margin:10px auto}.frame{max-height:205mm}.flow{background:#eff7fa;border-left:3px solid #4994ab;padding:14px;line-height:1.6}.twocol{display:grid;grid-template-columns:1fr 1fr;gap:12px}.twocol img{min-width:0}@media print{body{font-size:12px}section{padding:0}img{margin:6px auto}th,td{padding:4px 6px}}
</style><body>"""+sec+"</body></html>\n"
    (out/"index.html").write_text(page,encoding="utf-8",newline="\n")


def package(root,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    matrix_viz(root,out)
    source_viz(root,out)
    training_viz(root,out)
    communicate_viz(root,out)
    components_viz(root,out)
    for tag in ("N5_W0","N8_W0","F4_W0","E2_T0","E2_T1"):
        render_viz(root,out,tag)
    s=summary(root)
    (out/"summary.json").write_text(json.dumps(s,indent=1)+"\n",encoding="utf-8",newline="\n")
    extra=[*root.glob("*.json"),*(root/"diagnostic").glob("*.json"),*(root/"physical").glob("*_fit.json"),
           Path(__file__).with_name("protocol125a.json")]
    for p in extra:
        if p.name=="manifest.json":
            dest="input_manifest.json"
        elif p.parent.name=="diagnostic":
            dest=p.stem+"_communication.json"
        else:
            dest=p.name
        (out/dest).write_text(p.read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
    for w in ("sss","er"):
        for i in (1,2):
            p=root/"training"/w/str(i)/"curves.json"
            (out/f"training_{w}_{i}.json").write_text(p.read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
    index(root,out,s)


def manifest(out):
    files={k.name:hashlib.sha256(k.read_bytes()).hexdigest() for k in sorted(out.iterdir())
           if k.is_file() and k.name not in (".gitattributes","manifest.json")}
    (out/"manifest.json").write_text(json.dumps(files,indent=1)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--manifest-only",action="store_true")
    a=p.parse_args()
    if a.manifest_only:
        manifest(a.out)
    else:
        package(a.root,a.out)
