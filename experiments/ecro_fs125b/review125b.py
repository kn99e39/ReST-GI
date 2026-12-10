"""Review plots, measured tables, reproducibility record and artifact digests."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"ecro_fc125a"))
from review125a import md_table,save

RGB=np.array([.2126,.7152,.0722])
LABELS={"A":"Native · CAR","B":"Native · FSR9","C":"Functional sender","D":"Scalar · CAR",
        "E":"Scalar · FSR9","F":"Rich · CAR","G":"Rich · FSR9","H":"Rich · rank16"}


def obj(p):
    return json.loads(p.read_text(encoding="utf-8"))


def load(p):
    with np.load(p) as a:
        return {k:a[k] for k in a.files}


def fmt(x):
    return f"{100*x:.2f}%" if x is not None else "—"


def avg(x):
    return float(np.mean(list(x)))


def picture(root,out,pick,name,keys):
    d=load(root/"plots"/f"{pick}_image.npz")
    columns=len(keys)
    fig,axes=plt.subplots(4,columns,figsize=(2*columns,7.5),layout="constrained")
    clip=lambda x,k:(np.clip(x/k,0,1))**(1/2.2)
    peak=max(np.percentile(d["high_ref"]@RGB,99.3),1e-8)
    high=max(np.percentile(d["full_ref"]@RGB,98.8),1e-8)
    vmax=max(np.percentile(np.abs((d["high_A"]-d["high_ref"])@RGB),98.6),1e-8)
    mask=d["near"]
    v,w=np.where(mask)
    y,x=(slice(max(min(q)-8,0),min(max(q)+9,n)) for q,n in zip((v,w),mask.shape))
    for i,k in enumerate(keys):
        a,b=d["high_"+k],d["full_"+k]
        axes[0,i].imshow(clip(a,peak))
        axes[0,i].set_title(LABELS.get(k,k))
        axes[1,i].imshow(clip(b,high))
        res=(a-d["high_ref"])@RGB
        bar=axes[2,i].imshow(res,vmin=-vmax,vmax=vmax,cmap="coolwarm")
        axes[3,i].imshow(clip(a[y,x],peak))
        for q in axes[:,i]:
            q.set_xticks([])
            q.set_yticks([])
    for q,k in zip(axes[:,0],("HIGH","Complete","HIGH residual","HIGH ROI")):
        q.set_ylabel(k)
    fig.colorbar(bar,ax=axes[2,:],location="bottom",aspect=28,shrink=.72,label="Prediction minus reference · linear luminance")
    save(fig,out/(name+".png"))


def source_plots(root,out):
    d=load(root/"plots"/"physical_source.npz")
    q=load(root/"plots"/"witness.npz")
    fig,axes=plt.subplots(2,2,figsize=(8.6,5.0),layout="constrained")
    for row,n in zip(axes,("edge","disk")):
        row[0].imshow(d[n].T,origin="lower",extent=(0,1,0,1),cmap="viridis",vmin=0,vmax=1)
        raw=d[n+"_projected"].T
        row[1].imshow(raw/max(raw.max(),1e-10),origin="lower",extent=(0,1,0,1),cmap="viridis",vmin=0,vmax=1)
        row[0].set_title(n+" • source visibility")
        row[1].set_title(n+" • projected moment density")
        for ax in row:
            ax.set(xlabel="Local x",ylabel="Local y")
    save(fig,out/"source_boundaries.png")
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.3),layout="constrained")
    for j,ax in enumerate(axes):
        for i,color in zip((0,1),("#22597d","#b73752")):
            c=q["reference"][:,i,j]@RGB
            ax.fill_between(np.arange(64),c[0],c[1],color=color,alpha=.2)
            ax.plot(c.mean(0),label=f"Physical {(.1,.9)[i]}",color=color,lw=1.4)
            ax.plot(q["pred"][i,j]@RGB,color=color,ls="--",label=f"Functional {(.1,.9)[i]}")
        ax.set(xlabel="Original outgoing address",title=f"ER material {j} · input bin 35")
    axes[0].set_ylabel("Unit-irradiance response")
    axes[2].legend(fontsize=7.5)
    save(fig,out/"same_bin_direction.png")


def optics(root,out):
    fig,axes=plt.subplots(2,4,figsize=(10.6,5),layout="constrained")
    for row,name in zip(axes,("S","LZ")):
        d=load(root/"plots"/f"dielectric_{name}.npz")
        index=int(d["reference"].sum((0,2,3)).argmax())
        images=[t[i,index] for i in (0,1) for t in (d["reference"],d["functional"])]
        c=max(x.max() for x in images)
        for j,(ax,img) in enumerate(zip(row,images)):
            ax.imshow(img,cmap="magma",vmin=0,vmax=c)
            ax.set_title(f"{name} • input {j//2+1} • "+("physical" if j%2==0 else "functional"))
            ax.set(xticks=[],yticks=[])
    save(fig,out/"optical_component.png")


def training(root,out):
    fig,axes=plt.subplots(2,2,figsize=(9.5,5.05),layout="constrained")
    for row,arm in zip(axes,("sss","er")):
        for ax,i in zip(row,(1,2)):
            curves=obj(root/"training"/arm/str(i)/"curves.json")["traces"]
            for k in curves[0]["held"]:
                ax.plot([c["step"] for c in curves],[c["held"][k] for c in curves],label=k.replace("_"," "))
            ax.set(xlabel="Matched training steps",ylabel="Held relative L1",title=f"{arm.upper()} • seed {i}")
            ax.grid(alpha=.22)
    axes[0,1].legend(fontsize=7.5,ncol=2)
    save(fig,out/"learning.png")


def components(root,out):
    d=load(root/"plots"/"N5_W0_image.npz")
    fig,axes=plt.subplots(2,4,figsize=(9.7,4.6),layout="constrained")
    for row,labels in zip(axes,(("event3_ref","event3_A","event3_F","event3_G"),
                               ("tail_ref","tail_pred","high_physical_sender_receiver","high_physical_sender_functional"))):
        for j,(k,ax) in enumerate(zip(labels,row)):
            c=np.percentile(d[labels[0] if j<2 or k.startswith("event3") else "high_ref"]@RGB,99.3)
            ax.imshow(np.clip(d[k]/max(c,1e-8),0,1)**(1/2.2))
            ax.set(xticks=[],yticks=[],title=k.replace("high_physical_sender_","Pinned sender + ").replace("_"," "))
    save(fig,out/"components.png")


def lr3(root,out):
    path=root/"lr3_frames.npz"
    if not path.exists():
        return None
    d=load(path)
    quality={}
    refH=np.mean([d["ref_high_0"],d["ref_high_1"]],0)
    refF=np.mean([d["ref_full_0"],d["ref_full_1"]],0)
    image={"ref":(refH,refF)}
    keys=("A","C","D","F")
    for k in keys:
        x=np.mean([d[f"{k}_hl_{i}"] for i in (0,1)],0)
        y=np.mean([d[f"{k}_e1_{i}"]+d[f"{k}_e2_{i}"]+d[f"{k}_hl_{i}"] for i in (0,1)],0)
        image[k]=(x,y)
        q={"all":np.ones(x.shape[:2],dtype=bool)}
        q.update({name:d[name] for name in ("vertical_contact_proxy","floor") if name in d and d[name].any()})
        quality[k]={name:dict(high=float(np.abs((x-refH)[mask]).sum()/np.abs(refH[mask]).sum()),
                              full=float(np.abs((y-refF)[mask]).sum()/np.abs(refF[mask]).sum()),
                              pixels=int(mask.sum())) for name,mask in q.items()}
    fig,axes=plt.subplots(3,5,figsize=(10.4,6),layout="constrained")
    scale1=np.percentile(refH@RGB,99.5)
    scale2=np.percentile(refF@RGB,98.5)
    vmax=np.percentile(np.abs((image["A"][0]-refH)@RGB),98.5)
    for j,(k,(x,y)) in enumerate(image.items()):
        axes[0,j].imshow(np.clip(x/scale1,0,1)**(1/2.2))
        axes[1,j].imshow(np.clip(y/scale2,0,1)**(1/2.2))
        cl=axes[2,j].imshow((x-refH)@RGB,vmin=-vmax,vmax=vmax,cmap="coolwarm")
        axes[0,j].set_title(k)
        for ax in axes[:,j]:
            ax.set(xticks=[],yticks=[])
    for row,label in zip(axes,("HIGH","Complete","HIGH residual")):
        row[0].set_ylabel(label)
    fig.colorbar(cl,ax=axes[2,:],location="bottom",aspect=27,shrink=.7)
    save(fig,out/"lr3_transfer.png")
    return quality


def consolidate(root,out):
    q=obj(root/"sss_quality.json")
    e={k:obj(root/f"er_quality_{k}.json") for k in (1,2)}
    physical=obj(root/"physical.json")
    cases={k:obj(root/"diagnostic"/f"{k}.json")["cases"] for k in
           ("N5_W0_1","N5_W0_2","E2_T0_1","E2_T0_2","E2_T1_1","E2_T1_2")}
    runtime=obj(root/"runtime_1.json")
    sss={}
    for k in LABELS:
        z=[v["arms"][k] for v in q]
        sss[k]=dict(near_high=avg(avg(r["high_near"]["l1"]) for r in z),
                    opaque_high=avg(avg(r["high_opaque"]["l1"]) for r in z),full=avg(avg(r["full"]["l1"]) for r in z),
                    r1l=sum(r["R1L"]["failing"] for r in z),pass_all=sum(r["all_pass"] for r in z),n=len(z))
    er={f"seed{seed}_{name}":{k:dict(roi_high=avg(row[k]["C"]["high"]["l1"]),
          floor_high=avg(row[k]["obj_floor"]["high"]["l1"]),full=avg(row[k]["frame"]["full"]["l1"]),
          event3=avg(row[k]["C"]["event3"]["l1"])) for k in ("A","C","D","F","H","physical_sender","physical_sender_functional")}
        for seed,x in e.items() for name,row in x.items()}
    com={name:{k:dict(Bq=avg(x["ray_l1"]),E1=avg(x["receiver_l1"]),stress_Bq=avg(x["stress_ray_l1"]))
               for k,x in vals.items() if k!="split"} for name,vals in cases.items()}
    return dict(physical=physical,sss=sss,er=er,communication=com,optics=obj(root/"dielectric.json"),
                training={f"{a}{i}":obj(root/"training"/a/str(i)/"curves.json")["traces"][-1]["held"]
                         for a in ("sss","er") for i in (1,2)},
                pair_quality=dict(SSS_max_LOW=max(j["low_pairing_rel_l1"] for j in q),
                                  ER={k:{t:dict(split=d["split"],LOW=d["low"]) for t,d in v.items()} for k,v in e.items()}),
                event3={str(x["seed"]):x["components"] for x in q if "components" in x},
                runtime={k:dict(mem=d["payload"]["sum_bytes"],intensity=d["stages"]["intensity"]["to_frame"]["median_s"],
                      position=d["stages"]["position"]["to_frame"]["median_s"],edit=d["stages"]["geometry"]["to_frame"]["median_s"],
                      peak=max(x["torch_peak"] for l in d["memory"].values() for x in l))
                      for k,d in runtime["arms"].items()},
                lr3=lr3(root,out))


def index(out,s):
    witness=md_table(("Material","Physical response difference","Identical scalar oracle L1","Functional oracle L1","Reference split"),
        [(k,fmt(v["target_separation"]),fmt(v["identical_scalar_oracle_error"]),fmt(v["functional_action_error"]),fmt(v["reference_split"]))
         for k,v in s["physical"]["equal_bin"].items()])
    controlled=md_table(("Probe","Scalar","Spatial-only","Angular-only","Joint","Exact atoms"),
        [(k,*[fmt(v[j]) for j in ("scalar_action_l1","space_action_l1","angle_action_l1","joint_action_l1","native_atom_action_l1")])
         for k,v in s["physical"]["source_cases"].items()])
    d=s["sss"]
    cams=md_table(("Arm","Event-3 spatial style / summary","Near HIGH","Opaque HIGH","Complete L1","Gate passes"),
        [(k,LABELS[k],fmt(v["near_high"]),fmt(v["opaque_high"]),fmt(v["full"]),f'{v["pass_all"]}/{v["n"]}')
         for k,v in d.items()])
    glossy=md_table(("Pose / seed","Native A","Scalar bidirectional D","Joint source F","Rich rank16 H"),
                    [(k,*[fmt(v[x]["roi_high"]) for x in "ADFH"]) for k,v in s["er"].items()])
    rt=md_table(("Arm","Counted MiB","Intensity ms","Light-position ms","Geometry-edit ms","Peak Torch MiB"),
                [(k,f'{v["mem"]/2**20:.1f}',*[f'{v[j]*1000:.1f}' for j in ("intensity","position","edit")],
                  f'{v["peak"]/2**20:.1f}') for k,v in s["runtime"].items()])
    comm=md_table(("Scene/seed","Arm","Pinned sender","Native E1","Stress sender"),
                  [(k,a,fmt(v["Bq"]),fmt(v["E1"]),fmt(v["stress_Bq"])) for k,t in s["communication"].items()
                   if k in ("N5_W0_1","E2_T1_1") for a,v in t.items() if a in "ACDFH"])
    optics=md_table(("Optic","Uniform scalar","Joint function","Explicit atoms","Independent physical halves"),
        [(k,*( " / ".join(fmt(x) for x in v[i]) for i in ("scalar_uniform_l1","functional_oracle_l1",
                         "native_atom_oracle_l1","split_l1"))) for k,v in s["optics"].items()])
    series=s["lr3"]
    lrpage=("<p>The full-room transfer uses the authenticated LR3 mesh and paired native camera samples. "
        "It transfers the trained ER heads without refitting. The geometry-defined contact proxy has no owner-validated pillar correspondence.</p>"
        "<img src='lr3_transfer.png'>"+md_table(("Arm","Frame HIGH","Frame complete","Contact proxy HIGH"),
        [(k,fmt(v["all"]["high"]),fmt(v["all"]["full"]),fmt(v.get("vertical_contact_proxy",{}).get("high"))) for k,v in series.items()])) if series else (
        "<p>The full-room transfer could not be authenticated as a paired comparison. See the Worklog for the specific blocker.</p>")
    p=[
        ("Decision and preserved contract",
         "<div class='diagram'>Original point and visibility samples → atomic source → functional coefficients inside original cell<br>"
         "64-address sender → native C<sub>G</sub> · eight rays → 64-address receiver → CAR or FSR9 event 3<br>"
         "Original scalar source → original Q/P global tail → same HIGH component for every arm</div>"
         "<p>The equal-bin and controlled spatial actions establish physically useful source information. A–E preserve the scalar experiment. "
         "F and G add functional source information, with the rank16 source-enriched control H. "
         f"SSS near HIGH relative L1 is {fmt(d['D']['near_high'])} for D and {fmt(d['F']['near_high'])} for F with CAR, "
         f"and {fmt(d['E']['near_high'])} for E and {fmt(d['G']['near_high'])} for G with FSR9.</p><p><b>Decision.</b> The added information improves controlled physical actions. The tested learned sender/receiver and FSR9 do not meet the held image-quality and delivery criteria.</p>"),
        ("Same source address, different ER response",witness+"<img src='same_bin_direction.png'>"),
        ("Physical source variation and boundaries",controlled+"<img src='source_boundaries.png'>"),
        ("Qualified dielectric component diagnostic",optics+"<img src='optical_component.png'><p>Component results use native WL121 patch and "
            "direction addresses. The reference traces physical Fresnel exits. The functional column interpolates response to the retained source "
            "coefficients. The explicit atom control measures the information available before projection.</p>"),
        ("Learning on held geometry and light","<img src='learning.png'><p>All source enrichment uses the same held outputs for the functional and matched rank16 readouts. The held receiver sees physical SSS E1 or the declared planar ER target.</p>"),
        ("Sampled delivery through original C_G",comm+"<p>Reference pairs share original relation-ray addresses. Stress rays originate on the SSS sphere or the glossy panel. Replaying the physical outgoing means in the same native bins gives 28.2% stress-ray L1 on the SSS sphere and 58.6% on the glossy panel. See the projection and per-ring rank-one witness in information_limits.json.</p>"),
        ("Paired SSS images and historical gates",cams+"<p>4096 spp per half and two checkpoints. HIGH and complete image errors are reported independently. R1L failing windows and event-3/global metrics are in the package.</p>"),
        ("SSS contact · A/D/F/G","<img class='frame' src='sss_main.png'>"),
        ("SSS contact · historical scalar controls","<img class='frame' src='sss_control.png'>"),
        ("SSS held and fresh views","<div class='two'><img src='sss_hold.png'><img src='sss_fresh.png'></div>"),
        ("SSS event 3, global and substitutions","<img src='components.png'><p>The paired physical inputs stay in the 64-bin receiver layout. The two right local panels use the same native global tail.</p>"),
        ("Glossy poses and edits",glossy+"<p>E2 original masks at 256² and 1024 spp per half. These controlled coarse readouts use the native decoder and omit spatial comparisons requiring CAR addresses.</p>"),
        ("Glossy E2 T1","<img class='frame' src='glossy.png'>"),
        ("Full-room LR3 · coarse transfer",lrpage),
        ("RTX 5080 execution and state",rt+"<p>Three synchronized warmed trials per path at 256²/32 spp. The timing JSON includes coefficient acquisition, visibility, coupling, receiver, spatial refinement, and memory records.</p>"),
        ("Reproduction","<p>Run the experiment using run125b.py and generate this package with review125b.py in experiments/ecro_fs125b.</p>"
         "<ul><li><a href='protocol125b.json'>Frozen protocol</a></li><li><a href='summary.json'>Measured summary</a></li>"
         "<li><a href='provenance.json'>Hashes and run environment</a></li><li><a href='manifest.json'>Review manifest</a></li></ul>")]
    ss="\n".join(f"<section><header>ReST-GI / WL125B · {i+1:02}</header><h2>{html.escape(title)}</h2>{body}</section>"
                  for i,(title,body) in enumerate(p))
    text="""<!doctype html><html lang="en"><meta charset="utf-8"><title>WL125B — Functional source encoding</title>
<style>
@page{size:A4;margin:13mm}*{box-sizing:border-box}body{margin:auto;max-width:960px;color:#152939;font:14px/1.47 "Segoe UI",sans-serif}section{padding:28px 22px;break-after:page}section:last-child{break-after:auto}header{border-top:2px solid #237789;padding-top:8px;letter-spacing:.12em;font-size:11px;color:#456478}h2{margin:12px 0 16px;line-height:1.1;font-size:26px}p{margin:10px 0}table{width:100%;margin:8px 0 13px;border-collapse:collapse;font-size:12px}th,td{text-align:left;border-bottom:1px solid #cedce6;padding:5px 8px}th{background:#e7f3f7}img{display:block;width:100%;object-fit:contain;max-height:169mm;margin:8px auto}.frame{max-height:207mm}.two{display:grid;grid-template-columns:1fr 1fr;gap:10px}.diagram{padding:13px 14px;border-left:3px solid #399aaa;background:#e9f5f8;line-height:1.65}@media print{body{font-size:12px}section{padding:0}th,td{padding:4px 6px}}</style><body>"""+ss+"</body></html>\n"
    (out/"index.html").write_text(text,encoding="utf-8",newline="\n")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def package(root,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False})
    streams=list((root/"render").rglob("*.npz"))
    assert len(streams)==48,len(streams)
    for p in streams:
        shape=(512,512,3) if p.parent.parent.name=="sss" else (256,256,3)
        with np.load(p) as x:
            valid=x["hl|F"] if shape[0]==512 else x["F"]
            assert valid.shape==shape and np.isfinite(valid).all()
    source_plots(root,out)
    optics(root,out)
    training(root,out)
    components(root,out)
    for tag,name,arms in (("N5_W0","sss_main",("ref","A","D","F","G")),
                          ("N5_W0","sss_control",("ref","A","B","C","E","H")),
                          ("F4_W0","sss_hold",("ref","A","D","F","G")),
                          ("N8_W0","sss_fresh",("ref","A","D","F","G")),
                          ("E2_T1","glossy",("ref","A","D","F","H"))):
        picture(root,out,tag,name,arms)
    data=consolidate(root,out)
    (out/"summary.json").write_text(json.dumps(data,indent=1,allow_nan=False)+"\n",encoding="utf-8",newline="\n")
    for p in [*root.glob("*.json"),HERE/"protocol125b.json",*(root/"diagnostic").glob("*.json")]:
        key=p.name if p.parent.name!="diagnostic" else p.stem+"_delivery.json"
        (out/key).write_text(p.read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
    for p in (root/"training").rglob("curves.json"):
        name=p.parent.parent.name+"_"+p.parent.name+"_learning.json"
        (out/name).write_text(p.read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
    measured=streams+list((root/"training").glob("*/*/model.pt"))+list((root/"plots").glob("*.npz"))
    for k in ("lr3_state.npz","lr3_frames.npz","lr3_tables.npz"):
        if (root/k).exists():
            measured.append(root/k)
    home=HERE.parents[1]
    old125a=home/"evaluation"/"125A"
    inherited=[old125a/"verified_provenance.json",old125a/"input_manifest.json",
               home/"results"/"fsr124"/"primary"/"physical_e3_0.npz",home/"results"/"fsr124"/"primary"/"physical_e3_1.npz"]
    for w in ("sss","er"):
        inherited.extend(home/"results"/"fc125a"/"primary"/"training"/w/str(i)/f"{a}.pt"
                         for i in (1,2) for a in ("B7","rank16"))
    for i in (1,2):
        inherited.extend((home/"results"/"fsr124"/"primary"/"training"/str(i)/"fsr9.pt",
                          home/"results"/"ecro_sr115"/"primary"/"stageC"/f"CAR{i}"/"model.pt",
                          home/"results"/"ecro86"/"results"/"models"/f"ecro_s860{i}.pt"))
    for split,n in (("train",16),("val",4)):
        for i in range(n):
            k=f"g{i:05d}.npz"
            inherited.extend((home/"results"/"ecro_fd114"/"primary"/"stageC"/"data"/split/k,
                              home/"results"/"ibft125"/"primary"/"learn_data"/split/k,
                              home/"results"/"fsr124"/"primary"/"targets"/f"{split}_{i:05d}.npz"))
    environment=dict(commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),python=sys.version,
        gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name,driver_version","--format=csv,noheader"],text=True).strip())
    (out/"provenance.json").write_text(json.dumps(dict(environment=environment,verified_render_streams=len(streams),
        outputs={str(p.relative_to(root)):sha(p) for p in measured},
        inherited={str(p.relative_to(home)):sha(p) for p in inherited}),indent=1)+"\n",encoding="utf-8",newline="\n")
    index(out,data)


def manifest(out):
    d={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in (".gitattributes","manifest.json")}
    (out/"manifest.json").write_text(json.dumps(d,indent=1)+"\n",encoding="utf-8",newline="\n")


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
