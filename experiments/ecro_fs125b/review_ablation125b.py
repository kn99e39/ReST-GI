"""Review package for the inference-time cube and matched WL125B refits."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label

BANDS=("low","event3","tail","high","full")
NAMES=("Physical LOW","Event-3 HIGH","Global-tail HIGH","Combined HIGH","LOW + HIGH")
FACTORS=("Source","Sender","Receiver","Spatial")
LUM=np.array([.2126,.7152,.0722])


def obj(p):
    return json.loads(p.read_text(encoding="utf-8"))


def load(p):
    with np.load(p) as d:
        return {k:d[k] for k in d.files}


def save(fig,path):
    fig.savefig(path,facecolor="white",dpi=155,bbox_inches="tight",pad_inches=.07)
    plt.close(fig)


def box(mask,tight):
    if tight:
        islands,n=label(mask,structure=np.ones((3,3),bool))
        if n:
            home=int(np.argmax(np.bincount(islands[mask])))
            mask=islands==home
    yy,xx=np.where(mask)
    depth,width=mask.shape
    y0,y1=int(yy.min()),int(yy.max())
    x0,x1=int(xx.min()),int(xx.max())
    pad=max(9,round(max(y1-y0,x1-x0)*.12))
    if tight:
        pad=max(16,pad)
    return (slice(max(y0-pad,0),min(y1+pad+1,depth)),slice(max(x0-pad,0),min(x1+pad+1,width)))


def values(d,key,band):
    if key!="ref" and band in ("low","tail"):
        key="common"
    return d[f"{key}_{band}"]


def components(root,out,work,tag,focus,name,pick):
    d=load(root/"plots"/f"{work}_{tag}.npz")
    roi=d["mask_"+focus]
    crop=box(roi,work=="er")
    in_crop=roi[crop]
    exposures={}
    limits={}
    for k in BANDS:
        ref=d["ref_"+k][crop]
        exposures[k]=max(float(np.quantile(ref@LUM,.995)),1e-7)
        r=(values(d,"F0000",k)[crop]-ref)@LUM
        independent=max(float(np.quantile(np.abs(r),.985)),exposures[k]*.055)
        limits[k]=max(independent,1e-7)
    for residual in (False,True):
        fig,ax=plt.subplots(5,len(pick),figsize=(9.9,8.6),layout="constrained",squeeze=False)
        for row,k in zip(ax,BANDS):
            for n,(a,code) in enumerate(zip(row,pick)):
                p=values(d,code,k)[crop]
                if residual:
                    delta=(p-d["ref_"+k][crop])@LUM
                    vmax=limits[k]
                    a.imshow(delta,cmap="coolwarm",vmin=-vmax,vmax=vmax)
                    if n==len(pick)-1:
                        a.text(.02,.05,f"±{vmax:.3g}",transform=a.transAxes,fontsize=6,color="#243a50",
                               bbox=dict(facecolor="white",alpha=.7,edgecolor="none",pad=1))
                else:
                    a.imshow(np.clip(p/exposures[k],0,1)**(1/2.2))
                a.set(xticks=[],yticks=[])
                for side in a.spines.values():
                    side.set_visible(False)
            row[0].set_ylabel(NAMES[BANDS.index(k)],fontsize=7)
        for a,code in zip(ax[0],pick):
            a.set_title("Physical" if code=="ref" else code,fontsize=9)
        fig.suptitle("Prediction − reference · linear luminance" if residual else "Paired component renders · common band exposure",
                     fontsize=11)
        save(fig,out/(name+("_residual.png" if residual else "_components.png")))
    fig,a=plt.subplots(figsize=(6.6,3.7),layout="constrained")
    r=d["ref_full"]
    rr=np.clip(r/max(np.quantile(r@LUM,.99),1e-8),0,1)**(1/2.2)
    rr[roi]=rr[roi]*.58+np.array([.05,.78,.42])*.42
    a.imshow(rr)
    outline=plt.Rectangle((crop[1].start,crop[0].start),crop[1].stop-crop[1].start,
        crop[0].stop-crop[0].start,fill=False,linestyle="--",linewidth=1.6,color="#2a4b6f")
    a.add_patch(outline)
    a.set(xticks=[],yticks=[],title="Fixed metric region in green and selected crop outline")
    save(fig,out/(name+"_map.png"))


def mtable(h,rr):
    return "<table><thead><tr>"+"".join(f"<th>{html.escape(str(v))}</th>" for v in h)+"</tr></thead><tbody>"+           "".join("<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in r)+"</tr>" for r in rr)+"</tbody></table>"


def pct(x):
    return f"{100*x:.3f}%"


def pp(x):
    return f"{100*x:+.3f}"


def total(e,work,arm,region,band):
    return e[work]["averages"][arm][region][band]


def effects_table(e):
    rows=[]
    for work,roi,label_ in (("sss","target","SSS sphere/contact"),("sss","post_base","SSS Box B base"),
                            ("er","target","E2 reflection"),("lr3","target","LR3 floor-contact proxy")):
        effects=e[work]["effects"][roi+"/high"]
        end="1111" if work=="sss" else "1110"
        for i,k in enumerate(("source","sender","receiver","spatial")[:4 if work=="sss" else 3]):
            p="0"*i+"1"+"0"*(3-i)
            z=end[:i]+"0"+end[i+1:]
            frozen_alone=total(e,work,"F"+p,roi,"high")-total(e,work,"F0000",roi,"high")
            frozen_on=total(e,work,"F"+end,roi,"high")-total(e,work,"F"+z,roi,"high")
            trained=total(e,work,"J"+end,roi,"high")-total(e,work,"J"+z,roi,"high") if work!="lr3" else None
            rows.append((label_,k,pp(frozen_alone),pp(frozen_on),pp(effects["main"][k]["mean"]),pp(trained) if trained is not None else "—"))
    return mtable(("Region","Module","F alone","F added last","F average","J added last"),rows)


def inter_table(e):
    rr=[]
    for work,roi,label_ in (("sss","target","SSS sphere/contact"),("sss","post_base","SSS Box B base"),
                          ("er","target","E2 reflection"),("lr3","target","LR3 floor-contact proxy")):
        for pair,z in e[work]["effects"][roi+"/high"]["interactions"].items():
            rr.append((label_,pair,pp(z["mean"]),pp(z["min"]),pp(z["max"])))
    return mtable(("Region","Modules","Average ΔΔ","Smallest context","Largest context"),rr)


def paths_table(e,work,which):
    end="1111" if work=="sss" else "1110"
    rm=[end[:i]+"0"+end[i+1:] for i in range(4 if work=="sss" else 3)]
    acts=(("0000","1000","0100","0010")+(("0001",) if work=="sss" else ())+
          ("1100","1110",end,*rm)) if which=="F" else ("0000",end,*rm)
    cols=("Arm","Target event 3","Target combined HIGH","Opaque HIGH","Complete frame","Gate passes")
    rr=[]
    for p in dict.fromkeys(acts):
        d=e[work]["averages"][which+p]
        g=d.get("gate")
        rr.append((which+p,pct(d["target"]["event3"]),pct(d["target"]["high"]),pct(d["opaque"]["high"]),
                   pct(d["full_frame"]["full"]),f'{g["all_pass"]}/{g["views"]}' if g else "—"))
    return mtable(cols,rr)


def interaction_plot(e,out):
    fig,axes=plt.subplots(1,3,figsize=(10.4,3.8),layout="constrained")
    for a,work,label_ in zip(axes,("sss","er","lr3"),("SSS sphere/contact","E2 reflection","LR3 contact proxy")):
        z=e[work]["effects"]["target/high"]["interactions"]
        x=np.array([100*d["mean"] for d in z.values()])
        err=np.array([[100*(d["mean"]-d["min"]) for d in z.values()],
                      [100*(d["max"]-d["mean"]) for d in z.values()]])
        a.barh(np.arange(len(x)),x,color=["#4b859b" if p<0 else "#bb5961" for p in x],
               xerr=np.maximum(err,0),error_kw=dict(elinewidth=.8,capsize=2))
        a.axvline(0,color="#2c3d50",lw=.9)
        a.set_yticks(np.arange(len(x)),[k.replace("receiver","recv").replace("spatial","space") for k in z])
        a.set_title(label_)
        a.set_xlabel("Interaction · percentage points")
    save(fig,out/"effect_ranges.png")


def photometric_interactions(root,out):
    roles=[("sss","N5_W0","sphere_crop","SSS sphere"),
           ("sss","N5_W0","post_base","SSS Box B base"),
           ("er","E2_T1","target","E2 sharp reflection"),
           ("lr3","static","target","LR3 contact proxy")]
    fig,axes=plt.subplots(2,2,figsize=(9.5,6.4),layout="constrained")
    scores={}
    for a,(scene,tag,region,caption) in zip(axes.flat,roles):
        x=load(root/"plots"/f"{scene}_{tag}.npz")
        z="1" if scene=="sss" else "0"
        codes=["F"+p+z for p in ("111","110","101","100")]
        all_b={}
        mask=x["mask_"+region]
        for band in BANDS:
            w=[values(x,k,band).astype(np.float64) for k in codes]
            q=(w[0]-w[1]-w[2]+w[3])@LUM
            all_b[band]=dict(relative_l1=float(np.abs(q[mask]).sum()/max(np.abs(x["ref_"+band][mask]@LUM).sum(),1e-18)),
                             signed_bias=float(q[mask].sum()/max(np.abs(x["ref_"+band][mask]@LUM).sum(),1e-18)))
            if band=="event3":
                crop=box(mask,scene=="er")
                lim=max(float(np.quantile(np.abs(q[crop]),.99)),1e-7)
                c=a.imshow(q[crop],vmin=-lim,vmax=lim,cmap="coolwarm")
                fig.colorbar(c,ax=a,orientation="horizontal",fraction=.06,pad=.04)
                a.set(title=f"{caption} · event-3 signed ΔΔ",xticks=[],yticks=[])
        scores[caption]={"arms":codes,"bands":all_b}
    save(fig,out/"photometric_interactions.png")
    (out/"photometric_interactions.json").write_text(json.dumps(scores,indent=1)+"\n",encoding="utf-8",newline="\n")


def index(out,e):
    s=e["sss"]["averages"]
    er=e["er"]["averages"]
    pm=e["sss"]["contrasts"]["matched_removals"]["J1101→J1111"]["target/high"]["mean"]
    u="increases" if pm>0 else "decreases"
    lead=(f"<p>Matched SSS FULL J1111 has {pct(s['J1111']['target']['high'])} near-region HIGH L1 "
          f"against {pct(s['J0000']['target']['high'])} in the matched native calibration. Restoring the functional receiver from J1101 "
          f"{u} error by {abs(pm)*100:.3f} percentage points. No frozen or matched SSS arm clears the complete historical gate.</p>"
          f"<p>At E2, the matched full coarse candidate is {pct(er['J1110']['target']['high'])} against "
          f"{pct(er['J0000']['target']['high'])} for the native refit. Read the context-specific comparison and the retained physical split before interpreting this difference.</p>")
    pairs=inter_table(e)
    stages=[
        ("Four independently selectable modules",
         "<div class='diagram'>Source → sender → native C<sub>G</sub> with 8 rays → receiver → spatial readout<br>"
         "The original 64 native addresses, physical LOW and one common Q/P global tail hold across arms.</div>"
         "<p>Arm bits are source, sender, receiver, spatial. F means a frozen substitution. J means a matched two-stage refit with "
         "the same supervision, batches and optimizer. E2 and full-room LR3 expose the native coarse spatial readout.</p>"+lead),
        ("Measuring the individual mechanisms",
         effects_table(e)+"<p>All entries are percentage-point differences in paired relative L1. Negative values favor enabling the module. "
         "F alone enables it from historical F0000. F added last compares full to one removal. F average includes all contexts. "
         "J added last compares the corresponding independently refitted arms.</p>"),
        ("Interaction effects and context dependence",pairs+
         "<p>Each ΔΔ subtracts both single-factor effects from the combined change. Ranges are over held states of the other modules.</p>"),
        ("Context range by scene","<img src='effect_ranges.png'><p>The interaction on relative L1 includes the nonlinear effect of absolute error. Component images retain the signed photometric result.</p>"),
        ("Sender × receiver in the images","<img src='photometric_interactions.png'><p>Fixed functional source, with FSR9 on SSS and native coarse readout on the other scenes. The signed contrast uses all four sender/receiver combinations with a shared LOW and common global-tail image.</p>"),
        ("Frozen SSS and matched SSS results",paths_table(e,"sss","F")+paths_table(e,"sss","J")+
         "<p>Five registered cameras and edits, two seeds, and two 4096-spp reference halves. SSS keeps the complete historical mask and gate.</p>"),
        ("SSS sphere component crops","<img class='frame' src='sphere_components.png'>"),
        ("SSS sphere component residuals","<img class='frame' src='sphere_residual.png'>"),
        ("SSS Box B pillar-base crops","<img class='frame' src='pillar_components.png'>"),
        ("SSS Box B pillar-base residuals","<img class='frame' src='pillar_residual.png'>"),
        ("E2 held sharp reflection","<img class='frame' src='sharp_components.png'>"),
        ("E2 sharp reflection residuals","<img class='frame' src='sharp_residual.png'>"),
        ("Frozen E2 and matched E2 results",paths_table(e,"er","F")+paths_table(e,"er","J")+
         "<p>All registered E2 masks are preserved at the WL125B working resolution. No CAR/FSR9 arm is qualified for the coarse ER renderer.</p>"),
        ("LR3 exploratory contact proxy","<img class='frame' src='lr3_components.png'>"),
        ("LR3 exploratory contact proxy residuals","<img class='frame' src='lr3_residual.png'>"),
        ("Region provenance","<div class='grid'><img src='sphere_map.png'><img src='pillar_map.png'><img src='sharp_map.png'><img src='lr3_map.png'></div>"
         "<p>Top left sphere and near support, top right floor-standing Box B lower 120 mm and adjacent floor, bottom left E2 fixed reflective support, bottom right LR3 painted-contact proxy. The LR3 proxy has no owner-specific pillar annotation.</p>"),
        ("Reproduction and evidence checks",
         "<p>Run <code>run_ablation125b.py</code> to reproduce the staged refits, camera and score outputs. "
         "The renderer also accepts named source, sender, receiver and spatial options on an individual arm. "
         "Real camera images share the same exposure per component and residual limit across arms.</p>"
         "<ul><li><a href='ablation125b.json'>Frozen protocol</a></li><li><a href='effects.json'>All paired contrasts and interactions</a></li>"
         "<li><a href='scores.json'>Per-view component scores</a></li><li><a href='provenance.json'>Waveform inputs and output hashes</a></li>"
         "<li><a href='manifest.json'>Package digest</a></li></ul>")
    ]
    main="\n".join(f"<section><header>ReST-GI / WL125B Modular Ablation · {i+1:02}</header><h2>{html.escape(h)}</h2>{a}</section>"
                   for i,(h,a) in enumerate(stages))
    css="""<!doctype html><html lang="en"><meta charset="utf-8"><title>WL125B — Modular ablation</title>
<style>@page{size:A4;margin:13mm}*{box-sizing:border-box}
body{max-width:1000px;margin:auto;font:14px/1.4 "Segoe UI",sans-serif;color:#132d42}section{padding:24px 20px;break-after:page}section:last-child{break-after:auto}
header{border-top:2px solid #338294;padding-top:8px;font-size:11px;letter-spacing:.1em;color:#35536c}
h2{font-size:25px;line-height:1.15;margin:12px 0 15px}table{width:100%;border-collapse:collapse;font-size:11.7px;margin:10px 0}
th,td{text-align:left;padding:4.5px 6px;border-bottom:1px solid #d5e2ec}th{background:#e8f3f7}
img{display:block;width:100%;max-height:172mm;object-fit:contain;margin:8px 0}.frame{max-height:230mm}.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
.diagram{background:#e9f5f8;border-left:3px solid #5a9bb0;padding:12px 15px}.grid img{margin:0}
@media print{body{font-size:12px}section{padding:0}table{font-size:10.4px}th,td{padding:3.8px 6px}}
</style><body>"""
    (out/"index.html").write_text(css+main+"</body></html>\n",encoding="utf-8",newline="\n")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def pack(root,out):
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":8.8,"axes.spines.top":False,"axes.spines.right":False})
    detail=obj(root/"effects.json")
    paths=[
        ("sss","N5_W0","sphere_crop","sphere",("ref","F0000","F1111","J0000","J1111","J1101")),
        ("sss","N5_W0","post_base","pillar",("ref","F0000","F1111","J0000","J1111","J1101")),
        ("er","E2_T1","target","sharp",("ref","F0000","F1110","J0000","J1110","J1100")),
        ("lr3","static","target","lr3",("ref","F0000","F0100","F0110","F1110","F1100"))]
    for a in paths:
        components(root,out,*a)
    interaction_plot(detail,out)
    base=Path(__file__).resolve().parent
    files=[root/"scores.json",root/"effects.json",root/"lr3_table_checks.json",base/"ablation125b.json"]
    files.extend(root.glob("training/*/*/summary.json"))
    files.extend(root.glob("delivery/*.json"))
    for p in files:
        name=p.name if p.name!="summary.json" else f"training_{p.parent.parent.name}_{p.parent.name}.json"
        (out/name).write_text(p.read_text(encoding="utf-8"),encoding="utf-8",newline="\n")
    cams=sorted((root/"render").rglob("*.npz"))
    assert len(cams)==30,len(cams)
    checks={p.stem:obj(p) for p in sorted((root/"checks").glob("*.json"))}
    assert len(checks)==30 and max(v["low"] for v in checks.values())<5e-6
    assert max(n for v in checks.values() for n in v["historical"].values())<5e-6
    for p in cams:
        with np.load(p) as z:
            assert all(np.isfinite(z[k]).all() for k in z.files),p
    files=[*cams,*sorted((root/"reference").rglob("*.npz")),*sorted((root/"training").rglob("*.pt"))]
    previous=base.parents[1]/"evaluation"/"125B"
    originals={p.name:sha(p) for p in (previous/"manifest.json",previous/"provenance.json",previous/"protocol125b.json")}
    record=dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                camera_and_history_replay=checks,previous_review_assets_sha256=originals,
                files_sha256={str(p.relative_to(root)):sha(p) for p in files})
    (out/"provenance.json").write_text(json.dumps(record,indent=1)+"\n",encoding="utf-8",newline="\n")
    photometric_interactions(root,out)
    index(out,detail)


def manifest(out):
    m={p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name not in (".gitattributes","manifest.json")}
    (out/"manifest.json").write_text(json.dumps(m,indent=1)+"\n",encoding="utf-8",newline="\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--manifest-only",action="store_true")
    a=p.parse_args()
    manifest(a.out) if a.manifest_only else pack(a.root,a.out)
