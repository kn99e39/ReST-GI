"""Build the WL123C reviewer evidence from the frozen raw records."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
OUT=REPO/"evaluation"/"123C"
LUMA=np.array([.2126,.7152,.0722])
METHODS={
    "native":"Native refined final", "glossy_native":"Native coarse final", "pre_head":"Pre-head sender", "h1":"Pre-head sender",
    "h2_both":"Refined sender + final", "h2_intermediate":"Refined sender + coarse final",
    "pc":"Coarse sender + final", "post_radiance":"Radiance interpolation",
    "post_factor":"Post-head factor interp.", "refined":"Existing refined sender", "coarse":"Coarse sender",
}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def renderer(root, fname, arms, title):
    z=np.load(root/fname)
    modes=("high","complete")
    panels={}
    for mode in modes:
        ts={"ref":z[f"ref_{mode}" if f"ref_{mode}" in z.files else f"{mode}_ref"] @ LUMA}
        ts.update({a:z[f"{mode}_{a}"] @ LUMA for a in arms})
        mask=z["mask_near"] if "mask_near" in z.files else None
        if mask is None and "native" in ts:
            ts={("glossy_native" if a=="native" else a):v for a,v in ts.items()}
        if mask is not None:
            y,x=np.nonzero(mask)
            if len(x):
                c=(int(y.min()),int(y.max())+1,int(x.min()),int(x.max())+1)
                h,w=mask.shape
                # Use a shared crop with enough floor and silhouette for context.
                box=(slice(max(c[0]-90,0),min(c[1]+80,h)),slice(max(c[2]-70,0),min(c[3]+70,w)))
                ts={a:v[box] for a,v in ts.items()}
        panels[mode]=ts
    return title,panels


def render_fig(path,title,mode,views,scale):
    names=list(views)
    fig,axs=plt.subplots(2,len(names),figsize=(3.3*len(names),6.4),layout="constrained")
    black=1e-9
    white=max(float(np.quantile(views["ref"],.99)),black)
    for j,a in enumerate(names):
        val=views[a]
        axs[0,j].imshow(np.maximum(val,0),cmap="gray",norm=colors.PowerNorm(.45,vmin=0,vmax=white))
        im=axs[1,j].imshow(np.abs(val-views["ref"]),cmap="magma",norm=colors.PowerNorm(.5,vmin=0,vmax=scale))
        axs[0,j].set_title("Physical reference" if a=="ref" else METHODS[a],fontsize=10)
        for i in (0,1):
            axs[i,j].set_xticks([])
            axs[i,j].set_yticks([])
    axs[0,0].set_ylabel("Luminance")
    axs[1,0].set_ylabel("Absolute residual")
    fig.colorbar(im,ax=list(axs[1]),label="Linear luminance",fraction=.024,pad=.018)
    fig.suptitle(f"{title} | {mode.upper()} radiance",fontsize=16)
    fig.savefig(path,dpi=165)
    plt.close(fig)


def direction_fig(path,rec,title):
    arms=("coarse","post_radiance","pre_head")+(("refined",) if "refined" in rec["shape"] else ())
    shape=rec["shape"]
    raw={"ref":np.array(shape["coarse"]["ref_histogram"])}
    raw.update({a:np.array(shape[a]["histogram"]) for a in arms})
    vmax=max(float(x.max()) for x in raw.values())
    fig,axes=plt.subplots(1,len(raw),figsize=(3.2*len(raw),3.2),layout="constrained")
    for ax,(name,values) in zip(axes,raw.items()):
        im=ax.imshow(values,origin="lower",aspect="auto",extent=(-180,180,0,1),cmap="viridis",
                     norm=colors.PowerNorm(.45,vmin=0,vmax=vmax))
        ax.set_title("Physical reference" if name=="ref" else METHODS[name],fontsize=10)
        ax.set_xlabel("Local azimuth (degrees)")
    axes[0].set_ylabel("Local direction cosine")
    fig.colorbar(im,ax=list(axes),label="Weighted received luminance",fraction=.034)
    fig.suptitle(title)
    fig.savefig(path,dpi=175)
    plt.close(fig)


def loss_plot(path, records):
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout="constrained")
    names=list(records)
    for ax,metric,title in zip(axes,("direct","e1"),("Physical sender queries","Receiver incident E1")):
        for arm in ("coarse","post_radiance","pre_head","refined"):
            y=[records[n][metric].get(arm,{}).get("target",{}).get("rel_l1",np.nan) for n in names]
            ax.plot(np.arange(len(names)),y,"o-",label=METHODS[arm])
        ax.set_xticks(np.arange(len(names)), [n.replace("_CAR"," / CAR").replace("_860"," / 860") for n in names],rotation=25,ha="right")
        ax.set_ylabel("Target relative L1")
        ax.set_title(title)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(path,dpi=180)
    plt.close(fig)


def make(root,out,freeze):
    out.mkdir(parents=True,exist_ok=True)
    summary=read(root/"summary.json")
    protocol=read(HERE.parent/"protocol123c.json")
    records={f"{s}_{c}":read(root/f"{s}_{c}.json") for s,c in protocol["jobs"]}
    fixtures=[("physical_sender_and_E1_error.png","Direct sender and receiver incident error",
               "Target positions and physical labels are shared. Lower is better. Reference precision is reported in the case records.")]
    loss_plot(out/fixtures[0][0],records)
    for rec,title,slug in (("N5_CAR1","SSS contact room sender direction profile","sss_near_floor_sender"),
                           ("E2_T1_8601","Sharp panel sender direction profile","glossy_sharp_panel_sender")):
        name=f"{slug}_angle_reference_and_arms.png"
        direction_fig(out/name,records[rec],title)
        fixtures.append((name,title,"Weighted samples projected into local direction coordinates. The cells shown are reporting bins."))
    frames=[
        ("frames_N5_W0_CAR1.npz",("native","h1","h2_both"),"SSS near-contact room","sss_near_contact"),
        ("frames_E2_T1_8601.npz",("native","h1"),"Sharp glossy room","glossy_sharp_panel"),
    ]
    renders=[(renderer(root,file,arms,title),slug) for file,arms,title,slug in frames if (root/file).exists()]
    residual=max(float(np.abs(v-views["ref"]).max()) for ((_,modes),_) in renders for views in modes.values() for a,v in views.items() if a!="ref")
    for ((title,modes),slug) in renders:
        for mode,views in modes.items():
            name=f"{slug}_{mode}_physical_reference_learned_arms_and_residual.png"
            render_fig(out/name,title,mode,views,residual)
            fixtures.append((name,f"{title} {mode.upper()}","View exposure is matched across arms. Absolute residuals share the same scale."))
    sources=[HERE.parent/"protocol123c.json",root/"summary.json",root/"chain.status",root/"rigid.json",root/"scale_supplement.json"]
    sources.extend(root/f"{s}_{c}.json" for s,c in protocol["jobs"])
    sources.extend(sorted(root.glob("frame_*.json")))
    for source in sources:
        if source.exists():
            shutil.copyfile(source,out/source.name)
    table=[]
    for name,r in records.items():
        t=[]
        for a in ("coarse","post_radiance","pre_head","refined"):
            if a in r["direct"]:
                t.append(f"{r['direct'][a]['target']['rel_l1']:.3f} / {r['e1'][a]['target']['rel_l1']:.3f}")
            else:
                t.append("—")
        table.append(f"<tr><th>{html.escape(name.replace('_CAR',' / CAR'))}</th>"+''.join(f"<td>{v}</td>" for v in t)+"</tr>")
    outcome=" · ".join(f"{name.replace('_',' ')} {v['verdict'].replace('_',' ')}" for name,v in summary["physics"].items())
    figures="\n".join(f'<figure><h2>{html.escape(title)}</h2><img src="{file}" alt="{html.escape(title)}"><figcaption>{html.escape(cap)}</figcaption></figure>'
                      for file,title,cap in fixtures)
    style="""
@page {size:A4 landscape;margin:13mm}
body {font:15px/1.45 system-ui,sans-serif;color:#192836;max-width:1100px;margin:22px auto}
h1 {font-size:2rem;margin:0 0 14px} h2 {font-size:1.25rem;margin:0 0 10px}
table {border-collapse:collapse;width:100%;margin:12px 0} th,td {border-bottom:1px solid #ccd5dd;padding:5px 8px;text-align:right}
th:first-child {text-align:left} small {color:#53677a} figure {margin:30px 0 0}
figure img {display:block;max-height:143mm;max-width:100%;object-fit:contain;margin:auto} figcaption {margin-top:8px}
@media print {body {margin:0} figure {break-before:page;break-inside:avoid;margin:0}}
"""
    (out/"index.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>WL123C ECRO Internal Factor Utilization</title><style>{style}</style>
<body><small>ReST-GI / dielectric research line / learned SSS and glossy fixtures</small>
<h1>WL123C ECRO Internal Factor Utilization</h1>
<p><strong>{outcome}</strong></p>
<p>Freeze <code>{html.escape(freeze)}</code>. Both interventions use existing weights and source state.
Dielectric checkpoint behavior was unmeasured. The table reports SSS and glossy oracle-reference quality.</p>
<table><thead><tr><th>Fixture</th><th>Coarse</th><th>Radiance interp.</th><th>Pre-head</th><th>Refined sender</th></tr></thead>
<tbody>{''.join(table)}</tbody></table>
<p>Each cell gives target direct sender / incident E1 relative L1. The case records include split agreement and measured RTX 5080 costs.
Displayed absolute residuals share the scale [0, {residual:.5g}] in linear luminance.</p>
<p><a href="protocol123c.json">Protocol</a> · <a href="summary.json">Gate results</a> ·
<a href="manifest.json">Evidence manifest</a></p>{figures}</body></html>""",encoding="utf-8")
    return float(residual)


def seal(out,freeze):
    from re import findall
    h=(out/"index.html").read_text(encoding="utf-8")
    m={"batch":"WL123C","freeze":freeze,"figures":h.count("<figure>"),
       "absolute_residual_scale_for_display":float(findall(r"scale \[0, ([^\]]+)\]",h)[0]),
       "artifacts":{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name!="manifest.json"}}
    assert "index.pdf" in m["artifacts"]
    (out/"manifest.json").write_text(json.dumps(m,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("freeze")
    cli.add_argument("--seal",action="store_true")
    args=cli.parse_args()
    if args.seal:
        seal(OUT,args.freeze)
    else:
        make(args.root,OUT,args.freeze)
