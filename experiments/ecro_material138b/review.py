"""Produce the WL138B review from the frozen R0/R1/R2 comparisons."""

import argparse
import json
import shutil
import sys

import numpy as np

from train import ROOT, RAW, HERE, P, digest, record

sys.path.insert(0,str(HERE.parent/"ecro_use138"))
import review_84_101 as review


OUT=ROOT/"evaluation/138B"
GROUPS=(
    ("WL84 coated materials","coat",P["fixtures"]["wl84"]["cases"]),
    ("WL101 Mirror Like","near",["near_0","near_1"]),
    ("WL101 SSS Sphere","sss",["sss_0","sss_2"]),
    ("WL138 finite area light","area",P["fixtures"]["area"]["cases"]),
)
HEADS=(("WL138B · Common CoFLO transport",)
       +tuple(h for title,_,_ in GROUPS for h in (title,title+" · Transport orders"))
       +("WL138B · Qualification and costs",))
STYLE=review.STYLE.replace("WL138 · Original WL84 and WL101 scenes","WL138B · Common CoFLO")
STYLE+="@media print{section+section figure img{max-height:109mm}}"


def read(key):
    return json.loads((RAW/(key+".json")).read_text(encoding="utf-8"))


def pct(x):
    return f"{100*x:.2f}%"


def ref_full(a):
    return a.sum(-2) if a.ndim==5 else a


def edit_stats():
    rows=[]
    for first,second in (("near_0","near_1"),("sss_0","sss_2"),("baseline","light_moved"),("baseline","sphere_moved")):
        with np.load(RAW/(first+".npz")) as old,np.load(RAW/(second+".npz")) as new:
            a=old["learned"][...,:4,:].sum(-2)
            u=new["learned"][...,:4,:].sum(-2)
            b=ref_full(new["reference"])
            mask=new["mask_stationary"] if "mask_stationary" in new else new["mask_floor_crop"]
            def metric(x,y,roi):
                return float(np.linalg.norm(x.mean(0)[roi]-y.mean(0)[roi])/np.linalg.norm(y.mean(0)[roi]))
            f=np.ones(mask.shape,bool)
            changed=u-a
            rows.append(dict(pre_edit=first,updated_edit=second,stale_full=metric(a,b,f),updated_full=metric(u,b,f),
                             stale_region=metric(a,b,mask),updated_region=metric(u,b,mask),
                             region_change=float(np.linalg.norm(changed.mean(0)[mask])/np.linalg.norm(b.mean(0)[mask])),
                             parameter_hashes_identical=read(first)["parameters"]==read(second)["parameters"]))
    record("edit_metrics",rows)
    return rows


def images(title,key,names):
    visual, orders, rows, paths=[],[],[],[]
    frames=[]
    for name in names:
        with np.load(RAW/(name+".npz")) as arrays:
            learned=arrays["learned"].mean(0)
            truth=ref_full(arrays["reference"]).mean(0)
            frames.append((name,learned,truth,arrays["comparison"]))
        a=read(name)
        region=next(k for k in a["metrics"] if k!="full")
        f,g=a["metrics"]["full"]["total"],a["metrics"][region]["total"]
        more=a["metrics"].get("highlight",{}).get("total")
        rows.append((name,pct(f["raw_l2"]),pct(f["corrected_l2"]),region,pct(g["corrected_l2"]),
                     f'{g["energy_ratio"]:.3f}',f'{more["energy_ratio"]:.3f}' if more else "—"))
        p=a["path_energy_fraction"]
        paths.append((name,*(pct(p[k]) for k in ("learned","repeated","diffuse_glossy","glossy_diffuse","glossy_glossy","surface_medium_surface"))))
    scale=max(float(np.percentile(review.luminance(frames[0][2]),95)),1e-8)
    span=max(float(np.percentile(np.abs(review.luminance(frames[0][1][...,:4,:].sum(-2)-frames[0][2])),98)),1e-8)
    neutral=np.array([.92,.94,.94])
    for name,learned,truth,r1 in frames:
        image=learned[...,:4,:].sum(-2)
        diff=np.clip(review.luminance(image-truth)/span,-1,1)
        hue=np.where(diff[...,None]<0,[.10,.38,.67],[.78,.30,.12])
        error=neutral+np.abs(diff[...,None])*(hue-neutral)
        visual.append((name,[review.tone(k,scale) for k in (image,truth,r1)]+[error]))
        orders.append((name,[review.tone(learned[...,k,:],scale) for k in (1,2,3,4,5)]))
    labels={"test83_iid_1_L2":"IID 1 · L2", "test83_iid_0_L2":"IID 0 · L2", "test83_hard_1_L1":"Hard 1 · L1",
            "near_0":"State 0","near_1":"State 1","sss_0":"State 0","sss_2":"State 2","baseline":"Baseline",
            "light_moved":"Light moved","sphere_moved":"Sphere moved"}
    def column_layout(data,headings):
        return [(heading,[row[1][i] for row in data]) for i,heading in enumerate(headings)]
    row_labels=[labels[n] for n in names]
    review.montage(key+"_comparison",column_layout(visual,("R2 · CoFLO","R0 · independent","R1 / archive","R2 − R0")),row_labels)
    review.montage(key+"_transport",column_layout(orders,("E1","E2","H, events 3+","Learned paths","Repeated learned")),row_labels)
    r1_role="The archive row is the original WL138 4096 spp physical witness." if key=="area" else "R1 is the frozen WL138 material-specific fitted render."
    page=review.section(title,
        "<p>512 × 512 frames with common exposure within this group. "+r1_role+" Blue and orange indicate negative and positive luminance differences.</p>"
        +review.rendered_image(key+"_comparison",f"Original scene settings. Signed differences clip at ±{span:.3g} linear luminance.")
        +review.table(("Fixture","Full raw L2","Full corrected L2","Region","Region corrected L2","Region energy","Highlight energy"),rows)
        +"<p>Corrected errors account for split disagreement. Zero indicates unresolved excess at this budget. "
        +" ".join(f"<a href='{name}.json'>{name}</a>" for name in names)
        +(" · <a href='highlights.json'>Highlight location and spread</a>" if key=="coat" else "")+"</p>")
    transport=review.section(title+" · Transport orders",
        review.rendered_image(key+"_transport","R2 contribution layers shown with the full-image exposure.")
        +review.table(("Fixture","Learned","Repeated","Diffuse → glossy","Glossy → diffuse","Glossy → glossy","Surface → medium → surface"),paths)
        +"<p>Percentages report full-frame energy on each path support. Classes can overlap. Material order is camera-to-source. "
         "Ballistic transmission and visible emission use physical measures.</p>")
    return page+transport


def highlights():
    rows=[]
    for name in P["fixtures"]["wl84"]["cases"]:
        with np.load(RAW/(name+".npz")) as z:
            mask=z["mask_highlight"]
            xy=np.stack(np.nonzero(mask)[::-1],-1)
            images=(z["learned"].mean(0)[...,:4,:].sum(-2),z["reference"].mean(0),z["comparison"])
            points=[]
            for image in images:
                w=review.luminance(image[mask])
                center=np.average(xy,axis=0,weights=w)
                spread=np.sqrt(np.average(np.sum((xy-center)**2,axis=-1),weights=w))
                points.append(dict(x=float(center[0]),y=float(center[1]),rms_radius=float(spread)))
        displ=np.hypot(points[0]["x"]-points[1]["x"],points[0]["y"]-points[1]["y"])
        rows.append(dict(case=name,role="descriptive centroid and spread within the frozen WL84 highlight mask",
                         pixel_displacement=float(displ),r2=points[0],r0=points[1],r1=points[2]))
    record("highlights",rows)


def verdict():
    rows=(
        ("Common material execution","SUPPORTED","One repeated source, intrinsic action, geometry and camera graph executes all four fixture families."),
        ("Material conditioning","PARTIALLY_SUPPORTED","The same generators handle multiple descriptors. The coated response predictor misses held responses."),
        ("Held descriptor generality","PARTIALLY_SUPPORTED","Held diffuse, glossy and SSS local responses are measured. Coating errors remain large."),
        ("Coated response fidelity","NOT_SUPPORTED","The per-material control succeeds in the same chart. The shared material predictor does not recover it."),
        ("Diffuse and glossy response","SUPPORTED","Fitted cosine amplitude and joint masking qualify on the tested bases and scene materials."),
        ("Mirror-like sharp interreflection","PARTIALLY_SUPPORTED","Checker structure and panel E2 are reproduced. Higher-order pixel comparison is noise-limited."),
        ("SSS transport","PARTIALLY_SUPPORTED","The learned exit kernel composes with surfaces. Sphere-region energy and spatial fidelity are insufficient."),
        ("Heterogeneous composition","SUPPORTED","Measured mixed diffuse/glossy and surface/medium receiver paths use fitted actions."),
        ("Repeated functional transport","SUPPORTED","Measured energy traverses multiple learned responses and successive geometry flights."),
        ("Scene-level learned rendering","PARTIALLY_SUPPORTED","Actual renders cover all original fixtures. Coat and sphere fidelity prevent common-framework adoption."),
        ("Area-light transport","SUPPORTED","The existing rectangular source and both edits run through the common graph with measured indirect readout."),
        ("Frozen-parameter dynamic reuse","PARTIALLY_SUPPORTED","Parameter hashes are preserved through full rebuilds. Selective transport-state reuse was not evaluated."),
        ("Existing dielectric compatibility","SUPPORTED","Four focused WL130B checks pass on the unchanged dielectric path."),
    )
    record("verdict", {name:{"status":status,"evidence":text} for name,status,text in rows})
    raw=read("ablation")
    mc=read("medium_capacity")["region"]
    return review.section(HEADS[-1],
        review.table(("Capability","Verdict","Basis"),rows)
        +f"<p>Shared-stream ablations remove {pct(raw[0]['region_removed_energy'])} of the tested coating object energy and "
         f"{pct(raw[1]['region_removed_energy'])} of the tested sphere energy when the corresponding fitted response component is removed. "
         f"The same-chart exact-descriptor SSS control has {pct(mc['corrected_l2'])} sphere-region L2. "
         "<a href='ablation.json'>Ablations</a> · <a href='medium_capacity.json'>SSS capacity control</a></p>"
        +"<p>Training and per-scene timings, checkpoint hashes and render resource measurements are recorded alongside the source arrays. "
         "The candidate remains unadopted. <a href='resources.json'>Environment and resource measurements</a></p>")


def build():
    OUT.mkdir(parents=True,exist_ok=True)
    edits=edit_stats()
    highlights()
    training, comparisons, medium, other, d=[read(k) for k in
        ("coat_fit","coat_capacity","medium_fit","surface_fit","dielectric_checks")]
    table=[(k["case"],pct(k["conditional_l2"]),pct(k["oracle_l2"])) for k in comparisons]
    head=review.section(HEADS[0],
        "<p>The same graph binds material descriptors, applies intrinsic actions, creates outgoing atoms and repeatedly couples them "
        "through scene geometry. Camera evaluation accumulates emission, first, second and higher events. "
        "A learned joint exit kernel handles scattered SSS flux. The uncollided atom retains the physical chord and optical depth.</p>"
        +review.table(("Held coating","Conditioned L2","Same-chart oracle L2"),table)
        +f"<p>Coating training used {len(training['train'])} descriptors. Held diffuse coefficient L2 is {other['held_diffuse_l2']:.2e}. "
         f"Held directional masking L2 is {other['correlated_l2']:.2e} for correlated GGX and {other['separable_l2']:.2e} for separable GGX. "
         f"Held joint transfer error on the fixture medium is {pct(medium['held'][0]['debiased_l2'])}.</p>"
        +review.table(("Edit","Stale full L2","Updated full L2","Stale region L2","Updated region L2","Parameters"),
                      [(x["updated_edit"],pct(x["stale_full"]),pct(x["updated_full"]),
                        pct(x["stale_region"]),pct(x["updated_region"]),"Frozen" if x["parameter_hashes_identical"] else "Changed") for x in edits])
        +f"<p>Each edited state uses full recomputation. The original dielectric path passed {sum(v['pass'] for v in d.values())}/{len(d)} focused checks. "
         "<a href='protocol.json'>Frozen protocol</a> · <a href='edit_metrics.json'>Edit metrics</a> · <a href='dielectric_checks.json'>Dielectric checks</a></p>")
    html=head+"".join(images(title,key,names) for title,key,names in GROUPS)+verdict()
    (OUT/"index.html").write_text("<!doctype html><html lang='en'><meta charset='utf-8'><title>WL138B</title><style>"
                                +STYLE+"</style><body>"+html+"</body></html>",encoding="utf-8")
    shutil.copyfile(HERE/"protocol.json",OUT/"protocol.json")
    for filename in RAW.glob("*.json"):
        shutil.copyfile(filename,OUT/filename.name)
    proofs={k:digest(RAW/(k+".npz")) for k in ("coat","surface","medium")}
    (OUT/"checkpoint_sha256.json").write_text(json.dumps(proofs,indent=2)+"\n",encoding="utf-8")


def print_pdf():
    review.print_pdf()
    path=OUT/"manifest.json"
    manifest=review.read(path)
    manifest["raw_source_sha256"]={name:d for name,d in manifest["raw_source_sha256"].items()
                                    if name.endswith((".npz",".json"))}
    path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--print",action="store_true")
    review.OUT,review.RAW,review.QA,review.HEADS=OUT,RAW,RAW/"qa",HEADS
    (print_pdf if cli.parse_args().print else build)()
