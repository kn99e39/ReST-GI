"""Qualitative plates from actual Stage A witnesses and archived component renders."""

import json
import numpy as np

from analyze118h import ROOT, T, G

from visual118g import (MUTED, display, history, label, overlay,
                        paste_frame, plate, roi)


def point_figures(raw, out, hist, matches):
    data = G.pack(raw/"point_witnesses.npz")
    views = (3,4)
    cohorts = [(data["view"] == v)&(data["region"]==0) for v in views]
    fields = ("qexact","qbin","parent","projected","volume")
    means = {k:data[k].mean(0) for k in fields}
    both = cohorts[0]|cohorts[1]
    white = max(np.quantile(means["qbin"][both].max(1),.99),1e-20)
    residuals = {k:means[k]-means["qbin"] for k in ("projected","volume")}
    error_white = max(np.quantile(np.concatenate([np.abs(v[both].sum(1)) for v in residuals.values()]),.98),1e-20)
    full = hist["ref_e1"]+hist["ref_e2"]+hist["ref_high"]
    p, draw = plate(458, "BMW27 point-source HIGH at the same sampled pixels",
                    "Independent principal-reflector queries. The five columns share one RGB display scale.")
    e, edraw = plate(495,"Surface separation and the residual after projection",
                     "Blue underestimates Qbin, orange overestimates it. Both residual columns share one signed scale.")
    rgb_labels = ("Live physical","Bin-mean physical","Parent","8 x 8 projected","4 x 4 x 4")
    err_labels = ("Bin-mean physical","8 x 8 minus bin","4 x 4 x 4 minus bin","Collision separation")
    for i,n in enumerate(rgb_labels):
        label(draw,(20+242*i,85),n,21,bold=True)
    for i,n in enumerate(err_labels):
        label(edraw,(20+303*i,85),n,21,bold=True)
    scales = []
    for i,(v,sel) in enumerate(zip(views,cohorts)):
        y = 118+i*165
        pixels = data["pixel"][sel]
        crop = roi(pixels)
        base = full[matches[v]]
        for j,k in enumerate(fields):
            p.paste(overlay(base,means[k][sel],pixels,crop,(222,125),white),(20+242*j,y))
        ey = 118+i*178
        for j,k in enumerate(("qbin","projected","volume")):
            vals = means[k] if j==0 else residuals[k]
            e.paste(overlay(base,vals[sel],pixels,crop,(256,144),white if j==0 else error_white,j!=0),(20+303*j,ey))
        # Separation colors are categorical and use the same real camera coordinates.
        flag = data["separated"][sel]
        collision = data["collision"][sel]
        colors = np.where(flag[:,None],[.14,.68,.46],
                          np.where(collision[:,None],[.98,.60,.14],[.26,.30,.36]))
        e.paste(overlay(base,colors,pixels,crop,(256,144),1.),(929,ey))
        caption = f"Yaw {(-8,8)[i]:+} deg  |  {len(pixels)} states, {len(np.unique(pixels))} pixels"
        label(draw,(20,y+129),caption,19)
        label(edraw,(20,ey+147),caption,17)
        scales.append(dict(view=v,historical=int(matches[v]),crop_xyxy=crop))
    label(draw,(20,438),"Only the outlined pixels contain WL118H results. The muted WL118E frame is for orientation.",17,MUTED)
    label(edraw,(20,474),"Separation key: green = split pair, amber = still colliding, muted gray = no collision identified.",17,MUTED)
    p.save(out/"bmw_point_projections.png", optimize=True)
    e.save(out/"bmw_collision_and_residual.png", optimize=True)
    return dict(views=scales,rgb_asinh_white=float(white),signed_rgb_asinh_limit=float(error_white),
                checkpoint_sha256=T.digest(raw/"point_witnesses.npz"))


def component_plate(out, name, title, subtitle, rows, crop, white):
    x0,y0,x1,y1 = crop
    w = 272
    height = min(254,round(w*(y1-y0)/(x1-x0)))
    if height < round(w*(y1-y0)/(x1-x0)):
        w = round(height*(x1-x0)/(y1-y0))
    page, dr = plate(114 +(height+41)*len(rows),title,subtitle)
    for i,n in enumerate(("E1  ·  first event","E2  ·  second event","HIGH  ·  later events","TOTAL  ·  E1 + E2 + HIGH")):
        label(dr,(20+303*i,80),n,21,bold=True)
    for j,(caption, fields) in enumerate(rows):
        y = 114+j*(height+41)
        for i,values in enumerate(fields):
            x = 20 + 303*i +(272-w)//2
            paste_frame(page,display(values,white,15),(x,y),(w,height),crop)
        label(dr,(20,y+height+4),caption,18,MUTED)
    page.save(out/name,optimize=True)


def component_shares(components, selector):
    sums = np.array([v[selector].sum(dtype=np.float64) for v in components])
    return (sums/sums.sum()).tolist()


def bmw_historical(raw, out):
    meta = json.loads((ROOT/"results/ecro_high118g/raw69/bmw/identity.json").read_text())["previous"]
    hist,matches,identity = history("bmw",meta)
    matched = matches[4]
    ref = [hist[k][matched] for k in ("ref_e1","ref_e2","ref_high")]
    local = [hist[k][matched] for k in ("e1","e2")]
    tuples = [ref, [*local,hist["native"][matched]], [*local,hist["candidate"][matched]]]
    rows = [(name,[*c,sum(c)]) for name,c in zip(("Physical reference","Native 1 x 1 oracle","WL118E frozen 2 x 2 oracle"),tuples)]
    witness = G.pack(raw/"point_witnesses.npz")
    crop = roi(witness["pixel"][(witness["view"]==4)&(witness["region"]==0)])
    x0,y0,x1,y1 = crop
    white = float(np.quantile(sum(ref)[y0:y1,x0:x1],.995))
    component_plate(out,"bmw_historical_components.png","BMW27 headlight crop, historical HIGH ownership",
                    "WL118E yaw +8 deg, native lights. The same exposure applies to every component and arm.",
                    rows,crop,white)
    values = {label_:component_shares(c,np.s_[y0:y1,x0:x1]) for label_,c in zip(
              ("physical","native","historical_2x2"),tuples)}
    high_white = float(np.quantile(ref[-1][y0:y1,x0:x1],.99))
    errors = [(np.abs(c[-1]-ref[-1])).mean(-1) for c in tuples[1:]]
    error_white = float(np.quantile(np.stack([x[y0:y1,x0:x1] for x in errors]),.99))
    image, draw = plate(412,"Historical HIGH detail under its own exposure",
                        "Both oracle columns use the physical HIGH exposure. Absolute errors use a separate common scale.")
    for i,title in enumerate(("Physical HIGH","Oracle HIGH","Absolute HIGH error")):
        label(draw,(20+i*404,85),title,21,bold=True)
    for i,(which,c,res) in enumerate(zip(("Native 1 x 1","WL118E 2 x 2"),tuples[1:],errors)):
        y = 117+i*143
        for j,a in enumerate((display(ref[-1],high_white,10),display(c[-1],high_white,10),
                              display(np.repeat(res[:,:,None],3,axis=2),error_white,10))):
            paste_frame(image,a,(20+404*j,y),(222,125),crop)
        label(draw,(266,y+10),which,19,MUTED)
    image.save(out/"bmw_historical_high.png",optimize=True)
    identity.update(crop_xyxy=crop,view=matched,rgb_shares=values,asinh_white=white,
                    high_asinh_white=high_white,high_absolute_error_white=error_white)
    return identity,hist,matches


def historical_planar(out):
    home = ROOT/"results/ecro_nearmirror93e/results"
    roi_file = home/"maps_1024.npz"
    maps = G.pack(roi_file)
    region = maps["roi"]
    box = (0,195,421,811)
    seeds = (931500,931501)
    sources = {str(roi_file.relative_to(ROOT)):T.digest(roi_file)}
    cases = {}
    for material in ("G010","S1","ECRO8602"):
        reps = []
        for variant in ("bx38", "none") if material != "ECRO8602" else ("bx38",):
            components = []
            for s in seeds:
                f = home/"renders"/f"{material}_{variant}_1024_{s}.npz"
                sources[str(f.relative_to(ROOT))] = T.digest(f)
                b = G.pack(f)
                components.append([b[k] for k in ("e1","e2","hl" if material=="ECRO8602" else "h")])
            reps.append(np.mean(components,axis=0))
        cases[material] = reps
    rows = []
    stats = {}
    mask = region&(maps["edge"]>.04)
    bright = maps["parity"].astype(bool)
    for material,title in (("G010","Physical low-roughness GGX (alpha .01)"),
                           ("S1","Physical historical S1"),("ECRO8602","Frozen learned ECRO, historical S1")):
        vals = cases[material][0]
        rows.append((title,[*vals,vals.sum(0)]))
        stats[material] = dict(rgb_shares=component_shares(vals,region))
        if len(cases[material])>1:
            ratio = vals[1].mean(-1)/np.maximum(cases[material][1][1].mean(-1),1e-12)
            dark,light = float(np.median(ratio[mask&~bright])),float(np.median(ratio[mask&bright]))
            stats[material]["physical_E2_checker_contrast"]=(light-dark)/(light+dark)
    white = float(np.quantile(rows[0][1][-1][region],.99))
    component_plate(out,"planar_historical_components.png","Textured planar reflection, historical WL93E",
                    "The same checker ROI and exposure across columns. The G010 E2 comparison is prospectively qualified.",
                    rows,box,white)
    return dict(sources_sha256=sources,crop_xyxy=box,event_scope="1, 2, 3–6",raw_resolution=1024,replicas=seeds,
                asinh_white=white,qualified="G010 E2 reflection only",regions=stats)


def native_path(raw,out):
    path = raw/"native/audit.json"
    audit = json.loads(path.read_text())
    hit = audit["symbolic_peak"]
    vertices = [v for v in audit["scalar_path"] if v["event"] <= audit["peak_event"]]
    p = np.array([v["position"] for v in vertices[:-1]]+[hit["position"],hit["emitter_pos"]])
    archive = G.pack(raw/"native_witnesses.npz")
    old, new = archive["archived_lanes"].sum(-1), archive["independent"].sum(-1).ravel()
    image, draw = plate(422,"Native-source outlier: event 6 on the glossy body",
                        "Archived proposal 2922. The symbolic peak event exactly reproduces the inherited HIGH buckets.")
    label(draw,(20,90),"Traced event locations (world X / Y)",22,bold=True)
    label(draw,(610,90),"RGB sum per proposal (log scale)",22,bold=True)
    loc = p[:,:2]
    bound = max(np.ptp(loc[:,0]),np.ptp(loc[:,1]),1.)
    center = .5*(loc.min(0)+loc.max(0))
    normalized = (loc-center)*207/bound*np.array([1,-1])
    coords = normalized+[280,260]
    draw.rectangle((20,127,579,391), fill="#e8eef0")
    draw.line([tuple(x) for x in coords[:-1]], width=4, fill="#305c76")
    draw.line([tuple(x) for x in coords[-2:]], width=4, fill="#bd5d1a")
    # Several headlight bounces are too close together to label individually here.
    for x,y in coords[:-2]:
        draw.ellipse((x-4,y-4,x+4,y+4),fill="#305c76",outline="white")
    x,y = coords[0]
    label(draw,(max(29,x-195),y+17),"Events 2–5  ·  reflector / glass",17,MUTED)
    for (x,y), n in zip(coords[-2:],("6  Glossy body","Emitter sample")):
        draw.ellipse((x-6,y-6,x+6,y+6), fill="#bd5d1a")
        label(draw,(x+12,y-13),n,18,"#874012",True)
    axis = lambda val: 630 + (np.log10(val)+4)*69
    for power in range(-4,5):
        x = axis(10.**power)
        draw.line((x,149,x,339),fill="#c2d0d6")
        label(draw,(x-12,343),f"1e{power}",15,MUTED)
    for arr, yy, name, color in ((old,193,"3,072 archived proposals","#305c76"),
                                  (new,280,"131,072 independent proposals","#177b62")):
        pos = arr[arr>0]
        q = np.quantile(pos,[.1,.5,.9,.99,.999,1.])
        x0,x1 = [max(630.,axis(x)) for x in q[[0,-2]]]
        draw.line((x0,yy,x1,yy),fill=color,width=4)
        for x in [max(630.,axis(x)) for x in q[:-1]]:
            draw.ellipse((x-4,yy-4,x+4,yy+4),fill=color)
        x = axis(q[-1])
        draw.ellipse((x-7,yy-7,x+7,yy+7),fill="#bd5d1a")
        label(draw,(615,yy-33),name,18,color,True)
        label(draw,(min(x+9,1115),yy+11),f"max {q[-1]:.3g}",17,"#874012")
    label(draw,(610,381),"Dots show positive quantiles. Orange marks the actual maximum.",16,MUTED)
    image.save(out/"native_peak_path.png",optimize=True)
    return dict(audit_sha256=T.digest(path),emitter_pdf=hit["emitter_pdf"],event=hit["event"],
                old_max=float(old.max()),new_max=float(new.max()))


def figures(raw,out):
    bmw,hist,matches = bmw_historical(raw,out)
    return dict(point=point_figures(raw,out,hist,matches),native=native_path(raw,out),
                historical_bmw=bmw,historical_planar=historical_planar(out))
