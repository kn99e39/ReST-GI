"""WL139C analysis and reviewer package: residual structure of every arm x readout at the medium ROI, boundary-step
excess by boundary class (spatial patch, direction ring, direction sector), within-address structure, renders.

Images at medium-first pixels: total = L1 + L2 + sum of the medium-boundary states read at x1 (the x2 readings at
medium-first pixels are below 0.03 % of the x1 readings and are not part of these reads). C arms carry orders
b1..b5 and receive P's b6 under the same readout, so every arm has support b1..b6; P = q + Y2 + Yh + b6.

  python experiments/coflo139c/analyze139c.py RUN_DIR OUT_DIR [view=sss:0]
"""
import hashlib
import html
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments/ecro_d01b")]
import stats_b as SB                                                    # noqa: E402

G = ROOT / "results/coflo139/phase_d"
ARMS = ["C0", "C1", "C2", "P"]
READ = ["L", "K", "U"]
RLAB = {"L": "lumped (production)", "K": "consistent-mass", "U": "address-uniform"}
ALAB = {"C0": "C0 WL139 medium", "C1": "C1 v2 product", "C2": "C2 physical medium", "P": "P physical on lattice"}
CLASSES = ["patch", "ring", "sector"]
lum = lambda x: x @ np.array([0.2126, 0.7152, 0.0722])


def main(run, out, view="sss:0", boot=300):
    tag = view.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    Z = [np.load(run / f"reads_{tag}_h{h}.npz") for h in range(2)]
    MP = [np.load(run / f"maps_{tag}_h{h}.npz") for h in range(2)]
    rec = [json.loads((run / f"record_{tag}_h{h}.json").read_text()) for h in range(2)]
    R = np.load(G / f"reference/{tag}_R0.npz")["R0"].astype(np.float64)
    Rt = [R[h].sum(0) for h in range(2)]
    med = Z[0]["roi|medium"] & Z[1]["roi|medium"]
    H, W = med.shape
    arms = [a for a in ARMS if f"{a}|q|L" in Z[0].files]
    g = lambda z, k: z[k].astype(np.float64)

    def image(z, arm, r):
        base = g(z, "base|L1") + g(z, "base|L2")
        if arm == "P":
            return base + sum(g(z, f"P|{s}|{r}") for s in ("q", "Y2", "Yh", "b6"))
        b6 = g(z, f"P|b6|{r}") if "P|b6|L" in z.files else 0
        return base + sum(g(z, f"{arm}|{s}|{r}") for s in ("q", "single", "explicit", "learned")) + b6

    A = {(a, r): [image(Z[h], a, r) for h in range(2)] for a in arms for r in READ}
    ref = float(lum((Rt[0] + Rt[1]) / 2)[med].mean())
    resid = {k: [lum(A[k][h]) - lum(Rt[h]) for h in range(2)] for k in A}

    # pixel classes from the modal addresses (both halves): boundary pixels straddle more than one address
    mode = {c: MP[0][f"mode_{c}"].reshape(H, W) for c in CLASSES}
    cnt = {c: np.maximum(MP[0][f"count_{c}"], MP[1][f"count_{c}"]).reshape(H, W) for c in CLASSES}
    inner = med.copy()
    inner[1:, :] &= med[:-1, :]; inner[:-1, :] &= med[1:, :]; inner[:, 1:] &= med[:, :-1]; inner[:, :-1] &= med[:, 1:]
    pairs = []
    for dy, dx in ((0, 1), (1, 0)):
        a_ = inner[:H - dy, :W - dx] & inner[dy:, dx:]
        ys, xs = np.nonzero(a_)
        pairs.append((ys, xs, ys + dy, xs + dx))
    py = np.concatenate([p[0] for p in pairs]); px = np.concatenate([p[1] for p in pairs])
    qy = np.concatenate([p[2] for p in pairs]); qx = np.concatenate([p[3] for p in pairs])
    differ = {c: mode[c][py, px] != mode[c][qy, qx] for c in CLASSES}
    same = ~(differ["patch"] | differ["ring"] | differ["sector"])
    cluster = mode["patch"][py, px]
    uc, cidx = np.unique(cluster, return_inverse=True)
    rng = np.random.default_rng(139)

    def excess(r):
        s0 = r[0][py, px] - r[0][qy, qx]
        s1 = r[1][py, px] - r[1][qy, qx]
        d = s0 * s1
        outv = {}
        sums_same = np.bincount(cidx, d * same, minlength=len(uc)); n_same = np.bincount(cidx, same.astype(float), minlength=len(uc))
        for c in CLASSES:
            sel = differ[c]
            sums = np.bincount(cidx, d * sel, minlength=len(uc)); n = np.bincount(cidx, sel.astype(float), minlength=len(uc))
            est = sums.sum() / max(n.sum(), 1) - sums_same.sum() / max(n_same.sum(), 1)
            bs = []
            for _ in range(boot):
                w = np.bincount(rng.integers(0, len(uc), len(uc)), minlength=len(uc)).astype(float)
                bs.append((w * sums).sum() / max((w * n).sum(), 1) - (w * sums_same).sum() / max((w * n_same).sum(), 1))
            outv[c] = dict(excess=float(est / ref ** 2), se=float(np.std(bs) / ref ** 2),
                           step_rms=float(np.sqrt(max(est, 0)) / ref), pairs=int(sel.sum()))
        outv["same_pairs"] = int(same.sum())
        return outv

    # within-address structure: residual minus its address mean on single-address interior pixels (cross-half)
    single = inner & (cnt["patch"] == 1) & (cnt["ring"] == 1) & (cnt["sector"] == 1)
    addr = (mode["patch"] * 1000 + mode["ring"] * 100 + mode["sector"])[single]
    ua, ai = np.unique(addr, return_inverse=True)

    def within(r):
        x = [r[h][single] for h in range(2)]
        m = [np.bincount(ai, x[h], minlength=len(ua)) / np.bincount(ai, minlength=len(ua)) for h in range(2)]
        d0, d1 = x[0] - m[0][ai], x[1] - m[1][ai]
        return float(np.sqrt(max(np.mean(d0 * d1), 0)) / ref)

    rows = []
    for (a, r), im in A.items():
        st = SB.debiased(im[0], Rt[0], im[1], Rt[1], med)
        r_ = resid[(a, r)]
        sysrms = float(np.sqrt(max(np.mean(r_[0][med] * r_[1][med]), 0)) / ref)
        corr = float(np.corrcoef(r_[0][med], r_[1][med])[0, 1])
        rows.append(dict(arm=a, readout=r, eps=st["eps"], se=st.get("se"), energy=float(lum(im[0] + im[1])[med].sum() / lum(Rt[0] + Rt[1])[med].sum()),
                         systematic_rms=sysrms, half_corr=corr, within_address_rms=within(r_), boundary=excess(r_)))
        b = rows[-1]["boundary"]
        print(f"{a:3s} {r}  eps {st['eps']:.4f}  sys {sysrms:.4f}  corr {corr:.3f}  within {rows[-1]['within_address_rms']:.4f}  " +
              "  ".join(f"{c} {b[c]['step_rms']:.4f} ({b[c]['excess']:+.2e}±{b[c]['se']:.1e})" for c in CLASSES), flush=True)

    # ------------------------------------------------------------------ figures
    ys, xs = np.nonzero(med)
    y0, y1, x0, x1 = ys.min() - 6, ys.max() + 7, xs.min() - 6, xs.max() + 7
    crop = lambda a: a[y0:y1, x0:x1]
    Mres = float(np.percentile(np.abs(np.concatenate([((resid[(a, "L")][0] + resid[(a, "L")][1]) / 2)[med] for a in arms if a != "C0"])), 99.5))
    figs = []
    # boundary overlay mask
    bnd = {c: np.zeros((H, W), bool) for c in CLASSES}
    for c in CLASSES:
        bnd[c][:, :-1] |= mode[c][:, :-1] != mode[c][:, 1:]
        bnd[c][:-1, :] |= mode[c][:-1, :] != mode[c][1:, :]
        bnd[c] &= med
    colors = {"patch": (0, 0, 0), "ring": (0, .6, 0), "sector": (.8, 0, .8)}

    def overlay(ax, which):
        rgba = np.zeros((H, W, 4))
        for c in which:
            rgba[bnd[c]] = (*colors[c], .9)
        ax.imshow(crop(rgba))

    fig, ax = plt.subplots(1, 4, figsize=(16, 4.4))
    for i, c in enumerate(CLASSES):
        ax[i].imshow(crop(np.where(med, mode[c], np.nan)), cmap="tab20", interpolation="nearest")
        overlay(ax[i], [c]); ax[i].set_title(f"modal {c} per pixel with its boundaries", fontsize=8); ax[i].axis("off")
    ax[3].imshow(crop(np.where(med, 1.0, np.nan)), cmap="gray", vmin=0, vmax=2); overlay(ax[3], CLASSES)
    ax[3].set_title("all boundaries: patch black, ring green, sector magenta", fontsize=8); ax[3].axis("off")
    name = f"{tag}_address_maps_patch_ring_sector_boundaries_at_medium_pixels.png"
    fig.savefig(out / name, dpi=130, bbox_inches="tight"); plt.close(fig)
    figs.append((name, "Per-pixel modal address of the camera's first hits on the sphere: spatial patch, direction ring "
                       "(cos θ to the local normal, 4 rings) and direction sector (16 azimuth sectors), with their boundaries."))

    for withb in (False, True):
        fig, ax = plt.subplots(len(arms), 3, figsize=(12.5, 4.1 * len(arms)))
        for i, a in enumerate(arms):
            for j, r in enumerate(READ):
                d = (resid[(a, r)][0] + resid[(a, r)][1]) / 2
                im = ax[i, j].imshow(crop(np.where(med, d, np.nan)), cmap="RdBu_r", vmin=-Mres, vmax=Mres, interpolation="nearest")
                if withb:
                    overlay(ax[i, j], CLASSES)
                row = next(x for x in rows if x["arm"] == a and x["readout"] == r)
                ax[i, j].set_title(f"{ALAB[a]}, {RLAB[r]}\neps {row['eps']:.3f}  systematic {row['systematic_rms']:.3f}", fontsize=8)
                ax[i, j].axis("off")
        fig.subplots_adjust(right=0.9)
        cb = fig.colorbar(im, cax=fig.add_axes([0.92, 0.3, 0.015, 0.4]))
        cb.set_label("total luminance minus R0 (linear)", fontsize=7)
        fig.suptitle(f"{view}: residual of the total image (b1..b6) at medium pixels, mean of two halves, one scale ±{Mres:.3f}"
                     + (" — boundaries overlaid" if withb else ""), fontsize=9)
        name = f"{tag}_residual_by_arm_and_readout{'_with_boundaries' if withb else ''}.png"
        fig.savefig(out / name, dpi=115, bbox_inches="tight"); plt.close(fig)
        figs.append((name, "Residual against R0 of every arm under the three readouts of the same stored moments, on one "
                           "linear scale" + (", with the address boundaries overlaid." if withb else ".")))

    # renders
    tm = lambda x, e: (lambda y: np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055))(np.clip(x * e, 0, 1))
    Rm = (Rt[0] + Rt[1]) / 2
    e = 1.0 / np.percentile(lum(crop(Rm)), 99.5)
    fig, ax = plt.subplots(len(arms), 4, figsize=(13, 3.4 * len(arms)))
    for i, a in enumerate(arms):
        ax[i, 0].imshow(tm(crop(Rm), e)); ax[i, 0].set_title("R0", fontsize=8)
        for j, r in enumerate(READ, 1):
            ax[i, j].imshow(tm(crop((A[(a, r)][0] + A[(a, r)][1]) / 2), e)); ax[i, j].set_title(f"{ALAB[a]}, {RLAB[r]}", fontsize=8)
        for a_ in ax[i]:
            a_.axis("off")
    fig.suptitle(f"{view}: renders (total, b1..b6 at medium pixels), same exposure", fontsize=9)
    name = f"{tag}_renders_by_arm_and_readout.png"
    fig.savefig(out / name, dpi=115, bbox_inches="tight"); plt.close(fig)
    figs.append((name, "Rendered total images (crop around the sphere) of every arm under the three readouts, same exposure."))

    # boundary-step excess chart
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for k, c in enumerate(CLASSES):
        lab, val, err = [], [], []
        for a in arms:
            for r in READ:
                row = next(x for x in rows if x["arm"] == a and x["readout"] == r)
                lab.append(f"{a}-{r}"); val.append(row["boundary"][c]["excess"]); err.append(2 * row["boundary"][c]["se"])
        ax[k].bar(range(len(lab)), val, yerr=err, color=["#4a6fa5" if l.endswith("L") else "#9bb3d4" if l.endswith("K") else "#cfd8e6" for l in lab])
        ax[k].set_xticks(range(len(lab))); ax[k].set_xticklabels(lab, rotation=70, fontsize=7); ax[k].axhline(0, color="#555", lw=.8)
        ax[k].set_title(f"{c} boundaries: squared-step excess / mean² (± 2 SE)", fontsize=8)
    name = f"{tag}_boundary_step_excess_by_class.png"
    fig.savefig(out / name, dpi=120, bbox_inches="tight"); plt.close(fig)
    figs.append((name, "Debiased (cross-half) squared residual step across adjacent pixel pairs whose modal address differs "
                       "in the class, minus the same over same-address pairs, relative to the mean R0 luminance squared; "
                       "error bars 2 SE (patch-clustered bootstrap). L lumped, K consistent, U uniform."))

    # ------------------------------------------------------------------ page
    f3 = lambda v: "—" if v is None else f"{v:.3f}"
    trs = "".join(f"<tr><td>{ALAB[x['arm']]}</td><td>{RLAB[x['readout']]}</td><td>{f3(x['eps'])} ± {f3(x['se'])}</td>"
                  f"<td>{x['energy']:.3f}</td><td>{x['systematic_rms']:.4f}</td><td>{x['half_corr']:.3f}</td><td>{x['within_address_rms']:.4f}</td>"
                  + "".join(f"<td>{x['boundary'][c]['step_rms']:.4f}<br><small>{x['boundary'][c]['excess']:+.1e} ± {x['boundary'][c]['se']:.1e}</small></td>" for c in CLASSES)
                  + "</tr>" for x in rows)
    body = "".join(f'<figure><h3>{html.escape(n.replace("_", " ").replace(".png", ""))}</h3><img src="{n}">'
                   f"<figcaption>{html.escape(c)}</figcaption></figure>" for n, c in figs)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>WL139C — residual SSS patch artifact attribution</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1250px;margin:24px auto;color:#222}}
table{{border-collapse:collapse;font-size:12px;margin-bottom:14px}}td,th{{border:1px solid #bbb;padding:3px 7px;vertical-align:top}}
img{{max-width:100%}}figure{{margin:0 0 28px 0}}figcaption{{font-size:13px;color:#444}}
@media print{{figure{{break-before:page;break-inside:avoid}}img{{max-height:5.9in;max-width:100%;object-fit:contain;display:block;margin:auto}}
figcaption{{break-before:avoid}}h3{{font-size:13px}}}}@page{{size:A4 landscape;margin:12mm}}</style></head><body>
<h1>WL139C — residual SSS patch-boundary and within-patch artifacts ({html.escape(view)}, pose A)</h1>
<p>Same seeds and camera records as WL139B main. C arms at {rec[0]['launches']} launches × {rec[0]['packets']:,} packets; P at
{rec[0]['p_launches']} launches; {rec[0]['spp']} spp per half, two halves. Every arm carries orders b1..b6 (C arms with P's b6 under
the same readout). Columns: stats_b debiased rel-L2 against R0 ± SE; luminance energy ratio; cross-half systematic residual rms,
independent-half residual correlation and within-address structure rms (fractions of the mean R0 luminance {ref:.3f});
boundary-step rms per class (sqrt of the squared-step excess) with the excess ± SE.</p>
<table><tr><th>arm</th><th>readout</th><th>eps</th><th>E</th><th>systematic</th><th>half corr</th><th>within-address</th>
<th>patch step</th><th>ring step</th><th>sector step</th></tr>{trs}</table>
{body}</body></html>"""
    (out / "index.html").write_text(page, encoding="utf8")
    (out / "scores.json").write_text(json.dumps(dict(rows=rows, ref=ref, scale=Mres), indent=1, default=float))
    pdf = out / "index.pdf"
    pdf.unlink(missing_ok=True)
    prof = out.parent / "_edge_profile_139c"
    subprocess.call([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "--headless", "--disable-gpu",
                     f"--user-data-dir={prof}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", (out / "index.html").as_uri()])
    last = -1
    for _ in range(120):
        time.sleep(1)
        if pdf.exists() and pdf.stat().st_size == last and last > 0:
            break
        last = pdf.stat().st_size if pdf.exists() else -1
    shutil.rmtree(prof, ignore_errors=True)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    man = dict(built=time.strftime("%Y-%m-%d %H:%M:%S"), builder="experiments/coflo139c/analyze139c.py", view=view, scale=Mres,
               sources={p.name: sha(p) for p in sorted(run.iterdir()) if p.suffix in (".npz", ".json") and tag in p.name},
               files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(man, indent=1))


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[3:])
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), **kw)
