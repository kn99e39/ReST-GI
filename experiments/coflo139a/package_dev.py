"""WL139A development reviewer package (not evidence): rendered images of every dev row scored so far.

sss:0, camera pose A, Phase D camera records. Each image is the mean of the two halves.
  - n = 1 at the medium: the learned medium response read at camera first hits on the medium boundary (x1), as scored.
  - total image: the Phase D production total with its learned medium n = 1 part (WL139 qS + qB, diag re-run) replaced
    by the arm's n = 1 part; n = 2 and n >= 3 stay the Phase D production (the Global generator is not retrained).
Error maps: signed luminance difference against R0 on one absolute scale for all figures (sqrt display).

  python experiments/coflo139a/package_dev.py
"""
import hashlib
import html
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/coflo139a"
G = ROOT / "results/coflo139/phase_d"
OUT = ROOT / "evaluation/139A/dev_stage2"
ROW = "n1: atom-level M_scat + M_ball vs R0"

# (directory, readable label, deposit)
ARMS = [("atom_v1", "v1 per-atom product, sampled node", "node"),
        ("atom_v2", "v2 per-atom product, sampled node", "node"),
        ("atom_v3t", "v3t angular | exit position (hat draw)", "node"),
        ("atom_v4", "v4 angular | exit address + position", "node"),
        ("atom_v5", "v5 = v4 + entry pair features", "node"),
        ("atom_v6", "v6 = v4 + continuous exit position", "node"),
        ("atom_v1p", "v1 kernel, per-address product", "product"),
        ("atom_v2p", "v2 kernel, per-address product", "product"),
        ("atom_v2p69", "v2 kernel, per-address product (re-run on 69)", "product"),
        ("atom_v7", "v7 = v2 config, 80k steps, per-address product", "product")]
BEST = "atom_v2p"


def lum(x):
    return x @ np.array([0.2126, 0.7152, 0.0722])


def mean2(paths, key):
    return np.mean([np.load(p)[key].astype(np.float64) for p in paths], 0)


def load():
    R = np.load(G / "reference/sss_0_R0.npz")["R0"].astype(np.float64).mean(0)     # [3, H, W, 3]
    gp = [G / f"groups/sss/sss_0_h{h}.npz" for h in range(2)]
    g = [np.load(p) for p in gp]
    roi = g[0]["roi_medium@A"] & g[1]["roi_medium@A"]
    prod = mean2(gp, "prod@A")                                                    # [3, H, W, 3]
    dp = [RES / f"diag_medium/sss_0_h{h}.npz" for h in range(2)]
    q139 = mean2(dp, "qS") + mean2(dp, "qB")
    phys = mean2(dp, "phys_q")
    arms = {}
    for d, label, kind in ARMS:
        ap = [RES / d / f"atom_h{h}.npz" for h in range(2)]
        if not all(p.exists() for p in ap):
            continue
        sc = json.loads((RES / d / "scores.json").read_text())
        r = next(x for x in sc if x["row"] == ROW)
        arms[d] = dict(label=label, kind=kind, n1=mean2(ap, "atom_qS") + mean2(ap, "atom_qB"), score=r)
    sc0 = json.loads((RES / "atom_v2p/scores.json").read_text())
    s139 = next(x for x in sc0 if x["row"].startswith("n1: Phase D production vs R0"))
    sphys = next(x for x in sc0 if x["row"].startswith("n1: physical q vs R0"))
    return R, roi, prod, q139, phys, arms, s139, sphys


def tonemap(x, expo):
    y = np.clip(x * expo, 0, 1)
    return np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, roi, prod, q139, phys, arms, s139, sphys = load()
    tot = lambda n1: prod.sum(0) - q139 + n1
    ys, xs = np.nonzero(roi)
    y0, y1, x0, x1 = max(ys.min() - 16, 0), min(ys.max() + 17, 256), max(xs.min() - 16, 0), min(xs.max() + 17, 256)
    crop = lambda a: a[y0:y1, x0:x1]
    expo_t = 1.0 / np.percentile(lum(R.sum(0)), 99.5)
    expo_1 = 1.0 / np.percentile(lum(R[0])[roi], 99.5)

    # one absolute error scale over every difference map shown
    diffs_t = {"WL139": lum(prod.sum(0)) - lum(R.sum(0)), "phys": lum(tot(phys)) - lum(R.sum(0))}
    diffs_1 = {"WL139": (lum(q139) - lum(R[0])) * roi, "phys": (lum(phys) - lum(R[0])) * roi}
    for d, a in arms.items():
        diffs_t[d] = lum(tot(a["n1"])) - lum(R.sum(0))
        diffs_1[d] = (lum(a["n1"]) - lum(R[0])) * roi
    M = float(np.percentile(np.concatenate([np.abs(crop(v)).ravel() for v in diffs_t.values()]), 99.9))
    norm = lambda d: np.sign(d) * np.sqrt(np.clip(np.abs(d) / M, 0, 1))

    def diff_ax(ax, d, title):
        im = ax.imshow(norm(crop(d)), cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_title(title, fontsize=8)
        ax.axis("off")
        return im

    def cbar(fig, im, axes):
        cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01)
        t = np.array([-1, -.5, 0, .5, 1])
        cb.set_ticks(t)
        cb.set_ticklabels([f"{np.sign(v) * v * v * M:+.2f}" for v in t])
        cb.set_label("luminance difference vs R0 (radiance units, sqrt display)", fontsize=7)

    figs = []
    # figure 1: total image
    best = arms[BEST]
    cols = [("reference R0", R.sum(0), None),
            (f"WL139 Phase D production (n1 eps {s139['eps']:.3f})", prod.sum(0), diffs_t["WL139"]),
            (f"{best['label']} (n1 eps {best['score']['eps']:.3f})", tot(best["n1"]), diffs_t[BEST]),
            (f"physical n = 1 at the medium (n1 eps {sphys['eps']:.3f})", tot(phys), diffs_t["phys"])]
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.6))
    for i, (t, img, d) in enumerate(cols):
        ax[0, i].imshow(tonemap(crop(img), expo_t)); ax[0, i].set_title(t, fontsize=8); ax[0, i].axis("off")
        if d is None:
            ax[1, i].imshow(crop(roi), cmap="gray"); ax[1, i].set_title("scored pixels (medium ROI)", fontsize=8)
            ax[1, i].axis("off")
        else:
            im = diff_ax(ax[1, i], d, "minus R0")
    cbar(fig, im, ax[1, :])
    fig.suptitle("sss:0 pose A, total image (crop around the sphere). n = 2 and n >= 3 are the Phase D production in every column.",
                 fontsize=9)
    name = "sss0_total_image_reference_vs_WL139_vs_atom_level_per_address_product_vs_physical_medium_first_bounce.png"
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight"); plt.close(fig)
    figs.append((name, "Total image of sss:0 (pose A), cropped around the sphere. Top: reference R0, WL139 Phase D production, "
                       "the best dev arm (v2 kernel with the per-address product deposit) and the physical medium n = 1 "
                       "(same camera records). Bottom: luminance difference against R0 on the package's one absolute scale."))

    # figure 2: total image, full frame, reference vs best
    fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
    for a_, (t, img) in zip(ax, [("reference R0", R.sum(0)), ("WL139 Phase D production", prod.sum(0)),
                                 (best["label"], tot(best["n1"]))]):
        a_.imshow(tonemap(img, expo_t)); a_.set_title(t, fontsize=9); a_.axis("off")
    fig.suptitle("sss:0 pose A, total image, full frame", fontsize=9)
    name = "sss0_total_image_full_frame_reference_vs_WL139_vs_atom_level_per_address_product.png"
    fig.savefig(OUT / name, dpi=130, bbox_inches="tight"); plt.close(fig)
    figs.append((name, "Full frame of the total image: reference, WL139 Phase D production and the best dev arm."))

    # figure 3: n = 1 at the medium for every arm
    order = [("reference R0", R[0] * roi[..., None], None, None),
             ("physical walks", phys, diffs_1["phys"], sphys["eps"]),
             ("WL139 (address flux + 4 moments)", q139, diffs_1["WL139"], s139["eps"])]
    order += [(a["label"], a["n1"], diffs_1[d], a["score"]["eps"]) for d, a in arms.items()]
    ncol = 5
    nrow = int(np.ceil(len(order) / ncol))
    fig, ax = plt.subplots(2 * nrow, ncol, figsize=(3.2 * ncol, 3.3 * 2 * nrow))
    for k in range(nrow * ncol):
        r, c = divmod(k, ncol)
        ai, ad = ax[2 * r, c], ax[2 * r + 1, c]
        ai.axis("off"); ad.axis("off")
        if k >= len(order):
            continue
        t, img, d, e = order[k]
        ai.imshow(tonemap(crop(img), expo_1))
        ai.set_title(t if e is None else f"{t}\nn1 eps {e:.3f}", fontsize=7)
        if d is None:
            ad.imshow(crop(roi), cmap="gray"); ad.set_title("scored pixels", fontsize=7)
        else:
            im = diff_ax(ad, d, "minus R0 (scored pixels)")
    cbar(fig, im, ax.ravel().tolist())
    fig.suptitle("sss:0 pose A, n = 1 at the medium boundary (camera first hits on the medium), every dev arm", fontsize=10, y=0.995)
    fig.subplots_adjust(top=0.95, hspace=0.25)
    name = "sss0_medium_first_bounce_n1_every_dev_kernel_vs_reference_with_error_maps.png"
    fig.savefig(OUT / name, dpi=110, bbox_inches="tight"); plt.close(fig)
    figs.append((name, "Band n = 1 at the medium for the reference, the physical walks, WL139 and every dev arm, each with its "
                       "difference against R0 on the scored pixels (exposure set for this band; error scale shared with the "
                       "other figures)."))

    rows = [("physical walks (ceiling)", sphys), ("WL139 Phase D production", s139)] + \
           [(a["label"], a["score"]) for a in arms.values()]
    fmt = lambda v, n=3: "—" if v is None else f"{v:.{n}f}"
    trs = "".join(f"<tr><td>{html.escape(l)}</td><td>{fmt(s['eps'])}</td><td>{fmt(s.get('se'))}</td><td>{fmt(s['energy'])}</td></tr>"
                  for l, s in rows)
    body = "".join(f'<figure><h3>{html.escape(n.replace("_", " ").replace(".png", ""))}</h3><img src="{n}">'
                   f"<figcaption>{html.escape(c)}</figcaption></figure>" for n, c in figs)
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>WL139A dev stage 2 — rendered results</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1200px;margin:24px auto;color:#222}}
table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #bbb;padding:3px 8px}}img{{max-width:100%}}
figure{{margin:0 0 28px 0}}figcaption{{font-size:13px;color:#444}}
@media print{{figure{{break-before:page;break-inside:avoid}}img{{max-height:5.9in;max-width:100%;object-fit:contain;display:block;margin:auto}}figcaption{{break-before:avoid}}h3{{font-size:13px}}}}
@page{{size:A4 landscape;margin:12mm}}</style></head><body>
<h1>WL139A Stage 2 (development, not evidence) — rendered results</h1>
<p>sss:0, camera pose A, Phase D camera records, mean of two halves. Scores: stats_b debiased relative L2 of n = 1 at the
medium against the Phase D reference R0 on the medium ROI (n_eff 24). The total images replace only the learned medium
n = 1 part of the Phase D production; n = 2 and n ≥ 3 are unchanged (the Global generator is not retrained yet).
Difference maps share one absolute scale M = {M:.3f} (luminance, 99.9th percentile of the total-image differences in the crop; larger
values saturate), sqrt display.</p>
<h2>n = 1 at the medium, all rows</h2><table><tr><th>arm</th><th>eps</th><th>SE</th><th>energy</th></tr>{trs}</table>
{body}</body></html>"""
    (OUT / "index.html").write_text(page, encoding="utf8")
    pdf = OUT / "index.pdf"
    pdf.unlink(missing_ok=True)
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    prof = Path(OUT.parent / "_edge_profile")
    subprocess.call([edge, "--headless", "--disable-gpu", f"--user-data-dir={prof}", "--no-pdf-header-footer",
                     f"--print-to-pdf={pdf}", (OUT / "index.html").as_uri()])
    last = -1
    for _ in range(120):                                                # Edge may return before the PDF is written
        time.sleep(1)
        if pdf.exists() and pdf.stat().st_size == last and last > 0:
            break
        last = pdf.stat().st_size if pdf.exists() else -1
    import shutil
    shutil.rmtree(prof, ignore_errors=True)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    srcs = {}
    for d in arms:
        for h in range(2):
            p = RES / d / f"atom_h{h}.npz"
            srcs[str(p.relative_to(ROOT))] = sha(p)
    man = dict(built=time.strftime("%Y-%m-%d %H:%M:%S"), builder="experiments/coflo139a/package_dev.py",
               error_scale_M=M, crop_rows_cols=[int(y0), int(y1), int(x0), int(x1)], source_sha256=srcs,
               files={p.name: sha(p) for p in sorted(OUT.iterdir()) if p.suffix in (".png", ".html", ".pdf")})
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(dict(M=M, figs=[f[0] for f in figs])))


if __name__ == "__main__":
    main()
