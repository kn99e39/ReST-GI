"""WL139B analysis and reviewer package: camera bands of every arm, scores against R0 by band and ROI, RGB energy,
functional-state errors on the medium boundary, and the rendered figures (one exposure per band, one absolute
error scale).

Bands at a pixel (phase_d.camera_bands):  n1 = L1 + q@x1;  n2 = L2 + q@x2(medium) + single@x1;
n>=3 = (single + explicit + learned)@x2 + (explicit + learned)@x1;  total = n1 + n2 + n>=3 (directly seen emission is
in neither the R0 bands nor these).

  python experiments/coflo139b/analyze139b.py RUN_DIR OUT_DIR [view=sss:0]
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
DIAG = ROOT / "results/coflo139a/diag_medium"
LABEL = {"R0": "reference R0 (pt100, D = 6)",
         "PD": "WL139 Phase D production (original run)",
         "C0": "C0: WL139 medium everywhere (re-run)",
         "N1": "WL139A-style n1-only substitution (v2 product at q@x1 only)",
         "B1": "B1: terminal v2 product, incident fields of C0",
         "B2": "B2: terminal physical medium, incident fields of C0",
         "C1": "C1: v2 product at every medium application",
         "C2": "C2: physical medium at every application (oracle; functional coupling, frozen generator)"}
SHORT = {"R0": "R0", "PD": "WL139 Phase D", "C0": "C0 WL139 (re-run)", "N1": "n1-only subst.", "B1": "B1 terminal v2",
         "B2": "B2 terminal phys", "C1": "C1 full v2", "C2": "C2 full phys"}
ARMS = ["C0", "N1", "B1", "B2", "C1", "C2"]
BANDS = ["n1", "n2", "n3", "total"]
BAND_T = {"n1": "n = 1", "n2": "n = 2", "n3": "n ≥ 3", "total": "total (n = 1 + 2 + ≥ 3)"}


def lum(x):
    return x @ np.array([0.2126, 0.7152, 0.0722])


def bands_of(z, arm):
    """Camera bands of one arm. N1 (WL139A-style n1-only substitution) is C0 with q@x1 taken from B1 (equal to C1's q:
    step 1 is both terminal and first)."""
    base = "C0" if arm == "N1" else arm
    g = lambda a, st, w: z[f"{a}|{st}|{w}"].astype(np.float64)
    qarm = ("B1" if "B1|q|x1" in z.files else "C1") if arm == "N1" else arm
    n1 = z["base|L1"] + g(qarm, "q", "x1")
    n2 = z["base|L2"] + g(base, "q", "x2m") + g(base, "single", "x1")
    n3 = sum(g(base, st, "x2") for st in ("single", "explicit", "learned")) + \
        sum(g(base, st, "x1") for st in ("explicit", "learned"))
    b = {"n1": n1, "n2": n2, "n3": n3}
    b["total"] = n1 + n2 + n3
    return b


def main(run, out, view="sss:0", fixed_M=None):
    tag = view.replace(":", "_")
    out.mkdir(parents=True, exist_ok=True)
    Z = [np.load(run / f"reads_{tag}_h{h}.npz") for h in range(2)]
    F = [np.load(run / f"fields_{tag}_h{h}.npz") for h in range(2)]
    rec = [json.loads((run / f"record_{tag}_h{h}.json").read_text()) for h in range(2)]
    R = np.load(G / f"reference/{tag}_R0.npz")["R0"].astype(np.float64)          # [2, 3, H, W, 3]
    Rb = [{"n1": R[h, 0], "n2": R[h, 1], "n3": R[h, 2], "total": R[h].sum(0)} for h in range(2)]
    gp = [np.load(G / f"groups/sss/{tag}_h{h}.npz") for h in range(2)]
    PDb = [{"n1": g["prod@A"][0], "n2": g["prod@A"][1], "n3": g["prod@A"][2], "total": g["prod@A"].sum(0)} for g in gp]
    rois = {"medium": Z[0]["roi|medium"] & Z[1]["roi|medium"], "surface": Z[0]["roi|surface"] & Z[1]["roi|surface"]}
    rf = run / f"rois_{tag}.npz"
    if rf.exists():
        rois["contact"] = np.load(rf)["contact"]
    arms = [a for a in ARMS if a == "N1" or f"{a}|q|x1" in Z[0].files]
    A = {arm: [bands_of(Z[h], arm) for h in range(2)] for arm in arms}
    A["PD"] = PDb
    if "phys|b6|x1" in Z[0].files:                           # physical event-6 state read with this run's camera records
        b6 = [Z[h]["phys|b6|x1"].astype(np.float64) for h in range(2)]
        b6_src = "physical b6 state on the same lattice, same camera records (compose139b b6=1)"
    elif view == "sss:0":
        b6 = [np.load(DIAG / f"sss_0_h{h}.npz")["phys_b6"].astype(np.float64) for h in range(2)]
        b6_src = "physical b6 state on the same lattice, WL139A diag camera records"
    else:
        b6, b6_src = None, ""

    rows = []

    def score(arm, band, roi, a, r, note=""):
        m = rois[roi]
        st = SB.debiased(a[0], r[0], a[1], r[1], m)
        am, rm = (a[0] + a[1]) / 2, (r[0] + r[1]) / 2
        rgb = [float(am[..., c][m].sum() / rm[..., c][m].sum()) for c in range(3)]
        rows.append(dict(arm=arm, band=band, roi=roi, eps=st["eps"], se=st.get("se"), n_eff=st.get("n_eff"),
                         energy=float(lum(am)[m].sum() / lum(rm)[m].sum()), rgb=rgb, note=note,
                         verdict=SB.three_state(st["eps"], st.get("se"), .05, st.get("n_eff"), se_max=.015)))

    for arm in ["PD"] + arms:
        for band in BANDS:
            for roi in rois:
                score(arm, band, roi, [A[arm][h][band] for h in range(2)], [Rb[h][band] for h in range(2)])
    if b6 is not None:                                       # declared order-D truncation control at medium-first pixels
        for arm in ["C0", "C1", "C2"]:
            for band in ("n3", "total"):
                score(arm, band + "+b6", "medium", [A[arm][h][band] + b6[h] for h in range(2)],
                      [Rb[h][band] for h in range(2)], note=f"added at x1: {b6_src}")

    # functional-state error on the medium boundary against the physical-medium composition C2 (same atoms / seeds)
    frows = []
    for st in ("q", "single", "explicit", "learned"):
        for arm in [a for a in ("C0", "B1", "B2", "C1") if a in arms]:
            for comp in ("total", "spatial", "angular"):
                e = []
                for h in range(2):
                    x, y = F[h][f"{arm}|{st}|{comp}"].astype(np.float64), F[h][f"C2|{st}|{comp}"].astype(np.float64)
                    e.append(float(np.linalg.norm(x - y) / np.linalg.norm(y)))
                frows.append(dict(state=st, arm=arm, vs="C2", component=comp, rel_l2=float(np.mean(e))))
        for comp in ("total", "spatial", "angular"):       # half-to-half spread of C2 itself (noise floor)
            x, y = F[0][f"C2|{st}|{comp}"].astype(np.float64), F[1][f"C2|{st}|{comp}"].astype(np.float64)
            frows.append(dict(state=st, arm="C2 h0", vs="C2 h1", component=comp,
                              rel_l2=float(np.linalg.norm(x - y) / np.linalg.norm(y))))
    for comp in ("total", "spatial", "angular"):
        e = [float(np.linalg.norm(F[h][f"C0|SE|{comp}"] - F[h][f"C2|SE|{comp}"]) / np.linalg.norm(F[h][f"C2|SE|{comp}"]))
             for h in range(2)]
        frows.append(dict(state="SE", arm="C0", vs="C2", component=comp, rel_l2=float(np.mean(e))))

    # ------------------------------------------------------------------ figures
    med = rois["medium"]
    ys, xs = np.nonzero(med)
    pad = 28
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, 256), max(xs.min() - pad, 0), min(xs.max() + pad + 1, 256)
    crop = lambda a: a[y0:y1, x0:x1]
    mean = lambda arm, band: (A[arm][0][band] + A[arm][1][band]) / 2
    Rm = {b: (Rb[0][b] + Rb[1][b]) / 2 for b in BANDS}
    expo = {b: 1.0 / max(np.percentile(lum(Rm[b])[y0:y1, x0:x1], 99.5), 1e-9) for b in BANDS}
    diffs = {(arm, b): lum(mean(arm, b)) - lum(Rm[b]) for arm in ["PD"] + arms for b in BANDS}
    M = float(np.percentile(np.concatenate([np.abs(crop(diffs[(a, "total")])).ravel() for a in ["PD"] + arms]), 99.9))
    if fixed_M:                                              # one absolute error scale across packages (Stage E uses the main M)
        M = float(fixed_M)
    tm = lambda x, e: (lambda y: np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055))(np.clip(x * e, 0, 1))
    norm = lambda d: np.sign(d) * np.sqrt(np.clip(np.abs(d) / M, 0, 1))

    def cbar(fig, im, axes):
        cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
        t = np.array([-1, -.5, 0, .5, 1])
        cb.set_ticks(t)
        cb.set_ticklabels([f"{np.sign(v) * v * v * M:+.2f}" for v in t])
        cb.set_label("luminance difference vs R0 (sqrt display)", fontsize=7)

    sc = {(r["arm"], r["band"], r["roi"]): r for r in rows}
    figs = []
    order = [a for a in ["PD", "C0", "N1", "B1", "B2", "C1", "C2"] if a == "PD" or a in arms]
    for b in BANDS:
        fig, ax = plt.subplots(2, len(order) + 1, figsize=(2.6 * (len(order) + 1), 5.8))
        ax[0, 0].imshow(tm(crop(Rm[b]), expo[b])); ax[0, 0].set_title(SHORT["R0"], fontsize=8)
        ax[1, 0].imshow(crop(med), cmap="gray"); ax[1, 0].set_title("medium ROI", fontsize=8)
        for i, arm in enumerate(order, 1):
            r = sc[(arm, b, "medium")]
            ax[0, i].imshow(tm(crop(mean(arm, b)), expo[b]))
            ax[0, i].set_title(f"{SHORT[arm]}\nmedium eps {r['eps']:.3f}", fontsize=7)
            im = ax[1, i].imshow(norm(crop(diffs[(arm, b)])), cmap="RdBu_r", vmin=-1, vmax=1)
            ax[1, i].set_title("minus R0", fontsize=7)
        for a_ in ax.ravel():
            a_.axis("off")
        cbar(fig, im, ax[1, :])
        fig.suptitle(f"{view} pose A, band {BAND_T[b]}, crop around the sphere (same exposure for every arm of this band)",
                     fontsize=9)
        name = f"{tag}_band_{b}_reference_and_every_medium_arm_with_error_maps.png"
        fig.savefig(out / name, dpi=120, bbox_inches="tight"); plt.close(fig)
        figs.append((name, f"Band {BAND_T[b]}: reference, WL139 Phase D, C0 re-run, the n1-only substitution, the terminal "
                           f"arms B1 / B2 and the complete recompositions C1 / C2, with signed luminance differences "
                           f"against R0 on the package's single scale."))
    # full frame total
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.4))
    for i, arm in enumerate(["R0", "C0", "C1", "C2"]):
        img = Rm["total"] if arm == "R0" else mean(arm, "total")
        ax[0, i].imshow(tm(img, 1.0 / np.percentile(lum(Rm["total"]), 99.5))); ax[0, i].set_title(SHORT[arm], fontsize=9)
        if arm == "R0":
            ax[1, i].imshow(rois.get("contact", med) * 0.5 + med * 1.0, cmap="gray")
            ax[1, i].set_title("ROIs: medium (white), contact (grey)", fontsize=8)
        else:
            im = ax[1, i].imshow(norm(diffs[(arm, "total")]), cmap="RdBu_r", vmin=-1, vmax=1)
            ax[1, i].set_title("minus R0", fontsize=8)
    for a_ in ax.ravel():
        a_.axis("off")
    cbar(fig, im, ax[1, :])
    fig.suptitle(f"{view} pose A, total image, full frame", fontsize=9)
    name = f"{tag}_total_image_full_frame_reference_C0_C1_C2.png"
    fig.savefig(out / name, dpi=110, bbox_inches="tight"); plt.close(fig)
    figs.append((name, "Full frame of the total image: reference, C0 (WL139 medium), C1 (v2 product everywhere) and C2 "
                       "(physical medium everywhere), with differences against R0; the ROI panel shows the medium and "
                       "contact masks."))
    # residual structure at medium pixels, larger
    fig, ax = plt.subplots(1, 4, figsize=(16, 4.6))
    for a_, arm in zip(ax, ["C0", "N1", "C1", "C2"]):
        d = np.where(crop(med), crop(diffs[(arm, "total")]), np.nan)
        im = a_.imshow(norm(d), cmap="RdBu_r", vmin=-1, vmax=1); a_.set_title(f"{SHORT[arm]}: total minus R0, medium pixels", fontsize=8)
        a_.axis("off")
    cbar(fig, im, list(ax))
    name = f"{tag}_residual_structure_total_medium_pixels_C0_n1sub_C1_C2.png"
    fig.savefig(out / name, dpi=130, bbox_inches="tight"); plt.close(fig)
    figs.append((name, "Residual of the total image on the medium pixels only (patch-ring / bin-wedge structure), same scale."))
    if b6 is not None:                                       # order-D truncation control, rendered
        b6m = (b6[0] + b6[1]) / 2
        tarms = ["C0", "C1", "C2"]
        fig, ax = plt.subplots(4, 4, figsize=(11.5, 12.2))
        for j, band in enumerate(("n3", "total")):
            ax[2 * j, 0].imshow(tm(crop(Rm[band]), expo[band])); ax[2 * j, 0].set_title(f"R0 {BAND_T[band]}", fontsize=8)
            if j == 0:
                ax[1, 0].imshow(tm(crop(b6m), expo["n3"])); ax[1, 0].set_title("physical b6 at x1 (n≥3 exposure)", fontsize=8)
            else:
                ax[3, 0].axis("off")
            for i, arm in enumerate(tarms, 1):
                img = mean(arm, band) + b6m
                r = sc[(arm, band + "+b6", "medium")]
                ax[2 * j, i].imshow(tm(crop(img), expo[band]))
                ax[2 * j, i].set_title(f"{SHORT[arm]} {BAND_T[band]} + b6\nmedium eps {r['eps']:.3f}", fontsize=7)
                im = ax[2 * j + 1, i].imshow(norm(crop(lum(img) - lum(Rm[band]))), cmap="RdBu_r", vmin=-1, vmax=1)
                ax[2 * j + 1, i].set_title("minus R0", fontsize=7)
        for a_ in ax.ravel():
            a_.axis("off")
        fig.subplots_adjust(right=0.88)
        cb = fig.colorbar(im, cax=fig.add_axes([0.91, 0.3, 0.015, 0.4]))
        t_ = np.array([-1, -.5, 0, .5, 1])
        cb.set_ticks(t_); cb.set_ticklabels([f"{np.sign(v) * v * v * M:+.2f}" for v in t_])
        cb.set_label("luminance difference vs R0 (sqrt display)", fontsize=7)
        fig.suptitle(f"{view} pose A, order-D truncation control: physical b6 added at medium-first pixels ({b6_src})",
                     fontsize=9)
        name = f"{tag}_order_D_control_n3_and_total_plus_physical_b6_C0_C1_C2.png"
        fig.savefig(out / name, dpi=120, bbox_inches="tight"); plt.close(fig)
        figs.append((name, "Order-D truncation control: the camera's n ≥ 3 and total bands of C0 / C1 / C2 with the "
                           f"physical event-6 contribution at medium-first pixels added ({b6_src}), against R0, on "
                           "the package's single scale. b6 is a physical Monte Carlo state (its own noise shows as "
                           "blotches), not a CoFLO output; it is shown only to separate the declared truncation."))

    # ------------------------------------------------------------------ page
    fmt = lambda v, n=3: "—" if v is None else f"{v:.{n}f}"
    def table(roi):
        trs = ""
        for arm in ["PD"] + arms:
            trs += f"<tr><td>{html.escape(LABEL[arm])}</td>" + "".join(
                f"<td>{fmt(sc[(arm, b, roi)]['eps'])} ± {fmt(sc[(arm, b, roi)]['se'])}<br><small>E {fmt(sc[(arm, b, roi)]['energy'])}</small></td>"
                for b in BANDS) + "</tr>"
        return f"<table><tr><th>arm</th>{''.join(f'<th>{BAND_T[b]}</th>' for b in BANDS)}</tr>{trs}</table>"
    trunc = "".join(f"<tr><td>{r['arm']}</td><td>{r['band']}</td><td>{fmt(r['eps'])} ± {fmt(r['se'])}</td><td>{fmt(r['energy'])}</td></tr>"
                    for r in rows if "+b6" in r["band"])
    ftab = "".join(f"<tr><td>{r['state']}</td><td>{r['arm']}</td><td>{r['vs']}</td><td>{r['component']}</td><td>{fmt(r['rel_l2'])}</td></tr>"
                   for r in frows)
    body = "".join(f'<figure><h3>{html.escape(n.replace("_", " ").replace(".png", ""))}</h3><img src="{n}">'
                   f"<figcaption>{html.escape(c)}</figcaption></figure>" for n, c in figs)
    costs = {k: v for k, v in rec[0]["timing"].items()}
    calls = {}
    for r_ in rec:
        for c in r_["calls"]:
            calls.setdefault(c["op"], []).append(c["seconds"])
    ctab = "".join(f"<tr><td>{k}</td><td>{len(v)}</td><td>{np.mean(v):.1f}</td></tr>" for k, v in calls.items())
    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>WL139B — SSS end-to-end transport attribution</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;max-width:1250px;margin:24px auto;color:#222}}
table{{border-collapse:collapse;font-size:12px;margin-bottom:14px}}td,th{{border:1px solid #bbb;padding:3px 7px;vertical-align:top}}
img{{max-width:100%}}figure{{margin:0 0 28px 0}}figcaption{{font-size:13px;color:#444}}
@media print{{figure{{break-before:page;break-inside:avoid}}img{{max-height:5.9in;max-width:100%;object-fit:contain;display:block;margin:auto}}
figcaption{{break-before:avoid}}h3{{font-size:13px}}}}@page{{size:A4 landscape;margin:12mm}}</style></head><body>
<h1>WL139B — SSS end-to-end transport attribution ({html.escape(view)}, pose A)</h1>
<p>All arms share the source state, the frozen generator's incident field E, every coupling and medium seed and the
camera records (Phase D seeds; {rec[0]['launches']} launches × {rec[0]['packets']:,} packets, {rec[0]['spp']} spp per half).
Scores: stats_b debiased relative L2 against R0 (two halves), ± SE; E = luminance energy ratio. One absolute error scale
M = {M:.3f} (luminance, 99.9th percentile of the total-image differences in the crop), sqrt display.</p>
<h2>Medium ROI</h2>{table('medium')}
<h2>Sphere–floor contact ROI (WL112 near, r &lt; 0.18)</h2>{table('contact') if 'contact' in rois else '<p>not built</p>'}
<h2>Surface ROI</h2>{table('surface')}
<h2>Order-D truncation control (medium ROI)</h2><table><tr><th>arm</th><th>band</th><th>eps</th><th>energy</th></tr>{trunc}</table>
<h2>Functional-state error on the medium boundary (relative L2 against C2)</h2><table><tr><th>state</th><th>arm</th><th>vs</th><th>component</th><th>rel L2</th></tr>{ftab}</table>
<h2>Cost (medium applications)</h2><table><tr><th>operator</th><th>calls</th><th>mean s</th></tr>{ctab}</table>
<p>Peak torch memory: {max(r_['peak_gb'] for r_ in rec):.1f} GB. Timings half 0: {html.escape(json.dumps({k: round(v, 1) for k, v in costs.items()}))}</p>
{body}</body></html>"""
    (out / "index.html").write_text(page, encoding="utf8")
    (out / "scores.json").write_text(json.dumps(dict(rows=rows, functional=frows, M=M), indent=1, default=float))
    pdf = out / "index.pdf"
    pdf.unlink(missing_ok=True)
    prof = out.parent / "_edge_profile_139b"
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
    man = dict(built=time.strftime("%Y-%m-%d %H:%M:%S"), builder="experiments/coflo139b/analyze139b.py", view=view,
               error_scale_M=M, crop_rows_cols=[int(y0), int(y1), int(x0), int(x1)],
               sources={p.name: sha(p) for p in sorted(run.iterdir()) if p.suffix in (".npz", ".json") and tag in p.name},
               files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json")
                      and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    for r in rows:
        if r["roi"] in ("medium", "contact"):
            print(f"{r['arm']:3s} {r['band']:9s} {r['roi']:8s} eps {r['eps']:.4f} se {fmt(r['se'], 4)} E {r['energy']:.3f} {r['verdict']}")
    for r in frows:
        print(f"field {r['state']:8s} {r['arm']:6s} vs {r['vs']:5s} {r['component']:8s} {r['rel_l2']:.4f}")


if __name__ == "__main__":
    kw = dict(a.split("=", 1) for a in sys.argv[3:])
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), **kw)
