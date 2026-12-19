"""WL139 Stage 2 Phase A reviewer package: figures, HTML and its PDF, manifest (evaluation/139/phase_a/)."""

import argparse
import hashlib
import html
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

FIXTURES = ("area:baseline", "coat:test83_iid_1_L2", "coat:test83_iid_0_L2", "coat:test83_hard_1_L1", "near:0", "sss:0")
TITLE = {"area:baseline": "Area light room (I4)", "coat:test83_iid_1_L2": "WL84 coated, iid_1 (I1)",
         "coat:test83_iid_0_L2": "WL84 coated, iid_0 (I1)", "coat:test83_hard_1_L1": "WL84 coated, hard_1 (I1)",
         "near:0": "WL101 near-mirror (I2)", "sss:0": "WL101 subsurface sphere (I3)"}
SLUG = {"area:baseline": "area_light_room", "coat:test83_iid_1_L2": "wl84_coated_iid1", "coat:test83_iid_0_L2": "wl84_coated_iid0",
        "coat:test83_hard_1_L1": "wl84_coated_hard1", "near:0": "wl101_near_mirror", "sss:0": "wl101_subsurface_sphere"}
PRIMARY = ("E-A@x1", "E-F1@x1", "E-F2@x1", "B-A@x2", "B-F1@x2", "B-F2@x2")
LABEL = {"E-A@x1": "incident, address", "E-F1@x1": "incident, functional (7,3)", "E-F2@x1": "incident, functional (7,7)",
         "B-A@x2": "outgoing, address", "B-F1@x2": "outgoing, functional (3,7)", "B-F2@x2": "outgoing, functional (5,11)",
         "B-A@x1": "outgoing read at x1, address", "B-F1@x1": "outgoing read at x1, functional (3,7)",
         "B-F2@x1": "outgoing read at x1, functional (5,11)"}
PANELS = ("E-A@x1", "E-F2@x1", "B-A@x2", "B-F2@x2")
CLIP_PCT = 99.5  # shared difference scale: percentile of |difference| over all scored state pixels
COLORS = {"E": "#2a6f97", "B": "#c8553d"}
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"


def sha(p):
    """SHA-256 with LF newlines for JSON and HTML (stable across autocrlf checkouts); byte SHA-256 otherwise."""
    data = Path(p).read_bytes()
    if Path(p).suffix in (".json", ".html"):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def tone(x, exposure):
    v = np.maximum(x, 0) / exposure
    return np.clip(v / (1 + v), 0, 1) ** (1 / 2.2)


def load(root, f):
    t = f.replace(":", "_")
    ref = np.load(root / f"{t}_R0.npz")["R0"].mean(0)                   # [3, H, W, 3]
    ctl = np.load(root / f"{t}_readout_E-A_E-F1_E-F2.npz")
    imgs = {"X": ctl["X"].mean(0)}
    for r in ("E-A", "E-F1", "E-F2", "B-A", "B-F1", "B-F2"):
        p = root / f"{t}_composed_{r}.npz"
        if p.exists():
            z = np.load(p)
            for k in z.files:
                if "@" in k:
                    imgs[k] = z[k].mean(0)
    return ref, imgs, ctl["surface"], ctl["medium"]


def primary_chart(summary, out):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2), sharey=True)
    for ax, f in zip(axes.ravel(), FIXTURES):
        fx = summary["fixtures"].get(f, {})
        prim = fx.get("primary") or {}
        for i, arm in enumerate(PRIMARY):
            r = prim.get(arm)
            if not r:
                continue
            c = COLORS[arm[0]]
            ax.errorbar(i, r["eps"], yerr=2 * r["se"], fmt="o", ms=8, color=c, ecolor=c, elinewidth=2, capsize=4)
        ax.axhline(.05, color="#555", lw=1, ls="--")
        ax.set_xticks(range(len(PRIMARY)), ["inc. A", "inc. (7,3)", "inc. (7,7)", "out. A", "out. (3,7)", "out. (5,11)"],
                      rotation=35, ha="right", fontsize=9)
        ax.set_title(f"{TITLE[f]} — {fx.get('status', 'missing')}", fontsize=10)
        ax.grid(axis="y", color="#e4e4e4")
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("debiased relative L2 vs camera reference")
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS["E"], label="incident state read at x1"),
               plt.Line2D([], [], marker="o", ls="", color=COLORS["B"], label="outgoing state read at x2 (manuscript camera)"),
               plt.Line2D([], [], ls="--", color="#555", label="tolerance 0.05")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Higher-order band (n ≥ 3), composed at every order: error per representation (dots ± 2 SE)", fontsize=12)
    fig.tight_layout(rect=(0, .05, 1, .96))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fixture_figure(f, ref, imgs, surface, M, out):
    lum = lambda x: x.sum(-1)
    band = 2
    r = ref[band]
    exposure = max(float(np.percentile(lum(r)[surface], 99.5)), 1e-12) / 3
    cols = ["R0"] + ["X"] + list(PANELS)
    fig, axes = plt.subplots(2, len(cols), figsize=(3.0 * len(cols), 6.4))
    for j, name in enumerate(cols):
        img = r if name == "R0" else imgs.get(name, np.zeros_like(r))[band]
        axes[0, j].imshow(tone(img / 3, exposure / 3))
        axes[0, j].set_title({"R0": "camera reference", "X": "exact state (light tracing)"}.get(name) or LABEL[name], fontsize=9)
        if name == "R0":
            axes[1, j].imshow(np.where(surface, .85, .35), cmap="gray", vmin=0, vmax=1)
            axes[1, j].set_title("scored pixels (light)", fontsize=9)
        else:
            d = lum(img) - lum(r)
            im = axes[1, j].imshow(np.sign(d) * np.sqrt(np.abs(d) / M), cmap="RdBu_r", vmin=-1, vmax=1)
            axes[1, j].set_title("minus reference", fontsize=9)
        for a in axes[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    cb = fig.colorbar(im, ax=axes[1, :].tolist(), fraction=.02, pad=.01)
    ticks = np.array([-1, -.5, -.25, 0, .25, .5, 1])
    cb.set_ticks(ticks, labels=[f"{np.sign(t) * t * t * M:.3g}" for t in ticks])
    cb.set_label("luminance difference (radiance, RGB sum; signed square-root scale)", fontsize=8)
    fig.suptitle(f"{TITLE[f]}: higher-order band n ≥ 3 — reference, exact state and composed states", fontsize=12)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def medium_figure(ref, imgs, medium, M, out):
    lum = lambda x: x.sum(-1)
    cols = ["R0", "B-A@x1", "B-F1@x1", "B-F2@x1"]
    names = {"R0": "camera reference", "B-A@x1": "outgoing, address", "B-F1@x1": "outgoing, functional (3,7)",
             "B-F2@x1": "outgoing, functional (5,11)"}
    ys, xs = np.nonzero(medium)
    if len(ys) == 0:
        return False
    pad = 6
    sl = np.s_[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]
    fig, axes = plt.subplots(2, len(cols), figsize=(3.2 * len(cols), 6.6))
    r = ref[2]
    exposure = max(float(np.percentile(lum(r)[medium], 99.5)), 1e-12) / 3
    for j, name in enumerate(cols):
        img = r if name == "R0" else imgs.get(name, np.zeros_like(r))[2]
        axes[0, j].imshow(tone(img[sl] / 3, exposure / 3))
        axes[0, j].set_title(names[name], fontsize=9)
        if name == "R0":
            axes[1, j].imshow(np.where(medium[sl], .85, .35), cmap="gray", vmin=0, vmax=1)
            axes[1, j].set_title("scored medium pixels (light)", fontsize=9)
        else:
            d = lum(img) - lum(r)
            im = axes[1, j].imshow((np.sign(d) * np.sqrt(np.abs(d) / M))[sl], cmap="RdBu_r", vmin=-1, vmax=1)
            axes[1, j].set_title("minus reference", fontsize=9)
        for a in axes[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    cb = fig.colorbar(im, ax=axes[1, :].tolist(), fraction=.025, pad=.01)
    ticks = np.array([-1, -.5, -.25, 0, .25, .5, 1])
    cb.set_ticks(ticks, labels=[f"{np.sign(t) * t * t * M:.3g}" for t in ticks])
    cb.set_label("luminance difference (signed square-root scale)", fontsize=8)
    fig.suptitle("WL101 subsurface sphere: medium-surface pixels, n ≥ 3, outgoing state read at x1 (composed)", fontsize=12)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return True


def table(rows, head):
    h = "".join(f"<th>{html.escape(c)}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def fmt(v, d=4):
    return "—" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/coflo139/phase_a")
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", default="evaluation/139/phase_a")
    ap.add_argument("--commit", required=True)
    ap.add_argument("--diag", default=None, help="optional post hoc noise diagnostic (phase_a_noise_diag.py output)")
    a = ap.parse_args()
    root, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads(Path(a.summary).read_text(encoding="utf-8"))
    figs = []
    primary_chart(summary, out / "higher_order_error_by_representation_all_fixtures.png")
    figs.append(("higher_order_error_by_representation_all_fixtures.png",
                 "Higher-order band error of every primary arm per fixture (composed mode, scored surface pixels, against R0). "
                 "Dots are the debiased relative L2; bars are ± 2 bootstrap SE; the dashed line is the 0.05 tolerance."))
    data = {f: load(root, f) for f in FIXTURES if (root / f"{f.replace(':', '_')}_R0.npz").exists()}
    pool = []
    for f, (ref, imgs, surface, medium) in data.items():
        for name in PANELS + ("B-A@x1", "B-F1@x1", "B-F2@x1"):
            if name in imgs:
                d = np.abs(imgs[name][2].sum(-1) - ref[2].sum(-1))
                pool.append(d[surface | medium])
    M = float(np.percentile(np.concatenate(pool), CLIP_PCT))
    for f, (ref, imgs, surface, medium) in data.items():
        name = f"{SLUG[f]}_higher_order_reference_vs_states.png"
        fixture_figure(f, ref, imgs, surface, M, out / name)
        figs.append((name, f"{TITLE[f]}. Top: n ≥ 3 radiance (display exposure per fixture, same for every panel of the row). "
                           "Bottom: arm minus camera reference on the shared scale."))
        if f == "sss:0" and medium.any():
            mname = "wl101_subsurface_sphere_medium_pixels_outgoing_state_vs_reference.png"
            if medium_figure(ref, imgs, medium, M, out / mname):
                figs.append((mname, "Medium-surface pixels of the subsurface sphere (crop). These pixels are read only "
                                    "through the outgoing state at x1."))
    # tables
    fx_rows = []
    for f in FIXTURES:
        fx = summary["fixtures"].get(f, {})
        pre = fx.get("precondition", {})
        fx_rows.append([html.escape(TITLE[f]), fx.get("status", "missing"), ", ".join(f"{k}: {v}" for k, v in pre.items()),
                        fx.get("PA1", "—")])
    prim_rows = []
    for f in FIXTURES:
        for arm in PRIMARY:
            r = (summary["fixtures"].get(f, {}).get("primary") or {}).get(arm)
            if r:
                prim_rows.append([html.escape(TITLE[f]), html.escape(LABEL[arm]), fmt(r["eps"]), fmt(r["se"]), fmt(r["energy"], 3),
                                  r["verdict"]])
    pa2_rows, pa3_rows = [], []
    for f in FIXTURES:
        fx = summary["fixtures"].get(f, {})
        for path, d in (fx.get("PA2") or {}).items():
            imp = d["improvement"]
            cell = lambda m: "—" if not m else f"{m['delta']:+.3f} ± {m['se']:.3f} ({'established' if m['established'] else 'not established'})"
            pa2_rows.append([html.escape(TITLE[f]), path, d["smallest_adequate_functional"] or "none", cell(imp.get("F1")),
                             cell(imp.get("F2"))])
        for arm, d in (fx.get("PA3") or {}).items():
            if d:
                pa3_rows.append([html.escape(TITLE[f]), html.escape(LABEL.get(arm, arm)), f"{d['delta_c']:+.4f}", f"{d['se']:.4f}",
                                 d["label"]])
    pa4 = summary["PA4"]
    pa4_rows = []
    for path, d in pa4["paths"].items():
        pa4_rows.append([path, d["selected"], str(d["moments"]), html.escape(", ".join(TITLE[x] for x in d["cover"])) or "none",
                         html.escape("; ".join(f"{TITLE[k]}: {v}" for k, v in d["outside"].items())) or "none"])
    diag_html = ""
    if a.diag:
        dg = json.loads(Path(a.diag).read_text(encoding="utf-8"))["rows"]
        drows = []
        for f in FIXTURES:
            for key, v in dg.get(f.replace(":", "_"), {}).items():
                arm, roi = key.split("/")
                drows.append([html.escape(TITLE[f]), html.escape(LABEL.get(arm, arm)), roi, fmt(v["block8_bias"]), fmt(v["pixel_bias"]),
                              fmt(v["arm_noise"]), fmt(v["ref_noise"]), f"{v['corr']:+.3f}"])
        diag_html = ("<h2>Post hoc descriptive diagnostic (not frozen; no verdicts)</h2><p>Written after the results were read, because "
                     "the functional-state panels show visible texture that the frozen verdicts score as adequate "
                     "(<code>experiments/coflo139/phase_a_noise_diag.py</code>). Composed mode, n ≥ 3, luminance. "
                     "<b>block-8 bias</b>: debiased relative L2 of 8×8 block means (approximates the frozen metric, no bootstrap); "
                     "<b>pixel bias</b>: the same per pixel; <b>arm noise</b> / <b>reference noise</b>: relative RMS of half-to-half "
                     "difference / 2, i.e. the noise of one half-mean; <b>corr</b>: correlation of arm − reference between the two halves "
                     "(near 0: the visible error is noise rather than bias).</p>"
                     + table(drows, ["fixture", "state", "ROI", "block-8 bias", "pixel bias", "arm noise", "reference noise", "corr"]))
        shutil.copy(a.diag, out / "phase_a_noise_diag.json")
    css = """body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1d2b36;line-height:1.45}
h1{font-size:22px}h2{font-size:17px;margin-top:28px}table{border-collapse:collapse;font-size:12.5px;margin:8px 0 16px}
td,th{border:1px solid #cfd6dc;padding:3px 7px;text-align:left}th{background:#eef2f5}
figure{margin:18px 0}figcaption{font-size:12.5px;color:#36454f}img{max-width:100%}
@page{size:A4;margin:12mm}@page wide{size:A4 landscape;margin:10mm}
@media print{body{max-width:none;margin:0}figure{page:wide;break-before:page;break-inside:avoid}
img{max-height:6.6in;object-fit:contain;break-inside:avoid}h2{break-after:avoid}table{break-inside:auto}}"""
    fig_html = "".join(f'<figure><img src="{n}" alt="{html.escape(n)}"><figcaption><b>{html.escape(n)}</b> — {html.escape(c)}'
                       f"</figcaption></figure>" for n, c in figs)
    body = f"""<h1>WL139 Stage 2 Phase A — transport-state information loss with physical operators</h1>
<p>Frozen protocol <code>experiments/coflo139/protocol_phase_a.json</code> (commit c88ddece); results from commit {html.escape(a.commit)}.
Every operator is physical (no learning). Each candidate state stores the light transport on the canonical carrier; the camera reads it.
The primary estimand is the higher-order band n ≥ 3 with the representation applied at every transport order (composed), scored on
surface pixels against the camera reference R0.</p>
<h2>How to read the figures</h2>
<ul><li><b>Incident state read at x1</b>: the state of light arriving at the first camera hit, read through the physical material response there.</li>
<li><b>Outgoing state read at x2</b>: the manuscript camera (Eq. 18): the physical response at x1, then the outgoing state at the next hit.</li>
<li><b>address</b>: one value per (patch, direction bin); <b>functional (s, a)</b>: multilinear moments with s spatial and a angular nodes per axis inside the address.</li>
<li><b>exact state</b>: the same physical light paths connected to the camera with no representation (cross-check control).</li>
<li>Difference maps share one signed square-root scale over the whole package; M = {M:.4g} is the {CLIP_PCT}th percentile of the absolute luminance difference over all scored pixels of every state panel (exact-state panels excluded). Pixels beyond M are clipped to full colour; these are mostly isolated fireflies of the camera reference and noisy light-tracing pixels of the exact-state control.</li>
<li>Verdicts: ADEQUATE (eps ≤ 0.05 and SE ≤ 0.015), INADEQUATE (eps − 2 SE &gt; 0.05), PRECISION_LIMITED otherwise, NOT_EVALUABLE when n_eff &lt; 20.</li></ul>
<h2>Control precondition and PA1 (address-state loss)</h2>{table(fx_rows, ["fixture", "status", "X against R0 (n1, n2, n≥3)", "PA1"])}
<h2>Primary rows</h2>{table(prim_rows, ["fixture", "state", "eps", "SE", "energy ratio", "verdict"])}
<h2>PA2 functional recovery over the address state</h2>{table(pa2_rows, ["fixture", "path", "smallest adequate functional", "improvement (7,3)/(3,7)", "improvement (7,7)/(5,11)"])}
<h2>PA3 compounding (composed minus readout)</h2>{table(pa3_rows, ["fixture", "state", "delta", "SE", "label"])}
<h2>PA4 frozen selection rule</h2>{table(pa4_rows, ["path", "selected resolution", "moments per address", "fixtures covered", "outside the cover"])}
<p>Default Phase B state by the frozen rule: <b>{html.escape(pa4["default_state"])}</b>. The owner decides the Phase B state.</p>
{diag_html}<h2>Figures</h2>{fig_html}"""
    page = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>WL139 Phase A</title><style>{css}</style></head><body>{body}</body></html>"
    (out / "index.html").write_text(page, encoding="utf-8")
    pdf = out / "index.pdf"
    if pdf.exists():
        pdf.unlink()
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([EDGE, "--headless", "--disable-gpu", f"--user-data-dir={prof}", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf.resolve()}", (out / "index.html").resolve().as_uri()], check=False, timeout=180)
        last = -1
        for _ in range(60):
            if pdf.exists() and pdf.stat().st_size == last:
                break
            last = pdf.stat().st_size if pdf.exists() else -1
            time.sleep(1)
    shutil.copy(a.summary, out / "phase_a_summary.json")
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "manifest.json")
    manifest = dict(worklog="139", part="Stage 2 Phase A", results=root.as_posix(), commit=a.commit, protocol_commit="c88ddece",
                    difference_scale_M=M, difference_scale_rule=f"{CLIP_PCT}th percentile of |difference| over scored state pixels",
                    checksum_convention="SHA-256 with LF newlines for JSON and HTML; byte SHA-256 for binary files", files={p.name: sha(p) for p in files})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(dict(out=str(out), figures=[n for n, _ in figs], M=M)))


if __name__ == "__main__":
    main()
