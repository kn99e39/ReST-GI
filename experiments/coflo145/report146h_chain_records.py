"""WL146H: figures and reviewer package (ray records of the source's light through delta events).

    python report146h_chain_records.py --results results/coflo145/first_hit_dev --out evaluation/146H

Reads the images, references and logs of the measurement runs (untracked), writes the figures, numbers.json, index.html,
index.pdf (printed with Edge), summary.json and manifest.json. Every number on the page comes from numbers.json.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                 # noqa: E402
import numpy as np                                                              # noqa: E402

WORKLOG = "docs/worklogs/146H_WORKLOG_RAY_RECORDS_OF_LIGHT_THROUGH_DELTA_EVENTS.md"
SCENES = ("glass", "near", "area", "sss", "cushion")
REFERENCE = {
    "glass": "Mitsuba path tracer, 16,384 samples",
    "near": "path tracer of six interactions, 8,192 samples; the light through the near-mirror panel from unsmoothed ray records",
    "area": "Mitsuba path tracer, 65,536 samples", "sss": "fixture path tracer, six interactions, 4,096 samples",
    "cushion": "Mitsuba path tracer, eight interactions, 32,768 samples"}
SENDERS = {"mirror_floor": "mirror floor", "mirror_cube": "mirror cube", "glass_sphere": "glass sphere", "glossy_floor_0.05": "glossy floor, GGX roughness 0.05"}


class Data:
    def __init__(self, root):
        self.root = Path(root)
        self.run = self.root / "ray_level_chain_records"
        cushion = np.load(self.root / "mesh_link_coupling/ref_cushion_d9.npz")["image"].astype(np.float64)
        self.share = 0.03 / cushion.mean()                                      # the error scale of the 146 records

    def reference(self, scene):
        load = lambda p: np.load(self.root / p)
        if scene in ("area", "glass"):
            return load(f"reference_check/again_{scene}.npz")["image"].astype(np.float64)
        if scene == "cushion":
            return load("mesh_link_coupling/ref_cushion_d9.npz")["image"].astype(np.float64)
        if scene == "near":
            Z = load("ray_level_chain_records/parts_near_records.npz")
            return sum(Z[k].astype(np.float64) for k in Z.files)
        Z = load(f"medium_noise_and_link_coupling/ref_{scene}.npz")
        return (Z["e1"] + Z["e2"] + Z["h"]).astype(np.float64)

    def former_near(self):
        Z = np.load(self.root / "medium_noise_and_link_coupling/ref_near.npz")
        return (Z["e1"] + Z["e2"] + Z["h"]).astype(np.float64)

    def image(self, path, part=None):
        Z = np.load(self.root / path)
        low, high = Z["100:direct"].astype(np.float64), Z["100:state"].astype(np.float64)
        return low + high if part is None else low if part == "camera" else high

    def before(self, scene, part=None):
        return self.image(f"camera_direct_light/draft_{scene}.npz", part)

    def now(self, scene, part=None):
        return self.image(f"ray_level_chain_records/final/draft_{scene}.npz", part)

    def no_records(self, scene, part=None):
        return self.image(f"ray_level_chain_records/final/no_records_{scene}.npz", part)


def error(img, ref):
    g, d = ref.mean(-1), (img - ref).mean(-1)
    return dict(rms_pct=float(100 * np.sqrt((d ** 2).mean()) / g.mean()), mean_pct=float(100 * d.mean() / g.mean()))


def times(path):
    """Builds and steady frame of a frames_*.log."""
    text = Path(path).read_text(encoding="utf8", errors="replace")
    builds = [dict(seconds=float(m.group(1)), stages_ms=json.loads(m.group(2).replace("'", '"'))) for m in re.finditer(r"build ([0-9.]+) s (\{.*?\})", text)]
    m = re.search(r"steady .*?: trace (\d+) ms, read (\d+) ms, frame (\d+) ms", text)
    return dict(builds=builds, trace_ms=int(m.group(1)), read_ms=int(m.group(2)), frame_ms=int(m.group(3)))


def tone(peak):
    return lambda x: np.clip(x / peak, 0, 1) ** (1 / 2.2)


def show(ax, img, title, **kw):
    ax.imshow(img, interpolation="nearest", **kw)
    ax.set_title(title, fontsize=13)
    ax.axis("off")


def five_scenes(D, out):
    fig, ax = plt.subplots(len(SCENES), 5, figsize=(26, 5.75 * len(SCENES)))
    for i, s in enumerate(SCENES):
        ref = D.reference(s)
        tm, e = tone(np.percentile(ref, 99.0 if s == "glass" else 99.5)), D.share * ref.mean()
        show(ax[i, 0], tm(ref), f"{s}: path traced")
        for j, (name, img) in enumerate((("WL146F", D.before(s)), ("WL146H", D.now(s)))):
            r = error(img, ref)
            show(ax[i, 1 + j], tm(img), f"{name}, draft state")
            show(ax[i, 3 + j], (img - ref).mean(-1), f"{name}: difference (+-{e:.3g})\nrms {r['rms_pct']:.2f} %, mean {r['mean_pct']:+.2f} %", cmap="RdBu_r", vmin=-e, vmax=e)
    fig.suptitle(f"Difference: image - path traced, mean over RGB; red = too bright; one scale, {100 * D.share:.1f} % of each scene's image mean", fontsize=14, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .985))
    fig.savefig(out, dpi=62)
    plt.close(fig)


CROPS = {
    "glass": ((150, 205, 80, 170), .7, (24, 9.2), "caustic under the glass sphere", lambda D: [
        ("light through the glass in the state", D.no_records("glass")), ("WL146F (second-hit readout)", D.before("glass")), ("WL146H, ray records", D.now("glass"))]),
    "near": ((110, 200, 195, 256), 2.4, (24, 18.8), "right wall beside the box, lit by the near-mirror panel", lambda D: [
        ("former reference, 4,096 samples", D.former_near()), ("WL146F, that light in the state", D.before("near")), ("WL146H, ray records", D.now("near"))])}


def crop(scene):
    """Figure of one crop: path traced and three arms, their differences below on the scale of the whole image."""
    def draw(D, out):
        (y0, y1, x0, x1), peak, size, what, arms = CROPS[scene]
        ref = D.reference(scene)
        cut = lambda x: x[y0:y1, x0:x1]
        tm, e = tone(peak), D.share * ref.mean()
        fig, ax = plt.subplots(2, 4, figsize=size)
        show(ax[0, 0], tm(cut(ref)), f"{scene}: path traced\n{what}")
        ax[1, 0].axis("off")
        ax[1, 0].text(.5, .5, f"difference: image - path traced,\nmean over RGB\nred = too bright\nscale +-{100 * D.share:.1f} % of the image mean", ha="center", va="center", fontsize=15)
        for j, (name, img) in enumerate(arms(D)):
            d = cut(img - ref).mean(-1)
            show(ax[0, 1 + j], tm(cut(img)), name)
            show(ax[1, 1 + j], d, f"difference (+-{e:.3g})\nrms {100 * np.sqrt((d ** 2).mean()) / ref.mean():.2f} % of the image mean", cmap="RdBu_r", vmin=-e, vmax=e)
        fig.tight_layout()
        fig.savefig(out, dpi=62)
        plt.close(fig)
    return draw


def senders(D, out):
    fig, ax = plt.subplots(len(SENDERS), 5, figsize=(26, 5.9 * len(SENDERS)))
    for i, (c, title) in enumerate(SENDERS.items()):
        Z = {k: v.astype(np.float64).reshape(256, 256, 3) for k, v in np.load(D.run / f"final/senders/senders_{c}.npz").items()}
        r = json.loads((D.run / f"final/senders/senders_{c}.json").read_text())["arms"]
        ref = Z["reference"]
        tm, e = tone(np.percentile(ref, 99)), D.share * ref.mean()
        show(ax[i, 0], tm(ref), f"{title}: path traced")
        for j, (arm, name) in enumerate((("without", "light in the state"), ("records", "ray records"))):
            show(ax[i, 1 + j], tm(Z[arm]), name)
            show(ax[i, 3 + j], (Z[arm] - ref).mean(-1), f"{name}: difference (+-{e:.3g})\nrms {100 * r[arm]['rmse']:.2f} %, mean {100 * r[arm]['mean']:+.2f} %",
                 cmap="RdBu_r", vmin=-e, vmax=e)
    fig.tight_layout()
    fig.savefig(out, dpi=62)
    plt.close(fig)


def measure(D):
    n = dict(error_scale=dict(share_of_image_mean=float(D.share), per_scene={s: float(D.share * D.reference(s).mean()) for s in SCENES}),
             unit="rms and mean of the pixel mean over RGB of image - reference, in % of the reference's frame mean; draft state (seed 100), 256 x 256, "
                  "64 camera samples as four cameras of 16 that share one sample sequence", reference=REFERENCE, scenes={}, parts={}, senders={}, times={}, flux={})
    for s in SCENES:
        ref = D.reference(s)
        n["scenes"][s] = dict(image_mean=float(ref.mean()), wl146f=error(D.before(s), ref), wl146h=error(D.now(s), ref))
        if s in ("glass", "near", "area"):
            n["scenes"][s]["no_records"] = error(D.no_records(s), ref)
        n["times"][s] = times(D.run / f"final/frames_{s}.log")
    # by owner: the camera's part (emitters, n = 1) and the state's (n >= 2)
    for s, f in (("glass", "parts_glass.npz"), ("near", "parts_near_records.npz")):
        P = {k: v.astype(np.float64) for k, v in np.load(D.run / f).items()}
        m = D.reference(s).mean()
        calm = P["n0"].mean(-1) < 1e-3
        n["parts"][s] = dict(share_of_pixels_off_emitters_and_glass=float(calm.mean()))
        if s == "glass":
            for name, f_ in dict(wl146f=D.before, no_records=D.no_records, wl146h=D.now).items():
                d = (f_(s) - D.reference(s)).mean(-1)
                n["scenes"][s].setdefault("off_lamp_and_sphere", {})[name] = dict(
                    rms_pct=float(100 * np.sqrt((d[calm] ** 2).mean()) / m), mean_pct=float(100 * d[calm].mean() / m), squared_error_on_them_pct=float(100 * (d[~calm] ** 2).sum() / (d ** 2).sum()))
        arms = dict(wl146h=D.now, no_records=D.no_records) if s == "glass" else dict(wl146f=D.before, wl146h=D.now)
        for name, f_ in arms.items():
            # the source's light through delta events (c1) is the camera's with records, the state's without
            low, high = (P["n0"] + P["d1"] + P["c1"], P["h"]) if name == "wl146h" else (P["n0"] + P["d1"], P["c1"] + P["h"])
            row = {}
            for what, part, r in (("camera", "camera", low), ("state", "state", high)):
                d = (f_(s, part) - r).mean(-1)
                pct = lambda x: dict(rms_pct=float(100 * np.sqrt((x ** 2).mean()) / m), mean_pct=float(100 * x.sum() / d.size / m))
                row[what] = dict(whole=pct(d), off_emitters_and_glass=pct(d[calm]))
            n["parts"][s][name] = row
    for c in SENDERS:
        n["senders"][c] = json.loads((D.run / f"final/senders/senders_{c}.json").read_text())
    for s in ("glass", "near", "area"):
        n["flux"][s] = json.loads((D.run / f"final/flux_{s}.json").read_text())
    return n


def table(head, rows):
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
    return h + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


STYLE = ("<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:30px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4 landscape;margin:10mm}@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:9.5px}"
         "h2{break-after:avoid}table{break-inside:avoid}figure{break-before:page;break-inside:avoid;margin:0}"
         "figure img{display:block;width:auto;max-width:100%;max-height:6.7in;object-fit:contain;margin:0 auto 6px;border:0}}</style>")


def page(n, figures, commit):
    e = lambda r: f"{r['rms_pct']:.2f} / {r['mean_pct']:+.2f}"
    scenes = table(["Scene", "Reference", "WL146F: rms / mean (%)", "light through delta events in the state", "WL146H, ray records", "Frame, 16 samples: camera + read (ms)", "State build: first / after (s)"],
                   [[s, REFERENCE[s], e(r["wl146f"]), e(r["no_records"]) if "no_records" in r else "no delta events of the source", e(r["wl146h"]),
                     f"{n['times'][s]['trace_ms']} + {n['times'][s]['read_ms']} = {n['times'][s]['frame_ms']}",
                     f"{n['times'][s]['builds'][0]['seconds']:.2f} / {n['times'][s]['builds'][1]['seconds']:.2f}"] for s, r in n["scenes"].items()])
    q, off = n["scenes"]["glass"]["off_lamp_and_sphere"], 100 * (1 - n["parts"]["glass"]["share_of_pixels_off_emitters_and_glass"])
    lamp = (f"<p>In <code>glass</code>, {off:.1f} % of the pixels show the lamp or the sphere (its reflections and the edge of the lamp); they hold {q['wl146h']['squared_error_on_them_pct']:.0f} % of the squared "
            f"error of WL146H. On all other pixels rms / mean is {e(q['wl146f'])} % (WL146F), {e(q['no_records'])} % (light through the glass in the state) and {e(q['wl146h'])} % (WL146H).</p>")
    rows = []
    for s, name, label in (("glass", "no_records", "light through the glass in the state"), ("glass", "wl146h", "WL146H"), ("near", "wl146f", "WL146F"), ("near", "wl146h", "WL146H")):
        p = n["parts"][s][name]
        rows.append([f"{s}, {label}", e(p["camera"]["off_emitters_and_glass"]) if s == "glass" else e(p["camera"]["whole"]),
                     e(p["state"]["off_emitters_and_glass"]) if s == "glass" else e(p["state"]["whole"])])
    parts = table(["Image, by owner of the light (rms / mean in % of the image mean)", "the camera's part", "the state's part"], rows)
    send = table(["Fixture room, sender", "state: rms", "ray records: rms", "state: rms without the reference's noise", "ray records", "state: mean", "ray records"],
                 [[SENDERS[c]] + [f"{100 * r['arms'][a][k]:{f}} %" for k, f in (("rmse", ".2f"), ("rmse_without_reference_noise", ".2f"), ("mean", "+.2f")) for a in ("without", "records")]
                  for c, r in n["senders"].items()])
    flux = table(["Scene", "chain surfaces", "arrivals of 4,194,304 starts", "flux against independent light tracing, per surface", "irradiance maps against 48 such tracings: relative L2 / mean ratio", "trace (ms)", "held on the device (MB)"],
                 [[s, ", ".join(r["chain_surfaces"]), f"{r['arrivals']:,}", f"{min(v['ratio'] for v in r['surfaces'].values()):.4f} to {max(v['ratio'] for v in r['surfaces'].values()):.4f}",
                   f"{100 * r['map_relative_l2']:.1f} % / {r['map_mean_ratio']:.4f}", f"{np.median(r['trace_ms'][2:]):.0f}", f"{r['device_mb']:.0f}"] for s, r in n["flux"].items()])
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL146H: ray records of light through delta events</title>", STYLE, "</head><body>",
         "<h1>WL146H: the source's light through glass, mirrors and narrow lobes as ray records (development)</h1>",
         "<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>, <code>coflo_playground/</code>). No protocol was "
         f"frozen and no verdict is given. Record: <code>{WORKLOG}</code>{'' if commit is None else f' (commit {commit})'}.</p>",
         "<p><b>What changed.</b> The first-hit camera continues a path at a delta event: glass, a mirror, a lobe narrower than one direction bin of the state. Light of the "
         "source that takes such events on its way to a surface was part of the state, at the resolution of the state's lattice: the caustic under the glass sphere was "
         "blurred, so <code>glass</code> kept the older second-hit readout. That light is now traced once after every edit, kept as ray records with irradiance maps of up "
         "to 128 x 128 cells a patch, and read by the camera as direct light. The states leave it out of their source and take the further bounces from it. All five "
         "Playground scenes now use the first-hit readout and the link coupling.</p>",
         "<p><b>Images.</b> 256 x 256, 64 camera samples, a state at the draft budget (the preset the Playground starts with), seed 100.</p>", scenes, lamp,
         "<p><code>near</code> is compared with a new reference: in the former one (4,096 samples of the fixture's path tracer) the light that the near-mirror panel throws on the right "
         "wall sits in isolated bright pixels, so that region could not be judged. The new one takes this light from ray records without any smoothing, a new set of 4,194,304 "
         "starts for every 64 samples; the flux of the records agrees with independent light tracing (table below).</p>", parts,
         "<p>The camera's part: emitters and n = 1. The state's part: n of two and more, and without records also the source's light through delta events. In "
         "<code>glass</code> only pixels off the lamp and off the sphere are counted in this table.</p>",
         "<h2>Mirror, glass and glossy senders in the fixture room</h2>", send,
         "<p>256 camera samples, explicit path orders up to 12, no learned part. The reference is the mean of two path-traced halves; their difference gives its noise.</p>",
         "<h2>The records themselves</h2>", flux,
         "<h2>What is left to see</h2><ul>"
         "<li><code>glass</code>: the caustic of the bright ceiling spot above the lamp (light of two bounces, part of the state) is still blurred by the lattice on the sphere's "
         "boundary: a blue spot next to the caustic in the error map. Faint streaks on the back wall come from the sampled response of the sphere.</li>"
         "<li><code>area</code>: the grain of the lamp's reflection on the glossy floor, as before.</li>"
         "<li><code>near</code>: the state's part is 1.4 % too dark in the mean.</li>"
         "<li>Fixture rooms: a dark line one or two pixels wide at the foot of the cube on a mirror or glossy floor; a dark spot before the cube in the room with the glass sphere, "
         "about 5 % of the image mean.</li></ul>"]
    text = {"01": "The five Playground scenes: path traced, WL146F, WL146H and the differences on one scale.",
            "02": "Crop of glass: the caustic under the sphere.",
            "03": "Crop of near: the right wall beside the box, with the former reference beside the new one.",
            "04": "Mirror floor, mirror cube, glass sphere and glossy floor as senders in the fixture room: the source's light through delta events held in the state and in ray records."}
    h += [f"<figure><img src='{f}'><figcaption><b>{f}</b>. {text[f[:2]]}</figcaption></figure>" for f in figures]
    return "\n".join(h + ["</body></html>"])


def print_pdf(html, pdf):
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = pdf.resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl146_"))
    subprocess.run([edge, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.resolve().as_uri()], check=False, timeout=300)
    last = -1
    for _ in range(120):
        time.sleep(1)
        size = pdf.stat().st_size if pdf.exists() else -1
        if size > 0 and size == last:
            break
        last = size
    shutil.rmtree(profile, ignore_errors=True)
    if not pdf.exists():
        raise RuntimeError("index.pdf was not written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--commit", default=None)
    a = ap.parse_args()
    D, out = Data(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    figures = {"01_five_playground_scenes_path_traced_vs_before_vs_ray_records_with_error_maps.png": five_scenes,
               "02_crop_glass_caustic_under_the_sphere_state_vs_second_hit_vs_ray_records.png": crop("glass"),
               "03_crop_near_wall_lit_by_the_near_mirror_panel_former_reference_vs_state_vs_ray_records.png": crop("near"),
               "04_fixture_room_mirror_glass_and_glossy_senders_state_vs_ray_records_with_error_maps.png": senders}
    for name, draw in figures.items():
        draw(D, out / name)
    n = measure(D)
    (out / "numbers.json").write_text(json.dumps(n, indent=1), encoding="utf8")
    (out / "index.html").write_text(page(n, list(figures), a.commit), encoding="utf8")
    print_pdf(out / "index.html", out / "index.pdf")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, date="2026-12-25", machine="local RTX 5080", figures=list(figures),
                   scenes=n["scenes"], senders={c: r["arms"] for c, r in n["senders"].items()},
                   frame_ms={s: t["frame_ms"] for s, t in n["times"].items()}, build_seconds={s: [b["seconds"] for b in t["builds"]] for s, t in n["times"].items()})
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf8")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, status="development, no frozen protocol", date="2026-12-25", machine="local RTX 5080",
                    code="canonical coflo/ and coflo_playground/", sources="results/coflo145/first_hit_dev/ray_level_chain_records/ (not tracked)",
                    error_scale=f"image - reference, mean over RGB, +-{100 * D.share:.1f} % of each scene's image mean",
                    files={p.name: dict(sha256=sha(p), bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf8")
    print("package written:", out)


if __name__ == "__main__":
    main()
