"""WL146G: reviewer package of WL146A to WL146F (first-hit Canonical CoFLO on the Playground scenes).

    python report145_playground_scenes.py --evaluation evaluation --out evaluation/146G

The page shows the figures of evaluation/146A to evaluation/146F (it does not copy them) and takes every number from
their numbers.json. index.pdf is printed from index.html with Edge. Until 2026-12-25 these records were sections 17 to 22
of WL145 and their folders lay in evaluation/145; the figures still name the sections.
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

WORKLOG = "docs/worklogs/146G_WORKLOG_REVIEWER_PACKAGE_OF_THE_PLAYGROUND_SCENES.md"
COMMITS = [("146A", "41740cdb"), ("146B", "2511e5ab"), ("146C", "9c17a436"), ("146D", "12c5c371"), ("146E", "dfac6311"), ("146F", "0a354d3f")]
SECTIONS = [                                    # record = evaluation folder, its section in the former WL145, title, lead
    ("146F", "22", "The camera's direct light",
     "After section 21 the grain that stood out in the draft images was in the camera's own part (emitters and the direct light, n = 1), "
     "not in the state. The numbers that pick the point on an area light and the direction of a narrow reflection lobe are now stratified "
     "over the samples of a pixel, and at narrow lobes the light's reflection is shared between the next-event estimate and the lobe's own "
     "sample. The expectation of the image does not change."),
    ("146E", "21", "Covered parts of a patch at contacts",
     "Every build was too dark on the floor beside the cube of the cushion room and at the foot of a box that stands on the floor. A "
     "lattice node whose support lies partly under an object held the light of the exposed part only, the link coupling sent that lowered "
     "value and spread received light under the object. The covered part of a patch is now left out of the link coupling and of the read."),
    ("146D", "20", "Link coupling on mesh surfaces",
     "The cushion room (two triangle meshes) had the traced coupling only, whose sampling noise showed as slow blotches on the shaded side "
     "of the cushion at the draft budget. The link relation now covers carriers with mesh surfaces. Figure 03 of this folder shows the dark "
     "floor at the cube's base as it was before section 21."),
    ("146C", "19", "Path orders against the references; the readout at the surface normal and at sphere poles",
     "The path-traced reference of the near and sss rooms stops at six interactions; a deeper one is brighter. The rays on walls and the "
     "star on the sss sphere came from the readout, where direction sectors meet at the surface normal and at a sphere's pole; the readout "
     "now joins the values there (poles: the sss scene only)."),
    ("146B", "18", "Noise of the medium application; the unscattered crossing; link coupling in the Playground",
     "The petal pattern on the sss sphere was sampling noise of the medium application at the draft budget. The application was changed, "
     "the camera now follows the light that crosses the medium without scattering, and the Playground takes the coupling from the link "
     "relation where it can."),
    ("146A", "17", "First hit as the default execution order; the sss diagnosis",
     "The first-hit readout became the default path. The figures show what the sss scene looked like at that point, by budget and by "
     "part of the state."),
]
NOTE = {"area": "Mitsuba path tracer, 65,536 spp", "cushion": "Mitsuba path tracer, 8 interactions, 32,768 spp", "near": "fixture path tracer, six interactions, 4,096 spp",
        "sss": "fixture path tracer, six interactions, 4,096 spp", "glass": "Mitsuba path tracer from the Playground's view, 16,384 spp"}


def table(head, rows):
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
    return h + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


def builds(lines):
    """Seconds of the state builds in the 'seed ... build x s' lines of a draft log."""
    return [float(m.group(1)) for m in (re.search(r"build ([0-9.]+) s", l) for l in lines) if m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluation", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ev, out = Path(a.evaluation), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cam = json.loads((ev / "146F" / "numbers.json").read_text())
    con = json.loads((ev / "146E" / "numbers.json").read_text())
    noise = cam["own_part_noise"]
    first_label, adopted_label = list(noise["area"]["rows"])[0], list(noise["area"]["rows"])[3]
    mean3 = lambda scene, label: sum(noise[scene]["rows"][label]["rms_error_pct_of_mean"]) / 3
    rows = []
    for s, r in cam["scenes"].items():
        b = builds(con["stage_times"].get(f"{s}:exposure", [])) or builds(cam["stage_times"][s])
        build = f"{b[0]:.2f} / {b[1]:.2f}" if len(b) > 1 else f"{b[0]:.2f} / not run"
        grain = f"{mean3(s, first_label):.2f} &rarr; {mean3(s, adopted_label):.2f}" if s in noise else "not measured"
        rows.append([s, NOTE[s], build, f"{r['now']['frame_rms_pct']:.2f} / {r['now']['frame_mean_pct']:+.2f}",
                     f"{r['now']['settled_rms_pct']:.2f} / {r['now']['settled_mean_pct']:+.2f} ({r['settled_share_pct']:.0f} % of the pixels)", grain])
    scenes = table(["Scene", "Reference", "State build, first / next (s)", "Image against reference, whole frame: rms / mean (%)",
                    "The same on settled pixels", "Grain of the camera's part at 64 samples, section 21 &rarr; 22 (% of its mean)"], rows)
    cr = con["cushion_room"]["rows"]
    label = {"links_before:100": "link coupling, section 20", "links_covered_parts_left_out:100": "link coupling, covered parts left out (section 21)",
             "traced_128x:100": "traced coupling, 128 x draft", "traced_draft:100": "traced coupling, draft"}
    regions = list(con["cushion_room"]["pixels"])
    contact = table(["Cushion room, state part (two and more interactions), rms / mean in % of the frame mean"] + [x.replace("_", " ") for x in regions],
                    [[label[k]] + [f"{cr[k][x]['rms_pct']:.2f} / {cr[k][x]['mean_pct']:+.2f}" for x in regions] for k in label])
    figures, used = [], {}
    for folder, number, title, lead in SECTIONS:
        names = sorted(p.name for p in (ev / folder).glob("*.png"))
        used[folder] = names
        figures.append(f"<h2>WL{folder} (section {number}). {title}</h2><p>{lead}</p>")
        if folder == "146E":
            figures.append(contact)
            figures.append("<p>The table takes the light of two and more interactions from two references, and the one of the direct light alone "
                           "was 0.56 % too bright. Against the corrected one every build is about 0.3 points lower in the mean, and the last "
                           "column reads 0.97 / -0.67 for the draft with the covered parts left out and 0.87 / -0.42 for the traced coupling at "
                           "128 x draft. The whole table: addendum 2 of WL146E.</p>")
        figures += [f"<figure><img src='../{folder}/{n}'><figcaption><b>{folder}/{n}</b></figcaption></figure>" for n in names]
    es = cam["error_scale"]
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL146A to WL146F: first-hit Canonical CoFLO on the Playground scenes</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child,td:nth-child(2){text-align:left}img{max-width:100%;border:1px solid #ddd;margin:6px 0}"
         "h2{margin-top:30px;border-bottom:1px solid #bbb;padding-bottom:3px}figure{margin:14px 0}figcaption{font-size:12px;color:#444}"
         "@page{size:A4 landscape;margin:10mm}@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:9px}"
         "h2{break-before:page;break-after:avoid}h2.front{break-before:auto}figure{break-before:page;break-inside:avoid;margin:0}"
         "figure img{display:block;width:100%;max-height:6.5in;object-fit:contain;margin:0 auto 6px;border:0}}"
         "</style></head><body>",
         "<h1>WL146A to WL146F: first-hit Canonical CoFLO on the Playground scenes (development)</h1>",
         "<p><b>Status.</b> Development measurements on the local RTX 5080 with the canonical code (<code>coflo/</code>, "
         "<code>coflo_playground/</code>). No protocol was frozen and no verdict is given: the quality is for the reviewer to judge from the "
         "images. Commits (pushed on 2026-12-25): " + ", ".join(f"WL{n} {c}" for n, c in COMMITS) + f". Record: <code>{WORKLOG}</code>. These "
         "records were sections 17 (WL146A) to 22 (WL146F) of WL145 until 2026-12-25; the figures still name the sections.</p>",
         "<p><b>What the images are.</b> 256 x 256 pixels, 64 camera samples, first-hit readout, a state built at the <i>draft</i> budget "
         "(the preset the Playground starts with). The coupling comes from the link relation in <code>near</code>, <code>sss</code>, "
         "<code>area</code> and <code>cushion</code> and is traced in <code>glass</code>. <code>near</code> and <code>sss</code> use the WL139 "
         "generator, <code>cushion</code> has no learned part (explicit path orders up to n = 8).</p>",
         "<h2 class='front'>The five scenes after section 22</h2>", scenes,
         f"<p>The error maps of the overview figure use one scale: {100 * es['share_of_image_mean']:.1f} % of each scene's image mean "
         f"({es['per_scene']['cushion']:.2f} in the cushion room). Settled pixels: those whose reference value is within 10 % of its 3 x 3 "
         "median, which leaves out isolated bright pixels of a reference that has not converged. The three Mitsuba references were rendered again "
         "on 2026-12-25 and stand (image means within 0.03 %).</p>",
         "<h2 class='front'>What is left to see in the draft images</h2><ul>"
         "<li><code>area</code>: the light's reflection on the glossy floor is still grainy at 64 samples. It is the tail of a narrow "
         "lobe; the mirror image of the light lies below the frame.</li>"
         "<li><code>near</code>: on the right wall and the floor beside it the reference has its energy in isolated bright pixels and the "
         "draft shows a smooth glow. The reference has not settled there, so this region is not judged.</li>"
         "<li><code>glass</code>: the bright spot under the sphere is wider and dimmer than in the reference (the state holds it at the "
         "resolution of its lattice), and the walls show the slow blotches of the traced coupling at the draft budget.</li>"
         "<li><code>sss</code>: about 2 % below the six-interaction reference as a whole, more against a reference of 16 interactions "
         "(section 19: the generator's training target stops at five); a thin line at the edge of the sphere's shadow.</li>"
         "<li><code>cushion</code>: the floor within 8 pixels of the cube is still a little low, and a thin line remains at the cube's lower "
         "edge in every build, the traced one at 128 times the draft budget included.</li>"
         "<li>The cover test of section 21 and the mesh blockers of section 20 ask the renderer's ray test when the relation is built or "
         "updated. A mesh that stands on a surface without a gap is not recognised as a cover.</li></ul>"] + figures + ["</body></html>"]
    (out / "index.html").write_text("\n".join(h), encoding="utf8")
    summary = dict(status="development measurements, no frozen protocol", worklog=WORKLOG, commits=dict(COMMITS), figures=used,
                   scenes=cam["scenes"], own_part_noise=noise, cushion_room_state_part=con["cushion_room"], error_scale=es)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    pdf = (out / "index.pdf").resolve()
    pdf.unlink(missing_ok=True)
    profile = Path(tempfile.mkdtemp(prefix="edge_wl145_"))
    subprocess.run([edge, "--headless", "--disable-gpu", f"--user-data-dir={profile}", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    (out / "index.html").resolve().as_uri()], check=False, timeout=300)
    last = -1
    for _ in range(120):
        time.sleep(1)
        size_ = pdf.stat().st_size if pdf.exists() else -1
        if size_ > 0 and size_ == last:
            break
        last = size_
    shutil.rmtree(profile, ignore_errors=True)
    if not pdf.exists():
        raise RuntimeError("index.pdf was not written")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(worklog=WORKLOG, records=[f"WL{n}" for n, _ in COMMITS], status="development, no frozen protocol", date="2026-12-25", machine="local RTX 5080",
                    files={p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".html", ".pdf", ".json") and p.name != "manifest.json"},
                    figures={f"{folder}/{n}": sha(ev / folder / n) for folder, names in used.items() for n in names},
                    numbers={f"{folder}/numbers.json": sha(ev / folder / "numbers.json") for folder in ("146F", "146E")})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("package written:", out)


if __name__ == "__main__":
    main()
