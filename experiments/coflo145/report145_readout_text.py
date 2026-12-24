"""HTML fragment for the WL145 first-hit package: python report145_readout_text.py <first_hit_dev folder> <out.html>; the result is passed to report145_readout.py --text"""
import json, sys
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2])
cell = lambda v: f"{100 * v['rmse_without_reference_noise']:.2f} % ({100 * v['mean']:+.2f} %)"
def table(head, rows):
    h = "<table class='short'><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr>"
    return h + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"
NAMES = {"diffuse": "All diffuse", "glossy_floor_0.20": "Glossy floor, roughness 0.20", "glossy_floor_0.05": "Glossy floor, roughness 0.05",
         "glossy_cube_0.10": "Glossy cube, roughness 0.10", "mirror_floor": "Mirror floor", "mirror_cube": "Mirror cube", "glass_sphere": "Glass sphere"}
h = ["<h2>4c. Changes made after the first measurement, each measured on its own</h2>",
     "<p>All of them are changes of canonical code. The tables in sections 1 to 4b and the images are the state after all of them (run5).</p>"]
# links: before / after
b = {r["case"]: r for r in json.loads((root / "run4/before/first_hit_readout.json").read_text())["rows"]}
a = {r["case"]: r for r in json.loads((root / "run4/after/first_hit_readout.json").read_text())["rows"]}
rows = []
for case in b:
    x, y = b[case]["arms"]["level2_fast"], a[case]["arms"]
    rows.append([NAMES[case], cell(x["first"]["image"]), cell(y["level2_fast_nolobe"]["first"]["image"]), cell(y["level2_fast"]["first"]["image"]),
                 cell(y["level2_fast_min"]["first"]["image"]), f"{x['entries']:,}", f"{y['level2_fast_nolobe']['entries']:,}", f"{y['level2_fast']['entries']:,}",
                 f"{y['level2_fast_min']['entries']:,}"])
h += ["<h3>Link relation: where a link's light lands in direction, and how finely a sender is cut</h3>",
      "<p>(a) <i>Footprint.</i> A link spreads its light over the receiver's direction bins in a box as large as the sender element looks from the "
      "receiver. Near the receiver's normal the box was cut to at most 2 of the 16 azimuth sectors, so light from straight above landed in the wrong "
      "directions; a mirror then sent it on in the wrong directions. The box now reaches around the normal. "
      "(b) <i>Lobe rule.</i> Sender elements are cut finer on links that leave a surface with a narrow reflection lobe, and on the light's links that "
      "arrive on it. (c) <i>Least level</i> (an option, off by default): no sender element coarser than one node interval of its patch.</p>",
      "<p>State read at the first hit, links (fine), whole image, relative RMSE (mean):</p>",
      table(["Case", "Before", "(a)", "(a) + (b): now", "(a) + (b) + (c)", "Entries before", "(a)", "(a) + (b)", "(a) + (b) + (c)"], rows),
      "<p>(c) needs 3.8 times the entries; the state build took 7.1 s in place of 2.2 s where it fitted the 16 GB card and 12 to 128 s where it did not.</p>"]
# glass atoms
rows = [["134 M, every atom followed through 16 interior hits (first measurement, RTX 3090)", "17.88 % (+0.62 %)", "10.13 % (-0.15 %)", "2,188.9"]]
for name, label in (("a16M", "16 M"), ("a4M", "4 M"), ("a1M", "1 M: now")):
    r = json.loads((root / f"run4_glass/{name}/first_hit_readout.json").read_text())["rows"][0]["arms"]["level2_fast_nolobe"]
    rows.append([label + ", atoms ended early without bias", cell(r["first"]["image"]), cell(r["second"]["image"]), f"{r['state_seconds']['total']:.1f}"])
h += ["<h3>Glass sphere: cost of the domain's response on the state</h3>",
      "<p>Each application of the glass domain's response draws light packets (atoms) from the state on the sphere's boundary and follows them through "
      "the sphere. Their number was the one used for the rays of the whole room, and every atom was followed through 16 interior reflections.</p>",
      table(["Atoms per application", "First hit", "Second hit", "State build, s"], rows),
      "<p>The image error does not move with the number of atoms: it is the caustic under the sphere, which the receiving surface's state cannot hold "
      "at its resolution (see the difference maps of the glass case).</p>"]
# second-hit camera
h += ["<h3>Second-hit camera: light that reaches a surface by way of a mirror</h3>",
      "<p>With a mirror floor the image read at the second hit was 6 % too dark: the path light, mirror, surface, camera had no owner (the camera's "
      "direct-light estimate is zero on a mirror). The camera now follows the mirror direction to the light. The term is exact on average and "
      "arrives as rare bright samples, so the image is noisier per sample; compare the mirror rows of section 1 with the first measurement "
      "(mirror floor, second hit, traced: 9.10 % with mean -6.21 %).</p>"]
# camera: sums inside the kernel
pb, pa = root / "camera_sums/before_1440.json", root / "camera_sums/after_1440.json"
if pb.exists() and pa.exists():
    b_, a_ = json.loads(pb.read_text())["samples"], json.loads(pa.read_text())["samples"]
    rows = [[k, f"{1000 * b_[k]['trace']:.1f}", f"{1000 * a_[k]['trace']:.1f}", f"{1000 * a_[k]['read']:.1f}"] for k in a_]
    same = all(abs(b_[k]["sum_L1"] - a_[k]["sum_L1"]) <= 1e-9 * abs(a_[k]["sum_L1"]) for k in a_)
    h += ["<h3>Camera: the sum of each pixel is taken inside the kernel</h3>",
          "<p>The camera's own pass (first visible surface, direct light) first picked out the lit samples and then added them to their pixels "
          "outside the kernel; the kernel with the rays ran once for the selection and again for the values. The sums are now taken by the "
          "kernel that computes the values (double precision), and the fields of the read records come out of the same evaluation. The "
          "samples are the same" + (" and the image sums agree to nine digits or better" if same else "") + ". 1440 x 1440 pixels, all-diffuse "
          "scene, one read record a pixel, milliseconds (median of three images after a warm-up image):</p>",
          table(["Camera samples a pixel", "Pass before", "Pass now", "Read of the state (unchanged)"], rows)]
# profile
p = root / "compose_total/compose_profile.json"
FORMS = {"dense": "dense, three parts", "rotation": "rotation form, three parts", "rotation, one state": "rotation form, one state"}
if p.exists():
    d = json.loads(p.read_text())
    rows = []
    for setting, r in d["settings"].items():
        for form, v in r.items():
            m = v["median"]
            rows.append([setting, FORMS.get(form, form), f"{v['edits'][-1]['entries']:,}"] + [f"{1000 * m.get(k, 0):.1f}" for k in ("update", "source", "response", "coupling", "generator", "assemble")]
                        + [f"{1000 * v['median_total']:.1f}"])
    h += ["<h3>Time from a rigid edit to the state, production composition (learned Global part), all-diffuse scene</h3>",
          "<p>One edit moves the cube and the sphere. Median of four edits, RTX 5080, milliseconds. The composition is the canonical one with the "
          "link relation: relation update, source state from the light's links, the responses S, the couplings C and the learned Global state. "
          "<i>Three parts</i>: the state as single + explicit + learned, each part built on its own (five responses, three couplings), which is "
          "what the measurements of sections 1 to 4b read. <i>One state</i> (<code>compose.coflo_total</code>): the same sum built as "
          "R = S (E1 + C G) with G = S (E1 + E), three responses and two couplings; the two agree to 1e-5 of the sum (a test). "
          "The relation update of one arm varies by tens of milliseconds between runs.</p>",
          table(["Links", "Composition", "Entries", "Relation update", "Source state", "Responses", "Couplings", "Generator", "Assembly", "Total"], rows)]
    rows = [[k.replace("_", ", ").replace("spp", " samples a pixel"), f"{1000 * v['median']['trace_first']:.1f}", f"{1000 * v['median']['read']:.1f}"] for k, v in d["camera"].items()]
    h += ["<p>Camera, first hit (trace: rays and direct light; read: the state at the recorded hits), milliseconds:</p>",
          table(["Image", "Trace", "Read"], rows)]
    if d.get("path_tracer"):
        rows = [[k.replace("_", ", ").replace("spp", " samples a pixel"), f"{1000 * v:.1f}"] for k, v in d["path_tracer"].items()]
        h += ["<p>Path tracer (Mitsuba, same scene, same machine), milliseconds per image:</p>", table(["Image", "Render"], rows)]
out.write_text("\n".join(h), encoding="utf8")
print("written", out)
