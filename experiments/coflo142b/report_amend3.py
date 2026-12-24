"""WL142B Amendment 3 report: amendment3.html, amendment3.pdf, amendment3_summary.json in evaluation/142B, manifest updated.

    python report_amend3.py --raw results/coflo142b/amend3 --out evaluation/142B
"""
import argparse, hashlib, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from report_amend1 import print_pdf, table                        # noqa: E402

ARMS = (("C", "grid partition (WL141 candidate)"), ("U", "UV atlas (WL141A candidate)"))
EDITS = ("nudge", "far", "cube_turn", "both")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    raw, out = Path(args.raw), Path(args.out)
    data = {a: json.loads((raw / f"exposure_{a}.json").read_text()) for a, _ in ARMS}
    summary, rows, events = {}, [], []
    for a, label in ARMS:
        rr = data[a]["rows"]
        seeds = sorted({r["seed"] for r in rr})
        s = dict(seeds=seeds, rows=len(rr))
        for k in ("source", "coupling"):
            s[k] = dict(records_per_table=rr[0][k]["records"], compared=sum(r[k]["records"] for r in rr), different=sum(r[k]["different"] for r in rr),
                        kept_different=sum(r[k]["kept_different"] for r in rr), traced_different=sum(r[k]["traced_different"] for r in rr),
                        rows_with_a_difference=sum(r[k]["different"] > 0 for r in rr))
            for r in rr:
                for d in r[k]["details"]:
                    events.append([a, k, r["seed"], r["edit"], f"{d['index']:,}", "kept" if d["kept"] else "traced again", d.get("sender_surface", "emitter"),
                                   f"{d['selective']['surface']}, patch {d['selective']['patch']}, t {d['selective']['t']:.7f}",
                                   f"{d['full']['surface']}, patch {d['full']['patch']}, t {d['full']['t']:.7f}", "yes" if d["same_surface_and_distance"] else "no"])
        summary[a] = s
        for k in ("source", "coupling"):
            rows.append([f"{a}: {label}", k, len(seeds), len(rr), f"{s[k]['records_per_table']:,}", f"{s[k]['compared']:,}", s[k]["different"], s[k]["kept_different"],
                         s[k]["traced_different"], s[k]["rows_with_a_difference"]])
    (out / "amendment3_summary.json").write_text(json.dumps(dict(summary=summary, events=events), indent=1))
    h = ["<!doctype html><html><head><meta charset='utf-8'><title>WL142B Amendment 3</title>",
         "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:1180px;margin:24px auto;color:#1a1a1a;font-size:14px;line-height:1.45}"
         "table{border-collapse:collapse;margin:10px 0;font-size:12.5px}td,th{border:1px solid #c9c9c9;padding:3px 7px;text-align:right}"
         "th{background:#efefef}td:first-child,th:first-child{text-align:left}h2{margin-top:34px;border-bottom:1px solid #bbb;padding-bottom:3px}"
         "@page{size:A4 landscape;margin:12mm}@media print{body{max-width:none;margin:0;font-size:11px}table{font-size:8.5px}td,th{padding:2px 4px}tr{break-inside:avoid}}</style></head><body>",
         "<h1>WL142B, Amendment 3: how often a selectively updated table differs from its full re-trace</h1>",
         "<p>Read with index.html and section 12 of the worklog. The primary run found one coupling record of 21.1 M that the validity rule kept and "
         "that differs from the full re-trace (arm C, record seed 142002, the two edits that move only the cushion): a ray through an edge shared by "
         "two triangles of the cube, for which the tracer returns the other triangle once the cushion is elsewhere. This amendment, recorded in "
         "section 17 of the worklog before its run, repeats the table comparison of E1 with six more record seeds (142011 to 142016) for both arms: "
         "source table and coupling table with kept rays, the four edits, tables only. It is a measurement after the fact and changes no verdict.</p>",
         "<h2>Counts over all rows (a row = one record seed and one edit)</h2>",
         table(["Arm", "Table", "Record seeds", "Rows", "Records per table", "Records compared (rows x records)", "Different records", "of them kept by the rule",
                "of them traced again", "Rows with a difference"], rows),
         "<h2>Every differing record</h2>"]
    h.append(table(["Arm", "Table", "Record seed", "Edit", "Record", "Rule", "Sender surface", "Selective update: receiver", "Full re-trace: receiver",
                    "Same surface and same distance"], events) if events else "<p>None.</p>")
    h.append("<p>Patch -1: no receiver address (for example a hit on the back of a triangle). \"Same surface and same distance\" marks the signature of the "
             "record of section 12: the hit did not move; the tracer returned another triangle of the same surface.</p></body></html>")
    (out / "amendment3.html").write_text("\n".join(h), encoding="utf-8")
    print_pdf(out / "amendment3.html", out / "amendment3.pdf")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = json.loads((out / "manifest.json").read_text())
    manifest["files"] = {p.name: sha(p) for p in sorted(out.iterdir()) if p.suffix in (".png", ".html", ".pdf", ".json") and p.name != "manifest.json"}
    manifest["amendment3"] = dict(raw=str(raw).replace("\\", "/"), sources={p.name: sha(p) for p in sorted(raw.glob("exposure_*.json"))})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
