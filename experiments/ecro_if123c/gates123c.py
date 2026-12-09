"""Predeclared Stage B/C physics gates and the downstream interpretation."""
import json
from pathlib import Path
import sys

RULES = {
    "physics_labels":"Exact native relation rays, frozen ER, physical one-event sender, two independent reference replicas. "
      "The existing weighted flight of the reference is the E1 observable. Contact-valid WL115 for SSS.",
    "reference_precision":"Scope target must have nonzero physical signal. E1 inter-half relative L1 <= 0.20. "
      "Direct results must improve on each independent reference half. Raw per-ray split L1 is disclosed as an additional noise diagnostic.",
    "meaningful":"For each draw half, candidate rel L1 must improve over the comparator by max(0.01, 5% of comparator error) on targeted "
      "direct sender and target-only E1. The unit-flux angular marginal L1 must improve by >=0.005. "
      "Whole-scene E1 pooled rel L1 deterioration must be <=0.01.",
    "controls":"H1 comparator is coarse AND post-head radiance. Equivalent post-head factor control must pass the algebra test. "
      "H2 comparator is coarse. Both keep trained receiving c and global term unchanged.",
    "per_family":"Support requires every declared geometry x checkpoint record in that family to pass. "
      "No passing record with valid labels is NOT_SUPPORTED. Mixed records are CONDITIONAL. No precision-qualified records is INCONCLUSIVE.",
    "images":"Compare paired final images independently after direct reference qualification. No H1/H2 combination. "
      "Report historical WL115 3% criteria, near HIGH/complete relative L1, LOW pairing and native replay. "
      "A failed direct stage may have a descriptive camera diagnostic, not practical admission.",
    "dielectric":"NOT_EVALUATED because no checkpoint qualified under an applicable transport and ownership contract.",
}


def compare(row, arm, comparisons):
    target = row["e1"][arm]["target"]
    if target["signal"] <= 1e-6 or target["ref_split_relative_l1"] > 0.20 or not row["checks"]["all_pass"]:
        return {"precision_ok":False,"pass":False}
    out = {}
    for base in comparisons:
        d = {}
        for key in ("direct","e1"):
            b, x = row[key][base]["target"],row[key][arm]["target"]
            d[key] = all(b0-x0 >= max(0.01,0.05*b0) for b0,x0 in zip(b["split_rel_l1"],x["split_rel_l1"]))
        d["shape"] = row["shape"][base]["unit_flux_l1"] - row["shape"][arm]["unit_flux_l1"] >= 0.005
        d["nonregression"] = row["e1"][arm]["all"]["rel_l1"] <= row["e1"][base]["all"]["rel_l1"] + 0.01
        out[base] = d
    return {"precision_ok":True, "comparisons":out, "pass":all(all(x.values()) for x in out.values())}


def rule(rows):
    passed=sum(r["pass"] for r in rows)
    evaled=sum(r["precision_ok"] for r in rows)
    if passed==len(rows) and rows:
        return "SUPPORTED"
    if passed:
        return "CONDITIONAL"
    if not evaled:
        return "INCONCLUSIVE"
    if evaled<len(rows):
        return "NOT_SUPPORTED_ON_QUALIFIED_CASES"
    return "NOT_SUPPORTED"


def summarize(root):
    plan=json.loads((Path(__file__).parent/"protocol123c.json").read_text(encoding="utf-8"))
    runs={}
    h={"H1_SSS":{}, "H1_GLOSSY":{}, "H2_SSS":{}}
    for scene, ck in plan["jobs"]:
        tag=f"{scene}_{ck}"
        row=json.loads((root/f"{tag}.json").read_text())
        runs[tag]={"target":row["target"],"n":row["target_count"],"checks":row["checks"]["all_pass"]}
        if ck.startswith("CAR"):
            h["H1_SSS"][tag]=compare(row,"pre_head",("coarse","post_radiance"))
            h["H2_SSS"][tag]=compare(row,"refined",("coarse",))
        else:
            h["H1_GLOSSY"][tag]=compare(row,"pre_head",("coarse","post_radiance"))
    summary={k:{"verdict":rule(list(rows.values())),"cases":rows} for k,rows in h.items()}
    return {"rules":RULES,"physics":summary,"runs":runs,"dielectric":"NOT_EVALUATED","camera_completed":sorted(p.stem[6:] for p in root.glob("frame_*.json"))}


if __name__=="__main__":
    root=Path(sys.argv[1])
    out=summarize(root)
    fn=root/"summary.json"
    tmp=fn.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=1),encoding="utf-8")
    tmp.replace(fn)
    print({k:v["verdict"] for k,v in out["physics"].items()},flush=True)
