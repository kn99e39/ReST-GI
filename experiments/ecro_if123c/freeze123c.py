"""Write and verify the prospectively frozen WL123C protocol."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE / "protocol123c.json"
JOBS = (("N5","CAR1"),("N5","CAR2"),("N6","CAR1"),("N6","CAR2"),("E2_T1","8601"),("E2_T1","8602"))


def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def frozen_code():
    rel = ("ecro86/model86.py","ecro86/pt86.py","ecro86/scene86.py","ecro86/protocol/ecro86.json",
           "ecro_sss112/model112.py","ecro_sss112/tracer112.py","ecro_sss113/model113.py","ecro_sss113/train113.py",
           "ecro_sr115/model115.py","ecro_sr115/common115.py","ecro_sr115/tracer115.py","ecro_sr115/train115.py",
           "ecro_sr115/candidate115.py","ecro_sr115/geomdesc115.py","ecro_sr115/ref115.py","ecro_sr115/analyzeB115.py",
           "ecro_rt117/rt117_rep.py","ecro_rt117/gen117.py")
    paths = sorted(HERE.glob("*.py")) + [REPO/"experiments"/q for q in rel] + [HERE/"chain123c.ps1"]
    return {p.relative_to(REPO).as_posix(): sha(p) for p in paths}


def write():
    from gates123c import RULES
    from run123c import REF_ROOT, identity, PRIMARY_DRAWS
    refs = {}
    for stem in ("N5_W0","N6_W0"):
        for name in (f"gbuffer_{stem}.npz",f"ref_{stem}_0.npz",f"ref_{stem}_1.npz"):
            p = REF_ROOT / "refs" / name
            refs[str(p)] = sha(p)
        for j in (0,1):
            p = REF_ROOT/"stageD"/f"stream_{stem}_{j}.npz"
            if p.exists():
                refs[str(p)] = sha(p)
    cks = {}
    for _, ck in JOBS:
        p = identity(ck)
        cks[ck] = {"path":str(p),"sha256":sha(p)}
        if ck.startswith("CAR"):
            tr = p.with_name("training.json")
            train = json.loads(tr.read_text())
            cks[ck].update(training_seed=train["seed"],training_steps=train["steps"],training_log_sha256=sha(tr))
    payload = {
        "batch":"WL123C Internal Factor Utilization",
        "scope":"Checkpoint-preserving internal controls following WL123B. No external neural baseline or new fit.",
        "gpu":"RTX 5080 approved for WL123C. Original Mitsuba 3.5.1/Dr.Jit 0.4.6; Torch 2.8 cu128, FP32, TF32 disabled.",
        "jobs":JOBS,
        "camera":"WL115 FRESH W0 on N5/N6, CAR1 and CAR2. Historical 512 by 512, 4096 spp per seed, two matched WL115 deep references. "
                 "Descriptive camera diagnostics are retained after negative physics results. WL86 uses its native camera with 256 spp and split ER references. ",
        "h1":"One outgoing pre-head candidate. Keep the native patch token. Use exact local physical direction and existing "
             "z/azimuth interpolated embeddings. Periodic azimuth, convex ring pole closure in the last half-bin and PC fallback "
             "behind the patch-centre hemisphere. No changes to c, global state, checkpoints or source. Same stencil for both post-head controls.",
        "h2":"Reuse native CAR dense and active child factors with the WL115 geometric blend, evaluated with u. "
             "Only active native child addresses use a_ch. Measure actual E1 and hold the trained receiving/global terms fixed.",
        "reference":"Native relation rays before address reduction. Ctx112 trace112 one-event with pinned exact hit. The next-event "
                    "ballistic and HIGH terms are excluded. Two SSS reference halves use independent per-lane PCG streams. "
                    "WL86 uses existing frozen local ER and the held-out E2_T1 fixture.",
        "sss_samples_per_half":PRIMARY_DRAWS,
        "target":"SSS sphere hits from floor patch centres within 0.38m of projected sphere centre, with positive reference "
                 "signal and at least 32 events, otherwise all sphere hits. Glossy is sharp panel shape id 5. "
                 "Angle diagnostics pool at 2x2 reporting subdivisions per trained bin, without changing state.",
        "checkpoint_provenance":cks,
        "existing_reference_hashes":refs,
        "rules":RULES,
        "code_hashes":frozen_code(),
    }
    OUT.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")


def check():
    p=json.loads(OUT.read_text(encoding="utf-8"))
    assert frozen_code()==p["code_hashes"],"WL123C code hash mismatch"
    for k,v in p["checkpoint_provenance"].items():
        assert sha(Path(v["path"]))==v["sha256"],k
    for name,digest in p["existing_reference_hashes"].items():
        assert sha(Path(name))==digest,name
    print("WL123C protocol and inputs verified",flush=True)


if __name__=="__main__":
    {"write":write,"check":check}[sys.argv[1]]()
