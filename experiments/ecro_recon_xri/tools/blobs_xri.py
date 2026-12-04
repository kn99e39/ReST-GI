"""git blob list of a commit's experiments/ tree (and the runtime-dependency directory list) for the XRI identity checks.
python blobs_xri.py COMMIT > blobs.json   |   python blobs_xri.py --runtime-dirs > runtime_dirs.json
"""
import json
import subprocess
import sys

RUNTIME_DIRS = ["ecro_rt117", "ecro86", "ecro_dyn101", "ecro_fd114", "ecro_lr3_102", "ecro_lr3_114a", "ecro_lr3_114c", "ecro_material100",
                "ecro_sr115", "ecro_sss112", "ecro_sss113", "fnto_compiled81", "fnto_compiled82", "fnto_compiled83", "fnto_compiled80c",
                "ecro_nearmirror93e"]

if __name__ == "__main__":
    if sys.argv[1] == "--runtime-dirs":
        print(json.dumps({"dirs": RUNTIME_DIRS, "note": "Main's qualified native runtime experiments/ecro_rt117 and the directories its "
                                                        "import / data closure reaches (identical tree hashes at be08e0bd and 18d94c94)"}))
        sys.exit(0)
    c = subprocess.check_output(["git", "rev-parse", "--verify", sys.argv[1] + "^{commit}"], text=True).strip()
    out = subprocess.check_output(["git", "ls-tree", "-r", "-z", c, "experiments"])
    blobs = {}
    for rec in out.split(b"\0"):
        if not rec:
            continue
        meta, path = rec.split(b"\t", 1)
        mode, typ, obj = meta.split(b" ")
        if typ == b"blob":
            blobs[path.decode("utf-8")] = obj.decode()
    print(json.dumps({"commit": c, "blobs": blobs}))
