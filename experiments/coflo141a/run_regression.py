"""WL141A E6: the package tests of the carrier, the mesh carrier, the surfaces, the readout and the atlas.

    python run_regression.py --out DIR        writes regression.json (return code, counts, the end of the output)
"""
import argparse, json, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODULES = ("tests.test_coflo_carrier_contract", "tests.test_coflo_mesh_carrier", "tests.test_coflo_surfaces", "tests.test_coflo_readout",
           "tests.test_coflo_atlas")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = subprocess.run([sys.executable, "-m", "unittest", *MODULES], cwd=ROOT, capture_output=True, text=True)
    text = run.stdout + run.stderr
    ran = re.search(r"Ran (\d+) tests", text)
    out = dict(modules=MODULES, returncode=run.returncode, tests=int(ran.group(1)) if ran else None, tail=text.strip().splitlines()[-6:])
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "regression.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    sys.exit(run.returncode)
