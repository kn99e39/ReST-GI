"""WL141 E6: canonical regression (protocol 5.6). Writes regression.json.

    python run_regression.py --out DIR [--base 9ceb8c8c] [--pytest-path DIR]

The primitive path at the base revision (before any WL141 change to the package) against the working tree: the child
runs twice on the base package and once on the current one; the difference between the revisions is compared with
the difference between the two runs of the base.
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
TESTS = ("test_coflo_carrier_contract.py", "test_coflo_mesh_carrier.py", "test_coflo_surfaces.py", "test_coflo_readout.py",
         "test_coflo_scene_state.py", "test_coflo_package.py", "test_coflo_transport_b1.py", "test_coflo_transport_b2.py",
         "test_coflo_optical_room.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="9ceb8c8c")
    ap.add_argument("--pytest-path", default="")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    git = lambda *a: subprocess.run(("git", "-C", str(ROOT)) + a, check=True, capture_output=True).stdout
    result = dict(base=git("rev-parse", args.base).decode().strip(), head=git("rev-parse", "HEAD").decode().strip(),
                  dirty=bool(git("status", "--porcelain", "--", "coflo").strip()))
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "base.tar"
        archive.write_bytes(git("archive", "--format=tar", args.base, "coflo"))
        subprocess.run(("tar", "-xf", "base.tar"), check=True, cwd=tmp)      # relative name: no drive letter for tar
        runs = {}
        for name, root in (("base_1", tmp), ("base_2", tmp), ("current", str(ROOT))):
            path = Path(tmp) / f"{name}.npz"
            subprocess.run((sys.executable, str(HERE / "regress_child.py"), root, str(path)), check=True)
            runs[name] = dict(np.load(path))
        rows = {}
        for key in runs["base_1"]:
            a, b, c = (runs[k][key].astype(np.float64) for k in ("base_1", "base_2", "current"))
            same_shape = a.shape == c.shape
            rows[key] = dict(shape=list(a.shape), bitwise_equal=bool(same_shape and np.array_equal(runs["base_1"][key], runs["current"][key])),
                             base_reproduces_bitwise=bool(np.array_equal(runs["base_1"][key], runs["base_2"][key])),
                             max_abs_difference=float(np.abs(a - c).max()) if same_shape else None,
                             max_abs_run_to_run=float(np.abs(a - b).max()))
        result["primitive_path"] = rows
        result["primitive_path_pass"] = all(r["bitwise_equal"] or (r["max_abs_difference"] is not None and
                                                                  r["max_abs_difference"] <= r["max_abs_run_to_run"]) for r in rows.values())
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in (args.pytest_path, str(ROOT)) if p))
    run = subprocess.run((sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider") + tuple(str(ROOT / "tests" / t) for t in TESTS),
                         capture_output=True, text=True, env=env, cwd=str(ROOT))
    result["pytest"] = dict(returncode=run.returncode, tail=run.stdout.strip().splitlines()[-3:])
    (out_dir / "regression.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
