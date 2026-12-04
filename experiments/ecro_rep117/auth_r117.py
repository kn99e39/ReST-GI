"""WL117 Stage B authentication on the Main host (hashlib only; no GPU).

  * transport checkpoints (CAR1, CAR2, VDEN F_10202): full sha256 of the deployed input copies (WL115's authenticated copies through
    the inputs117 junctions) and of Main's own working-tree files (read-only), prefix check against manifest117.json;
  * reconstruction checkpoints: U x 6 (WL115), G / T / D x 6 (WL116) per scene, anchors R3C x 6 (WL114) / R3U_LR3 x 6 (WL115): sha256
    against WL116A's Stage A authentication records (results/ecro_rep116a/stageA/auth_<scene>.json) where they list the file, else
    recorded with its training log's own hash field when present;
  * imported runtime: sha256 of every experiments/ecro_rt117 file of the deployed copy vs Main's working tree, bytes and CRLF-normalized
    content (the Main host checks out with core.autocrlf=true; divergence is recorded: Main may have advanced after the frozen snapshot).
-> OUT/auth/auth.json
"""
import json
import os
from pathlib import Path

import common_r117 as C

MAIN = Path(os.environ.get("WL117_MAIN_REPO", r"C:\Projects\ReST-GI"))


def sha(p):
    return C.file_sha(p) if Path(p).exists() else None


def sha_lf(p):
    """sha256 of the content with CRLF normalized to LF (the Main host checks out with core.autocrlf=true)."""
    if not Path(p).exists():
        return None
    return C.hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main():
    man = json.loads((C.HERE / "upstream" / "manifest117.json").read_text(encoding="utf-8"))
    out = {"transport": {}, "reconstruction": {}, "runtime_files": {}}
    for k, v in man["checkpoints"].items():
        if not isinstance(v, dict):
            continue
        dep = sha(C.REPO / v["path"])
        mn = sha(MAIN / v["path"])
        out["transport"][k] = {"deployed_sha256": dep, "main_worktree_sha256": mn, "prefix_expected": v["sha256_prefix"],
                               "ok": dep is not None and dep.startswith(v["sha256_prefix"]) and (mn is None or mn == dep)}
    for scene in ("sss", "lr3"):
        ap = C.C6A.OUT / "stageA" / f"auth_{scene}.json"
        rec = json.loads(ap.read_text(encoding="utf-8"))["checkpoints"] if ap.exists() else {}
        sfx = "" if scene == "sss" else "_LR3"
        files = {}
        for k in range(6):
            files[f"U{sfx}_r{k}"] = C.C6A.MODELS115 / f"U{sfx}_r{k}.pt"
            for a in ("G", "T", "D"):
                files[f"{a}{sfx}_r{k}"] = C.C6A.MODELS116 / f"{a}{sfx}_r{k}.pt"
            if scene == "sss":
                files[f"R3C_r{k}"] = C.C6A.C6.MODELS114 / f"R3C_r{k}.pt"
            else:
                files[f"R3U_LR3_r{k}"] = C.C6A.MODELS115 / f"R3U_LR3_r{k}.pt"
        res = {}
        for name, p in files.items():
            h = sha(p)
            key = name.replace("_LR3", "") if scene == "lr3" and name.split("_")[0] in ("G", "T", "D") else name
            r = rec.get(name) or rec.get(key)
            lg = p.with_name(p.stem + "_log.json")
            lsha = None
            if lg.exists():
                try:
                    lsha = json.loads(lg.read_text(encoding="utf-8")).get("sha256")
                except Exception:                      # noqa: BLE001
                    lsha = None
            res[name] = {"path": str(p), "sha256": h, "wl116a_auth_sha256": r and r.get("sha256"), "log_sha256": lsha,
                         "ok": h is not None and ((r is None and (lsha is None or lsha == h)) or (r is not None and r.get("sha256") == h))}
        out["reconstruction"][scene] = res
    rt = C.RT117
    for p in sorted(rt.glob("*")):
        if p.is_file() and p.suffix in (".py", ".json", ".sh", ".md", ".txt", ".cmd", ".ps1"):
            q = MAIN / "experiments" / "ecro_rt117" / p.name
            out["runtime_files"][p.name] = {"deployed": sha(p), "main_worktree": sha(q), "equal_bytes": sha(p) == sha(q),
                                            "equal": sha_lf(p) == sha_lf(q)}
    for p in sorted((rt / "protocol").glob("*")):
        q = MAIN / "experiments" / "ecro_rt117" / "protocol" / p.name
        out["runtime_files"]["protocol/" + p.name] = {"deployed": sha(p), "main_worktree": sha(q), "equal_bytes": sha(p) == sha(q),
                                                      "equal": sha_lf(p) == sha_lf(q)}
    out["transport_ok"] = all(v["ok"] for v in out["transport"].values())
    out["reconstruction_ok"] = all(v["ok"] for s in out["reconstruction"].values() for v in s.values())
    out["runtime_files_equal_main_worktree"] = all(v["equal"] for v in out["runtime_files"].values())
    (C.OUT / "auth").mkdir(parents=True, exist_ok=True)
    (C.OUT / "auth" / "auth.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("AUTH117", out["transport_ok"], out["reconstruction_ok"], out["runtime_files_equal_main_worktree"], flush=True)


if __name__ == "__main__":
    main()
