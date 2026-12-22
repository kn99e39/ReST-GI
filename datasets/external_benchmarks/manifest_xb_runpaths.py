"""Per-file manifests for the scenes acquired 2026-12-20 for the external-baseline run paths.

rtxgi_assets is the RTXGI SDK's Assets/Media submodule, kept in place where the NRC samples load it.

Writes manifests/<id>.json in the format of acquire_external.py (archive hash, zip test, per-file size and
SHA-256 of the extracted tree). Archives were downloaded by hand with curl from the URLs below.
Run:  python datasets/external_benchmarks/manifest_xb_runpaths.py [id ...]   (no ids: all entries)
"""
import datetime
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path("C:/Users/dna10/ReST-GI-Datasets/external")
OUT = Path(__file__).resolve().parent / "manifests"
ENTRIES = {
    "orca_zeroday_v1": dict(archive="ZeroDay_v1.zip", url="https://developer.nvidia.com/beeple",
                            landing="https://developer.nvidia.com/orca/beeple-zero-day", license="CC BY 4.0 (LICENSE.txt in archive)"),
    "khronos_sponza_gltf": dict(archive=None, url="https://github.com/KhronosGroup/glTF-Sample-Models (sparse 2.0/Sponza @ d7a3cc8)",
                                landing="https://github.com/KhronosGroup/glTF-Sample-Models/tree/main/2.0/Sponza", license="see 2.0/Sponza/README.md (Crytek Sponza, CC BY 3.0)"),
    "bitterli_kitchen_pbrtv4": dict(archive="kitchen.zip", url="https://benedikt-bitterli.me/resources/pbrt-v4/kitchen.zip",
                                    landing="https://benedikt-bitterli.me/resources/", license="CC BY (Jay-Artist, 'Country Kitchen')"),
    "bitterli_living_room_2_pbrtv4": dict(archive="living-room-2.zip", url="https://benedikt-bitterli.me/resources/pbrt-v4/living-room-2.zip",
                                          landing="https://benedikt-bitterli.me/resources/", license="CC BY (Jay-Artist, 'The White Room')"),
    "mcguire_crytek_sponza": dict(archive="sponza.zip", url="https://casual-effects.com/g3d/data10/common/model/crytek_sponza/sponza.zip",
                                  landing="https://casual-effects.com/data/", license="Crytek Sponza (copyright.txt in archive)"),
    "mcguire_san_miguel": dict(archive="San_Miguel.zip", url="https://casual-effects.com/g3d/data10/research/model/San_Miguel/San_Miguel.zip",
                               landing="https://casual-effects.com/data/", license="license.txt in archive (Guillermo M. Leal Llaguno)"),
    "rtxgi_assets": dict(archive=None, tree="C:/Projects/NRC_RTXGI-SDK/Assets/Media",
                         url="https://github.com/NVIDIA-RTX/RTXGI-Assets @ 6c3caa6 (shallow submodule of NVIDIA-RTX/RTXGI v2.9.0)",
                         landing="https://github.com/NVIDIA-RTX/RTXGI-Assets",
                         license="no repository license file; per-scene notes inside (e.g. Bathroom/BLENDSWAP_LICENSE.txt, CC BY 3.0)"),
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    only = set(sys.argv[1:])
    for ident, e in ENTRIES.items():
        if only and ident not in only:
            continue
        base = Path(e["tree"]) if "tree" in e else ROOT / "original" / ident
        tree = base if "tree" in e else base / ("repo/2.0/Sponza" if e["archive"] is None else "extracted")
        m = dict(id=ident, kind="archive" if e["archive"] else ("git_checkout" if "tree" in e else "git_sparse"), script="datasets/external_benchmarks/manifest_xb_runpaths.py",
                 run_utc=now, source=dict(url=e["url"], landing=e["landing"], license=e["license"]))
        if e["archive"]:
            a = base / "archive" / e["archive"]
            with zipfile.ZipFile(a) as z:
                m["zip_test"] = "ok" if z.testzip() is None else "bad"
                m["zip_members"] = len(z.infolist())
            m["archive"] = dict(file=str(a.relative_to(ROOT)).replace("\\", "/"), bytes=a.stat().st_size, sha256=sha256(a))
        files = {str(p.relative_to(base)).replace("\\", "/"): dict(bytes=p.stat().st_size, sha256=sha256(p))
                 for p in sorted(tree.rglob("*")) if p.is_file() and ".git" not in p.parts and p.name != ".git"}
        m.update(files=files, file_count=len(files), total_bytes=sum(v["bytes"] for v in files.values()), status="ACQUIRED")
        (OUT / f"{ident}.json").write_text(json.dumps(m, indent=1))
        print(ident, m["file_count"], m["total_bytes"], m.get("archive", {}).get("sha256", "-")[:16])


if __name__ == "__main__":
    main()
