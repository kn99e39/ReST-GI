"""The pictures of view_run.py beside the path-traced reference: full-size images, one sheet per scene and a page to switch between them.

    python view_page.py <plan.json> --out DIR

plan = {"title", "intro": [text], "scenes": [{"scene", "title", "text": [text], "folder": outputs of view_run.py, "arm": NAME of the generator,
        "reference": folder of <scene>_R0.npz, "split": file of reference_split.py, "names": {view: label}, "notes": [text],
        "before": {"folder", "arm"}: an earlier picture of the scene as a view of the total image, "figures": [{"file", "text"}]: pictures shown below the scene}]}
"light_traced": files with phys_Yh and phys_b3 of the two halves (scene_run.py): the image of the light-traced b_4 + ..., which the Global part stands for. Without
them it is the entry "tail" of the reference file, and without that the reference minus the explicit part, which holds the errors of that part too.
split: compare with the light that never meets a shape outside the carrier (Spaceship's glass canopy before it was part of the transport); the whole reference
stays as a view of its own.

Reference: path tracer by orders (WL140's references, 2 x 1,024 samples a pixel; Lego: view_lego.py --reference). A reference file that also holds "total" [half, H, W, 3]
gives the total image by itself (Lego: Mitsuba's volpathmis, reference.py), the orders then serve the light of three and more bounces. All images of a group have one exposure, set by the reference of the
group. Differences are signed luminance differences on one absolute scale for all scenes and groups (manifest.json). Numbers: relative L2 over
8 x 8 pixel blocks with the noise of both sides taken out (ecro_d01b/stats_b.py), only when both halves of a scene are there.
"""

import argparse
import hashlib
import html
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "ecro_d01b")]
import matplotlib                                                             # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                               # noqa: E402
import stats_b as SB                                                          # noqa: E402
from PIL import Image                                                         # noqa: E402

plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
LUM = np.array([.2126, .7152, .0722])
GROUPS = (("total", "전체 이미지"), ("n3p", "세 번 이상 반사된 빛만"), ("global", "Global 부분만"))
VIEWS = (("full", "정답 전체"), ("reference", "정답 (path tracing)"), ("trained", "CoFLO, 학습된 generator"), ("without", "CoFLO, Global 부분 없이"),
         ("first", "CoFLO, 학습된 generator, first-hit"), ("direct", "CoFLO, 직접광만 정답의 것"), ("before", "이전 이미지"), ("difference", "차이: CoFLO(학습) − 정답"), ("difference_without", "차이: Global 없이 − 정답"))


def lum(x):
    return (np.asarray(x, np.float64) * LUM).sum(-1)


def tone(x, scale):
    y = np.clip(np.asarray(x, np.float64) * scale, 0, 1)
    return (np.where(y <= .0031308, 12.92 * y, 1.055 * np.maximum(y, 1e-9) ** (1 / 2.4) - .055) * 255 + .5).astype(np.uint8)


def signed(x, M):
    return (plt.get_cmap("RdBu_r")(np.clip(lum(x) / M, -1, 1) * .5 + .5)[..., :3] * 255 + .5).astype(np.uint8)


class Scene:
    def __init__(self, d):
        self.d, self.name = d, d["scene"]
        folder = Path(d["folder"])
        self.files = [f for f in (folder / f"{self.name}_view_h{h}.npz" for h in range(2)) if f.exists()]
        self.halves = [np.load(f) for f in self.files]
        ref_file = Path(d["reference"]) / f"{self.name}_R0.npz"
        ref = np.load(ref_file)
        self.R0, self.surface = ref["R0"], ref["surface"].astype(bool)
        emit = ref["EMIT"].mean(0)
        whole = ref["total"] - ref["EMIT"] if "total" in ref.files else self.R0.sum(1)
        self.files.append(ref_file)
        full = {}
        if "split" in d:
            full = dict(total=emit + whole.mean(0), n3p=self.R0[:, 2].mean(0))
            rest = np.load(d["split"])
            self.R0, emit = rest["rest"], rest["EMIT_rest"].mean(0)
            whole = self.R0.sum(1)
            self.files.append(Path(d["split"]))
        mean = lambda k: np.mean([z[k] for z in self.halves], 0)
        learned = f"learned_{d['arm']}"
        low, tail = mean("part_single") + mean("part_explicit"), mean(f"part_{learned}")
        camera = mean("EMIT") + mean("L1") + mean("L2")
        n3, tails = self.R0[:, 2].mean(0), None
        self.traced = "light tracing" if "light_traced" in d else "path tracing"       # how the light that the Global part stands for was made
        if "light_traced" in d:
            tails = np.stack([z["phys_Yh"] - z["phys_b3"] for z in map(np.load, d["light_traced"])])
            self.files += map(Path, d["light_traced"])
        elif "tail" in ref.files:
            tails = ref["tail"]
        self.groups = {
            "total": dict(reference=emit + whole.mean(0), trained=camera + low + tail, without=camera + low),
            "n3p": dict(reference=n3, trained=low + tail, without=low),
            "global": dict(reference=n3 - low if tails is None else tails.mean(0), trained=tail)}
        if f"first_{learned}" in self.halves[0].files:
            self.groups["total"]["first"] = sum(mean(f"first_{k}") for k in ("EMIT", "L1", "single", "explicit", learned))
        if not all(json.loads(f.with_suffix(".json").read_text(encoding="utf8")).get("light") for f in self.files[:len(self.halves)]):
            self.groups["total"]["direct"] = emit + self.R0[:, 0].mean(0) + mean("L2") + low + tail      # a file whose direct light was sampled towards the emitters alone
        if "before" in d:
            old = [np.load(f) for f in (Path(d["before"]["folder"]) / f"{self.name}_view_h{h}.npz" for h in range(2)) if f.exists()]
            self.groups["total"]["before"] = sum(np.mean([z[k] for z in old], 0) for k in ("EMIT", "L1", "L2", "part_single", "part_explicit", f"part_learned_{d['before']['arm']}"))
        self.groups["global"]["difference"] = tail - self.groups["global"]["reference"]
        for name in ("total", "n3p"):
            g = self.groups[name]
            g["difference"], g["difference_without"] = g["trained"] - g["reference"], g["without"] - g["reference"]
            if name in full:
                g["full"] = full[name]
        self.names = dict(VIEWS) | d.get("names", {})
        self.rows = []
        if len(self.halves) == 2:
            pair = lambda k: np.stack([z[k] for z in self.halves])
            whole_n3 = self.R0[:, 2]
            low, tail, camera = pair("part_single") + pair("part_explicit"), pair(f"part_{learned}"), pair("L1") + pair("L2")
            for band, label, x, r in (("전체 이미지", "학습된 generator", camera + low + tail, whole), ("전체 이미지", "Global 부분 없이", camera + low, whole),
                                      ("세 번 이상 반사된 빛", "학습된 generator", low + tail, whole_n3), ("세 번 이상 반사된 빛", "Global 부분 없이", low, whole_n3),
                                      *([] if tails is None else [("Global 부분만", "학습된 generator", tail, tails)])):
                st = SB.debiased(x[0], r[0], x[1], r[1], self.surface)
                self.rows.append(dict(band=band, arm=label, eps=float(st["eps"]), se=st.get("se"), n_eff=st.get("n_eff"),
                                      light=float(lum(x.mean(0))[self.surface].sum() / lum(r.mean(0))[self.surface].sum())))


CSS = """
:root{--ink:#1b1b1b;--soft:#6a6a6a;--line:#dddddd;--bg:#ffffff;--on:#1b1b1b;--onink:#ffffff}
@media (prefers-color-scheme:dark){:root{--ink:#ececec;--soft:#a2a2a2;--line:#3a3a3a;--bg:#161616;--on:#ececec;--onink:#161616}}
body{margin:0 auto;padding:28px 24px 80px;max-width:1320px;background:var(--bg);color:var(--ink);font:16px/1.65 'Malgun Gothic','Segoe UI',sans-serif}
h1{font-size:26px;margin:0 0 8px}h2{font-size:21px;margin:56px 0 6px}p{margin:6px 0;max-width:900px}.soft{color:var(--soft);font-size:14px}
.bar{display:flex;flex-wrap:wrap;gap:6px;margin:10px 0}
button{font:inherit;font-size:14px;padding:6px 12px;border:1px solid var(--line);border-radius:6px;background:transparent;color:var(--ink);cursor:pointer}
button[aria-pressed=true]{background:var(--on);color:var(--onink);border-color:var(--on)}button:disabled{opacity:.35;cursor:default}
.stage{border:1px solid var(--line);border-radius:6px;overflow:auto;background:#000}.stage img{display:block;width:100%;height:auto}
.stage.full img{width:auto;max-width:none}
figure{margin:18px 0}figure img{display:block;max-width:100%;height:auto;border-radius:6px}figcaption{font-size:14px;color:var(--soft);margin-top:6px}
table{border-collapse:collapse;margin:14px 0;font-size:14px;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid var(--line);padding:6px 14px 6px 0;text-align:left}
"""
JS = """
document.querySelectorAll('.view').forEach(v=>{
  const img=v.querySelector('img'),files=JSON.parse(v.dataset.files);let g='total',k='trained';
  const show=()=>{if(!files[g][k])k=Object.keys(files[g])[0];img.src=files[g][k];
    v.querySelectorAll('[data-g]').forEach(b=>b.setAttribute('aria-pressed',b.dataset.g===g));
    v.querySelectorAll('[data-k]').forEach(b=>{b.setAttribute('aria-pressed',b.dataset.k===k);b.disabled=!files[g][b.dataset.k]})};
  v.querySelectorAll('[data-g]').forEach(b=>b.onclick=()=>{g=b.dataset.g;show()});
  v.querySelectorAll('[data-k]').forEach(b=>b.onclick=()=>{k=b.dataset.k;show()});
  v.querySelector('.zoom').onclick=e=>{const s=v.querySelector('.stage');s.classList.toggle('full');e.target.setAttribute('aria-pressed',s.classList.contains('full'))};
  v.tabIndex=0;v.onkeydown=e=>{const o=[...v.querySelectorAll('[data-k]')].filter(b=>!b.disabled),i='123456789'.indexOf(e.key);
    if(i>=0&&o[i]){k=o[i].dataset.k;show();e.preventDefault()}
    if(e.key==='ArrowRight'||e.key==='ArrowLeft'){const j=o.findIndex(b=>b.dataset.k===k);k=o[(j+(e.key==='ArrowRight'?1:-1)+o.length)%o.length].dataset.k;show();e.preventDefault()}};
  Object.values(files).forEach(x=>Object.values(x).forEach(f=>{new Image().src=f}));show()});
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plan, out = json.loads(Path(a.plan).read_text(encoding="utf8")), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scenes = [Scene(d) for d in plan["scenes"]]
    M = max(float(np.percentile(np.abs(lum(s.groups[g]["difference"]))[s.surface], 99)) for s in scenes for g in ("n3p",))
    M = plan.get("difference_scale", float(f"{M:.2g}"))
    error = lambda r: f"{r['eps']:.3f} ± {r['se'] or float('nan'):.3f}" if r["eps"] > 0 else f"측정 노이즈보다 작음 (± {r['se'] or float('nan'):.3f})"
    page, manifest = [f"<h1>{html.escape(plan['title'])}</h1>", *(f"<p>{x}</p>" for x in plan.get("intro", []))], dict(difference_scale=M, scenes=[])
    for s in scenes:
        folder, files, used = out / s.name, {}, {}
        folder.mkdir(exist_ok=True)
        for g, _ in GROUPS:
            ref = s.groups[g]["reference"]
            used[g] = scale = plan.get("exposure", {}).get(s.name, {}).get(g) or 1 / max(float(np.percentile(lum(ref)[s.surface], 98.5)), 1e-12)
            files[g] = {}
            for k, x in s.groups[g].items():
                f = folder / f"{s.name}_{g}_{k}.png"
                Image.fromarray(signed(x, M) if k.startswith("difference") else tone(x, scale)).save(f)
                files[g][k] = f"{s.name}/{f.name}"
        sheet(s, used, M, out / f"{s.name}_overview.png")
        figures = ""
        for i, x in enumerate(s.d.get("figures", [])):
            shutil.copy(x["file"], folder / Path(x["file"]).name)
            figures += f"<figure><img src='{s.name}/{Path(x['file']).name}' alt='{html.escape(x['text'])}'><figcaption>{x['text']}</figcaption></figure>"
        buttons = lambda items, key: "".join(f'<button data-{key}="{k}">{html.escape(t)}</button>' for k, t in items)
        table = "" if not s.rows else ("<table><tr><th>비교 범위</th><th>CoFLO</th><th>상대 오차 (노이즈 제외)</th><th>빛의 양 (정답 = 1)</th></tr>" + "".join(
            f"<tr><td>{r['band']}</td><td>{r['arm']}</td><td>{error(r)}</td><td>{r['light']:.3f}</td></tr>" for r in s.rows) + "</table>")
        page.append(f"<h2>{html.escape(s.d['title'])}</h2>" + "".join(f"<p>{x}</p>" for x in s.d.get("text", [])) +
                    f"<div class=view data-files='{json.dumps(files)}'><div class=bar>{buttons(GROUPS, 'g')}<button class=zoom>원본 크기</button></div>"
                    f"<div class=stage><img alt='{html.escape(s.d['title'])}'></div><div class=bar>{buttons([(k, s.names[k]) for k, _ in VIEWS if any(k in files[g] for g in files)], 'k')}</div></div>" + table + figures +
                    "".join(f"<p class=soft>{x}</p>" for x in s.d.get("notes", [])))
        manifest["scenes"].append(dict(scene=s.name, arm=s.d["arm"], halves=len(s.halves), exposure=used, rows=s.rows,
                                       inputs={str(f): hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in s.files}))
    page.append(f"<p class=soft>차이 이미지: 빨강은 CoFLO가 더 밝은 곳, 파랑은 더 어두운 곳입니다. 색이 끝에 닿는 값은 모든 장면에서 휘도 차 {M:g}입니다.</p>")
    (out / "index.html").write_text(f"<!doctype html><html lang=ko><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>{html.escape(plan['title'])}</title>"
                                    f"<style>{CSS}</style>{''.join(page)}<script>{JS}</script></html>", encoding="utf8")
    manifest["files"] = {str(f.relative_to(out)).replace("\\", "/"): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(out.rglob("*.png"))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=float), encoding="utf8")
    for s in scenes:
        for r in s.rows:
            print(s.name, r)
    print("difference scale", M, "->", out / "index.html")


def sheet(s, scale, M, path):
    """Reference, trained and without the Global part side by side: total image, light of three and more bounces, the Global part alone."""
    H, W = s.surface.shape
    fig, axes = plt.subplots(3, 3, figsize=(18, 18 * H / W * 1. + 1.6), layout="constrained")
    rows = (("전체 이미지", "total", ("reference", "trained", "without")), ("세 번 이상 반사된 빛만", "n3p", ("reference", "trained", "without")),
            ("Global 부분만 / 차이", "global", ("reference", "trained")))
    names = s.names
    for i, (label, g, views) in enumerate(rows):
        for j in range(3):
            ax = axes[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if j < len(views):
                ax.imshow(tone(s.groups[g][views[j]], scale[g]))
                title = names[views[j]] if g != "global" else (f"Global 부분의 정답 ({s.traced})", "학습된 generator가 만든 Global 부분")[j]
            else:
                ax.imshow(signed(s.groups["n3p"]["difference"], M))
                title = f"차이: 세 번 이상 반사된 빛, CoFLO − 정답 (색 끝 = ±{M:g})"
            ax.set_title(title, fontsize=13)
        axes[i, 0].set_ylabel(label, fontsize=13)
    fig.suptitle(s.d["title"], fontsize=16)
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
