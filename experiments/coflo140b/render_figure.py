"""render_figure.py OUT.png TITLE PICTURES_FOLDER REFS_FOLDER RESULT.json SCENE NAME x0,y0,x1,y1 SCALE LABEL=GENERATOR LABEL=GENERATOR: first-hit images of the fast path with an object moved (pictures.py) by two generators,
beside path tracing: the whole view, the enlarged box, and the difference from path tracing in blocks of 8 x 8 pixels (box: 4 x 4), red brighter, blue darker, the strongest colour SCALE % of the image's mean. In the first
column, below the reference, the difference of the two generators from each other."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

F = lambda s: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", s)
srgb = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055).clip(0, 1)
named = lambda *a: "_".join(a).replace(" ", "_").replace("%", "percent").replace(",", "")


def difference(x, y, mean, k, scale):
    e = (x - y).mean(-1) / mean
    H, W = e.shape[0] // k * k, e.shape[1] // k * k
    e = e[:H, :W].reshape(H // k, k, W // k, k).mean((1, 3)).repeat(k, 0).repeat(k, 1) / scale
    a = np.clip(np.abs(e), 0, 1)[..., None]
    return (255 * np.where(e[..., None] > 0, (1 - a) + a * np.array([.75, .1, .1]), (1 - a) + a * np.array([.1, .25, .75]))).astype(np.uint8)


def main():
    out, title, pictures, refs, result, scene, name, box, scale, *specs = sys.argv[1:]
    box, scale = [float(v) for v in box.split(",")], float(scale) / 100
    d = json.loads(Path(result).read_text(encoding="utf8"))
    z = np.load(Path(refs) / f"{named(scene, name)}.npz")
    truth, panels = (z["R0"].sum(1) + z["EMIT"]).mean(0), []
    for spec in specs:
        label, g = spec.split("=", 1)
        z = np.load(Path(pictures) / f"{named(scene, name, g)}.npz")
        row = next(r for r in d["rows"] if r["view"] == name and r["generator"] == g)
        panels.append((label, row["error"], sum(z[k].mean(0) for k in ("EMIT", "L1", "H"))))
    (first, _, one), (second, _, two) = panels
    H, W = truth.shape[:2]
    y0, y1, x0, x1 = round(box[1] * H), round(box[3] * H), round(box[0] * W), round(box[2] * W)
    gain, mean = .8 / np.percentile(truth.mean(-1), 97), truth.mean()
    tone = lambda x: Image.fromarray((255 * srgb(np.clip(x * gain, 0, None))).astype(np.uint8))
    w, pad, top, under = 760, 12, 100, 36
    h, part = round(w * H / W), round(w * (y1 - y0) / (x1 - x0))
    sheet = Image.new("RGB", (3 * (w + pad) + pad, top + 2 * (h + part) + 3 * pad + under + 58), "white")
    D = ImageDraw.Draw(sheet)
    D.text((pad, 8), title, fill="black", font=F(29))
    low = top + h + part + 2 * pad + under
    for k, (t, x, (a, b), t2) in enumerate((("정답 (path tracing)", truth, (two, one), f"{second}에서 {first}을 뺀 차이"), *((f"{label}: 화면 오차 {100 * e:.1f} %", x, (x, truth), "정답과의 차이") for label, e, x in panels))):
        at = pad + k * (w + pad)
        D.text((at, 60), t, fill="#222222", font=F(23))
        sheet.paste(tone(x).resize((w, h), Image.LANCZOS), (at, top))
        D.rectangle([at + box[0] * w, top + box[1] * h, at + box[2] * w, top + box[3] * h], outline="#e08000", width=2)
        sheet.paste(tone(x).crop((x0, y0, x1, y1)).resize((w, part), Image.LANCZOS), (at, top + h + pad))
        D.text((at, low - under + 2), t2, fill="#222222", font=F(21))
        sheet.paste(Image.fromarray(difference(a, b, mean, 8, scale)).resize((w, h), Image.NEAREST), (at, low))
        sheet.paste(Image.fromarray(difference(a, b, mean, 4, scale)[y0:y1, x0:x1]).resize((w, part), Image.NEAREST), (at, low + h + pad))
    D.text((pad, sheet.height - 42), f"둘째 줄은 주황색 상자를 확대한 것. 차이: 빨강은 더 밝고 파랑은 더 어두움, 가장 진한 색이 이미지 평균 밝기의 {100 * scale:.0f} %. 화면 오차는 이미지 전체 (8 x 8 화소 평균, noise 제외).", fill="#333333", font=F(19))
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
