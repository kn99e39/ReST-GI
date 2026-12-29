"""before_after.py OUT.png TITLE PARTITION.npz PICTURES_FOLDER REFS_FOLDER RESULT.json SCENE NAME GENERATOR [x0,y0,x1,y1 [x0,y0,x1,y1]]: one move, before and after it side by side: path tracing, the image of the fast path
with the trained generator, the patch partition (the same patch in the same colour; the moved object in full colours). With a box (shares of the picture; a second one for the picture after the move): that part."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from partition_figure import F, colours, painted

srgb = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055).clip(0, 1)
named = lambda *a: "_".join(a).replace(" ", "_").replace("%", "percent").replace(",", "")


def main():
    out, title, partition, pictures, refs, result, scene, name, g = sys.argv[1:10]
    boxes = [[float(v) for v in b.split(",")] for b in sys.argv[10:12]] or [[0., 0., 1., 1.]]
    boxes = (boxes * 2)[:2]
    z, d = np.load(partition), json.loads(Path(result).read_text(encoding="utf8"))
    moved, table = z[f"{name}|moved"], colours(len(z["area"]))
    cells = []
    for n, b in zip(("rest", name), boxes):
        r = np.load(Path(refs) / f"{named(scene, n)}.npz")
        x = np.load(Path(pictures) / f"{named(scene, n, g)}.npz")
        row = next(k for k in d["rows"] if k["view"] == n and k["generator"] == g)
        cells.append(((r["R0"].sum(1) + r["EMIT"]).mean(0), sum(x[k].mean(0) for k in ("EMIT", "L1", "H")), painted(z[f"{n}|patch"], z[f"{n}|facing"], moved, table), row.get("error"), b))
    part = lambda im, b: im[round(b[1] * im.shape[0]):round(b[3] * im.shape[0]), round(b[0] * im.shape[1]):round(b[2] * im.shape[1])]
    gain = .8 / np.percentile(part(cells[1][0], boxes[1]).mean(-1), 97)
    tone = lambda x: Image.fromarray((255 * srgb(np.clip(x * gain, 0, None))).astype(np.uint8))
    W, H = 640, 360
    w, pad, left, top = 1040, 12, 200, 96
    h = [round(w * (b[3] - b[1]) * H / ((b[2] - b[0]) * W)) for b in boxes]
    tall = max(h)
    sheet = Image.new("RGB", (left + 2 * (w + pad) + pad, top + 3 * (tall + pad) + 52), "white")
    D = ImageDraw.Draw(sheet)
    D.text((pad, 8), title, fill="black", font=F(29))
    for k, (t, (truth, ours, patches, error, b)) in enumerate(zip(("옮기기 전", "옮긴 뒤"), cells)):
        x = left + k * (w + pad)
        D.text((x, 56), t + ("" if error is None else f"  (렌더링 오차 {100 * error:.1f} %)"), fill="#222222", font=F(24))
        for j, im in enumerate((tone(part(truth, b)), tone(part(ours, b)), Image.fromarray(part(patches, b)))):
            sheet.paste(im.resize((w, h[k]), Image.LANCZOS), (x, top + j * (tall + pad)))
    for j, t in enumerate(("정답\n(path tracing)", "학습 뒤\n렌더링", "Patch\nPartition")):
        D.multiline_text((pad, top + j * (tall + pad) + tall // 2 - 34), t, fill="#222222", font=F(24), spacing=8)
    D.text((pad, sheet.height - 42), f"Patch Partition: 같은 patch는 옮기기 전후에 같은 색. 진한 색이 옮긴 물체의 patch({int(moved.sum()):,}개), 옅은 색은 움직이지 않은 patch. 전체 {len(moved):,}개의 수와 면적은 옮긴 뒤에도 같음.", fill="#333333", font=F(20))
    sheet.save(out)
    print(out, sheet.size)


if __name__ == "__main__":
    main()
