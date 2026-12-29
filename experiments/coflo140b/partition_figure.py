"""partition_figure.py PARTITION.npz OUT.png TITLE TEST x0,y0,x1,y1 [x0,y0,x1,y1]: the patch partition before and after the move of a test (partition.py), the whole view and an enlarged part of each. The same patch has
the same colour in both; the patches of the moved object are in full colours, all others pale. The second box is that of the picture after the move, where the object has left the first one. Boxes in shares
of the picture (0 .. 1)."""

import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

F = lambda s: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", s)


def colours(count, seed=3):
    """[count, 3] a colour a patch, neighbours in number far apart in hue."""
    k = np.arange(count)
    h = (k * .61803398875 + .1) % 1.
    s, v = .55 + .4 * ((k * .7548776662) % 1.), .72 + .28 * ((k * .5698402910) % 1.)
    i = (h * 6).astype(int) % 6
    f = h * 6 - np.floor(h * 6)
    p, q, t = v * (1 - s), v * (1 - s * f), v * (1 - s * (1 - f))
    return np.stack([np.choose(i, c) for c in ([v, q, p, p, t, v], [t, v, v, q, p, p], [p, p, t, v, v, q])], 1)


def painted(patch, facing, moved, table):
    """[H, W, 3] uint8: the patches in their colours, borders dark, the unmoved ones pale."""
    on = patch >= 0
    c = np.where(on[..., None], table[np.maximum(patch, 0)], .08)
    mine = on & moved[np.maximum(patch, 0)]
    c = np.where((on & ~mine)[..., None], .80 + .17 * (c - .5), c)
    c = c * (.55 + .45 * np.clip(facing.astype(np.float32), 0, 1))[..., None]
    edge = np.zeros(patch.shape, bool)
    edge[:, 1:] |= patch[:, 1:] != patch[:, :-1]
    edge[1:] |= patch[1:] != patch[:-1]
    c = np.where((edge & mine)[..., None], c * .25, np.where((edge & ~mine)[..., None], c * .72, c))
    return (255 * np.clip(c, 0, 1)).astype(np.uint8)


def main():
    z = np.load(sys.argv[1])
    out, title, test, first = sys.argv[2:6]
    boxes = [[float(v) for v in b.split(",")] for b in (first, sys.argv[6] if len(sys.argv) > 6 else first)]
    moved, table = z[f"{test}|moved"], colours(len(z["area"]))
    pictures = [painted(z[f"{n}|patch"], z[f"{n}|facing"], moved, table) for n in ("rest", test)]
    H, W = pictures[0].shape[:2]
    w, pad, top = 1180, 14, 96
    h = round(w * H / W)
    part = [round(w * (b[3] - b[1]) * H / ((b[2] - b[0]) * W)) for b in boxes]
    sheet = Image.new("RGB", (2 * w + 3 * pad, top + h + pad + max(part) + 64), "white")
    d = ImageDraw.Draw(sheet)
    d.text((pad, 8), title, fill="black", font=F(30))
    seen = [len(np.unique(z[f"{n}|patch"][z[f"{n}|patch"] >= 0])) for n in ("rest", test)]
    for k, (name, picture, b, height) in enumerate(zip(("옮기기 전", "옮긴 뒤"), pictures, boxes, part)):
        x = pad + k * (w + pad)
        d.text((x, 56), f"{name}: 전체 {len(moved):,} patch 중 화면에 보이는 것 {seen[k]:,}", fill="#222222", font=F(22))
        I = Image.fromarray(picture)
        sheet.paste(I.resize((w, h), Image.LANCZOS), (x, top))
        d.rectangle([x + b[0] * w, top + b[1] * h, x + b[2] * w, top + b[3] * h], outline="#d06000", width=3)
        crop = I.crop((round(b[0] * W), round(b[1] * H), round(b[2] * W), round(b[3] * H)))
        sheet.paste(crop.resize((w, height), Image.LANCZOS), (x, top + h + pad))
    d.text((pad, sheet.height - 44), f"같은 patch는 옮기기 전후에 같은 색. 진한 색은 옮긴 물체의 patch({int(moved.sum()):,}개), 옅은 색은 움직이지 않은 patch. 아래 줄은 주황색 상자를 확대한 것.", fill="#333333", font=F(21))
    sheet.save(out)
    print(out, sheet.size, "patches seen", seen)


if __name__ == "__main__":
    main()
