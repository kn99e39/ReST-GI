"""light_figure.py OUT.png TITLE PARTITION.npz TRACED.npz[,MORE.npz] TEST x0,y0,x1,y1 LABEL=RESULT.npz:GENERATOR ..: the light that every patch sends by the generator's own state (third bounce and later; moved.py), one
colour a patch, where the camera sees the patch (partition.py): traced by packets, then every generator with the error on the moved object. A row for the enlarged box. TEST "rest": the scene as it was loaded."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

F = lambda s: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", s)
srgb = lambda x: np.where(x <= .0031308, 12.92 * x, 1.055 * np.clip(x, 1e-9, None) ** (1 / 2.4) - .055).clip(0, 1)


def main():
    out, title, partition, traced, test, box = sys.argv[1:7]
    z, box, T = np.load(partition), [float(v) for v in box.split(",")], {}
    for p in traced.split(","):
        if Path(p).is_file():
            T.update(np.load(p))
    patch, area = z[f"{test}|patch"], z["area"]
    H, W = patch.shape
    y0, y1, x0, x1 = round(box[1] * H), round(box[3] * H), round(box[0] * W), round(box[2] * W)
    part = patch[y0:y1, x0:x1]

    def picture(flux):
        L = np.vstack((flux / area[:, None] / np.pi, np.zeros((1, 3))))        # (patch -1: nothing there)
        return L[part]
    truth = T["rest_traced" if test == "rest" else f"{test}|traced"].mean(0)
    panels = [("정답 (light tracing)", picture(truth))]
    for spec in sys.argv[7:]:
        label, rest = spec.split("=", 1)
        path, g = rest.rsplit(":", 1)
        d = json.loads(Path(path).with_suffix(".json").read_text(encoding="utf8"))["generators"][g]["tests"][test]
        e = d["error"]["all"] if test == "rest" else d["error"]["kept"]["object"]
        panels.append((f"{label}: 오차 {100 * e:.0f} %", picture(np.load(path)[f"{g}|rest" if test == "rest" else f"{g}|{test}|kept"])))
    gain = .8 / np.percentile(panels[0][1].mean(-1), 97)
    w, pad, top = 760, 12, 104
    h = round(w * (y1 - y0) / (x1 - x0))
    sheet = Image.new("RGB", (len(panels) * (w + pad) + pad, top + h + 60), "white")
    d = ImageDraw.Draw(sheet)
    d.text((pad, 8), title, fill="black", font=F(28))
    for k, (t, im) in enumerate(panels):
        x = pad + k * (w + pad)
        d.text((x, 62), t, fill="#222222", font=F(22))
        sheet.paste(Image.fromarray((255 * srgb(np.clip(im * gain, 0, None))).astype(np.uint8)).resize((w, h), Image.LANCZOS), (x, top))
    d.text((pad, sheet.height - 42), "최종 화면이 아니라 generator의 출력(세 번째 반사부터의 빛)을 patch마다 한 색으로 그린 것. 화면에는 이 빛이 한 번 더 반사된 뒤에 나타남. 오차는 옮긴 물체의 patch별 빛 (rest: 장면 전체).", fill="#333333", font=F(19))
    sheet.save(out)
    print(out, sheet.size, [t for t, _ in panels])


if __name__ == "__main__":
    main()
