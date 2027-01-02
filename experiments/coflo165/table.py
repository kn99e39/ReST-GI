"""table.py RUN.npz [BASE_ARM]: worklog 165: the images of arms.py against path tracing and against one arm (default: the last), over the whole picture and over the pixels of each kind of thing (arms.py, shown). Mean over the frames.
light: sum of the arm over sum of the other, less one, in %. L2: relative L2 of the pixels, %. blocks: the same of means over 8 x 8 pixels (whole picture only). dB: PSNR of the shown (sRGB) images."""
import json, sys
import numpy as np
z = np.load(sys.argv[1]); frames = sorted(int(k.split("_")[1]) for k in z.files if k.startswith("reference_")); arms = list(dict.fromkeys(k.rsplit("_", 1)[0] for k in z.files if not k.startswith(("reference_", "shown_"))))
if len(sys.argv) > 2 and sys.argv[2] not in arms: raise SystemExit(f"no arm {sys.argv[2]} among {arms}")
base = sys.argv[2] if len(sys.argv) > 2 else arms[-1]
KINDS = {0: "all", 1: "ground near", 2: "ground far", 3: "pillars", 4: "ship, read", 5: "ship, chain"}
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
def blocks(v): H, W, _ = v.shape; return v[:H // 8 * 8, :W // 8 * 8].reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3))
def numbers(x, y, on):
    x, y = x[on], y[on]; return 100 * (x.sum() / y.sum() - 1), 100 * np.linalg.norm(x - y) / np.linalg.norm(y), -10 * np.log10(((show(x) - show(y)) ** 2).mean() + 1e-30)
out = {}
for other in ("reference", base):
    print(f"\nagainst {'path tracing' if other == 'reference' else 'the arm ' + base}: light % / L2 % / dB" + (", and blocks %" if other == "reference" else ""))
    print("arm".ljust(12) + "".join(v.rjust(25) for v in KINDS.values()) + "   blocks")
    for arm in arms:
        if arm == other: continue
        line, row = arm.ljust(12), {}
        for kind, name in KINDS.items():
            q = []
            for k in frames:
                on = np.ones(z[f"shown_{k}"].shape, bool) if kind == 0 else z[f"shown_{k}"] == kind
                if on.any(): q.append(numbers(z[f"{arm}_{k}"].astype(np.float64), z[f"{other}_{k}"].astype(np.float64), on))
            if not q: line += "-".rjust(25); continue
            m = np.mean(q, 0); row[name] = m.tolist(); line += f"{m[0]:+7.2f} {m[1]:6.2f} {m[2]:6.2f}".rjust(25)
        b = np.mean([100 * np.linalg.norm(blocks(z[f"{arm}_{k}"].astype(np.float64)) - blocks(z[f"{other}_{k}"].astype(np.float64))) / np.linalg.norm(blocks(z[f"{other}_{k}"].astype(np.float64))) for k in frames])
        row["blocks"] = float(b); out[f"{arm} | {other}"] = row; print(line + f"{b:9.2f}")
share = {KINDS[k]: float(np.mean([(z[f"shown_{f}"] == k).mean() for f in frames])) for k in KINDS if k}
print("\nshare of the pixels:", ", ".join(f"{n} {100 * v:.1f} %" for n, v in share.items()))
json.dump(dict(base=base, frames=frames, share=share, rows=out), open(sys.argv[1].replace(".npz", "_table.json"), "w"), indent=1)
