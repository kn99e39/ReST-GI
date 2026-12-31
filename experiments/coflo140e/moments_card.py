"""moments_card.py SCENE TITLE OUT.png NAME=LABEL ..: the pictures of moments.py for the owner: a row a moment: path tracing, and for each NAME.npz the image with its error map below it, on one absolute scale."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
fm.fontManager.addfont("C:/Windows/Fonts/malgun.ttf"); plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
s = lambda v: np.where((v := np.clip(v.astype(float), 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055); B = lambda v: v[:360, :640].reshape(45, 8, 80, 8, 3).astype(float).mean((1, 3))
scene, title, out = sys.argv[1:4]; ways = [(l, np.load(f"C:/Projects/ReST-GI/results/coflo140e/pictures/{n}.npz")) for n, l in (a.split("=", 1) for a in sys.argv[4:])]; F = (0, 16, 32); fig, ax = plt.subplots(6, 1 + len(ways), figsize=(8 * (1 + len(ways)), 29), constrained_layout=True)
for i, f in enumerate(F):
    y = ways[0][1][f"reference_{f}"]; ax[2 * i, 0].imshow(s(y)); ax[2 * i, 0].set_title(f"정답 (path tracing), frame {f}", fontsize=18); ax[2 * i + 1, 0].axis("off")
    for j, (l, z) in enumerate(ways, 1):
        x = z[f"image_{f}"]; e = 100 * np.linalg.norm(B(x) - B(y)) / np.linalg.norm(B(y)); p = -10 * np.log10(((s(x) - s(y)) ** 2).mean()); ax[2 * i, j].imshow(s(x)); ax[2 * i, j].set_title(l, fontsize=18)
        h = ax[2 * i + 1, j].imshow((s(x) - s(y)).mean(2), cmap="RdBu_r", vmin=-.06, vmax=.06); ax[2 * i + 1, j].set_title(f"블록 오차 {e:.2f} %, {p:.2f} dB", fontsize=17)
for q in ax.ravel(): q.set_xticks([]); q.set_yticks([])
fig.colorbar(h, ax=ax[-1, 0], orientation="horizontal", fraction=.06, extend="both").set_label("그림에서 정답을 뺀 값 (빨강: 밝음, 파랑: 어두움)", fontsize=14); fig.suptitle(title, fontsize=22); fig.savefig(out, dpi=50, bbox_inches="tight")
