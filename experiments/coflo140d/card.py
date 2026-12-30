"""card.py OUT.png TITLE REFERENCE.npz IMAGE.npz ..: each row a view: path tracing, the image, their difference on one absolute scale."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
fm.fontManager.addfont("C:/Windows/Fonts/malgun.ttf"); plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
s = lambda v: np.where((v := np.clip(v.astype(float), 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055)
out, title, pairs = sys.argv[1], sys.argv[2], list(zip(sys.argv[3::3], sys.argv[4::3], sys.argv[5::3])); fig, ax = plt.subplots(len(pairs), 3, figsize=(33, 6.6 * len(pairs)), squeeze=False, constrained_layout=True)
for row, (name, ref, image) in zip(ax, pairs):
    z = np.load(ref); y, x = s((z["R0"].sum(1) + z["EMIT"]).mean(0)), s(np.load(image)["image"])
    row[0].imshow(y); row[1].imshow(x); h = row[2].imshow((x - y).mean(2), cmap="RdBu_r", vmin=-.06, vmax=.06); row[0].set_ylabel(name, fontsize=20)
    for q, t in zip(row, ("정답 (path tracing)", "generator (새 가중치)", "그림에서 정답을 뺀 값 (빨강: 밝음, 파랑: 어두움)")): q.set_title(t, fontsize=19); q.set_xticks([]); q.set_yticks([])
fig.colorbar(h, ax=ax[:, 2], extend="both", fraction=.03); fig.suptitle(title, fontsize=23); fig.savefig(out, dpi=52, bbox_inches="tight")
