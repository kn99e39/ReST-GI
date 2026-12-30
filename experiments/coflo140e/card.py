"""card.py NAME TITLE OUT.png: the pictures of picture.py for the owner: path tracing, without learned light, with the generator, every order composed; below, the error of the shown image on one absolute scale."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
fm.fontManager.addfont("C:/Windows/Fonts/malgun.ttf"); plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
name, title, out = sys.argv[1:4]; z = np.load(f"C:/Projects/ReST-GI/results/coflo140e/pictures/{name}.npz"); s = lambda v: np.where((v := np.clip(v.astype(float), 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055); y = s(z["reference"])
ways = [(t, k) for t, k in (("배운 빛 없음", "no learned light"), ("generator (배치 하나로 학습)", "generator"), ("모든 차수를 직접 계산", "every order")) if k in z.files]; fig, ax = plt.subplots(2, 1 + len(ways), figsize=(7.2 * (1 + len(ways)), 8.6), gridspec_kw=dict(wspace=.02, hspace=.12))
ax[0, 0].imshow(y); ax[0, 0].set_title("정답 (path tracing)", fontsize=19); ax[1, 0].axis("off"); ax[1, 0].text(.02, .75, title, fontsize=21); H, W = y.shape[:2]; B = lambda v: v.reshape(H // 8, 8, W // 8, 8, 3).mean((1, 3)); lin = lambda k: z[k].astype(float)
for j, (t, k) in enumerate(ways):
    x = s(z[k]); ax[0, j + 1].imshow(x); ax[0, j + 1].set_title(t, fontsize=19); h = ax[1, j + 1].imshow((x - y).mean(2), cmap="RdBu_r", vmin=-.06, vmax=.06); e = 100 * np.linalg.norm(B(lin(k)) - B(lin("reference"))) / np.linalg.norm(B(lin("reference"))); ax[1, j + 1].set_title(f"8×8 블록 오차 {e:.2f} %,  {-10 * np.log10(((x - y) ** 2).mean()):.2f} dB", fontsize=17)
for q in ax.ravel(): q.set_xticks([]); q.set_yticks([])
fig.colorbar(h, ax=ax[1, 0], orientation="horizontal", fraction=.06, pad=.02, extend="both").set_label("그림에서 정답을 뺀 값 (빨강: 밝음, 파랑: 어두움)", fontsize=14); fig.savefig(out, dpi=62, bbox_inches="tight")
