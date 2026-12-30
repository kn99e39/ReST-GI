import numpy as np, glob, os
f = 80 / np.tan(np.radians(10)); c, t = np.array([0, .9, 6.]), np.array([0, .75, 0]); d = (t - c) / np.linalg.norm(t - c); u = np.cross(np.cross(d, [0, 1, 0]), d)
def height(k):
    w = d * f + u * (119.5 - k); s = (.225 - c[2]) / w[2]; return c[1] + s * w[1]
rows = list(range(150, 182, 2)); print("%-26s" % "height on the front, m", " ".join("%5.2f" % height(k + .5) for k in rows))
for p in sorted(glob.glob("C:/Projects/ReST-GI/results/spaceship/three/foot/*.npz")):
    z = np.load(p); a, b = z["x"][:, 66:94].mean(1), z["y"][:, 66:94].mean(1); print("%-26s" % os.path.basename(p)[:-4], " ".join("%5.3f" % (a[k:k + 2].sum() / b[k:k + 2].sum()) for k in rows))
