import numpy as np
z, old = np.load("results/coflo161/flicker/films.npz"), np.load("results/spaceship/film158a/frames.npz")["now"]; F = dict(before=old, now=z["now"], same_rays=z["same_rays"], clean=z["clean"]); g = lambda v: v.astype(np.float32).mean(-1)
rough = lambda x: x[1:-1] - .5 * (x[:-2] + x[2:]); B = lambda x: x.reshape(len(x), 64, 8, 64, 8).mean((2, 4))
s = {n: np.sqrt((rough(g(v)) ** 2).mean(0)) for n, v in F.items()}; b = {n: np.sqrt((rough(B(g(v))) ** 2).mean(0)) for n, v in F.items()}
P = dict(left_wall=(180, 330, 5, 60), window_blinds=(75, 240, 440, 510), chair_legs=(360, 420, 160, 340), back_wall_stripes=(200, 280, 100, 170), floor=(430, 510, 100, 400), bare_wall=(20, 120, 90, 180), whole=(0, 512, 0, 512))
print(f"{'':20s}" + "".join(f"{n:>18s}" for n in F) + "     (pixel / 8 x 8 blocks, of 255)")
for n, (a, c, d, e) in P.items(): print(f"{n:20s}" + "".join(f"{np.sqrt((s[k][a:c, d:e] ** 2).mean()):10.2f} / {np.sqrt((b[k][a // 8:c // 8, d // 8:e // 8] ** 2).mean()):5.2f}" for k in F))
q = g(z["still"]); print("one pose, 24 seeds: standard deviation x sqrt(1.5), pixel / blocks:", {n: (round(float(np.sqrt(1.5 * q.var(0, ddof=1)[a:c, d:e].mean())), 2), round(float(np.sqrt(1.5 * B(q).var(0, ddof=1)[a // 8:c // 8, d // 8:e // 8].mean())), 2)) for n, (a, c, d, e) in P.items()})
