"""camera_numbers.py file.npz: does the error stand still on the screen? e = shown image - the same state without noise, of 255. Over windows of 6 frames, in which the picture moves by up to 10 pixels: what is left of the mean of e at a pixel"""
import sys, numpy as np
z = np.load(sys.argv[1]); c = z["clean"].mean(-1); e = {n: z[n].mean(-1) - c for n in ("other", "same")}; T = len(c)
rms = lambda x: float(np.sqrt((x.astype(np.float64) ** 2).mean()))
def blur(x, n): p = np.pad(x, ((0, 0), (n // 2 + 1, n // 2), (n // 2 + 1, n // 2)), mode="edge").astype(np.float64); s = p.cumsum(1).cumsum(2); return (s[:, n:, n:] - s[:, :-n, n:] - s[:, n:, :-n] + s[:, :-n, :-n]) / n ** 2
win = lambda x: np.stack([np.take(x, range(t, t + 6), 0, mode="wrap").mean(0) for t in range(T)])
step = lambda x: np.roll(x, -1, 0) - x
print(f"{'':34s}{'other numbers':>16s}{'same numbers':>16s}")
rows = {"error of a frame, rms": lambda x: rms(x), "change of the error, frame to frame": lambda x: rms(step(x)), ".. of 5 x 5 pixels": lambda x: rms(step(blur(x, 5))), "left in the mean of 6 frames": lambda x: rms(win(x)), ".. of 5 x 5 pixels": lambda x: rms(win(blur(x, 5)))}
for n, f in (("error of a frame, rms", rows["error of a frame, rms"]), ("change from frame to frame", rows["change of the error, frame to frame"]), ("   of 5 x 5 pixels", lambda x: rms(step(blur(x, 5)))), ("left in the mean of 6 frames", rows["left in the mean of 6 frames"]), ("   of 5 x 5 pixels", lambda x: rms(win(blur(x, 5)))), ("   the worst 0.1 % of these", lambda x: float(np.quantile(np.abs(win(blur(x, 5))), .999)))): print(f"{n:34s}{f(e['other']):16.3f}{f(e['same']):16.3f}")
m = {n: win(blur(x, 5)) for n, x in e.items()}; print("part that stands on the screen (5 x 5, 6 frames):", round(max(rms(m["same"]) ** 2 - rms(m["other"]) ** 2, 0) ** .5, 3), "of 255")
psnr = lambda n: -10 * np.log10(np.mean((z[n] / 255 - z["clean"] / 255) ** 2)); print("dB against the state without noise:", {n: round(float(psnr(n)), 2) for n in ("other", "same")})
