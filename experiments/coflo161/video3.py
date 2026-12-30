"""video3.py folder: the films with a moving camera (camera_film.py) as MP4: other random numbers, the same ones, and the same state without noise; whole pictures and places enlarged"""
import sys; src = open(sys.argv[1] + "/video2.py", encoding="utf8").read(); exec(src[:src.index("z = np.load(D")])
three = ("frame마다 다른 난수", "매 frame 같은 난수", "참고: 저희 64 spp, Reconstructor 없음")
for name, places in (("dining", (("창문 블라인드", 90, 330), ("의자 다리와 바닥", 352, 170), ("전등과 빛줄기", 130, 180))), ("ship", (("캐노피", 85, 225), ("엔진", 60, 385), ("바닥의 그림자", 230, 250)))):
    f = D / f"camera_{name}.npz"
    if not f.exists(): print("not there:", f); continue
    z = np.load(f); X = [(z[n] + .5).clip(0, 255).astype(np.uint8) for n in ("other", "same", "clean")]; h, w = X[0].shape[1:3]; s = 2 if name == "dining" else 1; n = "spaceship" if name == "ship" else name
    s = 2; heads = strip(3 * w * s + 32, [(i * (w * s + 16), t) for i, t in enumerate(three)], 44, 24)
    if name == "ship":                                                      # (three pictures of 1,280 pixels beside each other are too wide for many players: the reference stands below)
        a, b = strip(2 * w * s + 16, ((0, three[0]), (w * s + 16, three[1])), 44, 24), strip(2 * w * s + 16, ((0, three[2]),), 44, 24); empty = np.full((h * s, w * s, 3), 24, np.uint8)
        write(f"{n}_camera_1_whole.mp4", lambda k: np.concatenate((a, beside((grow(X[0][k], s), grow(X[1][k], s))), b, beside((grow(X[2][k], s), empty)))))
    else: write(f"{n}_camera_1_whole.mp4", lambda k: np.concatenate((heads, beside([grow(x[k], s) for x in X]))))
    W = 3 * 700 + 32; H3 = strip(W, [(i * 716, t) for i, t in enumerate(three)], 44, 24); NN = [strip(W, ((0, t),), 34, 19) for t, _, _ in places]
    write(f"{n}_camera_2_close.mp4", lambda k: np.concatenate([H3] + [v for (t, r, c), q in zip(places, NN) for v in (q, beside([grow(x[k][r:r + 80, c:c + 140], 5) for x in X]))]))
