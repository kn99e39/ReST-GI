"""video2.py folder: the films as MP4 (as video.py): the Dining Room after the repair of the lamps, and the Spaceship beside path tracing with the OptiX denoiser; whole pictures and places enlarged"""
import subprocess, sys
from pathlib import Path
import imageio_ffmpeg, numpy as np
from PIL import Image, ImageDraw, ImageFont
D = Path(sys.argv[1]); FPS, LOOPS = 15, 8; exe = imageio_ffmpeg.get_ffmpeg_exe(); font = lambda n: ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", n); grow = lambda x, n: x.repeat(n, 0).repeat(n, 1); BG = (24, 24, 24)
def strip(width, texts, h, size): im = Image.new("RGB", (width, h), BG); d = ImageDraw.Draw(im); [d.text((x + 8, (h - size) // 2 - 3), t, font=font(size), fill=(235, 235, 235)) for x, t in texts]; return np.asarray(im)
def beside(pics, gap=16): out = []; [out.extend((p, np.full((p.shape[0], gap, 3), 24, np.uint8))) for p in pics]; return np.concatenate(out[:-1], 1)
def write(name, make):
    first = make(0); h, w = first.shape[0] // 2 * 2, first.shape[1] // 2 * 2
    run = subprocess.Popen([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int", "-c:v", "libx264", "-preset", "medium", "-crf", "7", "-pix_fmt", "yuv420p",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", "-threads", "8", str(D / name)], stdin=subprocess.PIPE)
    pics = [make(k)[:h, :w].tobytes() for k in range(48)]
    for _ in range(LOOPS): [run.stdin.write(p) for p in pics]
    run.stdin.close(); assert run.wait() == 0; Image.fromarray(make(16)).save(D / name.replace(".mp4", "_frame.png")); print(name, f"{w} x {h}, {(D / name).stat().st_size / 1e6:.0f} MB", flush=True)
z = np.load(D / "films.npz"); A, B = z["now"], z["same_rays"]; two = ("frame마다 다른 난수", "매 frame 같은 난수")
HEAD = strip(2 * 1024 + 16, ((0, two[0]), (1040, two[1])), 44, 24); write("dining_1_whole.mp4", lambda k: np.concatenate((HEAD, beside((grow(A[k], 2), grow(B[k], 2))))))
P = (("전등 (고친 뒤)", 130, 180), ("창문 블라인드", 90, 352), ("의자 다리", 352, 170)); W = 2 * 800 + 16; HEAD2, NAMES = strip(W, ((0, two[0]), (816, two[1])), 44, 24), [strip(W, ((0, t),), 34, 19) for t, _, _ in P]
write("dining_2_close.mp4", lambda k: np.concatenate([HEAD2] + [v for (t, r, c), s in zip(P, NAMES) for v in (s, beside((grow(A[k][r:r + 90, c:c + 160], 5), grow(B[k][r:r + 90, c:c + 160], 5))))]))
s = np.load(D / "ship/eight.npz"); N, S, Q, R = (s[n] for n in ("now", "same_rays", "pt64", "pt4096")); four = ("저희 4 spp, frame마다 다른 난수", "저희 4 spp, 매 frame 같은 난수", "Path Traced 64 spp + OptiX", "Reference: Path Traced 4,096 spp + OptiX")
WW = 2 * 1280 + 16; T1, T2 = (strip(WW, ((0, four[i]), (1296, four[i + 1])), 44, 24) for i in (0, 2)); write("spaceship_1_whole.mp4", lambda k: np.concatenate((T1, beside((grow(N[k], 2), grow(S[k], 2))), T2, beside((grow(Q[k], 2), grow(R[k], 2))))))
PS = (("캐노피", 85, 225), ("엔진", 60, 385), ("다리와 바닥", 185, 290)); W4 = 4 * 600 + 48; H4 = strip(W4, [(616 * i, t) for i, t in enumerate(("저희 4 spp, 다른 난수", "저희 4 spp, 같은 난수", "Path Traced 64 spp + OptiX", "Reference: 4,096 spp + OptiX"))], 44, 24); NS = [strip(W4, ((0, t),), 34, 19) for t, _, _ in PS]
write("spaceship_2_close.mp4", lambda k: np.concatenate([H4] + [v for (t, r, c), n in zip(PS, NS) for v in (n, beside([grow(x[k][r:r + 80, c:c + 120], 5) for x in (N, S, Q, R)]))]))
