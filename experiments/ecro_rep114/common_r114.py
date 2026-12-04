"""WL114 (Denoise_Reconstructor) shared definitions, numpy only (no renderer import).

Current ECRO reconstruction baseline and bottleneck attribution on the imported learned WL115 ECRO-CAR (CAR1 primary,
CAR2 transfer control). Host: the Main RTX 5080 workstation (owner decision 2026-12-02), code at
C:\\Projects\\rep114\\repo (git archive of this branch), outputs at REPO/results/ecro_rep114 (REP114_OUT).

Contents: paths, protocol, seeds (splitmix64 launch rule), view sets (train / val / dev / historical / held fixture /
sealed / edited), camera rule, ROI construction (historical WL111 ROIs generalised to the state's sphere + the WL114
disjoint error-accounting classes), metrics and statistics (WL111 common_r111 functions imported unchanged).
"""
import copy
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
for d in (EXP / "ecro_recon111", EXP / "ecro_recon111a", EXP / "ecro_sr115", EXP / "ecro_fd114", EXP / "ecro_sss113",
          EXP / "ecro_sss112", EXP / "ecro_denoise105"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
if str(EXP / "ecro_rep113") not in sys.path:
    sys.path.append(str(EXP / "ecro_rep113"))        # core113 (WL113 layer over the imported stack); appended: lowest priority
import common_r111 as C111  # noqa: E402  (metrics, statistics; numpy only)
import common115 as C115  # noqa: E402    (fixtures, views, sequences; numpy only)
import cameras105  # noqa: E402

PROTOCOL = HERE / "protocol" / "rep114.json"
P = json.loads(PROTOCOL.read_text(encoding="utf-8")) if PROTOCOL.exists() else {}
OUT = Path(os.environ.get("REP114_OUT", str(REPO / "results" / "ecro_rep114")))
INPUTS = REPO / "results"
MODELS = OUT / os.environ.get("REP114_MODELS", "models")       # smoke runs use a separate folder (REP114_MODELS=models_smoke)
WL105_MANIFEST = Path(os.environ.get("REP114_WL105_MANIFEST",
                                     r"C:\Projects\recon111\inputs\results\ecro_denoise105\data\run_manifest.json"))
R3_HIST = Path(os.environ.get("REP114_R3_HIST", r"C:\Projects\recon111\inputs\results\ecro_denoise105\models\R3.pt"))
RES = 512
FOV = 32.0
R_SPHERE = C115.R_SPHERE
LUMA = C111.LUMA
LIFT = 0.03                      # WL115: a sphere gap >= 3 cm is "lifted" (no contact regime)

sha, array_sha, read, write = C111.sha, C111.array_sha, C111.read, C111.write
splitmix64 = C111.splitmix64


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------ seeds
FAMILIES = {"ladder": 114_100_000, "r3data": 114_200_000, "target": 114_300_000, "ref": 114_400_000,
            "eval": 114_500_000, "timing": 114_600_000, "dev": 114_700_000, "stageA": 114_800_000,
            "smoke": 119_000_000}
TRAIN_SEEDS = {"AM": [114_900_001 + k for k in range(6)], "R3C": [114_910_001 + k for k in range(6)]}
CAMERA_SEEDS = {"train_U": 114_950_001, "sealed": 114_950_002, "lights": 114_950_003}
BOOT_SEED = 114_990_001


def seed(family, i0, i1, i2):
    """Structured evidence seed base(family) + i0 * 100000 + i1 * 1000 + i2 (i0 < 10, i1 < 100, i2 < 1000). Families are
    >= 1,000,000 apart, so seeds of different families never coincide; every family is disjoint from WL113's
    (1131xxxxx-1133xxxxx, 113990001) and from the WL114 / WL115 (Main) seeds (< 20,000,000)."""
    assert 0 <= i0 < 10 and 0 <= i1 < 100 and 0 <= i2 < 1000, (family, i0, i1, i2)
    return FAMILIES[family] + i0 * 100_000 + i1 * 1_000 + i2


def launch_seed(s, launch):
    """WL109 / WL111 rule: main-stream value splitmix64((seed << 16) + launch)."""
    return splitmix64((int(s) << 16) + int(launch))


# ------------------------------------------------------------------------------------------------ cameras
def rule_cam(target_xy, az, d, el, tz=0.35, fov=FOV):
    return dict(C115.C112.rule_cam(target_xy, az, d, el, tz), fov_deg=float(fov))


def _dir(c):
    d = np.asarray(c["target"], float) - np.asarray(c["origin"], float)
    return d / np.linalg.norm(d)


def inside_solid(o, geom):
    """cameras105._inside_solid generalised to the state's sphere centre."""
    if np.linalg.norm(o - np.asarray(geom["S"]["c"])) < R_SPHERE + 0.05:
        return True
    for b in ("A", "B"):
        c, h, yaw = np.asarray(geom[b]["c"]), np.asarray(geom[b]["h"]), geom[b]["yaw"]
        ax = np.array([[math.cos(yaw), math.sin(yaw), 0], [-math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
        if np.all(np.abs(ax @ (o - c)) < h + 0.05):
            return True
    return False


def camera_candidates(seed_, geom, forbidden, n_max=400):
    """cameras105.random_cameras statements with the target distribution centred on the state's sphere (60 % near the
    sphere, 40 % anywhere in the room; origin inside the room or just outside the open front face; fov 28-50 deg;
    rejected within 0.75 m AND 15 deg of a forbidden view). Yields candidates in order (acceptance is geometric, by the
    caller, from rendered guides)."""
    rs = np.random.default_rng(seed_)
    sc = np.asarray(geom["S"]["c"], float)
    tgt = np.array([sc[0], sc[1], 0.35])
    k = 0
    while k < n_max:
        if rs.random() < 0.6:
            t = tgt + rs.uniform([-0.6, -0.6, -0.3], [0.6, 0.6, 0.4])
        else:
            t = rs.uniform([-1.6, -1.2, 0.1], [1.7, 1.7, 1.6])
        az, el, dist = rs.uniform(0, 2 * math.pi), math.radians(rs.uniform(8, 55)), rs.uniform(1.2, 3.4)
        o = t + dist * np.array([math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)])
        inside = (-1.9 < o[0] < 1.9) and (-1.9 < o[1] < 1.9) and (0.1 < o[2] < 2.9)
        outside_front = (-1.9 < o[0] < 1.9) and (-3.2 < o[1] < -2.05) and (0.1 < o[2] < 2.9)
        fov = float(rs.uniform(28, 50))
        if not (inside or outside_front) or inside_solid(o, geom):
            continue
        cam = {"origin": o.tolist(), "target": t.tolist(), "fov_deg": fov}
        if any(np.linalg.norm(o - np.asarray(f["origin"])) < 0.75 and
               math.degrees(math.acos(np.clip(_dir(cam) @ _dir(f), -1, 1))) < 15 for f in forbidden):
            continue
        k += 1
        yield cam


# ------------------------------------------------------------------------------------------------ states
def fixture(name):
    """(geometry, light list) of a WL112-WL115 fixture (F0-F4, N1-N8)."""
    g, l = C115.fixture(name)
    return copy.deepcopy(g), copy.deepcopy(l if isinstance(l, list) else [l])


def fixture_light(l):
    return l if isinstance(l, list) else [l]


def train_configs(n=10):
    """CAR's own training distribution (WL112 (Main) sss112 stage_C, split 'train', index 0..n-1, first light): states the
    imported transport model was trained on; never an evaluation state of any WL112-WL115 or WL114 view set."""
    out = []
    for i in range(n):
        c = C115.C112.train_config("train", i)
        out.append((f"U{i:02d}", c["geom"], c["lights"][0]))
    return out


def sampled_lights(n, geom, seed_):
    """Light edits: n lights from the WL100 SSS light distribution (sss112 train_config statements) valid for geom."""
    rs = np.random.default_rng(seed_)
    out = []
    while len(out) < n:
        pos = [float(rs.uniform(.35, 1.5)), float(rs.uniform(.85, 1.5)), float(rs.uniform(1.0, 1.7))]
        if C115.C112.light_valid(pos, geom):
            out.append([{"pos": pos, "rgb": [float(rs.uniform(20, 32))] * 3}])
    return out


def wl105_cameras():
    m = json.loads(WL105_MANIFEST.read_text(encoding="utf-8"))
    return {k.split("/")[1]: v["camera"] for k, v in m["views"].items()}


# ------------------------------------------------------------------------------------------------ ROIs
def erode(m, k):
    return C111.erode(m, k)


def dilate(m, k):
    p = np.pad(m, k, constant_values=False)
    H, W = m.shape
    return np.logical_or.reduce([p[y:y + H, x:x + W] for y in range(2 * k + 1) for x in range(2 * k + 1)])


def neighbour_differs(a, valid):
    """True where a 4-neighbour (both valid) has a different value."""
    out = np.zeros(a.shape, bool)
    for ax in (0, 1):
        d = np.diff(a, axis=ax) != 0
        v = (valid[:-1, :] & valid[1:, :]) if ax == 0 else (valid[:, :-1] & valid[:, 1:])
        d &= v
        if ax == 0:
            out[:-1, :] |= d
            out[1:, :] |= d
        else:
            out[:, :-1] |= d
            out[:, 1:] |= d
    return out


DISJOINT = ("contact", "sss_silhouette", "geom_silhouette", "sss_rim", "sss_interior", "texture_boundary", "car_seam",
            "radiance_edge", "smooth")
HIST_ROIS = ("primary", "sss_interior", "silhouette", "material_boundary", "control", "contact", "texture_boundary",
             "cell_seam", "bin_seam")
DECISION_ROIS = ("silhouette", "sss_interior", "material_boundary")


def regions(aux, geom, ref_low=None, edge_tau=None):
    """aux: the 8 x 8 evaluation guide record (rt_r114.aux): cover (9,H,W), valid_frac, alb (3,H,W), alb_std, p (H,W,3) and
    sid / pid / cell / bin (H,W) of the centre ray, cell_mixed / pid_mixed (sub-pixels on > 1 cell / patch).
    -> (historical ROIs dict, disjoint classes dict). The historical WL111 ROIs use the state's sphere support point
    (generalisation of WL111's fixed cfg0 disk); 'contact' is empty for a lifted sphere (gap >= 3 cm).
    ref_low (3,H,W) (T_ECRO LOW): the radiance-edge class (evaluation-only ROI from the reference, never an input)."""
    cover, vf = aux["cover"], aux["valid_frac"]
    sid, p = aux["sid"], aux["p"]
    ok = vf > 0
    sc = np.asarray(geom["S"]["c"], float)
    gap = float(sc[2] - R_SPHERE)
    r = np.hypot(p[..., 0] - sc[0], p[..., 1] - sc[1])
    contact = ok & (sid == 0) & (r < 0.25) & (gap < LIFT)
    sph = cover[6]
    pure = cover.max(0) >= 1.0
    # texture / albedo boundary: a fully covered single-shape pixel whose sub-pixels see different albedo, or whose
    # 4-neighbour of the same shape has a different centre albedo (a within-surface material edge; shape ids cannot see it)
    alb_l = np.tensordot(LUMA, aux["alb_c"], 1)
    same = pure & (sph == 0)
    tex = same & ((aux["alb_std"] > 1e-6) | neighbour_differs(np.where(same, np.round(alb_l, 6), -1.0), same))
    tex = tex & ~contact
    hist = {"primary": (vf > 0) & ~contact, "sss_interior": erode(sph >= 1.0, 2) & ~contact,
            "silhouette": (sph > 0) & (sph < 1) & ~contact,
            "material_boundary": (cover.max(0) < 1) & (sph == 0) & (vf >= 1) & ~contact,
            "control": erode(cover[2] >= 1.0, 4) & ~contact, "contact": contact, "texture_boundary": tex,
            # descriptive CAR representation boundaries at the primary vertex (dense in the image: every 4 x 4 / 16 x 16 cell
            # edge and every direction-bin change; HIGH itself is read at the event-2 vertex, so these mark the prior's steps)
            "cell_seam": ok & (aux["cell_mixed"] | neighbour_differs(aux["cell"], ok)) & ~contact,
            "bin_seam": ok & neighbour_differs(aux["bin"], ok) & ~contact}
    cls = {}
    taken = ~ok
    for name, m in (("contact", contact), ("sss_silhouette", (sph > 0) & (sph < 1)),
                    ("geom_silhouette", ~pure & ok), ("sss_rim", (sph >= 1.0) & ~erode(sph >= 1.0, 2)),
                    ("sss_interior", erode(sph >= 1.0, 2)), ("texture_boundary", tex),
                    ("car_seam", aux["pid_mixed"] | neighbour_differs(aux["pid"], ok))):
        cls[name] = m & ~taken
        taken |= m
    if ref_low is not None:
        lum = np.tensordot(LUMA, np.asarray(ref_low, np.float64), 1)
        eps = 0.01 * float(lum[ok].mean())
        lg = np.log(np.maximum(lum, 0) + eps)
        e = np.zeros(lum.shape, bool)
        for ax in (0, 1):
            d = np.abs(np.diff(lg, axis=ax)) > edge_tau
            if ax == 0:
                e[:-1, :] |= d
                e[1:, :] |= d
            else:
                e[:, :-1] |= d
                e[:, 1:] |= d
        cls["radiance_edge"] = e & ok & ~taken
        taken |= e
    else:
        cls["radiance_edge"] = np.zeros_like(ok)
    cls["smooth"] = ok & ~taken
    return hist, cls


# ------------------------------------------------------------------------------------------------ metrics
frame_metrics = C111.frame_metrics
signed_bias, grad_ratio, grad_error = C111.signed_bias, C111.grad_ratio, C111.grad_error


def sse(y, ref, mask):
    d = (np.asarray(y, np.float64) - ref)[:, mask]
    return float((d ** 2).sum())


def tstat_interval(logs, conf=0.95):
    """Mean of per-realization log ratios with a Student-t interval -> (GM, lo, hi, n, sd)."""
    x = np.asarray(logs, np.float64)
    n = len(x)
    if n < 2:
        return float(np.exp(x.mean())), float("nan"), float("nan"), n, float("nan")
    from math import sqrt
    tq = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
          11: 2.201}[n - 1]
    m, s = float(x.mean()), float(x.std(ddof=1))
    h = tq * s / sqrt(n)
    return float(math.exp(m)), float(math.exp(m - h)), float(math.exp(m + h)), n, s


def welch_interval(a, b):
    """Difference of means of two independent samples of log values (a - b) with a Welch t interval -> ratio GM, lo, hi."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    dfree = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)) if va + vb > 0 else 1e9
    from scipy import stats as _st  # noqa: WPS433 (present in the Main venv)
    tq = float(_st.t.ppf(0.975, dfree))
    d = ma - mb
    return float(math.exp(d)), float(math.exp(d - tq * se)), float(math.exp(d + tq * se)), float(dfree)
