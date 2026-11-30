"""WL101J — ECRO live demonstrator: frozen WL100 checkpoint, WL101 optimized runtime (rt101.RT), scripted rigid animation.

Every presented frame executes the complete WL101 dynamic lifecycle on the current pose:
  set_geom (incremental tables + BVH) -> relation update (selective: dirty re-trace | full: all state rays)
  -> source encoding -> ECRO generator + apply (model86, unchanged, no grad) -> DLPack table hand-off
  -> LOW + lookup frame (pt100 estimator, recorded kernel replay) -> joint RGB (E1 + E2 + HL) / spp
  -> [optional WL101B SVGF, history reset on every geometry change] -> fixed display transform -> window.
Nothing is pre-rendered, cached per animation frame or loaded from disk after start-up; the checkpoint is loaded once.

  python live101j.py [--case sss|near] [--anim tour|anim21] [--spp 1] [--relation selective|full] [--recon 0|1]
                     [--pace 30 | 0 = unthrottled] [--clock wall|fixed] [--seconds S | --frames N] [--warm-loops 1]
                     [--part-sync 1|0] [--headless] [--dump-every K] [--out DIR] [--tag NAME] [--topmost 1]
Presentation: OpenCV HighGUI (Win32) window, imshow + pollKey; timeBeginPeriod(1); per-monitor DPI aware.
Keys (window): q / Esc quit, r toggle reconstruction (sss only), space pause animation time (renderer keeps executing).
"""
import argparse, hashlib, json, math, os, platform, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
REPO = EXP.parent
DEPS = REPO / 'external' / 'live_demo_deps'
os.environ.setdefault('CC', str(DEPS / 'triton' / 'runtime' / 'tcc' / 'tcc.exe'))   # triton-windows bundled TinyCC (target install)
sys.path.insert(0, str(EXP / 'ecro_dyn101'))
import rt101 as R  # noqa: E402  (inserts external/mi39_dyn101 first: Mitsuba 3.9.1 / Dr.Jit 1.5.0)
sys.path.append(str(DEPS))                       # appended: cv2 / triton / imageio_ffmpeg only; cannot shadow the frozen stack
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import anim101j as A  # noqa: E402
import seq101 as SEQ  # noqa: E402  (WL101 helpers: gpu_snapshot, stats)

torch, mi, dr = R.torch, R.mi, R.dr
EXPOSURE = {'sss': 0.1938553403045695, 'near': 0.4834977801154364}     # WL100 per-dataset display keys (WL101A / WL101B SSS)
CK_SHA = {'sss': '2d9cb5805ecff8a6aae6639ddca7a3bcd0c84b0eaa9b2a3282fe127df9284f42'}  # WL101 / WL101B record (near: prefix b3550787)
CK_PREFIX = {'near': 'b3550787'}
TITLE = 'ReST-GI ECRO live (WL101J)'


def sha_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def model_digest(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--case', default='sss'); p.add_argument('--anim', default='tour')
    p.add_argument('--move', type=float, default=1.5); p.add_argument('--hold', type=float, default=0.75)
    p.add_argument('--res', type=int, default=512); p.add_argument('--spp', type=int, default=1)
    p.add_argument('--relation', default='selective', choices=['selective', 'full'])
    p.add_argument('--recon', type=int, default=0); p.add_argument('--pace', type=float, default=30.0)
    p.add_argument('--clock', default='wall', choices=['wall', 'fixed']); p.add_argument('--fixed-fps', type=float, default=30.0)
    p.add_argument('--seconds', type=float, default=0.0); p.add_argument('--frames', type=int, default=0)
    p.add_argument('--warm-loops', type=float, default=1.0); p.add_argument('--part-sync', type=int, default=1)
    p.add_argument('--headless', action='store_true'); p.add_argument('--dump-every', type=int, default=0)
    p.add_argument('--seed-base', type=int, default=1010000); p.add_argument('--out', default=str(REPO / 'results' / 'ecro_live101j' / 'runs'))
    p.add_argument('--tag', default=''); p.add_argument('--topmost', type=int, default=1)
    p.add_argument('--record-seconds', type=float, default=0.0, help='screen-record the window (ffmpeg gdigrab, separate process)')
    p.add_argument('--record-start', type=float, default=2.0, help='seconds after the live loop starts')
    p.add_argument('--record-fps', type=int, default=60)
    p.add_argument('--screenshot-at', type=float, default=-1.0, help='window screenshot at this live time (s)')
    p.add_argument('--recon-check-every', type=int, default=0, help='forced-reset control on every K-th edit frame (validation)')
    return p.parse_args()


class Timer:
    """Part timer. part_sync=1: device sync before/after every part (WL101 convention, nothing unfinished hidden).
    part_sync=0: no per-part sync (parts then measure host submission only); the frame total is always synchronised."""

    def __init__(self, part_sync):
        self.ps = part_sync; self.t = {}

    def __call__(self, name, fn):
        if self.ps:
            R.sync()
        t0 = time.perf_counter()
        r = fn()
        if self.ps:
            R.sync()
        self.t[name] = self.t.get(name, 0.0) + (time.perf_counter() - t0) * 1e3
        return r


class Recon:
    """WL101B reconstruction, reused unchanged: svgf.SVGF + the run.Runtime first-hit guide program (center ray)."""

    def __init__(self, rt, cam):
        sys.path.insert(0, str(EXP / 'ecro_sss101b'))
        import svgf as SV
        import run as WB                                  # WL101B module (main() only under __main__)
        self.SV, self.WB = SV, WB
        g = WB.Runtime.__new__(WB.Runtime)                # reuse its guide program without a second model / runtime
        g.R, g.rt, g.guides, g.frames = R, rt, {}, {}
        self.g, self.cam = g, cam
        self.den = g.denoiser()
        self.cold = g.denoiser()
        self.settings = WB.P['reconstruction']
        assert WB.W == cam['res']

    def apply(self, raw, revision, check=False):
        guide = self.g.guide(self.cam)
        out, count, _ = self.den.apply(raw, guide, self.cam, revision)
        ctrl = None
        if check:                                         # same-frame forced-reset control (WL101B tour rule)
            c, _, _ = self.cold.apply(raw, guide, self.cam, revision, reset=True)
            ctrl = bool(torch.equal(c, out))
        return out, count, ctrl


class Display:
    def __init__(self, res, headless, topmost):
        self.headless = headless
        self.res = res
        self.panel_w = 360
        if not headless:
            import ctypes
            try:                                   # 1:1 pixels (no DWM DPI upscaling of the 512^2 image)
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:  # noqa: BLE001
                pass
            import cv2
            self.cv2 = cv2
            cv2.namedWindow(TITLE, cv2.WINDOW_AUTOSIZE)
            if topmost:
                try:
                    cv2.setWindowProperty(TITLE, cv2.WND_PROP_TOPMOST, 1)
                except Exception:  # noqa: BLE001
                    pass

    def present(self, img_u8, lines):
        """img_u8: host uint8 [H, W, 3] RGB. Returns the pressed key (or -1)."""
        if self.headless:
            return -1
        cv2 = self.cv2
        panel = np.zeros((self.res, self.panel_w, 3), np.uint8)
        y = 18
        for ln, col in lines:
            cv2.putText(panel, ln, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
            y += 17
        frame = np.concatenate([img_u8[:, :, ::-1], panel], 1)
        cv2.imshow(TITLE, frame)
        return cv2.pollKey() & 0xFF                # pumps the window messages (repaint) without a timer wait


def main():
    a = parse()
    try:                                           # 1 ms system timer resolution for this process (pacing sleep precision)
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:  # noqa: BLE001
        pass
    case = a.case
    anim = A.Animation(case, a.anim, a.move, a.hold)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tag = a.tag or time.strftime('%Y%m%d_%H%M%S')
    stem = out / tag
    dump_dir = out / f'{tag}_dumps'
    if a.dump_every:
        dump_dir.mkdir(exist_ok=True)
    if a.recon and case != 'sss':
        raise SystemExit('WL101B reconstruction is qualified for the SSS case only')

    # ---------------- provenance + one-time load
    ck = R.ROOT100 / case / 'model.pt'
    ck_sha0 = sha_file(ck)
    if case in CK_SHA:
        assert ck_sha0 == CK_SHA[case], ck_sha0
    else:
        assert ck_sha0.startswith(CK_PREFIX[case]), ck_sha0
    loads = {'n': 0}
    _tl = torch.load

    def counted_load(*x, **k):
        loads['n'] += 1
        return _tl(*x, **k)
    torch.load = counted_load
    model = R.load_model(case)
    for p_ in model.parameters():
        p_.requires_grad_(False)
    md0 = model_digest(model)
    cam = dict(R.C100.P['datasets'][case]['camera'], res=a.res)
    free0 = torch.cuda.mem_get_info()[0]
    g0, lab0 = anim.pose(0.0)
    t_init = time.perf_counter()
    rt = R.RT(g0, case, model, anim.light)
    R.sync(); t_init = (time.perf_counter() - t_init) * 1e3
    rec = Recon(rt, cam) if a.recon or case == 'sss' else None     # constructed for sss so 'r' can toggle; costs nothing unless used
    recon_on = bool(a.recon)
    disp = Display(a.res, a.headless, a.topmost)
    exposure = EXPOSURE[case]
    ridx = torch.arange(rt.N * R.K, device='cuda', dtype=torch.float64)
    wvec = torch.rand(rt.N * R.NB * 3, generator=torch.Generator(device='cuda').manual_seed(12345), device='cuda', dtype=torch.float64)
    frozen = {f: sha_file(R.EXP / f) for f in
              ['ecro86/pt86.py', 'ecro86/model86.py', 'ecro86/scene86.py', 'ecro_material100/pt100.py', 'ecro_material100/common100.py',
               'fnto_compiled83/closure83_dr.py', 'ecro_dyn101/rt101.py', 'ecro_sss101b/svgf.py', 'ecro_sss101b/run.py']}
    try:
        commit = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(['git', '-C', str(REPO), 'status', '--porcelain', '--', 'experiments/ecro_live101j', 'experiments/ecro_dyn101',
                                'experiments/ecro_sss101b', 'experiments/ecro86', 'experiments/ecro_material100'],
                               capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit, dirty = None, None
    import triton
    meta = {'tag': tag, 'argv': sys.argv, 'args': vars(a), 'commit': commit, 'worktree_changes_in_used_dirs': dirty,
            'checkpoint': str(ck.relative_to(REPO)), 'checkpoint_sha256': ck_sha0, 'model_state_digest_start': md0,
            'animation': anim.describe(), 'camera': cam, 'exposure': exposure, 'N': int(rt.N), 'state_rays': int(rt.N * R.K),
            'init_ms': t_init, 'frozen_source_sha256': frozen,
            'reconstruction_settings': rec.settings if rec else None,
            'versions': {'python': platform.python_version(), 'os': platform.platform(), 'gpu': torch.cuda.get_device_name(),
                         'mitsuba': mi.__version__, 'drjit': dr.__version__, 'torch': torch.__version__, 'triton': triton.__version__,
                         'numpy': np.__version__, 'cv2': (disp.cv2.__version__ if not a.headless else None)},
            'gpu_snapshot_before': SEQ.gpu_snapshot()}
    print('loaded', case, 'N', rt.N, 'init ms', round(t_init, 1), 'ckpt', ck_sha0[:12], flush=True)

    # ---------------- frame function: the complete lifecycle on pose(t)
    state = {'geom': g0, 'rev': 0, 'B_prev': None}

    def frame(k, t, timed, dump=False, recon_check=False):
        g, lab = anim.pose(t)
        tm = Timer(a.part_sync)
        R.sync()
        t0 = time.perf_counter()
        moved, g_old = tm('geometry', lambda: rt.set_geom(g))
        if a.relation == 'full':
            nd = tm('relation', lambda: rt.rebuild_state())
        else:
            nd = tm('relation', lambda: rt.update_state(g_old, moved))
        s = tm('source', lambda: rt.source())
        B, _ = tm('neural', lambda: rt.respond(s))
        Bd = tm('handoff', lambda: R.t2d(B.view(-1)))
        seed = a.seed_base + k
        ch = tm('rays', lambda: rt.frame(Bd, cam, a.res, a.spp, seed))
        if moved:
            state['rev'] += 1

        def compose():
            c = [x.torch() for x in ch]
            return torch.stack([(c[i] + c[i + 3] + c[i + 6]) / a.spp for i in range(3)])    # keys e1*, e2*, hl* ; == svgf.compose
        raw = tm('compose', compose)
        count = None; rchk = None
        img = raw
        if recon_on:
            img, count, rchk = tm('recon', lambda: rec.apply(raw, state['rev'], check=recon_check))

        def tone():
            x = exposure * img.clamp_min(0)
            y = (x / (1 + x)) ** (1 / 2.2)
            return (y * 255 + 0.5).clamp(0, 255).to(torch.uint8).T.reshape(a.res, a.res, 3).contiguous().cpu().numpy()
        u8 = tm('display_transform', tone)
        R.sync()
        t_compute = (time.perf_counter() - t0) * 1e3
        # ---- per-frame execution evidence (outside the compute timer; one host read)
        t1 = time.perf_counter()
        Bf = B.view(-1).double()
        v = torch.stack([Bf.sum(), (Bf * wvec).sum(), rt.hit.double().sum(), (rt.hit.double() * ridx).sum(),
                         raw.double().mean(), img.double().mean(), (count.double().max() if count is not None else torch.zeros((), device='cuda', dtype=torch.float64))]).cpu().numpy()
        changed = None if state['B_prev'] is None else bool(state['B_prev'] != (float(v[0]), float(v[1])))
        state['B_prev'] = (float(v[0]), float(v[1]))
        t_evid = (time.perf_counter() - t1) * 1e3
        r = {'k': k, 't_sim': t, 'phase': lab, 'pose': {b: {'c': g[b]['c'], 'yaw': g[b]['yaw']} for b in 'AB'}, 'moved': moved, 'rev': state['rev'],
             'seed': seed, 'dirty_rays': int(nd), 'parts_ms': tm.t, 'compute_ms': t_compute, 'evidence_ms': t_evid, 'recon': recon_on,
             'table_sum': float(v[0]), 'table_wsum': float(v[1]), 'table_changed_vs_prev': changed, 'hit_sum': float(v[2]), 'hit_wsum': float(v[3]),
             'raw_mean': float(v[4]), 'shown_mean': float(v[5]), 'history_max': float(v[6]) if count is not None else None,
             'recon_reset_equal_control': rchk, 'timed': timed}
        if dump:
            np.savez_compressed(dump_dir / f'f{k:06d}.npz', raw=raw.cpu().numpy(), shown=(img.cpu().numpy() if recon_on else np.zeros(0)),
                                u8=u8, table=B.cpu().numpy(), hit=rt.hit.cpu().numpy(), dbin=rt.dbin.cpu().numpy(),
                                meta=json.dumps({'k': k, 't_sim': t, 'seed': seed, 'geom': g, 'rev': state['rev'], 'recon': recon_on, 'moved': moved}))
        return u8, r

    # ---------------- warm-up (records every kernel capacity of the loop; not timed, not presented)
    clock_fps = a.fixed_fps
    nwarm = int(math.ceil(a.warm_loops * anim.period * clock_fps))
    t_w = time.perf_counter()
    for k in range(nwarm):
        frame(-1 - k, k / clock_fps, False)
    if rec is not None:                                                  # warm reconstruction kernels once
        raw0 = torch.zeros(3, a.res * a.res, device='cuda'); rec.apply(raw0, -99)
        rec.den = rec.g.denoiser(); rec.cold = rec.g.denoiser()
    R.sync()
    print('warm-up', nwarm, 'frames', round(time.perf_counter() - t_w, 1), 's', flush=True)
    torch.cuda.reset_peak_memory_stats()

    # ---------------- live loop
    log = open(str(stem) + '_frames.jsonl', 'w')
    nmax = a.frames if a.frames else (int(1e12))
    t_start = time.perf_counter()
    paused_at, paused_total = None, 0.0
    last_present = None
    sched = None
    intervals, computes, missed = [], [], 0
    win = []
    k = 0
    status = 'ok'
    FF = str(DEPS / 'imageio_ffmpeg' / 'binaries' / 'ffmpeg-win-x86_64-v7.1.exe')
    rec_proc, shot_proc, rec_info = None, None, {}

    def ffmpeg(args, log_name):
        return subprocess.Popen([FF, '-hide_banner', '-loglevel', 'error', '-y', '-f', 'gdigrab', '-draw_mouse', '0'] + args,
                                stdout=open(str(stem) + log_name, 'w'), stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0))
    while k < nmax:
        now = time.perf_counter()
        if not a.headless and a.record_seconds and rec_proc is None and now - t_start >= a.record_start:
            rec_info = {'file': str(stem) + '_recording.mp4', 'start_live_s': now - t_start, 'start_frame': k, 'fps': a.record_fps,
                        'seconds': a.record_seconds, 'encoder': 'libx264 ultrafast yuv420p (CPU), gdigrab window capture, below-normal priority'}
            rec_proc = ffmpeg(['-framerate', str(a.record_fps), '-t', str(a.record_seconds), '-i', f'title={TITLE}', '-c:v', 'libx264',
                               '-preset', 'ultrafast', '-pix_fmt', 'yuv420p', rec_info['file']], '_recording.log')
        if rec_proc is not None and 'end_frame' not in rec_info and rec_proc.poll() is not None:
            rec_info.update(end_frame=k, end_live_s=now - t_start, returncode=rec_proc.returncode)
        if not a.headless and a.screenshot_at >= 0 and shot_proc is None and now - t_start >= a.screenshot_at:
            shot_proc = ffmpeg(['-i', f'title={TITLE}', '-frames:v', '1', str(stem) + '_screenshot.png'], '_screenshot.log')
            rec_info['screenshot_frame'] = k
        if a.seconds and now - t_start >= a.seconds:
            break
        if a.clock == 'wall':
            t = (now - t_start - paused_total) if paused_at is None else (paused_at - t_start - paused_total)
        else:
            t = k / clock_fps
        dump = bool(a.dump_every) and k % a.dump_every == 0
        rc = bool(a.recon_check_every) and recon_on and k % a.recon_check_every == 0
        u8, r = frame(k, t, True, dump=dump, recon_check=rc)
        # ---- overlay (rolling statistics over the last presented frames)
        med = lambda v: float(np.median(v)) if v else float('nan')
        p95 = lambda v: float(np.percentile(v, 95)) if v else float('nan')
        fps_now = (len(win) - 1) / (win[-1] - win[0]) if len(win) > 1 and win[-1] > win[0] else float('nan')
        P = r['parts_ms']
        W_, G_, Y_ = (255, 255, 255), (140, 255, 140), (120, 220, 255)
        lines = [(f'ReST-GI ECRO live  [{case.upper()}]  WL101J', W_),
                 (f'ckpt {ck.parent.name}/model.pt sha {ck_sha0[:10]} (loaded 1x)', W_),
                 (f'{"SVGF (WL101B, reset on edit)" if recon_on else "RAW"}  {a.res}x{a.res}  {a.spp} spp  rel={a.relation}', Y_),
                 (f'frame {k}  t={t:6.2f}s  rev {r["rev"]}', W_),
                 (f'pose: {r["phase"]["phase"]} cfg{r["phase"]["cfg"]}' + (f'->cfg{r["phase"]["to"]} u={r["phase"]["u"]:.2f}' if r['phase']['to'] is not None else ''), W_),
                 (f'A c=({r["pose"]["A"]["c"][0]:+.3f},{r["pose"]["A"]["c"][1]:+.3f}) yaw {r["pose"]["A"]["yaw"]:.3f}', W_),
                 (f'B c=({r["pose"]["B"]["c"][0]:+.3f},{r["pose"]["B"]["c"][1]:+.3f}) yaw {r["pose"]["B"]["yaw"]:.3f}', W_),
                 ('-- presented --', G_),
                 (f'presented FPS {fps_now:5.1f}  (pace {a.pace:g}{", unthrottled" if not a.pace else ""})', G_),
                 (f'interval med {med(intervals[-120:]):5.1f}  p95 {p95(intervals[-120:]):5.1f} ms', G_),
                 (f'missed deadlines {missed} / {k}', G_),
                 ('-- compute (synced) --', G_),
                 (f'frame wall {r["compute_ms"]:5.1f}  med {med(computes[-120:]):5.1f}  p95 {p95(computes[-120:]):5.1f} ms', W_),
                 (f' geometry {P["geometry"]:4.1f}  relation {P["relation"]:4.1f}  source {P["source"]:4.1f}', W_),
                 (f' neural   {P["neural"]:4.1f}  handoff {P["handoff"]:4.2f}', W_),
                 (f' rays     {P["rays"]:4.1f}  compose {P["compose"]:4.2f}  tone+copy {P["display_transform"]:4.2f}', W_),
                 (f' recon    {P.get("recon", float("nan")):4.2f}' if recon_on else ' recon    off', W_),
                 (f'dirty rays {r["dirty_rays"]:,} / {rt.N * R.K:,}', W_),
                 (f'table changed vs prev: {r["table_changed_vs_prev"]}', W_),
                 (f'history max {r["history_max"]:.0f}' if recon_on else '', W_),
                 (f'torch peak {torch.cuda.max_memory_allocated() / 2**20:6.0f} MiB', W_),
                 ('q quit  r recon  space pause', (160, 160, 160))]
        tp0 = time.perf_counter()
        key = disp.present(u8, lines)
        tp1 = time.perf_counter()
        # ---- pacing: one deadline per presented frame, 1/pace after the previous deadline; a late present is a missed
        #      deadline and re-anchors the schedule at that present (no burst catch-up, no frames skipped by design)
        late = False
        if a.pace:
            deadline = (sched if sched is not None else t_start) + 1.0 / a.pace
            if tp1 > deadline + 1e-4:
                missed += 1; late = True; sched = tp1
            else:
                while time.perf_counter() < deadline:
                    rem = deadline - time.perf_counter()
                    if rem > 0.002:
                        time.sleep(rem - 0.0015)
                sched = deadline
        tp2 = time.perf_counter()
        r['present_ms'] = (tp1 - tp0) * 1e3
        r['t_present'] = tp1 - t_start
        r['interval_ms'] = None if last_present is None else (tp1 - last_present) * 1e3
        r['missed_deadline'] = late
        r['wait_ms'] = (tp2 - tp1) * 1e3
        r['recording'] = rec_proc is not None and rec_proc.poll() is None
        if r['interval_ms'] is not None:
            intervals.append(r['interval_ms'])
        last_present = tp1
        computes.append(r['compute_ms'])
        win.append(tp1); win = [x for x in win if tp1 - x <= 1.0]
        log.write(json.dumps(r) + '\n')
        k += 1
        if key in (ord('q'), 27):
            status = 'user_quit'; break
        if key == ord('r') and rec is not None:
            recon_on = not recon_on
            rec.den = rec.g.denoiser()                                   # a mode switch starts with an empty history
        if key == ord(' '):
            if paused_at is None:
                paused_at = time.perf_counter()
            else:
                paused_total += time.perf_counter() - paused_at; paused_at = None
    log.close()
    t_total = time.perf_counter() - t_start
    for pr in (rec_proc, shot_proc):
        if pr is not None:
            try:
                pr.wait(timeout=60)
            except Exception:  # noqa: BLE001
                pr.kill()
    if rec_proc is not None:
        rec_info.setdefault('end_frame', k); rec_info['returncode'] = rec_proc.returncode
    # ---------------- end-of-run integrity
    md1 = model_digest(model)
    meta.update({'status': status, 'frames': k, 'run_seconds': t_total, 'torch_load_calls': loads['n'], 'model_state_digest_end': md1,
                 'model_unchanged': md0 == md1, 'checkpoint_sha256_end': sha_file(ck),
                 'recordings': {'state': getattr(rt._f_state, 'n_recordings', None), 'source': getattr(rt._f_source, 'n_recordings', None),
                                'frames': {str(kk): getattr(v, 'n_recordings', None) for kk, v in rt._frames.items()}},
                 'memory': {'torch_peak_mib': torch.cuda.max_memory_allocated() / 2 ** 20,
                            'device_used_delta_mib': (free0 - torch.cuda.mem_get_info()[0]) / 2 ** 20,
                            'reconstruction_buffers_mib': (rec.den.buffers_bytes / 2 ** 20) if rec else None},
                 'gpu_snapshot_after': SEQ.gpu_snapshot(), 'missed_deadlines': missed, 'recording': rec_info})
    json.dump(meta, open(str(stem) + '_meta.json', 'w'), indent=1)
    print('DONE', tag, 'frames', k, 'seconds', round(t_total, 2), 'presented fps', round(k / t_total, 2),
          'median compute', round(float(np.median(computes)), 2) if computes else None, 'missed', missed, flush=True)
    os._exit(0)


if __name__ == '__main__':
    main()
