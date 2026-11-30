"""WL116 configurations and seeds (numpy only). WL115 common115 (and through it WL114 / WL113 / WL112) is imported unchanged.

Evidence classes (fixed before any WL116 evidence stream):
  SELECTION  - WL115 SELECTION (F0-F3, SEQ_A / SEQ_B / SEQ_C, all their WL114 views): the ONLY configurations used for the WL116 Stage A
               attribution, the Stage B compressibility analysis and the mechanical Stage B candidate selection.
  HELD_SEEN  - WL115 HELD_SEEN (F4, N1-N4, SEQ_D) and
  FRESH      - WL115 FRESH (N5-N8, SEQ_E): evaluated in WL114 / WL115, never used for any WL116 design, selection or calibration decision;
               reported as held-out / regression evidence (previously inspected).
  FRESH2     - N9-N13 and SEQ_F: NEW independent configurations drawn here (boxes / light from the D112 sampling rule with the new seed
               family 11616000; support points / gaps fixed by the stress design below) before any WL116 evidence; never rendered before,
               never used for selection, calibration or training targets. The primary independent evidence of Stage C / E / F.
"""
import copy, json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'ecro_sr115'))
import common115 as C115  # noqa: E402

C114, C113, C112 = C115.C114, C115.C113, C115.C112
REPO = C115.REPO
PROTOCOL = HERE / 'protocol' / 'sa116.json'
P = json.loads(PROTOCOL.read_text()) if PROTOCOL.exists() else {}
DEV = os.environ.get('WL116_DEV') == '1'
SO = 7000000 if DEV else 0
def dv(full, dev):
    return dev if DEV else full
jd, sha, RES, R_SPHERE = C115.jd, C115.sha, C115.RES, C115.R_SPHERE
geometry_valid, light_valid, rule_cam, contact_valid = C115.geometry_valid, C115.light_valid, C115.rule_cam, C115.contact_valid
gdigest = C115.gdigest
WL114_ROOT = C115.WL114_ROOT
WL115_ROOT = REPO / 'results' / 'ecro_sr115' / 'primary'
ROOT = REPO / 'results' / os.environ.get('WL116_RESULTS', 'ecro_sa116') / ('dev' if DEV else 'primary')   # WL116A: WL116_RESULTS=ecro_sa116a

# ------------------------------------------------------------------------------------------------ resolutions (Stage A, frozen)
K_FINE = 16              # spatial children per patch side on the support (CAR-16 resolution; Q16R ~ Q32R in WL115 Stage A)
KA_FINE = 8              # angular sub-bins per bin side: the ONE predeclared further level beyond the WL115 A2 4 x 4 (Ka = 8)
N_J = int(os.environ.get('WL116_NJ', dv(64, 2)))   # WL116A: noise-qualified budget via WL116_NJ;         # proposals per (child, bin, sub-bin) slot at Ka = 8 (= 4,096 per (child, bin), 256 per Ka = 4 sub-bin)
CHUNK = int(os.environ.get('WL116_CHUNK', dv(8, 16)))  #        # support patches per construction launch group (full-scale probe: 8 patches, b = 2 -> peak 7.6 GB, 84 patches in 223 s; 16 patches -> 13.6 GB, WDDM paging)
CON_B = int(os.environ.get('WL116_CONB', dv(2, 1)))  #         # proposals per slot per launch

# ------------------------------------------------------------------------------------------------ seeds (fixed before any evidence)
SEED_J_SEL = 11610000          # + 100 i  (SELECTION unique geometries, stageA)
SEED_J_PROBE = 11611000        # + 100 i + 10 k (source probes)
SEED_J_EVAL = 11612000         # + 100 i  (Stage C evaluation geometries)
SEED_DENSE_F2 = 11613000       # + 100 i  (FRESH2 dense 4 x 4 base, n = 2,048)
SEED_CAP = 11615000            # + 10 vi  (camera-conditioned capture, SELECTION capture views)
FRESH2_SEED = 11616000         # FRESH2 boxes / lights
PROBE_LIGHT_SEED = 11616500    # source-probe lights (D112 light rule)
SEED_REF_F2 = 11617000         # FRESH2 references
SEED_REF_SRC = 11618000        # source-response references
SEED_D116 = {'train': 11619000, 'val': 11619500}
ARM_SEEDS = {'CAM1': 11330001, 'CAM2': 11330002}   # = CAR1 / CAR2 = B1 / B2 seeds (matched shared initialisation)

# ------------------------------------------------------------------------------------------------ evidence classes
SELECTION_FIX, SELECTION_SEQ = C115.SELECTION_FIX, C115.SELECTION_SEQ
HELD_FIX, HELD_SEQ = C115.HELD_FIX, C115.HELD_SEQ
FRESH_FIX = tuple(C115.FRESH_SUPPORT)
FRESH2_SUPPORT = {'N9': ((0.875, 0.50), 0.0),       # contact on a floor-patch edge (y = 0.50 boundary)
                  'N10': ((0.75, 0.25), 0.0),       # contact on a floor-patch corner
                  'N11': ((1.10, 0.62), 0.003),     # small gap 3 mm
                  'N12': ((0.95, 0.40), 0.035),     # lifted 35 mm
                  'N13': ((0.68, 0.58), 0.095)}     # lifted 95 mm
CAPTURE_VIEWS = ('F0_V0', 'F1_W0', 'F2_W0', 'F3_W0', 'SEQ_A_lift_3_V0', 'SEQ_C_independent_1_W0', 'SEQ_C_independent_3_W0', 'SEQ_B_slide_2_V0')
PROBE_KEYS = ('F0', 'F2', 'SEQ_A_lift_3', 'SEQ_C_independent_1')      # Stage B source probes (2 extra lights each)
PROBE_F2_KEYS = ('N9', 'N12')                                          # Stage C source probes (1 extra light each)


def _fresh2_scene(tag_index):
    rng = np.random.default_rng([FRESH2_SEED + SO, tag_index])
    while True:
        A = {'c': [float(rng.uniform(-.35, .05)), float(rng.uniform(.25, .75)), .75], 'h': [.22, .35, .50], 'yaw': float(rng.uniform(0, .4))}
        B = {'c': [float(rng.uniform(1.5, 1.7)), float(rng.uniform(.8, 1.3)), .35], 'h': [.15, .18, .35], 'yaw': float(rng.uniform(0, .3))}
        pos = [float(rng.uniform(.35, 1.5)), float(rng.uniform(.85, 1.5)), float(rng.uniform(1.0, 1.7))]
        yield {'A': A, 'B': B}, [{'pos': pos, 'rgb': [float(rng.uniform(20, 32))] * 3}]


def fresh2_fixture(name):
    (x, y), gap = FRESH2_SUPPORT[name]
    for g0, l in _fresh2_scene(int(name[1:])):
        g = dict(copy.deepcopy(g0), S={'c': [x, y, R_SPHERE + gap]})
        if geometry_valid(g, 0.05) and light_valid(l[0]['pos'], g):
            return g, l
    raise RuntimeError(name)


def fresh2_views(name):
    (x, y), _ = FRESH2_SUPPORT[name]
    w2 = rule_cam((x, y), 35, 1.75, 20) if x < 0.95 else rule_cam((x, y), 20, 1.5, 22)
    return {'W0': rule_cam((x, y), 0, 2.8, 14), 'W1': rule_cam((x, y), -45, 2.2, 18), 'W2': w2}


def seq_F():
    """New independent dynamic sequence: contact slide across the floor-patch boundary x = 1.00, contact removal (3 mm), lifts to 40 and
    100 mm, contact re-formation (revisit of state 1) and a slide back (revisit of state 0)."""
    path = [((0.95, 0.60), 0.0), ((1.05, 0.60), 0.0), ((1.05, 0.60), 0.003), ((1.05, 0.60), 0.040), ((1.05, 0.60), 0.100),
            ((1.05, 0.60), 0.0), ((0.95, 0.60), 0.0)]
    for g0, l in _fresh2_scene(20):
        states = [dict(copy.deepcopy(g0), S={'c': [x, y, R_SPHERE + z]}) for (x, y), z in path]
        if all(geometry_valid(g, 0.05) for g in states) and all(light_valid(l[0]['pos'], g) for g in states):
            break
    lab = [f'xy ({x:.2f},{y:.2f}) gap {1000 * z:g} mm' for (x, y), z in path]
    return {'light': l, 'views': ['W0', 'W2'], 'fixture': None, 'xy': (1.0, 0.60), 'states': states, 'label': lab,
            'revisits': [[1, 5], [0, 6]], 'gaps': None, 'track_states': [1, 2, 3, 4], 'track_gaps': [0.0, 0.003, 0.040, 0.100]}


def sequences():
    s = C115.sequences()
    s['SEQ_F_fresh2'] = seq_F()
    return s


def seq_views(seq):
    return C115.seq_views(seq)


def probe_lights(geom, k_count, tag_index):
    """Independent source probes for a fixed geometry: k_count lights from the D112 light rule (new seed)."""
    rng = np.random.default_rng([PROBE_LIGHT_SEED + SO, tag_index])
    out = []
    while len(out) < k_count:
        pos = [float(rng.uniform(.35, 1.5)), float(rng.uniform(.85, 1.5)), float(rng.uniform(1.0, 1.7))]
        if light_valid(pos, geom):
            out.append([{'pos': pos, 'rgb': [float(rng.uniform(20, 32))] * 3}])
    return out


def fresh2_eval_states():
    return [fresh2_fixture(n)[0] for n in FRESH2_SUPPORT] + seq_F()['states']


def isolation_check(train_cfgs):
    res = []
    for g in fresh2_eval_states():
        best = 1e9
        for cfg in train_cfgs:
            t = cfg['geom']
            d = np.linalg.norm(np.asarray(g['S']['c']) - np.asarray(t['S']['c'])) + sum(np.linalg.norm(np.asarray(g[b]['c']) - np.asarray(t[b]['c'])) for b in 'AB')
            best = min(best, float(d))
        res.append(best)
    return res
