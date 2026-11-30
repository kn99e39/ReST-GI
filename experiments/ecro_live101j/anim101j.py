"""WL101J scripted rigid animation (numpy only, deterministic in t).

Every pose is a function of simulation time t alone; nothing depends on frame rate or wall clock, so a recorded t reproduces
the pose bit for bit (Python floats, fixed operation order).

Supported animations (all rigid; only the two boxes move; sphere / panel, room, light and camera are fixed):
  tour   : the WL101 V_SSS_TOUR (sss) / V_NEAR_TOUR (near) state order. HOLD seconds at each WL100 held-out test configuration,
           then a cosine-eased linear interpolation (centre and yaw, as seq101._lerp_geom) to the next one in MOVE seconds;
           loops back to the first state. Frames during HOLD are exactly the WL100 test geometries evaluated in WL101.
  anim21 : the WL101 V_SSS_ANIM path (sss only): test config 2 <-> test config 1, cosine ping-pong (WL101 sampled it at
           k/16 steps; here t is continuous). HOLD at both ends.
Light: fixed to light 0 of WL100 test configuration 0 of the case (WL101 geometry-only workloads).

Range statement: WL100 sampled every box coordinate independently and uniformly from a rectangle (common100.config); a convex
combination of two in-range test poses is therefore inside the same sampling support. Intermediate poses were NOT
quality-evaluated against physical references (WL101 evaluated quality at the 8 tour states only); they are in-support, not
validated, and are not evidence of generalization.
"""
import copy, json, math
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
CONFIGS = REPO / 'results' / 'ecro_material100' / 'configs.json'
TOURS = {'sss': [0, 2, 3, 4, 5, 6, 7, 1], 'near': [0, 1, 2, 3, 4, 5, 6, 7]}     # seq101.workload order
SUPPORT = {   # common100.config sampling rectangles (for the in-support check only)
    'sss': {'A': {'x': (-.35, .05), 'y': (.25, .75), 'yaw': (0., .4)}, 'B': {'x': (1.5, 1.7), 'y': (.8, 1.3), 'yaw': (0., .3)}},
}


def rows(case):
    return json.loads(CONFIGS.read_text())[case]['test']


def lerp_geom(g0, g1, u):
    """seq101._lerp_geom (centre and yaw linear, half extents unchanged)."""
    g = copy.deepcopy(g0)
    for b in 'AB':
        g[b]['c'] = [float((1 - u) * a + u * c) for a, c in zip(g0[b]['c'], g1[b]['c'])]
        g[b]['yaw'] = float((1 - u) * g0[b]['yaw'] + u * g1[b]['yaw'])
    return g


def ease(u):
    return 0.5 - 0.5 * math.cos(math.pi * u)


class Animation:
    def __init__(self, case, name, move_s=1.5, hold_s=0.75):
        self.case, self.name, self.move_s, self.hold_s = case, name, float(move_s), float(hold_s)
        r = rows(case)
        if name == 'tour':
            self.keys = TOURS[case]
        elif name == 'anim21':
            assert case == 'sss', 'anim21 is the WL101 V_SSS_ANIM path (sss only)'
            self.keys = [2, 1]
        else:
            raise KeyError(name)
        self.states = [r[i]['geom'] for i in self.keys]
        self.light = r[0]['lights'][0]
        self.seg = self.move_s + self.hold_s
        self.period = self.seg * len(self.keys)

    def pose(self, t):
        """-> (geom, label dict). Segment i: HOLD at state i, then MOVE to state i+1 (cyclic)."""
        n = len(self.keys)
        tt = math.fmod(max(t, 0.0), self.period)
        i = min(int(tt // self.seg), n - 1)
        local = tt - i * self.seg
        j = (i + 1) % n
        if local < self.hold_s:
            return copy.deepcopy(self.states[i]), {'phase': 'hold', 'cfg': self.keys[i], 'to': None, 'u': 0.0}
        u = ease(min(1.0, (local - self.hold_s) / self.move_s))
        return lerp_geom(self.states[i], self.states[j], u), {'phase': 'move', 'cfg': self.keys[i], 'to': self.keys[j], 'u': u}

    def describe(self):
        return {'case': self.case, 'animation': self.name, 'test_configs': self.keys, 'move_s': self.move_s, 'hold_s': self.hold_s,
                'period_s': self.period, 'light': self.light, 'states': self.states}


def in_support(case, geom):
    if case not in SUPPORT:
        return None
    ok = True
    for b, lim in SUPPORT[case].items():
        x, y = geom[b]['c'][:2]
        ok &= lim['x'][0] <= x <= lim['x'][1] and lim['y'][0] <= y <= lim['y'][1] and lim['yaw'][0] <= geom[b]['yaw'] <= lim['yaw'][1]
    return bool(ok)


if __name__ == '__main__':   # range check of every animation over a dense time grid
    for case, name in (('sss', 'tour'), ('sss', 'anim21'), ('near', 'tour')):
        a = Animation(case, name)
        ts = [k * a.period / 4000 for k in range(4000)]
        sup = [in_support(case, a.pose(t)[0]) for t in ts]
        lo = {b: [min(a.pose(t)[0][b]['c'][d] for t in ts) for d in range(3)] for b in 'AB'}
        hi = {b: [max(a.pose(t)[0][b]['c'][d] for t in ts) for d in range(3)] for b in 'AB'}
        print(case, name, 'period', a.period, 'in_support', None if sup[0] is None else all(sup), 'min', lo, 'max', hi)
