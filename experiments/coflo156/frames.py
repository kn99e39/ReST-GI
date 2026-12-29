"""frames.py: WL156, WL157: the moving Dining Room with the directions of the states by a rule: the image against path tracing, and the time of a frame (experiments/coflo155a/default.py, whose measurements these are).

    python frames.py quality|time rule out.. [spp ..]     rule: price (price=4e-5), or full (every direction that the responses tell apart); small (small=.04) until worklog 156A; all with links between clusters and the sky from the points;
                                                          clusters or sky: that one of the two alone; neither"""

import sys

import default                                                          # first (experiments/coflo155a)

FAST = dict(sky=dict(suns=4, first=8), clusters=True)
RULES = dict(small=dict(FAST, small=.04), price=dict(FAST, price=4e-5), full=dict(FAST, price=None),
             clusters=dict(sky=None, clusters=True), sky=dict(sky=FAST["sky"], clusters=False), neither=dict(sky=None, clusters=False))     # one of the two at a time, else the renderer's defaults (worklog 156A; both are defaults since 151A and 154B)

if __name__ == "__main__":
    what, rule, *out = sys.argv[1:]
    spps, out = tuple(int(x) for x in out if x.isdigit()), [x for x in out if not x.isdigit()]
    default.WAYS[rule], default.SPPS = RULES[rule], spps or default.SPPS
    dict(quality=default.quality, time=default.times)[what](rule, *out)
    default.dining.end()
