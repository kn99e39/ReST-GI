"""frames.py: WL156, WL157: the moving Dining Room with the directions of the states by a rule: the image against path tracing, and the time of a frame (experiments/coflo155a/default.py, whose measurements these are).

    python frames.py quality|time rule out.. [spp ..]     rule: small (small=.04), price (price=4e-5), or full (every direction that the responses tell apart); all with links between clusters and the sky from the points"""

import sys

import default                                                          # first (experiments/coflo155a)

FAST = dict(sky=dict(suns=4, first=8), clusters=True)
RULES = dict(small=dict(FAST, small=.04), price=dict(FAST, price=4e-5), full=FAST)

if __name__ == "__main__":
    what, rule, *out = sys.argv[1:]
    spps, out = tuple(int(x) for x in out if x.isdigit()), [x for x in out if not x.isdigit()]
    default.WAYS[rule], default.SPPS = RULES[rule], spps or default.SPPS
    dict(quality=default.quality, time=default.times)[what](rule, *out)
    default.dining.end()
