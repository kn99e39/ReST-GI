"""WL129A development check (pre-freeze): eval129a.correspondence with exact rational evaluation on every pose of a case.
python corrtest129a.py CASE"""
import json
import sys

import cq129a as Q
import carrier129 as C
import ctx129 as X
import eval129a as E
import moduleG129 as G
from diagI_129a import load_objs

case = sys.argv[1]
sc, objs = load_objs(case)
b1 = C.B1(objs)
ctx = X.Ctx129(sc, objs, b1, 'B1')
poses0 = C.identity_poses(len(objs))
for ed in E.edits_for(case):
    ids = G.resolve_movers(objs, ed['movers'])
    poses = poses0
    for si_, st in enumerate(ed['steps']):
        poses = G.compose(poses, ids, st, objs)
        ctx.set_poses(poses)
        r = E.correspondence(objs, b1.tab, poses, ctx.poser)
        Q.log(case, ed['id'], si_, json.dumps(r)[:1500])
    ctx.set_poses(poses0)
