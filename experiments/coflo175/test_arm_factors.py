"""test_arm_factors.py OUT.json: worklog 175: the arms of this folder add no behaviour to the renderer's own path: ArmFactors without a plan is KeptFactors to the bit. On the scene of REUSE_SCENE both are given the same
making (all factors at the rest pose), then the same edit; compared are the patches made again, every kept array (token, axes, c, Q, P, a summed and a by bin), and E's numbers as they go into the state. A plan that
holds exactly the patches that the rule held gives the same again. Exits with 1 if anything differs."""
import json, sys
from lib175 import *                                                    # noqa: F401,F403
place(REST, mitsuba=True); r = renderer(); own = r.factors; arm = ArmFactors(own.model, own.states, own.tolerance, own.chunk)
geo0 = geometry_of(kept_geometry(inputs_now(r, 3)[0]))                 # (a copy: the renderer writes the next pose into the geometry it handed out)
name = next(iter(PICTURES)); out = dict(scene=SCENE, edit=name)
for kf in (own, arm): kf.geometry = None; kf.follow(geo0)
snap = arm.snapshot(); same = lambda a, b: all(torch.equal(getattr(a, n), getattr(b, n)) for n in ArmFactors.NAMES)
out["making_same"] = same(own, arm)
r.factors = arm; place(EDITS[name]); geo, src = inputs_now(r, 2)        # (the renderer goes on with the ArmFactors; its own KeptFactors keeps the making at rest until the line below)
own.follow(geo); arm.restore(snap); arm.plan = None; arm.follow(geo)
out["made_again"] = (int(own.renewed), int(arm.renewed)); out["after_edit_same"] = same(own, arm)
a, b = own._numbers(geo, src), arm._numbers(geo, src); out["E_same"] = bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]))
hold = (own.token == snap["token"]).all(1)                              # the patches that the rule held: their token is still the one of the making
arm.restore(snap); arm.plan = dict(hold=hold); arm.follow(geo); c = arm._numbers(geo, src)
out["plan_of_the_rule"] = dict(held=int(hold.sum()), made_again=int(arm.renewed), arrays_same=same(own, arm), E_same=bool(torch.equal(a[0], c[0]) and torch.equal(a[1], c[1])))
ok = out["making_same"] and out["after_edit_same"] and out["E_same"] and out["made_again"][0] == out["made_again"][1] and out["plan_of_the_rule"]["arrays_same"] and out["plan_of_the_rule"]["E_same"]
out["passed"] = bool(ok); say("ArmFactors without a plan against KeptFactors:", out); json.dump(out, open(sys.argv[1], "w"), indent=1); sys.stdout.flush(); os._exit(0 if ok else 1)
