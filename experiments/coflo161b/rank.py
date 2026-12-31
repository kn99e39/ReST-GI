"""rank.py [share]: the surfaces of the Dining Room by what patches half as wide take off the error of the picture, for every patch that they add; writes those that make ``share`` of the gain (some.json)"""
import json, sys, numpy as np
O = "C:/Projects/ReST-GI/results/coflo162/"; a, b = (np.load(O + f"dining_{f}.npz") for f in ("1", "0.5")); share = float(sys.argv[1]) if len(sys.argv) > 1 else .9
show = lambda v: np.where((v := np.clip(v, 0, 1)) <= .0031308, 12.92 * v, 1.055 * np.maximum(v, .0031308) ** (1 / 2.4) - .055); y = show(a["y"]); assert (a["names"] == b["names"]).all()
e = lambda z: ((show(z["one"]) - y) ** 2).mean(-1).mean(0); ea, eb = e(a), e(b); s, n = a["surface"], len(a["names"]); gain = np.array([(ea - eb)[s == k].sum() for k in range(n)]); add = b["many"] - a["many"]
print("squared error a pixel %.2e -> %.2e; off the surfaces %.2e" % (ea.mean(), eb.mean(), (ea - eb)[s < 0].sum() / ea.size)); per = gain / np.maximum(add, 1); order = np.argsort(-per); got, some, total = 0., [], gain[gain > 0].sum()
for k in order:
    if gain[k] <= 0 or got >= share * total: break
    some.append(str(a["names"][k])); got += gain[k]
    if len(some) <= 14: print(f"  {a['names'][k]:22s} gain {100 * gain[k] / total:5.1f} %  patches {a['many'][k]} -> {b['many'][k]}")
idx = [list(a["names"]).index(q) for q in some]; print(len(some), "of", n, "surfaces, %.0f %% of the gain, %d patches more (all: %d)" % (100 * got / total, add[idx].sum(), add.sum())); json.dump(some, open(O + "some.json", "w"))
