"""keep_dining.py OUT.pt: the Dining Room's carrier as experiments/coflo150/dining.py makes it."""
import sys, dining, torch
r = dining.Room(256, 256, .8, None, log=print); torch.save(dict(carrier=r.carrier), sys.argv[1]); print(r.carrier.NP, "patches"); dining.end()
