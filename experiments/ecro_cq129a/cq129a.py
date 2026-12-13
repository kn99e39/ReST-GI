"""WL129A shared setup: imports the unchanged WL129 modules (experiments/ecro_apf129) and gives the WL129A paths.

B1-Historical is carrier129.B1 / ctx129.Ctx129(kind='B1') exactly as frozen in WL129 (freeze 3a3abb67, amendments 1dfb50f7,
69c07a73, f3efced8, close-out 5da16e53). Nothing in ecro_apf129 is modified by WL129A; every B1-Q change lives in this directory.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
APF = EXP / 'ecro_apf129'
for d in (str(APF),):
    if d not in sys.path:
        sys.path.insert(0, d)

import common129 as CM  # noqa: E402

WORK129 = Path.home() / 'rest_apf129' / 'results'          # WL129 raw results (LabServer69), carriers / scenes reused read-only


def save_json(path, obj):
    CM.save_json(path, obj)


def log(*a):
    CM.log(*a)


def jdump(o):
    return json.dumps(o, default=CM._conv)
