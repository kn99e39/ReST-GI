"""Local WL135B adapters to the authenticated S route."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_sched135a"))
from control import CA, C, O, Resident, SEED, WA, clock, execution, frame, match
from timing import settings
from measure_camera import NSYS, Stages, W, step
from candidate import annotate, replacement
