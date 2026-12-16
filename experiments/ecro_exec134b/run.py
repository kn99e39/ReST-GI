"""Run one WL134B bench process with the existing desktop and compute contention monitor."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ecro_diag134a"))
from campaign import step


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("log_dir", type=Path)
    cli.add_argument("label")
    cli.add_argument("target")
    cli.add_argument("args", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", str(HERE / args.target), *args.args]
    with (args.log_dir / "campaign.jsonl").open("a", encoding="utf-8") as stream:
        step(args.log_dir, args.label, command, stream)
