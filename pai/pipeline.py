"""Stroke trainer: Firebase -> data/controller -> pai_model.h (-> flash).

  python -m pai.pipeline board [--flash] [--offline] [--name board-v2] [--port /dev/cu.X]

Downloads every session, imports it as 300 ms intervals, trains the on-board models (linear and a
small random forest), writes pai_model.h and optionally flashes stroke-trainer-ui.ino. Each step runs
as its own process so PAI_DATA_DIR points at data/controller.
"""

import argparse
import os
import subprocess
import sys

from . import config


def board(args):
    data = "data/controller"
    env = {**os.environ, "PAI_DATA_DIR": str(config.ROOT / data)}
    steps = []
    if not args.offline:
        steps.append([sys.executable, "tools/download_sessions.py", "--all", "--out", data])
    steps.append([sys.executable, "-m", "pai.trainer_import", "--source-dir", data])
    steps.append([sys.executable, "-m", "pai.board_model"] + (["--name", args.name] if args.name else []))
    if args.flash:
        steps.append(["tools/flash.sh", "stroke-trainer-ui.ino"] + ([args.port] if args.port else []))
    for step in steps:
        print("\n$ " + " ".join(step[1:] if step[0] == sys.executable else step), flush=True)
        if subprocess.run(step, cwd=config.ROOT, env=env).returncode:
            raise SystemExit("stopped: the step above failed")
    if not args.flash:
        print("\nflash it with: tools/flash.sh stroke-trainer-ui.ino   (or rerun with --flash)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["board"])
    parser.add_argument("--port")
    parser.add_argument("--name", help="name for the new model")
    parser.add_argument("--offline", action="store_true", help="skip the Firebase download")
    parser.add_argument("--flash", action="store_true", help="flash stroke-trainer-ui.ino afterwards")
    board(parser.parse_args())


if __name__ == "__main__":
    main()
