"""Rebuild a named experiment from data and flags. Never execute saved command strings."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument(
    "run", type=Path, help="Experiment directory containing manifest.json and model.ink"
)
parser.add_argument("output", type=Path, help="Fresh .ink path")
args = parser.parse_args()
source = args.run / "model.ink"
meta = json.loads((args.run / "manifest.json").read_bytes())
if "config" not in meta:
    raise SystemExit("This is a snapshot. Replay the source run instead.")
data = args.run / "data.txt"
if not data.is_file():
    data = Path("data/alice.txt")
if hashlib.sha256(data.read_bytes()).hexdigest() != meta["sha256"]:
    raise SystemExit("Corpus fingerprint mismatch")


def inspect(model):
    return json.loads(subprocess.check_output(["bin/ink", "inspect", "--model", model]))


original = inspect(source)
cfg = meta["config"]
allowed = set(
    "width heads layers batch context accum steps seed vocab warmup cosine tied lr optimizer every".split()
)
if not isinstance(cfg, dict) or cfg.keys() - allowed or not 0 < original["step"] <= 10000000:
    raise SystemExit("Invalid configuration or no completed steps")
cfg["steps"] = original["step"]
flags = [part for key, value in cfg.items() for part in ("--" + key, str(value))]
subprocess.run(["bin/ink", "train", "--model", args.output, "--data", data, *flags], check=True)
result = inspect(args.output)
size = result["params"] * 12


def parameters(path):
    with path.open("rb") as f:
        f.seek(-size - 8, 2)
        return hashlib.sha256(f.read(size)).digest()


equal = original["params"] == result["params"] and parameters(source) == parameters(args.output)
print("identical weights and moments:", equal)
if not equal:
    raise SystemExit("Replay diverged. Compare platform, engine version and runtime flags.")
