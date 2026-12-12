"""Short matched-budget scaling study. Start from the repository root."""

import argparse
import hashlib
import json
import platform
import re
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, default=Path("runs"))
parser.add_argument("--prefix", default="scale")
args = parser.parse_args()
data = Path("data/alice.txt")
sha = hashlib.sha256(data.read_bytes()).hexdigest()
prompt = "Alice was beginning to"
steps = 400


def thermal():
    if platform.system() == "Darwin":
        return subprocess.check_output(["pmset", "-g", "therm"], text=True).strip()
    return "unavailable"


for index, (name, width, layers, heads, tied) in enumerate(
    [
        ("1m-control", 128, 5, 4, 0),
        ("1m", 128, 5, 4, 1),
        ("5m", 256, 6, 8, 1),
        ("10m", 320, 8, 8, 1),
    ]
):
    if index:
        time.sleep(4)
    status = thermal()
    if re.search(r"CPU_Speed_Limit\s*=\s*(?!100\b)\d+|Thermal_Level\s*=\s*[1-9]", status):
        raise SystemExit("Thermal limit recorded. End study and let the system cool.")
    path = args.out / (args.prefix + "-" + name)
    path.mkdir(parents=True, exist_ok=False)
    model = path / "model.ink"
    cfg = dict(
        width=width,
        layers=layers,
        heads=heads,
        batch=4,
        context=48,
        vocab=512,
        lr=0.001,
        accum=1,
        warmup=25,
        cosine=steps,
        tied=tied,
        seed=42,
        optimizer="adamw",
        steps=steps,
        every=100,
    )
    flags = [arg for key, value in cfg.items() for arg in ("--" + key, str(value))]
    cmd = ["bin/ink", "train", "--model", str(model), "--data", str(data), *flags]
    manifest = dict(config=cfg, dataset=data.name, sha256=sha, commands=[cmd])
    (path / "manifest.json").write_text(json.dumps(manifest, indent=2))
    start = time.perf_counter()
    train = subprocess.check_output(["nice", "-n", "8", *cmd], text=True, timeout=90)
    wall = time.perf_counter() - start
    (path / "train.log").write_text(train)

    def ink(action, *flags, model=model):
        return subprocess.check_output(
            ["bin/ink", action, "--model", model, *flags], timeout=30
        )

    info = json.loads(ink("inspect"))
    h = info["history"]
    assert info["step"] == steps and h[-1][2] < h[0][2]
    result = dict(
        name=path.name,
        manifest=manifest,
        params=info["params"],
        log=train,
        validation=ink("eval").decode().strip(),
        prompt=prompt,
        sample=ink("generate", "--tokens", "80", "--seed", "42", "--prompt", prompt).decode(
            errors="replace"
        ),
        wall_s=wall,
        train_tps=len(h[1:]) / sum(1 / r[3] for r in h[1:]),
        end_to_end_tps=steps * 48 * 4 / wall,
        bytes=model.stat().st_size,
        thermal_before=status,
        thermal_after=thermal(),
    )
    print(json.dumps(result), flush=True)
