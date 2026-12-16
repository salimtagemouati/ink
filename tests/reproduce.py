"""Repeat the shipped experiment in a temporary directory, leaving user runs alone."""

import json
import platform
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "example/alice.ink"


def command(action, model, *args):
    return subprocess.check_output(
        [ROOT / "bin/ink", action, "--model", model, *args], cwd=ROOT
    )


with tempfile.TemporaryDirectory() as tmp:
    model = Path(tmp) / "repeat.ink"
    start = perf_counter()
    log = command("train", model, "--steps", "3000", "--every", "25", "--seed", "42")
    print(f"wall_seconds={perf_counter() - start:.3f}")
    print(log.decode().splitlines()[-1])
    expected = json.loads(command("inspect", EXAMPLE))
    result = json.loads(command("inspect", model))
    history = result["history"]
    assert len(history) == 121 and result["step"] == 3000
    assert history[-1][2] < history[0][2] - 2, "validation loss did not improve enough"
    assert min(r[3] for r in history[1:]) > 0
    print(f"validation_nats={history[0][2]} -> {history[-1][2]}")
    print(command("eval", model).decode().strip())

    # Parameters and both optimizer buffers are the final 3*P floats before the checksum.
    def state(path):
        return path.read_bytes()[-12 * result["params"] - 8 : -8]

    checks = {
        "identical parameters and moments": state(model) == state(EXAMPLE),
        "identical reported losses": [r[:3] for r in history]
        == [r[:3] for r in expected["history"]],
        "same seeded sample": command("generate", model) == command("generate", EXAMPLE),
    }
    for name, ok in checks.items():
        print(f"{name}: {ok}")

    # The example was trained on macOS arm64 with Accelerate, and CI on GitHub's
    # macOS arm64 runners replays it bit for bit, so there a mismatch is a failure.
    # Other CPUs, compilers and BLAS builds can drift in the last float bits, so
    # elsewhere the comparison is reported but not enforced.
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        failed = [name for name, ok in checks.items() if not ok]
        assert not failed, f"exact replay failed on macOS arm64: {failed}"
    elif not all(checks.values()):
        print("note: exact replay is only expected on macOS arm64; small drift here is normal")
