"""Exercise the built executable and its real loopback server in a temporary directory."""

import fcntl
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "bin/ink"


def cli(*args, fail=False):
    proc = subprocess.run([BIN, *map(str, args)], capture_output=True, timeout=20, check=False)
    assert bool(proc.returncode) == fail, (args, proc.stderr)
    return proc.stderr if fail else proc.stdout


def web(model, data):
    proc = subprocess.Popen(
        [
            sys.executable,
            ROOT / "web/server.py",
            "--port",
            "0",
            "--model",
            model,
            "--data",
            data,
            "--runs",
            model.parent / "runs",
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        url = proc.stdout.readline().strip()
        assert url.startswith("http://127.0.0.1:")

        def api(path, body=None, code=200, origin=url):
            headers = {"Content-Type": "application/json", "Origin": origin}
            req = Request(
                url + path,
                headers=headers,
                data=None if body is None else json.dumps(body).encode(),
            )
            try:
                res = urlopen(req, timeout=10)
            except HTTPError as err:
                res = err
            with res:
                assert res.status == code, (res.status, path)
                return json.load(res) if path.startswith("/api/") else res.read()

        assert b"Continue training" in api("/")
        assert b"drawMap" in api("/app.js")
        api("/../src/main.cpp", code=404)
        api("/api/train", {"steps": 10}, 403, origin="http://example.invalid")
        api("/api/train", {"steps": -1}, 400)
        before = api("/api/state")
        assert before["step"] == 20
        body = dict(prompt="茶\naba", tokens=10, seed=42, layer=0, head=1, temp=0.8, k=10)
        probe = api("/api/probe", body)
        assert probe == api("/api/probe", body)
        assert probe["completion"]
        t = len(probe["tokens"])
        assert 1 <= t <= before["context"] and len(probe["attention"]) == t * t
        for i in range(t):
            row = probe["attention"][i * t : i * t + t]
            assert abs(sum(row) - 1) < 1e-5 and not any(row[i + 1 :])
        for key, value in [
            ("tokens", 257),
            ("layer", 1),
            ("head", 2),
            ("prompt", ""),
            ("temp", -1),
            ("seed", 0.5),
        ]:
            api("/api/probe", {**body, key: value}, 400)
        api("/api/train", {"steps": 77})
        for _ in range(150):
            state = api("/api/state")
            if not state["training"]:
                break
            time.sleep(0.05)
        assert not state["training"] and not state["error"] and state["step"] == 97
        assert api("/api/probe", body)["step"] == 97
        assert len(probe["predictions"]) == len(probe["ids"]) == t
        for row in probe["predictions"]:
            values = [item[2] for item in row]
            assert values == sorted(values, reverse=True) and 0 < sum(values) <= 1.00001
        cfg = dict(
            name="trial",
            text=data.read_text(),
            width=32,
            heads=4,
            layers=2,
            batch=2,
            context=16,
            accum=2,
            steps=5000,
            seed=2,
            vocab=265,
            warmup=10,
            cosine=50,
            tied=1,
            lr=0.002,
            optimizer="adamw",
        )
        api("/api/create", {**cfg, "name": "../bad"}, 400)
        api("/api/create", {**cfg, "heads": 3}, 400)
        api("/api/create", cfg)
        api("/api/select", {"name": "baseline"}, 400)
        api("/api/train", {"steps": 2}, 400)
        for _ in range(100):
            live = api("/api/state")
            if live["ready"] and live["step"]:
                break
            time.sleep(0.02)
        api("/api/stop", {})
        for _ in range(100):
            stopped = api("/api/state")
            if not stopped["training"]:
                break
            time.sleep(0.02)
        assert not stopped["error"] and 0 < stopped["step"] < 5000
        assert stopped["history"][-1][5] > 0 and stopped["accum"] == 2
        api("/api/create", cfg, 400)
        manifest = api("/api/manifest", {"name": "trial"})
        assert manifest["config"]["tied"] == 1
        snap = api("/api/snapshot", {})["name"]
        api("/api/train", {"steps": 10})
        for _ in range(100):
            if not api("/api/state")["training"]:
                break
            time.sleep(0.02)
        assert api("/api/state")["step"] == stopped["step"] + 10
        assert api("/api/compare", {"name": snap})["step"] == stopped["step"]
        api("/api/select", {"name": snap})
        assert api("/api/state")["readonly"]
        api("/api/train", {"steps": 1}, 400)
        api("/api/select", {"name": "baseline"})
        assert api("/api/state")["step"] == 3000
        api("/api/probe", {**body, "active": "trial"}, 400)
        assert float(api("/api/profile", {})["rows"][0]["tokens_s"]) > 0
    finally:
        proc.terminate()
        proc.wait(timeout=5)


with tempfile.TemporaryDirectory() as folder:
    path = Path(folder)
    data = path / "a corpus.txt"
    data.write_text("ababab blue and green. Alice in a garden.\n" * 100)
    model = path / "test.ink"
    args = ["--model", model, "--data", data]
    cfg = [
        "--steps",
        20,
        "--width",
        16,
        "--batch",
        2,
        "--context",
        8,
        "--layers",
        1,
        "--vocab",
        265,
        "--heads",
        2,
        "--every",
        5,
    ]
    cli("train", *args, *cfg)
    assert b"exists" in cli("train", *args, fail=True)
    assert b"perplexity=" in cli("eval", *args)
    snap = json.loads(cli("inspect", "--model", model))
    assert [row[0] for row in snap["history"]] == [0, 5, 10, 15, 20]
    assert all(row[3] > 0 for row in snap["history"][1:])
    assert snap["history"][0][2] > snap["history"][-1][2]
    assert cli("generate", "--model", model, "--prompt", "Alice", "--tokens", 30).startswith(
        b"Alice"
    )
    assert b"unknown option" in cli("resume", *args, "--bad", 1, fail=True)
    altered = path / "altered.txt"
    altered.write_bytes(data.read_bytes() + b"x")
    assert b"mismatch" in cli("resume", "--model", model, "--data", altered, fail=True)
    assert b"tokens_s" in cli("bench", "--steps", 1)
    with Path(str(model) + ".lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert b"another writer" in cli("resume", *args, "--steps", 1, fail=True)
        assert b"step" in cli("inspect", "--model", model)
    web(model, data)
    example = ROOT / "example/alice.ink"
    assert json.loads(cli("inspect", "--model", example))["step"] == 3000
    print("CLI, example checkpoint and loopback integration tests passed")
