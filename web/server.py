"""Loopback-only UI adapter. All numerical work runs in the C++ executable."""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
BIN = ROOT / "bin/ink"
EXAMPLE = ROOT / "example/alice.ink"


def run(*args, prompt=None):
    p = subprocess.run(
        [BIN, *map(str, args)],
        input=prompt,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if p.returncode:
        raise ValueError(p.stderr.strip() or "Model process failed")
    return json.loads(p.stdout)


def number(body, key, low, high, kind=int):
    value = body.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid {key}")
    if kind is int and int(value) != value:
        raise ValueError(f"Expected an integer for {key}")
    return kind(value)


class Lab:
    """One selected run and at most one job per local server. Paths stay server-side."""

    def __init__(self, model, data, runs):
        self.model, self.data, self.runs = model, data, runs
        self.default = model, data
        self.key = "working"
        self.lock = threading.RLock()
        self.probes = threading.BoundedSemaphore(1)
        self.process = None
        self.profiling = False
        self.cooldown = 0
        self.error = ""
        self.stamp = self.cached = None
        self.job_log = None

    def catalog(self):
        result = {
            "working": self.default,
            "baseline": (EXAMPLE, ROOT / "data/alice.txt"),
        }
        if self.runs.exists():
            for directory in sorted(self.runs.iterdir()):
                name = directory.name
                if (
                    not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", name)
                    or name in result
                    or directory.is_symlink()
                    or not directory.is_dir()
                ):
                    continue
                model = directory / "model.ink"
                if model.is_file() and not model.is_symlink():
                    corpus = directory / "data.txt"
                    result[name] = (
                        model,
                        corpus if corpus.exists() else ROOT / "data/alice.txt",
                    )
        return result

    def current(self):
        return self.model if self.model.exists() else EXAMPLE

    def refresh(self):
        if self.process and self.process.poll() is not None:
            if self.process.returncode:
                self.error = self.process.stderr.read().strip() or "Training failed"
                if not self.model.exists():
                    self.key, (self.model, self.data) = "working", self.default
            self.process.stderr.close()
            if self.job_log:
                self.job_log.close()
                self.job_log = None
            self.process = None
            self.cooldown = 0

    def available(self, body):
        self.refresh()
        if self.process or self.profiling:
            raise ValueError("A training or profiling job is running")
        self.check_key(body)

    def check_key(self, body):
        if body.get("active", self.key) != self.key:
            raise ValueError("The selected experiment changed. Refresh and retry.")

    def status(self):
        with self.lock:
            self.refresh()
            path = self.current()
            info = path.stat()
            stamp = path, info.st_ino, info.st_mtime_ns
            # A large checkpoint can take longer to verify than a polling interval.
            if (
                self.stamp != stamp
                and self.process
                and self.stamp
                and path == self.stamp[0]
                and time.monotonic() < self.cooldown
            ):
                stamp = self.stamp
            if self.stamp != stamp:
                self.cached = run("inspect", "--model", path)
                self.stamp = stamp
                self.cooldown = time.monotonic() + (1 if info.st_size > 16 * 1024 * 1024 else 0)
            created = self.model.exists()
            readonly = self.key == "baseline" or self.key.startswith("snap-")
            ready = self.key == "working" or created
            return dict(
                self.cached,
                name=path.name if self.key == "working" else self.key,
                training=bool(self.process),
                error=self.error,
                active=self.key,
                catalog=list(self.catalog()),
                readonly=readonly,
                ready=ready,
                profiling=self.profiling,
                hardware=platform.machine(),
            )

    def launch(self, command):
        self.error = ""
        output = subprocess.DEVNULL
        if self.key != "working":
            directory = self.model.parent
            with (directory / "events.jsonl").open("a") as journal:
                public = command.copy()
                public[0] = "bin/ink"
                public[public.index("--model") + 1] = "model.ink"
                public[public.index("--data") + 1] = self.data.name
                journal.write(json.dumps({"command": public}) + "\n")
            self.job_log = (directory / "train.log").open("a")
            output = self.job_log
        self.process = subprocess.Popen(
            command,
            stdout=output,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        return {"accepted": True}

    def train(self, body):
        steps = number(body, "steps", 1, 5000)
        with self.lock:
            self.available(body)
            if self.model.resolve() == EXAMPLE.resolve() or self.key.startswith("snap-"):
                raise ValueError("Select a writable experiment")
            if not self.model.exists():
                tmp = self.model.with_suffix(".copying")
                with EXAMPLE.open("rb") as source, tmp.open("xb") as out:
                    shutil.copyfileobj(source, out)
                try:
                    os.link(tmp, self.model)
                finally:
                    tmp.unlink()
            return self.launch(
                [
                    str(BIN),
                    "resume",
                    "--model",
                    str(self.model),
                    "--data",
                    str(self.data),
                    "--steps",
                    str(steps),
                    "--every",
                    "25",
                ]
            )

    def create(self, body):
        key = body.get("name")
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", key)
            or key in ("working", "baseline")
            or key.startswith("snap-")
        ):
            raise ValueError(
                "Use a unique experiment name with letters, digits, dash or underscore"
            )
        limits = dict(
            width=(4, 320),
            heads=(1, 16),
            layers=(1, 8),
            batch=(1, 8),
            context=(4, 128),
            accum=(1, 8),
            steps=(1, 5000),
            seed=(0, 2147483647),
            vocab=(256, 2048),
            warmup=(0, 5000),
            cosine=(0, 5000),
            tied=(0, 1),
            lr=(0.000001, 0.1, float),
        )
        cfg = {k: number(body, k, *bounds) for k, bounds in limits.items()}
        cfg["optimizer"] = body.get("optimizer")
        if cfg["optimizer"] not in ("adamw", "sgd") or cfg["width"] % cfg["heads"]:
            raise ValueError("Choose a valid optimizer and a width divisible by the head count")
        if cfg["cosine"] and cfg["cosine"] <= cfg["warmup"]:
            raise ValueError("The cosine end step must follow warmup")
        text = body.get("text")
        if text is not None and (
            not isinstance(text, str)
            or len(text.strip()) < 256
            or len(text.encode()) > 4 * 1024**2
        ):
            raise ValueError(
                "Use a UTF-8 text file of at least 256 characters and at most 4 MiB"
            )
        corpus = (ROOT / "data/alice.txt").read_bytes() if text is None else text.encode()
        with self.lock:
            self.available(body)
            directory = self.runs / key
            if directory.exists():
                raise ValueError(
                    "Name already used. Pick a new name to preserve the earlier run."
                )
            directory.mkdir(parents=True, mode=0o700)
            model = directory / "model.ink"
            data = directory / "data.txt"
            data.write_bytes(corpus)
            flags = [item for k, v in cfg.items() for item in ("--" + k, str(v))]
            cmd = [
                str(BIN),
                "train",
                "--model",
                str(model),
                "--data",
                str(data),
                *flags,
            ]
            manifest = dict(
                config=cfg,
                sha256=hashlib.sha256(corpus).hexdigest(),
                dataset="alice.txt" if text is None else "data.txt",
                commands=[
                    [
                        "bin/ink",
                        "train",
                        "--model",
                        "new.ink",
                        "--data",
                        "data.txt",
                        *flags,
                    ]
                ],
            )
            (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
            self.key, self.model, self.data = key, model, data
            return self.launch(cmd)

    def experiment(self, action, body):
        with self.lock:
            if action == "stop":
                self.check_key(body)
                self.refresh()
                if self.process:
                    self.process.send_signal(signal.SIGINT)
                return {"stopping": True}
            self.available(body)
            if action == "snapshot":
                key = "snap-" + str(self.status()["step"]) + "-" + uuid.uuid4().hex[:8]
                directory = self.runs / key
                directory.mkdir(parents=True, mode=0o700)
                shutil.copyfile(self.current(), directory / "model.ink")
                (directory / "manifest.json").write_text(
                    json.dumps({"source": self.key, "step": self.cached["step"]})
                )
                return {"name": key}
            key = body.get("name")
            catalog = self.catalog()
            if not isinstance(key, str) or key not in catalog:
                raise ValueError("Unknown experiment")
            model, data = catalog[key]
            if action == "select":
                run("inspect", "--model", model if model.exists() else EXAMPLE)
                self.key, self.model, self.data = key, model, data
                self.error = ""
                return {"active": key}
            if action == "compare":
                return run("inspect", "--model", model if model.exists() else EXAMPLE)
            if action == "manifest":
                if key in ("working", "baseline"):
                    return (
                        self.status() if key == "working" else run("inspect", "--model", model)
                    )
                manifest = json.loads((model.parent / "manifest.json").read_text())
                manifest["observed_step"] = run("inspect", "--model", model)["step"]
                events = model.parent / "events.jsonl"
                if events.exists():
                    manifest["invocations"] = [
                        json.loads(line) for line in events.read_text().splitlines()
                    ]
                return manifest
        raise ValueError("Unknown experiment action")

    def profile(self, body):
        with self.lock:
            self.available(body)
            self.profiling = True
        try:
            text = subprocess.check_output(
                [BIN, "bench", "--steps", "20"], text=True, timeout=40
            )
            return {
                "rows": list(csv.DictReader(text.splitlines())),
                "machine": platform.machine(),
            }
        finally:
            with self.lock:
                self.profiling = False

    def probe(self, body):
        with self.lock:
            self.check_key(body)
            path = self.current()
            if self.key != "working" and not self.model.exists():
                raise ValueError("Waiting for initial checkpoint")
        prompt = body.get("prompt")
        if (
            not isinstance(prompt, str)
            or not prompt.strip()
            or "\x00" in prompt
            or len(prompt) > 2048
        ):
            raise ValueError("Enter a prompt of 1–2048 characters")
        if not self.probes.acquire(blocking=False):
            raise ValueError("Model busy. Try again in a moment.")
        try:
            result = run(
                "probe",
                "--model",
                path,
                "--prompt",
                "-",
                "--tokens",
                number(body, "tokens", 0, 256),
                "--temp",
                number(body, "temp", 0, 2, float),
                "--top-k",
                number(body, "k", 0, 4096),
                "--seed",
                number(body, "seed", 0, 2147483647),
                "--layer",
                number(body, "layer", 0, 11),
                "--head",
                number(body, "head", 0, 31),
                prompt=prompt,
            )

            def decode(s):
                return bytes.fromhex(s).decode("utf-8", "replace")

            result["completion"] = decode(result["completion"])
            result["tokens"] = list(map(decode, result["tokens"]))
            for row in result["predictions"]:
                for item in row:
                    item[1] = decode(item[1])
            return result
        finally:
            self.probes.release()


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def send(self, data, mime="application/json", code=200):
        if not isinstance(data, bytes):
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)

    def handle_request(self, post):
        host = f"127.0.0.1:{self.server.server_port}"
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin", "http://" + host) != "http://" + host
        ):
            return self.send({"error": "Use the local server address"}, code=403)
        lab = self.server.lab
        try:
            if post:
                size = int(self.headers.get("Content-Length", "0"))
                if (
                    not 0 < size <= (12 * 1024**2 if self.path == "/api/create" else 16384)
                    or self.headers.get_content_type() != "application/json"
                ):
                    raise ValueError("Expected a small JSON request")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/create":
                    return self.send(lab.create(body))
                if self.path == "/api/profile":
                    return self.send(lab.profile(body))
                if self.path in [
                    "/api/" + name
                    for name in ("select", "compare", "snapshot", "stop", "manifest")
                ]:
                    return self.send(lab.experiment(self.path[5:], body))
                if self.path == "/api/train":
                    return self.send(lab.train(body))
                if self.path == "/api/probe":
                    return self.send(lab.probe(body))
            else:
                if self.path == "/api/state":
                    return self.send(lab.status())
                assets = {
                    "/": ("index.html", "text/html"),
                    "/app.js": ("app.js", "text/javascript"),
                    "/style.css": ("style.css", "text/css"),
                    "/mark.svg": ("mark.svg", "image/svg+xml"),
                }
                if self.path in assets:
                    name, mime = assets[self.path]
                    return self.send((WEB / name).read_bytes(), mime)
            return self.send({"error": "Unknown route"}, code=404)
        except (ValueError, OSError, subprocess.SubprocessError, OverflowError) as exc:
            self.send({"error": str(exc)}, code=400)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--model", type=Path, default=ROOT / "run.ink")
    parser.add_argument("--data", type=Path, default=ROOT / "data/alice.txt")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    opts = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", opts.port), Handler) as server:
        server.lab = Lab(opts.model, opts.data, opts.runs)
        server.lab.status()
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if server.lab.process:
                server.lab.process.send_signal(signal.SIGINT)
                server.lab.process.wait()


if __name__ == "__main__":
    main()
