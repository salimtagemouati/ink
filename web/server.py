"""Loopback-only UI adapter. All numerical work runs in the C++ executable."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
BIN = ROOT / "bin/ink"
EXAMPLE = ROOT / "example/alice.ink"


def run(*args, prompt=None):
    p = subprocess.run([BIN, *map(str, args)], input=prompt, capture_output=True,
                       text=True, timeout=60)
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
    def __init__(self, model, data):
        self.model, self.data = model, data
        self.lock = threading.Lock()
        self.probes = threading.BoundedSemaphore(2)
        self.process = None
        self.error = ""
        self.stamp = None
        self.cached = None

    def current(self):
        return self.model if self.model.exists() else EXAMPLE

    def refresh(self):
        if self.process and self.process.poll() is not None:
            if self.process.returncode:
                self.error = self.process.stderr.read().strip() or "Training failed"
            self.process.stderr.close()
            self.process = None

    def status(self):
        with self.lock:
            self.refresh()
            path = self.current()
            info = path.stat()
            stamp = path, info.st_ino, info.st_mtime_ns
            if self.stamp != stamp:
                self.cached = run("inspect", "--model", path)
                self.stamp = stamp
            return dict(self.cached, name=path.name, training=bool(self.process), error=self.error)

    def train(self, body):
        steps = number(body, "steps", 1, 5000)
        with self.lock:
            self.refresh()
            if self.process:
                raise ValueError("Training is already running")
            if self.model.resolve() == EXAMPLE.resolve():
                raise ValueError("Choose a working copy of the example")
            if not self.model.exists():
                tmp = self.model.with_suffix(".copying")
                with EXAMPLE.open("rb") as source, tmp.open("xb") as out:
                    shutil.copyfileobj(source, out)
                try:
                    os.link(tmp, self.model)
                finally:
                    tmp.unlink()
            self.error = ""
            self.process = subprocess.Popen(
                [BIN, "resume", "--model", self.model, "--data", self.data,
                 "--steps", str(steps), "--every", "25"],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        return {"accepted": True}

    def probe(self, body):
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip() or "\x00" in prompt or len(prompt) > 2048:
            raise ValueError("Enter a prompt of 1–2048 characters")
        if not self.probes.acquire(blocking=False):
            raise ValueError("Model busy. Try again in a moment.")
        try:
            result = run("probe", "--model", self.current(), "--prompt", "-",
                         "--tokens", number(body, "tokens", 0, 256),
                         "--temp", number(body, "temp", 0, 2, float),
                         "--top-k", number(body, "k", 0, 4096),
                         "--seed", number(body, "seed", 0, 2147483647),
                         "--layer", number(body, "layer", 0, 11),
                         "--head", number(body, "head", 0, 31), prompt=prompt)

            def decode(s):
                return bytes.fromhex(s).decode("utf-8", "replace")
            result["completion"] = decode(result["completion"])
            result["tokens"] = list(map(decode, result["tokens"]))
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
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.handle_request(False)

    def do_POST(self):
        self.handle_request(True)

    def handle_request(self, post):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or self.headers.get("Origin", "http://" + host) != "http://" + host:
            return self.send({"error": "Use the local server address"}, code=403)
        lab = self.server.lab
        try:
            if post:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16384 or self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected a small JSON request")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                if self.path == "/api/train":
                    return self.send(lab.train(body))
                if self.path == "/api/probe":
                    return self.send(lab.probe(body))
            else:
                if self.path == "/api/state":
                    return self.send(lab.status())
                assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                          "/style.css": ("style.css", "text/css"), "/mark.svg": ("mark.svg", "image/svg+xml")}
                if self.path in assets:
                    name, mime = assets[self.path]
                    return self.send((WEB / name).read_bytes(), mime)
            return self.send({"error": "Unknown route"}, code=404)
        except (ValueError, OSError, subprocess.TimeoutExpired, OverflowError) as exc:
            self.send({"error": str(exc)}, code=400)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--model", type=Path, default=ROOT / "run.ink")
    parser.add_argument("--data", type=Path, default=ROOT / "data/alice.txt")
    opts = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", opts.port), Handler) as server:
        server.lab = Lab(opts.model, opts.data)
        server.lab.status()
        print(f"http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            if server.lab.process:
                server.lab.process.wait()


if __name__ == "__main__":
    main()
