"""Read the original binary independently and score the actual validation tokens in PyTorch."""

import math
import struct
from pathlib import Path

import torch
import torch.nn.functional as F

torch.set_num_threads(1)
raw = bytearray(Path("example/alice.ink").read_bytes())
assert raw[:8] == b"INKLM001"
offset = 8


def unpack(fmt):
    global offset
    values = struct.unpack_from("<" + fmt, raw, offset)
    offset += struct.calcsize("<" + fmt)
    return values


def fingerprint(data):
    value = 14695981039346656037
    for byte in data:
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return value


v, t, d, h, layers, batch, sgd, lr, decay, clip = unpack("7i3f")
merges = [unpack("ii") for _ in range(v - 256)]
step, rng, corpus_hash, points = unpack("iQQi")
history = [unpack("i4f") for _ in range(points)]
assert history[-1][0] == step == 3000
text = Path("data/alice.txt").read_bytes()
assert fingerprint(text) == corpus_hash
split = 9 * len(text) // 10
while text[split] & 192 == 128:
    split -= 1
train, val = text[:split], text[split:]
print("byte split", split, "validation bytes", len(val))
for n in (16, 32, 64):
    seen = {train[i : i + n] for i in range(len(train) - n + 1)}
    total = len(val) - n + 1
    print(
        n,
        "byte windows also present in train",
        sum(val[i : i + n] in seen for i in range(total)),
        "of",
        total,
    )

# Reimplement non-overlap merging over validation bytes, independently of the C++ loader.
ids = list(val)
for token, (a, b) in enumerate(merges, 256):
    assert 0 <= a < token and 0 <= b < token
    out = []
    i = 0
    while i < len(ids):
        if ids[i] == a and i + 1 < len(ids) and ids[i + 1] == b:
            out.append(token)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    ids = out


def weight(*shape):
    global offset
    count = math.prod(shape)
    data = torch.frombuffer(raw, dtype=torch.float32, count=count, offset=offset)
    offset += count * 12
    return data.view(*shape)


n = (len(ids) - 1) // t * t
input_ids = torch.tensor(ids[:n]).view(-1, t)
x = F.embedding(input_ids, weight(v, d)) + weight(t, d)
for _layer in range(layers):
    z = F.layer_norm(x, (d,), weight(d), weight(d))
    q, k, value = [
        u.view(-1, t, h, d // h).transpose(1, 2) for u in (z @ weight(d, d * 3)).chunk(3, -1)
    ]
    att = F.scaled_dot_product_attention(q, k, value, is_causal=True)
    x = x + att.transpose(1, 2).reshape(-1, t, d) @ weight(d, d)
    z = F.layer_norm(x, (d,), weight(d), weight(d))
    x = x + F.gelu(z @ weight(d, d * 4), approximate="tanh") @ weight(d * 4, d)
scores = F.layer_norm(x, (d,), weight(d), weight(d)) @ weight(d, v)
assert unpack("Q")[0] == fingerprint(raw[:-8]) and offset == len(raw)
losses = F.cross_entropy(scores.flatten(0, 1), torch.tensor(ids[1 : n + 1]), reduction="none")
monitor = losses[: 2048 // t * t].double().mean().item()
overall = losses.double().mean().item()
print(
    "tokens",
    len(ids),
    "scored",
    n,
    "monitor",
    monitor,
    "all complete windows",
    overall,
    "ppl",
    math.exp(overall),
)
assert abs(monitor - history[-1][2]) < 1e-5 and abs(overall - 3.53974) < 1e-5
