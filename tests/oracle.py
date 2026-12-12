"""Independent CPU PyTorch graph. Compare at matched weights. Separately replay matched gradients."""

import subprocess

import torch
from torch.nn import functional as F

torch.set_num_threads(1)
print("torch", torch.__version__)
D, H, B, T, V = 16, 4, 2, 33, 256


def verify(method, isolate):
    raw = bytearray(subprocess.check_output(["bin/oracle", method]))
    stream = torch.frombuffer(raw, dtype=torch.float32)
    maxima = {}

    def take(shape):
        nonlocal stream
        n = torch.Size(shape).numel()
        out, stream = stream[:n].view(shape), stream[n:]
        return out

    def check(key, actual, tol):
        actual = actual.detach()
        expected = take(actual.shape)
        maxima[key] = max(maxima.get(key, 0), (actual - expected).abs().max().item())
        torch.testing.assert_close(
            actual, expected, atol=tol, rtol=2e-4, msg=lambda msg: key + " " + msg
        )

    block = [(D,), (D,), (D, 3 * D), (D, D), (D,), (D,), (D, 4 * D), (4 * D, D)]
    shapes = [(V, D), (T, D)] + block * 2 + [(D,), (D,), (D, V)]
    params = [torch.nn.Parameter(take(s).clone()) for s in shapes]
    groups = [
        {"params": [p], "weight_decay": 0.01 if i >= 2 and p.ndim == 2 else 0.0}
        for i, p in enumerate(params)
    ]
    cls = torch.optim.SGD if method == "sgd" else torch.optim.AdamW
    opt = cls(groups, lr=0.002, foreach=False)
    for step in range(1, 4):
        opt.zero_grad()
        i = torch.arange(B * T)
        ids = ((i**2 + step * 7) % 103).view(B, T)
        target = (i * 31 + step) % V
        x = F.embedding(ids, params[0]) + params[1]
        for offset in (2, 10):
            s, b, w, o, s2, b2, u, v = params[offset : offset + 8]
            qkv = F.layer_norm(x, (D,), s, b) @ w
            q, k, value = [p.view(B, T, H, D // H).transpose(1, 2) for p in qkv.chunk(3, -1)]
            scores = q @ k.transpose(-1, -2) / (D // H) ** 0.5
            prob = scores.masked_fill(
                torch.ones(T, T, dtype=torch.bool).triu(1), -torch.inf
            ).softmax(-1)
            x = x + (prob @ value).transpose(1, 2).reshape(B, T, D) @ o
            x = x + F.gelu(F.layer_norm(x, (D,), s2, b2) @ u, approximate="tanh") @ v
        logits = F.layer_norm(x, (D,), params[-3], params[-2]) @ params[-1]
        loss = F.cross_entropy(logits.flatten(0, 1), target)
        loss.backward()
        check("logits", logits, 4e-5)
        check("attention", prob, 1e-5)
        check("loss", loss, 2e-6)
        for p in params:
            grad = stream[: p.numel()].view_as(p)
            check("gradients", p.grad, 2e-5)
            if isolate:
                p.grad.copy_(grad)
        norm = torch.nn.utils.clip_grad_norm_(params, 0.25)
        check("norm", norm, 2e-5)
        before = [p.detach().clone() for p in params]
        opt.step()
        for p, old in zip(params, before, strict=True):
            current = take(p.shape)
            expected = current - old
            delta = p.detach() - old
            maxima["updates"] = max(
                maxima.get("updates", 0), (delta - expected).abs().max().item()
            )
            if isolate:
                torch.testing.assert_close(delta, expected, atol=2e-6, rtol=1e-4)
            else:
                # Adam's epsilon makes individual near-zero first moments sensitive.
                assert (delta - expected).abs().max() < 5e-5
                assert (delta - expected).norm() < 0.002 * expected.norm() + 1e-6
            with torch.no_grad():
                p.copy_(current)  # same starting point next step, optimizer state persists
    assert not len(stream)
    print(
        method,
        "matched gradients" if isolate else "independent gradients",
        "max_abs",
        maxima,
    )


for method in ("adamw", "sgd"):
    for isolate in (False, True):
        verify(method, isolate)
