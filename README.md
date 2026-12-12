# Ink

A small decoder-only language model that trains on a Mac CPU. The C++20 code implements the tokenizer, tensor graph, gradients, Transformer, optimizers and sampler. The default model has **167,552 parameters**. Its 1.92 MiB checkpoint contains everything needed to generate text and resume training with the original corpus.

The included experiment trained from random initialization on Lewis Carroll’s *Alice’s Adventures in Wonderland*. In 3,000 updates the monitored validation loss fell from **6.743 to 3.458 nats per token**. A second run on the same M5 reproduced the weights, optimizer moments, logged losses and seeded output exactly. See [measurements and verification](RESULTS.md).

This model learns local spelling, dialogue and punctuation. Expect invented words, repetitions and broken sentences. It has a 48-token memory and no instruction tuning.

## Run locally

Use a native arm64 terminal with Apple Command Line Tools, Make and Python 3.10 or newer. Python serves the dashboard and runs integration tests. The numerical core and CLI need only the C++ toolchain and system libraries. No package installation, external API, model download or network connection is needed. Run commands from this directory.

```sh
make
make test
make serve
```

Open [the local dashboard](http://127.0.0.1:8791/). Stop the server with Control-C. To use another port run `python3 web/server.py --port 8790`. Use the printed numeric loopback address.

* **Continue training** adds the selected number of steps. On first use the server copies `example/alice.ink` to `run.ink`. If a local `run.ink` exists it opens that run instead. Training runs in a separate C++ process and saves every 25 steps plus the final step. Refreshing or closing a tab leaves that process running.
* **Loss** shows per-token cross-entropy. Hover, tap or focus and use left/right arrows to read individual reports. Switch the time range to inspect recent changes. The rate covers training steps and excludes evaluation and writes.
* **Generate** submits the prompt and sampling settings to the loaded model. The highlighted prefix is the input. A seed repeats a draw at the same checkpoint. Zero temperature is greedy, and top-k zero samples from the entire vocabulary.
* **Attention** shows the submitted prompt's last context window. Each row is a query and each column a key. The upper triangle is causally masked. Color intensity uses the square root of the probability. Inspect a cell with a pointer or arrow keys for its actual percentage. A middle dot represents a space. The layer and head controls use one-based labels. Each probe and completion displays its own checkpoint step. Generate again to resample after training.
* For a custom model, train it first, then run `python3 web/server.py --model my.ink --data corpus.txt`. The dashboard only continues the existing architecture. The server binds to 127.0.0.1, checks Host and Origin, and accepts no filenames from the page. It is a local development tool. Keep it off public networks.

## Train, inspect and sample

```sh
# Fresh model, independent of the dashboard working copy
bin/ink train --data data/alice.txt --model my.ink --steps 3000 --every 25 --seed 42
bin/ink inspect --model my.ink
bin/ink eval --data data/alice.txt --model my.ink
bin/ink generate --model my.ink --prompt 'Alice was beginning to' --temp 0.8 --top-k 30 --tokens 80 --seed 42
bin/ink resume --model my.ink --data data/alice.txt --steps 250

# Generate directly from the shipped checkpoint
bin/ink generate --model example/alice.ink --prompt 'The White Rabbit' --temp 0.65

# A smaller configuration on your own UTF-8 text
bin/ink train --data corpus.txt --model small.ink --width 32 --layers 1 --heads 2 \
  --context 32 --batch 4 --vocab 384 --lr 0.002 --steps 500
```

`train` refuses to overwrite an existing checkpoint. `resume` adds steps with the stored architecture, tokenizer and optimizer. Both resume and evaluation require the same corpus bytes. Supply a new path for each fresh run. Directories must already exist. If training is interrupted, resume from the last successful report. An interruption before the first report requires a fresh run.

| Option | Default | Meaning |
|---|---:|---|
| `--steps`, `--every` | 1000, 25 | Updates per invocation and absolute step interval between reports |
| `--vocab` | 512 | Target size from 256 to 4096, including 256 base bytes |
| `--context`, `--batch` | 48, 4 | Positions per sequence and independent windows per step |
| `--width`, `--heads`, `--layers` | 64, 4, 2 | Width must divide evenly into heads |
| `--optimizer` | adamw | `adamw` or plain `sgd` |
| `--lr`, `--decay`, `--clip` | 0.002, 0.01, 1 | Constant learning rate, projection weight decay and global gradient norm cap |
| `--seed` | 42 | SplitMix64 seed at initialization or sampling |
| `--backend` | auto | Accelerate on macOS. Alternatives are `portable`, arm64 `neon`, or Apple `blas` |
| `--parallel` | 1 for training | Set 0 for serial attention or 1 for Grand Central Dispatch on macOS |

`bin/ink help` lists commands. `make train` starts a fresh default `run.ink`. Set `--prompt -` to read from standard input. `probe` takes the generation flags and zero-based `--layer` and `--head` indices. Its JSON contains hex-encoded token bytes, hex completion bytes, a row-major probability matrix and step. Use `--tokens 0` for attention alone. `inspect` returns JSON with architecture and history rows of [step, training loss, validation loss, tokens/s, last pre-clip gradient norm].

## How the implementation works

| File | Responsibility |
|---|---|
| [tensor.hpp](src/tensor.hpp) | Row-major FP32 matrices, vectorized math, reverse-mode graph, fused attention and cross-entropy |
| [model.hpp](src/model.hpp) | Byte-pair encoding, parameter registry, decoder, AdamW, SGD and top-k sampling |
| [run.hpp](src/run.hpp) | Corpus splits, deterministic batches, evaluation, timings and binary checkpoints |
| [main.cpp](src/main.cpp) | CLI, reporting, benchmarking and probe output |
| [metal.mm](src/metal.mm) | Optional standalone Metal matrix kernel and numerical comparison |
| [web/](web/) | Python standard-library server and dependency-free HTML, canvas, CSS and JavaScript |
| [tests/](tests/) | C++ unit and gradient suite, CLI and HTTP integration tests, replay script |

**Data.** A contiguous split at 90% of the original bytes backs up to a UTF-8 boundary. BPE repeatedly counts adjacent pairs in the training partition, breaks frequency ties by smaller pair ID and replaces nonoverlapping matches left to right. Merges stop at the target size or when no repeated eligible pair remains. Pieces are capped at 256 bytes. Training and validation encode separately. Byte-level encoding round-trips arbitrary data. A generated sequence or an individual token may end inside a UTF-8 character. The dashboard replaces undecodable bytes for display.

**Decoder.** Each batch draws windows uniformly with replacement from the training stream. Inputs and one-step-shifted targets have shape [B,T]. Token embeddings plus learned positions give [B×T,D]. Each pre-normalized residual block projects packed Q, K and V, computes causal softmax of scaled dot products within each head, combines the heads and applies a linear projection. The second branch uses LayerNorm, a D → 4D projection, tanh-approximate GELU and a 4D → D projection. Final LayerNorm and an untied output matrix produce vocabulary logits. Projection layers omit bias. There is no dropout. Sampling recomputes the most recent window with positions reset to zero. There is no KV cache.

**Autodiff.** Operations record parents and a pullback. Backward topologically sorts reachable nodes, clears their gradients, seeds a scalar loss with one and accumulates contributions in reverse order. It handles reused tensors, repeated embedding indices and row broadcasting. Each attention worker owns one batch/head slice and uses the softmax derivative p × (g − dot(p,g)). The graph supports first derivatives. Keep inputs unchanged until backward finishes. A new backward pass replaces previous gradients. Use `ink::NoGrad` during inference.

```cpp
#include "tensor.hpp"
int main() {
    auto w = ink::tensor(1, 1);
    w->data[0] = 3;
    auto y = ink::matmul(w, w);
    ink::backward(ink::add(y, y));
    return w->grad[0] == 12 ? 0 : 1;
}
```

**Optimization.** Mean cross-entropy uses a maximum shift before exponentiation. The global norm is accumulated in double precision before clipping. AdamW uses bias-corrected moments with β₁ = 0.9, β₂ = 0.999 and ε = 1e−8. Both optimizers decay projection matrices only. The CPU fast path uses Accelerate SGEMM and vector exponentials and tanh. The attention implementation and derivatives are handwritten. No ML framework is involved.

**Memory.** Parameters, gradients and two optimizer buffers cost roughly 16 bytes per scalar. Saved attention matrices scale as B × heads × T² per layer. The CLI checks a conservative 4 GiB estimate for a single model's working arrays and caps text at 16 MiB, context at 256, width at 512, layers at 12 and batch at 64. This estimate excludes OS, file buffers and concurrent processes. BPE rescans the stream per merge and targets small corpora. Keep a few KiB or more of varied text so both splits have at least one full window and a target.

**Checkpoint.** Little-endian `INKLM001` stores fixed-width configuration fields, ranked BPE pairs, step, batch RNG state, corpus fingerprint, measurement history, then FP32 weights and both moments per registered parameter. An FNV-1a checksum detects accidental damage. Use trusted local files. Saves write a unique sibling temporary file and rename it atomically. A persistent `.lock` file gives the CLI one advisory writer lock per path. The lock releases on process exit. Readers see a complete old or new checkpoint. There is no power-loss durability guarantee. Exact replay assumes the same backend, software and hardware. Cross-platform floating-point drift can change later samples.

## Verify or profile

```sh
make test             # C++ suite plus CLI and real loopback API tests
make sanitize         # AddressSanitizer and UndefinedBehaviorSanitizer on C++ suite
make reproduce        # Fresh 3,000-step run and comparison in a temporary folder
bin/ink bench --steps 100
make metal            # Optional, requires macOS and a Metal-capable GPU
make clean            # Removes only build products
```

The replay script checks the training improvement and reports exact parameter, moment, loss and sample comparisons separately. The framework can use the portable C++ kernels without Accelerate. Only native Apple Silicon was tested. For troubleshooting, build with `make clean && make CXXFLAGS="-O0 -g"`. If a corpus mismatch appears, restore the original bytes including line endings or train a new checkpoint. If validation rises while training loss falls, try fewer steps or a smaller model.

## Corpus

[data/alice.txt](data/alice.txt) contains chapters I–XII through THE END from Lewis Carroll’s *Alice’s Adventures in Wonderland*, sourced from [Project Gutenberg eBook 11](https://www.gutenberg.org/ebooks/11), transcription by Arthur DiBianca and David Widger. The included text omits the ebook header, contents and footer. Its SHA-256 is `93d669b42c033b246b1a959dd0c0c09d723162ea67c2afb753c5e28b1b2e6564`. The bundled copy is the reproducibility input.
