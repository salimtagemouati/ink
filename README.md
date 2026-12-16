# Ink · An Apple Silicon language model lab

[![Ink verification](https://github.com/salimtagemouati/ink/actions/workflows/ci.yml/badge.svg)](https://github.com/salimtagemouati/ink/actions/workflows/ci.yml) ![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white) ![Apple Silicon](https://img.shields.io/badge/Apple_Silicon-arm64-000000?logo=apple&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

**Train a Transformer, inspect one attention head, then check the math against an independent implementation.** Ink is a C++20 decoder with handwritten reverse-mode differentiation, byte-level BPE and a local browser lab. The runtime uses no machine learning framework. PyTorch lives in two optional verification scripts.

![Ink showing actual results from a 10M-parameter experiment](docs/lab.png)

On one 16 GiB M5 MacBook Air the included **167,552-parameter** run trained through 3,000 updates in **4.70 seconds** including data preparation and checkpoint writes. A separate **10,020,480-parameter** trial ran for 400 updates in **14.34 seconds**, peaking at **396 MiB** resident memory. These are short CPU experiments. The models produce fragments of English and invented words.

[Engineering report](REPORT.md) · [Architecture](docs/architecture.md) · [Experiment guide](docs/experiments.md) · [Baseline measurements](RESULTS.md)

## Start in a minute

Use a native arm64 shell with Apple Command Line Tools, Make and Python 3.10+. Run `xcode-select --install` if the toolchain is missing. From the extracted repository directory, run

```sh
make
make test
make serve
```

Open [127.0.0.1:8791](http://127.0.0.1:8791). The server uses only the Python standard library. No sign-in, network download, package manager or external service is required for a normal build. Stop with Control-C. Change the port with `python3 web/server.py --port 8790`.

1. **Inspect the bundled checkpoint.** Hover the loss chart or focus it and use arrow keys. Choose a layer and head. Inspect any attention cell, including the masked triangle.
2. **Generate text.** Select a BPE token in the inspector to examine its eight most probable successors. This distribution uses the visible prefix through that position.
3. **Create an experiment.** Set width, heads, layers, tokenizer size, accumulation and schedule. Use the supplied novel or choose local UTF-8 text. Stop and save, resume, snapshot or compare.
4. **Profile CPU.** Compare portable loops, explicit NEON, Accelerate and parallel attention on one fixed workload. The training diagnostics show the actual selected run.

The source release includes the small checkpoint, corpus and raw results. The four larger checkpoints can be regenerated with `make scale`. They appear automatically in the experiment selector under `runs/`.

## Use the CLI

```sh
# No training required
bin/ink generate --model example/alice.ink --prompt 'The White Rabbit' --tokens 64

# Train on the bundled text under a fresh name
bin/ink train --model first.ink --steps 500 --warmup 25 --cosine 500 --accum 2
bin/ink eval --model first.ink
bin/ink resume --model first.ink --steps 100
bin/ink inspect --model first.ink
bin/ink help
```

The CLI refuses to overwrite an existing training destination. Resume requires the original corpus bytes. A saved run includes its vocabulary, optimizer state, sampling cursor for minibatches and diagnostics. Ink reads the original `INKLM001` files. A subsequent save upgrades that file to `INKLM002`. Work on a copy when older binaries still need to read it.

## Verify and benchmark

| Command | Scope |
|---|---|
| `make test` | Central differences, masking, optimizers, caching, accumulation, CLI and HTTP integration |
| `make sanitize` · `make tsan` | Address and undefined behavior sanitizers, then a separate thread sanitizer build |
| `make reproduce` | Rebuild the original 3,000-step experiment in a temporary folder |
| `bin/ink bench --steps 100` | Fixed synthetic training workload by backend |
| `make micro` | Decoding, tokenizer and operator measurements |
| `make metal` | Standalone Metal kernel and CPU comparison on macOS |
| `make scale` | Four sequential 400-update runs, approximately 200 MB of local files |

For an independent numerical check, use a separate Python 3.13 environment. The pinned packages match the audit machine. Only these verification steps require downloading ML packages.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r tests/requirements.txt
make oracle PYTHON=.venv/bin/python
```

See the [reference comparison](tests/oracle.py) and [independent checkpoint evaluator](tests/validation.py). The test workflow is defined in [CI](.github/workflows/ci.yml). Native Apple Silicon is the measured platform. The POSIX fallback uses portable CPU loops. Other platforms have not been certified.

## What to expect

Ink uses FP32 throughout, absolute positions, fixed context windows and a contiguous validation suffix. It targets small experiments on one machine. It does not provide distributed training, pretrained chat models, production serving or a GPU training backend. The short runs measure engineering behavior. They are too small for conclusions about model scaling laws.

Named datasets, model files and logs stay in the local `runs/` directory, ignored by Git. Checkpoint contents and generated text can reveal training data. Use only trusted local files and inputs you are permitted to train on. Keep the development server on loopback.

## Contributing and attribution

Read [CONTRIBUTING.md](CONTRIBUTING.md) before changing kernels, formats or benchmark protocols. Code is under the [MIT license](LICENSE). The included text and its attribution are described in [data/README.md](data/README.md). No external model weights are used.

## Author

Built by [Salim Tagemouati](https://salimtagemouati.dev) · [LinkedIn](https://www.linkedin.com/in/salim-tagemouati/) · [GitHub](https://github.com/salimtagemouati)
