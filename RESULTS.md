# Measured results

These are local measurements on an Apple M5 MacBook Air with 10 CPU cores and 16 GiB unified memory. The build used Apple Clang 21.0.0, arm64, C++20 and `-O3 -DNDEBUG`. Python 3.13 ran the integration and replay scripts. Timings describe this machine and workload.

## Training

The bundled [checkpoint](example/alice.ink) and [training log](example/train.log) came from a fresh run equivalent to the following command on a new path.

```sh
make
/usr/bin/time -l bin/ink train --model experiment.ink --steps 3000 --every 25 --seed 42
bin/ink eval --model experiment.ink
make reproduce
```

The training split contained 60,955 BPE tokens and validation contained 6,806. With 4 windows of length 48 per update, the model processed **576,000 training targets**, sampled with replacement. It used 512 vocabulary entries, 2 layers, 4 heads, width 64, AdamW at 0.002 and gradient norm clipping at 1.

| Step | Training loss | Monitored validation loss |
|---:|---:|---:|
| 0 | 6.68468 | 6.74279 |
| 1,000 | 3.70255 | 3.87528 |
| 2,000 | 3.31607 | 3.61359 |
| 3,000 | 2.95827 | 3.45790 |

Loss is in natural-log units per token. Step zero evaluates 2,016 fixed targets from each split. Subsequent training points average the preceding 25 minibatches before their updates. Monitoring evaluates the same 2,016 validation targets after each report. The separate `eval` command used all 141 complete nonoverlapping validation windows, scoring **6,768 targets at 3.53974 nats, perplexity 34.458**. It drops an incomplete tail. There is no third test set. Perplexity depends on this tokenizer.

* Original wall time was 4.93 s including tokenization, evaluation and saves. Peak resident memory reported by the process was 23.91 MiB. Training alone averaged approximately 165,968 targets/s, calculated as the harmonic mean of equal-size report rates.
* Mean forward, backward and optimizer times were 0.594, 0.366 and 0.191 ms per update. Rate measurements also include batch creation and graph teardown.
* A [fresh replay](example/repeat.txt) took 4.773 s with 27.75 MiB peak RSS. All parameter and moment bytes, reported losses and an 80-token seeded sample matched. Timing fields differ between runs. Checkpoint SHA-256 for the shipped file is `1b8ebfa0117da7779cf2c9dbdf93ad1e25e0dfe6b016e240e345c4e7049b82e4`.

For example, `bin/ink generate --model example/alice.ink` began with the following output, including spelling errors.

> Alice was beginning to say her hurrightened a most
> tany muzzled her when Alice ken the join the samed.

## CPU comparison

[Raw CSV](example/cpu.csv) from `bin/ink bench --steps 100`. Each backend starts with the same fresh weights and deterministic synthetic token stream. It takes three warmup updates before timing 100 complete updates. These runs isolate numerical work from BPE, validation, console output and file writes. RSS in the CSV is the process high-water mark across sequential backends.

| Backend | Forward ms | Backward ms | Update ms | Training targets/s |
|---|---:|---:|---:|---:|
| Portable loops | 2.310 | 7.735 | 0.177 | 18,774 |
| Explicit arm64 NEON loop | 2.957 | 8.121 | 0.174 | 17,057 |
| Accelerate | 0.716 | 0.461 | 0.174 | 141,867 |
| Accelerate + parallel attention | 0.596 | 0.377 | 0.192 | 164,050 |

The compiler can vectorize the portable path. A four-lane fused multiply-add loop for contiguous products lost to those loops here and left transposed-right products unoptimized. Accelerate SGEMM supports both transposes directly. Vector tanh and exponential calls reduced the serial Accelerate forward pass from about 1.16 ms in an earlier run to 0.72 ms. Dispatching independent batch/head slices gave a further 16% throughput gain. The default macOS training path combines both changes. No attempt is made to force a particular internal BLAS thread count.

## Metal experiment

[Raw CSV](example/metal.csv) from the standalone `make metal` target. The Objective-C++ harness compiles a handwritten tiled FP32 kernel at runtime. It uses shared buffers, 16 × 16 threadgroups, exact tile multiples, preallocated inputs and one warmup per shape. The CPU is timed over 150 SGEMMs. GPU times include encoding, submission and a completion wait for each of 60 single-product commands or 10 commands of 16 repeated products. Values below are microseconds **per product**. The maximum absolute difference from the CPU reference was zero for every tested input.

| M × K × N | CPU | GPU synchronous | GPU amortized over 16 |
|---|---:|---:|---:|
| 192 × 64 × 192 | 2.88 | 561.43 | 27.58 |
| 192 × 64 × 256 | 5.50 | 318.51 | 33.60 |
| 192 × 64 × 512 | 11.61 | 231.03 | 35.78 |
| 512 × 512 × 512 | 176.94 | 730.27 | 508.17 |

The first three products represent QKV, feed-forward expansion and vocabulary projection. Even amortizing the dispatch cost did not justify moving these operations to this GPU kernel. Metal remains a separate benchmark. This experiment does not measure a fully GPU-resident training graph or a tuned large-matrix implementation.

## Correctness and failure investigation

`make test` and `make sanitize` passed. Central differences used a perturbation of 0.002 on each side of every scalar. Each entry must satisfy a mixed absolute and relative tolerance. The suite also requires relative L2 error below 0.005, measured as the norm of the difference divided by the square root of the sum of both squared norms.

| Gradient group | Scalars | Worst absolute error | Relative L2 |
|---|---:|---:|---:|
| Gather, matrix product, bias, LayerNorm, GELU, cross-entropy | 42 | 0.00002985 | 0.000105 |
| Multi-batch, multi-head causal attention | 72 | 0.00003828 | 0.000333 |
| Complete one-block decoder, every parameter | 2,276 | 0.00020290 | 0.000699 |

Additional checks covered shared-node accumulation, all byte values, BPE tie and overlap rules, stable extreme logits, causal invariance, batch isolation, probability normalization, backend agreement, optimizer updates, clipping, sampling, corrupt and truncated checkpoints, exact resume, writer exclusion and corpus mismatch. A short repeating-sequence test reduced loss from 5.98271 to 0.00266 in 40 updates. The Python integration test exercises a real loopback server and subprocesses.

An initial throughput trace fell roughly as 1/step while per-phase timings stayed flat. The interval token count reset after each report but elapsed seconds did not. Resetting both counters and repeating the run removed the artifact. The shipped log comes from the corrected counter.

Manual Ardia checks covered 1440, 768, 390 and 320 CSS-pixel widths, changing the chart range, switching layers and heads, inspecting canvas cells with arrow keys, blank-prompt recovery and generating from a different prompt. A scratch working copy advanced from step 3,000 to 4,000 through the web control. The saved example remained at 3,000. Screen-reader and physical touch-device testing remain unverified.
