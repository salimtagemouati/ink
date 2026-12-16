# Ink v0.2.0 engineering report

## Decision summary

Keep the CPU implementation and the original 167,552-parameter checkpoint as the default. Add cached decoding, optional tying, accumulation and step-based schedules. Retain the original small-vocabulary encoder. Use a ranked encoder for larger vocabularies. Keep Metal isolated as an experiment. The scale trials showed that more parameters fit comfortably, but a larger model trained briefly on one book did not beat the longer baseline run.

The original tree is preserved locally at **v0.1.0**, commit `a3ef1ce`. Its [original report](RESULTS.md) and [raw log](example/train.log) remain unchanged. All tests and experiments below ran locally on an Apple M5 MacBook Air, 10 CPU cores, 16 GiB unified memory, native arm64, Apple Clang 21.0.0 with C++20 and `-O3 -DNDEBUG` unless a sanitizer build is specified. Verification used Python 3.13 and PyTorch 2.15.0 on CPU. GitHub Actions now runs the test suite on Linux and macOS, and replays the saved experiment exactly on macOS arm64.

## 1. Baseline audit

A clean build of the tagged tree ran the original unit, integration and sanitizer suites, four-backend training comparison, Metal shape tests and 3,000-step replay. Weights, first and second moments, reported losses and seeded generation matched. Timing fields varied. [Full baseline transcript](reports/baseline/replay.txt)

| Backend | Original synthetic targets/s | Audit rerun |
|---|---:|---:|
| Portable C++ | 18,774 | 17,603 |
| Explicit NEON | 17,057 | 15,901 |
| Accelerate | 141,867 | 140,749 |
| Accelerate plus GCD | 164,050 | 157,977 |

Three warmups and 100 timed optimizer updates used fixed synthetic token data. The 157,977 figure excludes corpus preparation, validation and saving. The real baseline rerun processed 576,000 targets in 4.880 s, **118,033 end-to-end targets/s**. The revised engine's [fresh replay](reports/replay.txt) took 4.702 s, approximately **122,501 end-to-end targets/s**. The final state again matched. The original 4.93 s wall time and roughly 166k training-only rate are consistent with different measurement boundaries. These single runs cannot establish a reliable speedup between releases.

### Numerical verification

Two independent checks used PyTorch only in tests. [Matched-weight reference](tests/oracle.py) · [Baseline differences](reports/baseline/oracle.txt) · [Final results](reports/torch.txt)

The first builds an independent two-layer graph with a batch of two, 33 positions, width 16 and four heads. It uses PyTorch LayerNorm, GELU, cross-entropy, AdamW and SGD, with an explicit triangular mask. Inputs and targets follow the same deterministic formula. At each of three updates the reference starts from identical weights. Optimizer state persists across updates. This isolates local errors and does not claim bitwise agreement between freely diverging training trajectories.

| Quantity | Largest absolute difference across the two optimizer cases |
|---|---:|
| Logits | 3.14e−6 |
| Second-layer attention | 6.26e−7 |
| Cross-entropy | 9.54e−7 |
| Raw parameter gradients | 2.98e−6 |
| AdamW update with independently computed gradients | 2.85e−5 |
| AdamW update with the same input gradients | 1.19e−7 |
| SGD update with independent gradients | 7.45e−9 |

**Failure investigated.** A 2e−6 absolute update tolerance initially failed for embedding row 20, column 6. The raw first-step gradient was 1.80304e−6 in PyTorch versus 1.63913e−6 in Ink. Global clipping brought this small component near the Adam denominator epsilon. Updates were −0.00164838 versus −0.00161991. Replaying identical gradients removed most of the gap. The independent comparison now bounds both the worst coordinate at 5e−5 and each tensor's update error norm at 0.2% plus 1e−6. The isolated optimizer keeps the tighter test. These tolerances are empirical for the fixture.

The C++ suite now checks **2,408 scalar central differences**, including a shared transposed projection, repeated IDs and every weight of a tiny untied decoder. Worst absolute error was 0.000203. Additional tests cover future-token perturbations, zero upper-triangle probabilities, cross-batch isolation, zero variance, extreme logits, clipping, tied and untied accumulation, schedule boundaries, cached logits, rollover samples, invalid shapes, checkpoint damage and exact resume. The accumulation test compares two microbatches with one equal-size effective batch.

### Validation and leakage

The [independent checkpoint evaluator](tests/validation.py) parses the original archive without the C++ loader, checks both fingerprints, reapplies merges, reconstructs the trained model with PyTorch scaled dot-product attention and scores every complete validation window.

| Evaluation | Targets | Mean nats/token | Perplexity |
|---|---:|---:|---:|
| Dashboard monitor | 2,016 | 3.457896 | 31.75 |
| All complete validation windows | 6,768 | 3.539742 | 34.458 |

The monitor uses 42 windows and full evaluation uses 141. The tail has 6,806 BPE tokens. After reserving the initial input, 37 targets fall outside complete windows. Exponentiating the monitor loss therefore gives a different result from full-validation perplexity. Both refer to the same contiguous suffix. There is no untouched third test set.

The split is at byte 135,452 inside a word, with no byte overlap. Merges are learned exclusively on the training prefix. A test changes just the validation bytes and checks that training IDs and merges stay fixed. A direct scan found 896 of 15,036 validation windows of length 16 bytes somewhere in the prefix, 11 of 15,020 at length 32, and zero of 14,988 at length 64. This rules out exact long duplicate spans in this file. Same-author style, reused dialogue, semantic repetition and repeated validation exposure remain sources of bias.

## 2. Scaling study

Four sequential reduced-priority runs used the bundled text, 512 BPE tokens, context 48, batch four, 400 AdamW updates, seed 42, peak LR 0.001, 25 warmup steps and cosine end at step 400. Each processed **76,800 targets** and saved every 100 updates. All used Accelerate and GCD. The [raw JSON lines](reports/scale.jsonl) contain each configuration, log, wall time, thermal status and unedited sample. [Study driver](tools/scale.py)

| Parameters | Layers × width / heads | Tied | Peak MiB | Train targets/s | End-to-end targets/s | Wall s | Full val nats | PPL |
|---:|---|:---:|---:|---:|---:|---:|---:|---:|
| 1,123,072 | 5 × 128 / 4 | No | 65.3 | 35,291 | 29,972 | 2.56 | 4.338 | 76.56 |
| 1,057,536 | 5 × 128 / 4 | Yes | 60.0 | 36,175 | 30,482 | 2.52 | 4.679 | 107.68 |
| 4,868,608 | 6 × 256 / 8 | Yes | 217.0 | 10,947 | 9,731 | 7.89 | 4.308 | 74.26 |
| 10,020,480 | 8 × 320 / 8 | Yes | 395.9 | 5,967 | 5,356 | 14.34 | 4.299 | 73.65 |

Training-only rates use the harmonic mean of equal-length report intervals. External wall time covers launching the trainer through its exit, including BPE, monitoring, serialization and saves. It excludes separate evaluation, sample generation, cooling pauses and subsequent inspection. RSS comes from the trainer process high-water mark. It is not a whole-system unified memory reading. macOS reported no thermal or performance warning before or after the trials. No temperature sensor, energy reading or sustained throttling measurement was collected.

**Interpretation.** The tied 1M run removes 65,536 parameters. The input table uses a different initialization scale and decay policy than a standalone output matrix, so this comparison bundles those changes. The small memory reduction came with worse validation. Tying remains opt-in. The 5M and 10M results differ by only 0.008 nats, uninformative with a single seed. The original run processed 7.5 times as many training targets and used different optimization settings. This is a capacity and throughput study, not an accuracy leaderboard.

**Generation quality.** For the same prompt, “Alice was beginning to”, 80-token samples at temperature 0.8, top-k 30 and seed 42 were fragmentary across all four runs. The untied control continued “thist to bishow st”, the tied 1M continued “to frort a bant”, the 5M “a con se, ban” and the 10M “a musetion to was play arome”. The best loss did not yield sustained grammatical prose. No human panel, multi-seed quality test or open-domain evaluation was performed.

## 3. Performance decisions

[Microbenchmark output](reports/micro.txt) · [Harness](tools/micro.cpp)

* **Decode cache.** From a two-token prefix, 60 timed completions of 40 new tokens improved from 13,759 to 53,125 generated tokens/s, about 3.86×. At 96 new tokens the rates were 8,407 and 11,327, about 1.35×. Timings include prefill and sampling with an already loaded model. After position 48, resetting absolute positions forces a full window rebuild. A rolling cache that silently changes the model's outputs was rejected.
* **BPE.** For 1 MiB of repeated Alice text, the original scan took 58.6 ms versus 68.7 ms for the ranked queue at vocabulary 512. At 1,024 it took 116.2 ms versus 93.0 ms. Both emitted identical IDs in each comparison. The engine uses the scan through 256 learned merges. The threshold is a heuristic based on two shapes. Fitting still rescans the training sample, now capped at 256 KiB. A prefix sample can underrepresent later topics.
* **Operator profile.** At width 320 the measured forward feed-forward branch took 0.441 ms per block, compared with 0.101 for attention, 0.064 for QKV and 0.077 for one norm. These are isolated medians over five sets of 20 calls. Whole-model AdamW took 10.81 ms in isolation. In the actual tied 10M training log, forward, backward and optimizer averaged 8.96, 12.11 and 11.09 ms. Optimizer work alone took about a third of the update. Further work should measure memory traffic and fused optimizer kernels before optimizing attention alone.
* **CPU and Metal.** The original benchmark compares a handwritten 16×16 FP32 Metal kernel on shared buffers with SGEMM. The audit reproduced zero maximum absolute error on the four test inputs. The 192×64×512 product took 11.49 µs on CPU, 385.49 µs in a synchronous GPU dispatch or 123.22 µs per product when grouped by 16. CPU won all tested shapes. Neither this kernel nor the slower explicit NEON loop became the default. A fused GPU-resident graph, tuned Metal libraries and training-specific large GPU shapes remain unmeasured.
* **Memory.** The revised archive reserves storage before appending arrays. The updated replay reported 17.88 MiB peak RSS versus 29.91 MiB in the baseline rerun. Allocator history and OS behavior vary. This is an observation from separate runs, not an attribution of the entire difference to that change.

## 4. Integrity, concurrency and lab behavior

[Address and undefined behavior results](reports/sanitize.txt) · [ThreadSanitizer results](reports/tsan.txt) · [Integration tests](tests/integration.py)

The numerical suite passed all three sanitizer checks. They cover the exercised C++ paths. The tests do not establish memory safety for arbitrary files, unsanitized system libraries or every schedule. Checkpoint corruption and truncation fail closed. The v2 reader additionally rejects invalid diagnostics and negative second moments. A writer lock plus atomic replacement protects normal readers. Saving to the same path is not power-loss durable, and checksum verification is not authentication.

The original UI coupled a single path to the last available model. Missing data could lead to accidental continuation of the wrong experiment. The server now tracks named run IDs and rejects stale actions. Only one local training or benchmark job can run per server. During preparation, controls wait for the first saved checkpoint. Named runs retain the data digest, settings, logs and invocation history. The replay tool reads known flags and actual final step, never executes a serialized shell command, and compared a browser-created 500-step run byte-for-byte on weights and moments.

HTTP tests cover invalid configurations, a custom dataset, stop and resume, attempted concurrent writes, read-only snapshots, comparison, token rankings, profiling and invalid origin rejection. Manual browser checks (in the Ardia browser) exercised experiment creation, changing the predicted token position, snapshot and comparison, the CPU profile, switching to the actual 10M checkpoint and responsive geometry at 320, 390, 768 and desktop widths. Physical touch and screen-reader testing remain open.

## 5. Remaining risks and next measurements

1. **Generalization.** Evaluate multiple seeds on independently sourced training and test books. Fix a token budget, optimizer policy and evaluation suite before comparing sizes. Do not use the current monitor for independent model selection claims.
2. **Scale.** Replace prefix sampling with a representative training-only sample and stream encoded shards if corpora exceed the current cap. Benchmark gradient and optimizer memory traffic. Inspection and inference still load the full optimizer state.
3. **Reliability.** The server is for trusted local use. It has shared selection across tabs, no authentication, no remote deployment controls and no multi-user isolation. Reports are checkpoint snapshots. Very frequent reporting can dominate runtime and disk writes. Use dedicated run folders.
4. **Portability.** CI is configured for Linux and macOS. Exact replay of the saved example is checked on this M5 and on GitHub's macOS arm64 runners. Replay across other CPUs, compilers and BLAS builds remains unverified, so `make reproduce` reports but does not enforce it there.
