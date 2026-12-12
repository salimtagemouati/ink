# Experiment guide

## First run

From the repository root, run `make && make serve`. Open [the lab](http://127.0.0.1:8791). Working copy reads the bundled checkpoint until the first continuation, which creates `run.ink`. Bundled baseline is always read-only in the UI. To open a preexisting custom checkpoint with its original dataset, run

```sh
python3 web/server.py --model my.ink --data corpus.txt --runs private-runs --port 8790
```

Choose **New experiment** and enter a fresh name using ASCII letters, digits, dash or underscore. The defaults are a useful first experiment. A custom UTF-8 file must contain at least 256 characters and fit within 4 MiB. Use several KiB of varied text or more so that each split remains longer than one full window after merging. Preparation can take longer than the first few updates.

For each named run the lab stores `model.ink`, `manifest.json`, the local dataset copy, `events.jsonl` and `train.log` under `runs/<name>/`. Scale experiments reuse the repository corpus. A failed run can leave its directory and data in place for investigation. Use a new name when retrying. The server never deletes experiments. Snapshot creates a separate read-only checkpoint without copying the underlying dataset. It occupies about as much disk space as the original checkpoint.

**Stop & save** requests an interrupt. Wait until the UI reports an idle CPU before continuing or switching models. A stop during data preparation can take until the first completed update. **Continue training** adds the chosen number of optimizer updates. Closing a browser tab does not cancel a running job. Stop the local server with Control-C.

**Export JSON** returns a named run's creation settings, dataset digest, recorded invocations and observed step. The working copy and baseline export inspection metadata. A snapshot exports its source and step. The JSON alone does not contain the training bytes or learned weights.

To replay a named experiment, replace `trial` with the run name and supply a new checkpoint path. The script validates the corpus digest and takes the target step from the saved checkpoint, including for an early stop. It never evaluates commands contained in the manifest.

```sh
python3 tools/replay.py runs/trial repeated.ink
```

Keep the same engine, machine and backend when exact comparisons matter. The script compares the final weights and both optimizer moments. Different reporting intervals, timing fields or operating systems can produce different archive bytes.

## CLI controls

```sh
bin/ink train --model custom.ink --data corpus.txt --width 128 --layers 5 \
  --heads 4 --context 48 --batch 2 --accum 2 --vocab 512 --tied 1 \
  --optimizer adamw --lr 0.001 --warmup 25 --cosine 400 --steps 400 --every 100
bin/ink eval --model custom.ink --data corpus.txt
bin/ink generate --model custom.ink --prompt 'Once upon' --tokens 48 --temp 0.8 --top-k 30 --seed 42
bin/ink probe --model custom.ink --prompt 'Once upon' --tokens 0 --layer 0 --head 1
```

| Option | Default | Meaning |
|---|---:|---|
| `--steps`, `--every` | 1000, 25 | Additional optimizer updates and absolute reporting interval |
| `--vocab` | 512 | BPE target including 256 base bytes, up to 4096. Early stop is possible |
| `--width`, `--heads`, `--layers` | 64, 4, 2 | Width must be divisible by heads. CLI maxima 512, 32, 12 |
| `--batch`, `--context`, `--accum` | 4, 48, 1 | Targets per update are the product of all three. Maxima 64, 256, 64 |
| `--optimizer`, `--lr` | adamw, 0.002 | AdamW or plain SGD. Peak or fixed learning rate |
| `--decay`, `--clip` | 0.01, 1 | Projection weight decay and global pre-update norm cap |
| `--warmup`, `--cosine` | 0, 0 | Zero disables each. A nonzero cosine end must exceed warmup |
| `--tied` | 0 | Share input embeddings and output weights with 1 |
| `--backend` | auto | Apple Accelerate, or portable elsewhere. Specify portable, neon or blas when supported |
| `--parallel` | 1 for training | Grand Central Dispatch attention on macOS. Set 0 for serial |
| `--seed` | 42 | Initialization or sampling seed. Resume restores the minibatch RNG |
| `--cache` | 1 | Use 0 to decode with full recomputation |
| `--temp`, `--top-k` | 0.8, 30 | Temperature 0 is greedy. Top-k 0 allows the whole vocabulary |

Training flags are stored with the checkpoint. Resume accepts data, model, step count, reporting interval and runtime backend flags. Runtime backend choices are external to the saved model. CLI corpus files are limited to 64 MiB. The browser offers a smaller range of architectures for local use. Run `make clean` to remove build products only.

## Read the measurements

The chart's initial training point is a fixed evaluation. Later points average the preceding interval of minibatch losses before each update. The validation curve evaluates the same prefix after each interval. Both use nats per BPE token. Hover or use arrows to see corresponding diagnostics. Missing v1 timing and activation fields display as dashes. The gradient norm is pre-clip across all microbatches in the final update. RMS is over the residual stream just before the last LayerNorm on the final microbatch. The update times are cumulative means for this invocation. Peak memory is the trainer process high-water mark observed at that report.

`inspect` emits architecture, corpus and tokenizer identifiers and an array of history rows in this order

```text
step, train_nats, monitor_nats, train_targets_s, preclip_norm, residual_rms,
learning_rate, forward_ms, backward_ms, update_ms, peak_rss_mib
```

Compare only after checking corpus, merge order, context, encoding boundaries and update budgets. The monitor scores at most 2,048 targets, rounded down to full windows. `eval` uses every complete validation window. Perplexity equals exp(mean loss). Other tokenizers change the unit of measurement.

The prompt inspector uses the most recent context window. Each row of attention is a query. The upper triangle is masked. Color uses the square root of probability. The token inspector displays the eight highest unfiltered probabilities at temperature one, so they need not sum to one. Dots mark spaces. A token may split a UTF-8 character. The CLI probe encodes bytes in hex and the browser uses replacement characters for undecodable pieces. The probe's step can lag a live run. Generate again for updated weights. The CLI uses zero-based heads and layers, and the UI uses one-based labels.

## Reproduce the scaling study

```sh
make
python3 tools/scale.py --prefix repeat > repeat.jsonl
```

Give each invocation a unique prefix. The four jobs run sequentially under reduced scheduling priority, pause four seconds between trials and have a 90-second timeout per trainer. The script checks macOS thermal status before each run. On a warm or battery-limited machine, skip the study or stop it early. The process snapshot is not continuous thermal monitoring.
