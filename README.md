# grad.cpp

[![CI](https://github.com/liamford1/grad.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/liamford1/grad.cpp/actions/workflows/ci.yml)

A from-scratch autograd engine and the GPT-style language models it trains, implemented in C++20: tensors, reverse-mode automatic differentiation with hand-derived backward passes, multi-head attention, AdamW, and a byte-level BPE tokenizer, with no ML frameworks. The only external dependency is a BLAS library (Apple Accelerate on macOS, OpenBLAS on Linux) for fast matrix multiplication.

The largest model trained with it so far is a **70M-parameter GPT trained from scratch on TinyStories**: 40,000 optimizer steps, 328M tokens and 37 hours on a single M3 Pro laptop. It reaches a held-out loss of 1.693 (perplexity 5.44). Here is a sample from it, at temperature 0.8, the first draw, unedited:

> **Once upon a time, there was a little dragon who** wanted to meet someone else. He flew around and saw an old lady. She smiled at the dragon, and said, "Hello! My name is Frank." The big queen thought this sounded like fun, so she asked Frank if he would join her for some fun. Then, they became best friends. They went on adventures together, learning to be as friendly with one another.

Every gradient that trained it was derived and implemented by hand. A second 70M run with the Llama-style block, on the same budget, [beat it by 0.046 nats](docs/runs/2026-09-tinystories-modern-ab/README.md) (held-out loss 1.647); its weights are the [`tinystories-70m-llama` release](https://github.com/liamford1/grad.cpp/releases/tag/tinystories-70m-llama). A third run, the same Llama block on the lossless tokenizer v2 and trained on the Apple GPU in [12 hours instead of 35](docs/runs/2026-09-tinystories-v2-metal/README.md), writes stories with real paragraph breaks; its weights are the [`tinystories-70m-llama-v2` release](https://github.com/liamford1/grad.cpp/releases/tag/tinystories-70m-llama-v2). The [run report](docs/runs/2026-09-tinystories-70m/README.md) has the full configuration, loss curves, a checkpoint evaluation, more samples, and an audit finding: the trainer's in-loop validation read 0.25 nats optimistic, and that has since been fixed. The weights are published as a [GitHub Release](https://github.com/liamford1/grad.cpp/releases/tag/tinystories-70m); after building, two downloads and `./build/grad chat grad-tinystories-70m.bin data/tinystories.txt` let you talk to it.

![70M TinyStories training run](docs/runs/2026-09-tinystories-70m/loss.svg)

## What's inside

- **Tensor library** (`tensor.h/cpp`): 2D/3D float tensors with BLAS-backed matmul, broadcasting, and numerically stable softmax/log-softmax
- **Reverse-mode autograd** (`variable.h/cpp`): dynamic computation graph with hand-derived backward passes for every op, validated against numerical gradients
- **Transformer components**: multi-head self-attention with causal masking, pre-LayerNorm residual blocks, GELU feed-forward, learned positional embeddings, and weight tying between the token embedding and the output projection
- **Tokenizers**: OpenAI's official tiktoken encodings — `cl100k_base` (GPT-4, 100,277 ids) and `o200k_base` (GPT-4o, 200,019 ids) — loaded from the `.tiktoken` vocabularies and byte-for-byte compatible with tiktoken, special tokens and all; checkpoints record which encoding they belong to. The original v1/v2 tokenizers were removed: this build does not train a tokenizer from the corpus.
- **Training stack**: AdamW (decoupled weight decay, matrices only) with linear warmup + cosine LR decay, gradient accumulation, gradient clipping, seeded dropout (each mask is a pure function of seed, stream and position, so it does not depend on thread scheduling), a memory-mapped data pipeline for multi-GB corpora, resumable validated checkpoints written atomically, per-step metrics, and held-out validation during training
- **Text generation and evaluation**: KV-cached incremental decoding (`inference.h`), greedy or sampled with temperature, top-k, top-p, and a repetition penalty; `grad eval` scores a checkpoint on sampled or full held-out data
- **Tooling**: a live terminal training dashboard (`grad watch`), a self-resuming training supervisor, a benchmark harness with repeated trials and JSON provenance, and a PyTorch baseline for head-to-head comparisons

About 9,900 lines of implementation and 2,800 lines of tests.

## Trained models

> **Note:** this build keeps only the two tiktoken encodings. The historical runs below were trained with the removed v1/v2 tokenizers, so their checkpoints need the earlier tokenizer code to load. They are kept as the project's performance and architecture history.

| | Tiny Shakespeare | TinyStories: GPT-2 block | TinyStories: Llama block | **TinyStories: Llama block, v2, GPU** |
|---|---|---|---|---|
| Preset | `small` | `medium` | `modern` | `modern` |
| Parameters | ~22M | 69.8M | 69.0M | 69.0M |
| Shape | d512 × 6 layers × 8 heads, FFN 2048 | d768 × 8 layers × 12 heads, GELU FFN 3072 | d768 × 8 layers × 12 heads, SwiGLU FFN 2048 | same as Llama block |
| Norm / positions | LayerNorm / learned | LayerNorm / learned | RMSNorm / RoPE | RMSNorm / RoPE |
| Tokenizer | v1, 5,000 tokens | v1, 16,000 tokens | v1, 16,000 tokens | **v2 (lossless), 16,000 tokens** |
| Context at training time | 96 tokens | 256 tokens | 256 tokens | 256 tokens |
| Batch | 8 sequences | 8 × 4 accumulation = 32 sequences | same | same |
| Optimizer | AdamW, lr 3e-4, 500 warmup, dropout 0.1 | AdamW, lr 3e-4, 1,000 warmup, no dropout | same | same |
| Trained on | CPU | CPU, 37.1 h | CPU, 35.0 h | **Apple GPU, 12.1 h** |
| Held-out bits/byte | n/a | 0.4852 | **0.4720** | 0.4777 |
| Held-out loss (per token) | n/a | 1.693 | 1.647 | 1.383 (v2 tokens; not comparable) |
| Report | | [report](docs/runs/2026-09-tinystories-70m/README.md) | [A/B report](docs/runs/2026-09-tinystories-modern-ab/README.md) | [report](docs/runs/2026-09-tinystories-v2-metal/README.md) |

The two v1 TinyStories models are a controlled A/B: same data, tokenizer, optimizer, schedule and 40,000-step budget, differing only in the block. The Llama-style block (RMSNorm, rotary positions, bias-free SwiGLU) wins by 0.046 nats on held-out data with 0.8M fewer parameters, and reaches the GPT-2 block's final training loss about 9,800 steps early. The v2 model is the same Llama block on the lossless tokenizer, trained on the GPU in a third of the time. It models every newline, which v1 drops, and it reads 17% less text at the same token budget. So its 0.006 bits-per-byte gap to the v1 Llama model is not a like-for-like difference. Its samples are the first with paragraph structure. All models tie the token embedding and the output projection.

## Build and run

Requires CMake ≥ 3.16 and a C++20 compiler (GCC 11+, Clang 14+, or Xcode 15+). On Linux, install OpenBLAS first (`sudo apt-get install libopenblas-dev`); macOS uses the built-in Accelerate framework.

```bash
cmake -S . -B build -DBUILD_TESTS=ON
cmake --build build -j
```

Common commands:

```bash
# Quick end-to-end smoke test: trains a tiny model for 50 steps (~1 min)
./build/grad train-fast

# Or use the interactive menu: pick options, it runs the commands for you
./grad.sh

# One command: prepare, train, then sample (the old train_and_run.sh pipeline)
./build/grad all                                    # fast; cl100k (GPT-4) by default
./build/grad all data/tinystories.txt medium --tokenizer o200k
./build/grad all --resume                           # continue from the latest save
./build/grad all --fresh --preset small             # ignore saved state, start over
./build/grad all --chat                             # open the REPL after sampling

# Full training run on Tiny Shakespeare (produces runs/shakespeare_cl100k_final.bin)
./build/grad train

# Sample from a trained checkpoint (vocab is read from the checkpoint)
./build/grad generate runs/shakespeare_cl100k_final.bin "ROMEO:"
./build/grad generate runs/shakespeare_cl100k_final.bin "ROMEO:" --temperature 0.6 --top-k 40 --max-tokens 300

# Score a checkpoint on 500 sampled batches of held-out and training windows
./build/grad eval runs/tinystories_cl100k_best.bin data/tinystories.txt 256 500
./build/grad eval runs/tinystories_cl100k_best.bin data/tinystories.txt --batches 500   # same, by name

# Interactive REPL: type a prompt, watch it stream a continuation
./build/grad chat runs/shakespeare_cl100k_final.bin

# Reproduce the benchmark with repeated trials and a machine-readable record
./build/grad bench --steps 20 --trials 5 --json grad-benchmark.json

# Pre-tokenize a corpus for fast, memory-mapped training (see below)
./build/grad prepare my_corpus.txt --tokenizer cl100k   # GPT-4 vocabulary
./build/grad prepare my_corpus.txt --tokenizer o200k    # GPT-4o vocabulary

# List the model/training presets (--json for tools)
./build/grad presets
```

Generated artifacts — tokenizer caches, `.bin` token files, checkpoints, metrics and resume state — go under `runs/`, which is created on demand; set `GRAD_OUT_DIR=/some/path` to put them elsewhere. Each corpus gets the same stem, so `data/shakespeare.txt` produces `runs/shakespeare.cl100k.100277.{train,val}.bin`, `runs/shakespeare_cl100k_final.bin`, and so on. `generate`, `chat` and `eval` take a checkpoint path, so files moved elsewhere still load.

`./build/grad --help` lists the commands, and `./build/grad <command> --help` shows a command's arguments, options, and defaults. Optional arguments can also be given by name (`--corpus`, `--seq`, ...), so a later one can be set without spelling out those before it. `generate` and `chat` take the decoding settings as flags: `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`, `--max-tokens`, and `--greedy`. Every command that tokenizes takes `--tokenizer cl100k|o200k` (see [Tokenizers](#tokenizers)).

The first `prepare` loads the official vocabulary and caches it (`runs/shakespeare.cl100k.tok`); later runs reuse it. Checkpoints are plain binary dumps of the weights plus hyperparameters and the tokenizer's fingerprint, so `generate` can reconstruct the model from the file alone and pick the matching encoding. Fetch the vocabularies once with `tools/fetch_tiktoken_vocab.sh`.

The build also produces an installable `grad::core` CMake target:

```bash
cmake --install build --prefix ./dist
```

Downstream CMake projects can use `find_package(grad CONFIG REQUIRED)` and link `grad::core` after adding `dist` to `CMAKE_PREFIX_PATH`. Headers install under `dist/include/grad/` (`#include "grad/transformer/gpt_model.h"`) and everything is in `namespace grad` (`grad::GPTModel`, `grad::training::Trainer`); [tests/package](tests/package/main.cpp) is a minimal consumer.

Runtime switches are environment variables:

| Variable | Effect |
|---|---|
| `GRAD_THREADS=N` | Thread pool size (default: all hardware threads) |
| `GRAD_METAL=0` | Keep every matmul on the CPU |
| `GRAD_METAL_THRESHOLD=N` | Minimum FLOPs (2·M·N·K) for a matmul to go to the Metal GPU (default 10 GFLOPs) |
| `GRAD_METAL_FP16=1` | fp16 GPU operands with fp32 accumulation (off by default, BENCHMARKS.md #11) |
| `GRAD_METAL_CHECK=1` | Debugging: wait for the GPU after every op and stop at the first non-finite value, naming the op, step and index (`GRAD_METAL_CHECK_FROM=N` starts at step N, `GRAD_METAL_CHECK_DUMP=DIR` writes the op's tensors; see `op_check.h`) |

They were named `TRANSFORMER_*` before; the old names are still read when the new one is unset.

Release builds are tuned for the build machine with `-march=native` (that is how every number in [BENCHMARKS.md](BENCHMARKS.md) was measured). For a binary you intend to run on another CPU, configure with `-DGRAD_NATIVE_ARCH=OFF`.

### Background training in Docker

The repository has a two-stage `Dockerfile` and a `docker-compose.yml` for a long run that survives crashes and reboots. The image builds with `-DGRAD_NATIVE_ARCH=OFF` (portable), and the compose service bind-mounts `data/` and `runs/`, runs as your host UID, resumes from `runs/<prefix>_resume_state.bin` automatically, and has `restart: unless-stopped`. Once `<prefix>_final.bin` exists it idles instead of starting over, so a completed run is not overwritten.

```bash
mkdir -p runs
docker compose up -d --build

docker compose logs -f            # follow training
docker compose ps                 # running, or up and idling when done
docker compose down               # stop (SIGTERM gets time to save resume state)
```

The defaults are preset `small`, `cl100k`, and `GRAD_CORPUS=auto`: every `.txt` file under `data/` is collected in sorted order. One file is used as-is (so a single `data/shakespeare.txt` keeps the same run lineage); several are concatenated into `runs/corpus-<hash>.txt`, where the hash covers the file list, sizes and mtimes. Adding, removing or editing a file therefore starts a new run instead of reusing tokenized data from a different corpus. To use one file only, set `GRAD_CORPUS` to its path. Override the rest with environment variables (a `docker-compose.override.yml` or the shell):

```bash
GRAD_PRESET=medium GRAD_STEPS=12000 docker compose up -d
```

With `GRAD_CORPUS=auto`, drop as many `.txt` files as you want into `data/` and restart the container; they are all used. (A subdirectory works too: `GRAD_CORPUS=my_corpora`.) Sets that differ from the current run get their own `corpus-<hash>` prefix, so old checkpoints are left alone.

`GRAD_EXTRA_ARGS` passes any other `grad all` flags (`--seed 7`, `--device cpu`, ...), and `GRAD_IGNORE_DONE=1` retrains even when a final checkpoint already exists. `GRAD_UID`/`GRAD_GID` select the runtime user (default 1000:1000). Fetch non-Shakespeare corpora before starting; `tools/fetch_tiktoken_vocab.sh` runs inside the container on first start and is a no-op afterwards. The restart policy needs the Docker daemon enabled at boot (`systemctl enable --now docker` on most Linux distributions).

## Training on your own corpus

Any plain-text file works. Fetch the vocabularies once, then pre-tokenize:

```bash
tools/fetch_tiktoken_vocab.sh
./build/grad prepare my_corpus.txt --tokenizer cl100k   # runs/my_corpus.cl100k.tok and
                                                        # runs/my_corpus.cl100k.100277.{train,val}.bin
./build/grad train my_corpus.txt --tokenizer cl100k     # memory-maps the .bin files
```

`prepare` loads the fixed OpenAI vocabulary (nothing is trained from the corpus) and writes the encoded tokens as binary files (TOK2/uint32 ids, because 100k+ does not fit in 16 bits; 95/5 train/val split). Training memory-maps them, so the corpus is never re-encoded and usable corpus size is bounded by disk, not RAM: the kernel pages in only the windows each batch actually touches. Without the `.bin` files, `train` falls back to encoding the corpus in memory.

Three model presets are built in (`./build/grad presets` prints every field, including the `fast` smoke-test presets):

| preset | params (cl100k) | config | intended for |
|---|---|---|---|
| `fast` | ~13M | d128 × 2L × 4H, seq 64, batch 4, vocab 100,277 | smoke test |
| `small` (default) | ~71M | d512 × 6L × 8H, seq 96, batch 8, vocab 100,277 | Tiny Shakespeare |
| `medium` | ~135M | d768 × 8L × 12H, seq 256, batch 8×4 accum, vocab 100,277 | TinyStories-scale corpora |
| `modern` | ~134M | `medium` with a Llama-style block: RMSNorm, RoPE, bias-free SwiGLU | architecture A/B against `medium` |

The parameter counts include the token embedding, which is tied to the output projection, so they grow with the encoding: `o200k` (200,019 ids) adds about 51M parameters to `small` and 77M to `medium`/`modern`. Historical runs below used the removed 5k/16k tokenizers and were correspondingly smaller.

`modern` swaps the GPT-2-style block (LayerNorm, learned positional embeddings, GELU FFN) for the recipe used by current LLMs, at the same parameter count and training budget, so a `medium` run and a `modern` run on the same corpus A/B the architecture and nothing else. Checkpoints record their architecture (format v2; older files load as GPT-2-style) and `modern` checkpoints are prefixed `<corpus>_modern_*` so both lineages coexist. Runs on `cl100k`/`o200k` add `_cl100k`/`_o200k` after the corpus name (`runs/tinystories_cl100k_best.bin`), so the two encodings never overwrite each other; `train_supervised.sh` follows the same rule and takes `GRAD_TOKENIZER=cl100k|o200k` when a corpus has both.

`num_steps` counts **optimizer steps**, not tokens. One step consumes `batch_size × grad_accum × seq_length` tokens, so the budget is:

| preset | tokens/step | steps | tokens seen |
|---|---:|---:|---:|
| `fast` / `fast-modern` | 256 | 50 | 12,800 (smoke test) |
| `small` | 768 | 8,000 | 6.1M |
| `medium` / `modern` | 8,192 | 40,000 | 327.7M |

Override the preset's step count with `--steps N` on `train`, `train-fast`, or `all`. This is the usual knob for a new corpus: start with the preset, then set steps from the token budget you want (`steps = target_tokens / tokens_per_step`). For example, 100M tokens with `medium` is about 12,200 steps:

```bash
./build/grad prepare my_corpus.txt --tokenizer cl100k
./build/grad all my_corpus.txt medium --tokenizer cl100k --steps 12200 --save-every 100
```

`prepare` reads the corpus once and holds the encoded ids in memory, so leave roughly `text size + 4 bytes/token` of RAM free on a first preparation; training itself memory-maps the `.bin` files afterwards.

`medium`'s logits matmul crosses the ~10 GFLOP threshold where the Metal GPU backend engages (BENCHMARKS.md #7). Its micro-batch size is set by memory, not compute: one micro-batch peaks at ~4GB of footprint, sized to fit a 16GB machine (BENCHMARKS.md #8–9), and gradient accumulation gives the optimizer an effective batch of 32 at that same peak. Example end-to-end:

```bash
curl -L -o data/tinystories.txt \
  "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt"
./build/grad prepare data/tinystories.txt --tokenizer cl100k
./build/grad train data/tinystories.txt medium --tokenizer cl100k  # runs/tinystories_cl100k_final.bin
./build/grad chat runs/tinystories_cl100k_final.bin data/tinystories.txt
```

That trains with OpenAI's GPT-4 encoding. The 70M runs above used the removed v1/v2 tokenizers; their published checkpoints need the earlier tokenizer code to load.

### Tokenizers

Only the two OpenAI tiktoken encodings ship with this build. `Tiktoken` loads the official `.tiktoken` vocabularies and reproduces tiktoken's `encode` byte for byte: the same pre-tokenization regex, rank-priority BPE and special-token ids. `--tokenizer cl100k` is `cl100k_base` (GPT-4 / GPT-3.5, 100,277 ids, the default) and `--tokenizer o200k` is `o200k_base` (GPT-4o, 200,019 ids). Their vocabulary sizes are fixed, so nothing is trained from the corpus and `--vocab` is ignored. Fetch the files once, then prepare or train with the flag:

```bash
tools/fetch_tiktoken_vocab.sh                 # writes data/tiktoken/*.tiktoken
./build/grad prepare data/tinystories.txt --tokenizer cl100k
./build/grad train data/tinystories.txt medium --tokenizer cl100k
```

The first prepare copies the loaded vocabulary into `<corpus>.cl100k.tok`, so later runs do not need the official file. Because these vocabularies exceed 16 bits, their token files use the `TOK2` format with 32-bit ids.

Each encoding's files have their own names, so they can coexist for one corpus. They live under `runs/` with the corpus stem: `<stem>.cl100k.tok` / `<stem>.o200k.tok`, and `<stem>.cl100k.100277.{train,val}.bin` / `<stem>.o200k.200019.{train,val}.bin`. `GRAD_OUT_DIR` overrides `runs/`. Commands pick the encoding from `--tokenizer` when given; otherwise the one the checkpoint records wins. A command that must infer an encoding for a checkpoint with no recorded fingerprint asks for `--tokenizer` explicitly. Checkpoints store the encoding's 64-bit fingerprint in a trailer that older binaries ignore, and `generate`, `chat`, `eval` and resumed or warm-started training refuse a checkpoint whose fingerprint does not match an explicitly requested encoding.

The original v1 (whitespace BPE) and v2 (byte-level BPE) tokenizers were removed: this build cannot train a tokenizer, load their caches, or read their checkpoints.

Every run logs per-step metrics to `<prefix>_metrics.csv`, and a live terminal dashboard renders them: loss curves on a braille canvas (raw + EMA), the validation track with running best, gradient-norm and step-time sparklines, progress and ETA. Open it in a second terminal while training:

```bash
./build/grad watch                      # newest run in this directory
./build/grad watch tinystories_modern   # or a specific run prefix
```

It refreshes once a second, works on finished runs too (the CSV is the run's permanent record), and `q` quits.

Long runs are interruptible: Ctrl-C saves a resume pair (`runs/<prefix>_resume_model.bin` + `runs/<prefix>_resume_state.bin`, holding weights, Adam moments, and schedule position). It is refreshed on interruption, at every eval interval, and every `--save-every N` steps, so a crash costs at most that many steps. `grad all` defaults to `--save-every 50` and, on the next run, notices the saved state and continues automatically (`--fresh` starts over):

```bash
./build/grad train data/tinystories.txt medium --save-every 50      # save every 50 steps
./build/grad train data/tinystories.txt medium resume               # continue where it stopped
./build/grad train data/tinystories.txt medium runs/tinystories_cl100k_best.bin # warm-start
./build/grad all data/tinystories.txt medium --tokenizer cl100k     # auto-resumes if state exists
```

A resumed or warm-started run reseeds the data loader (by step position and checkpoint path respectively), so it draws fresh training windows instead of replaying the batches the checkpoint already saw.

`--seed N` (default 42) drives weight initialization, window sampling, and dropout together, for repeating an experiment under a different seed; the default reproduces runs made before the flag existed. Resume such a run with the same `--seed`:

```bash
./build/grad train data/tinystories.txt medium --seed 7
./build/grad train data/tinystories.txt medium resume --seed 7
```

## Performance

Training throughput against PyTorch 2.14 on the same M3 Pro, fp32, under the repeated-trial protocol. The PyTorch side ([`benchmarks/pytorch_baseline.py`](benchmarks/pytorch_baseline.py)) builds the identical models with idiomatic fused QKV and `scaled_dot_product_attention`:

| training config | grad.cpp (CPU) | PyTorch (CPU) | PyTorch (MPS GPU) |
|---|---:|---:|---:|
| 22M · d512 L6 · seq 96 | **6,560 tok/s** | 4,370 | 9,464 |
| 70M · d768 L8 · seq 256 | **2,542 tok/s** | 2,458 | 6,794 |

On CPU, grad.cpp is 1.5× faster than PyTorch at 22M, where per-op overhead matters. At 70M they are at parity, because both spend the step in the same Accelerate GEMMs. PyTorch's GPU backend is 1.4× faster than grad.cpp's CPU mode at 22M and 2.7× faster at 70M, because it keeps the whole step on the device. grad.cpp's [Metal-resident mode](#metal-resident-execution) does the same and beats it: 14,760 vs 9,464 tok/s at 22M, 7,282 vs 6,794 at 70M. These are results for these workloads, not claims about either framework in general. Raw records and method: [BENCHMARKS.md](BENCHMARKS.md#head-to-head-pytorch-214-on-m3-pro-2026-09-25). The 22M/70M labels and their numbers were measured with the removed 5k/16k tokenizers; the same presets now carry a 100k+ vocabulary, whose embedding dominates the extra parameters.

The full optimization history, 1.2 → 7.9 steps/s across 11 measured rounds including null results, is in [BENCHMARKS.md](BENCHMARKS.md). Current benchmark commands run repeated trials, report the median, identify dirty builds, record the compiler/system/backend, and optionally write JSON.

## Metal-resident execution

`--device metal` (or `GRAD_DEVICE=metal`) runs the whole training step, forward, backward, gradient clipping and AdamW, on the Apple GPU:

```bash
./build/grad train data/shakespeare.txt small --device metal
./build/grad bench --device metal --json grad-metal.json
./build/grad eval ckpt.bin data/tinystories.txt --device metal
```

**Status: measured, and faster than PyTorch's GPU backend at every size tested** (M3 Pro, fp32; [BENCHMARKS.md](BENCHMARKS.md#metal-resident-mode-2026-09-27-m3-pro)):

| training config | grad.cpp CPU | grad.cpp Metal | PyTorch MPS |
|---|---:|---:|---:|
| 22M | 6,380 tok/s | **14,760 tok/s** | 9,464 |
| 70M GPT-2 block | 2,542 | **7,282** | 6,794 |
| 69M Llama block | 2,602 | **7,509** | 6,008 |

Metal and CPU training losses agree to the log's 6 significant digits at 70M from the same seed. The price is memory: a flat 5.1GB at 70M against the CPU mode's 1.3 to 3.1GB. The default device is still the CPU, including its large-matmul GPU offload.

**How it works.** Unified memory means tensors never move: in Metal mode their storage is shared `MTLBuffer`s, and each op encodes its kernel into one command stream instead of running on the calling thread. The CPU encodes a whole step while the GPU executes it, and waits only when it reads a result: once per optimizer step in `grad train` (the losses and gradient norm, read together after AdamW is encoded), never inside a `grad bench` trial. Reads are safe by construction: a tensor handed to the GPU makes its CPU accessors wait for queued work first, and one never handed to the GPU never waits. GEMMs run on MPS; attention's per-head products, norms, softmax, the fused cross-entropy, embeddings, RoPE, dropout, AdamW and the gradient norm are kernels in [`metal_kernels.metal`](src/transformer/metal_kernels.metal), compiled at startup, so building needs no Metal toolchain.

**What stays on the CPU:** data loading, token-id validation, KV-cached generation (single-token decoding is latency-bound; it reads the GPU-trained weights directly), and checkpoint I/O. Checkpoints are the same files in both modes.

**Numerics.** Everything is fp32, and the kernels use Metal's precise math functions: the fast ones, Metal's default even in safe math mode, break at large arguments (fast `tanh` is NaN above 44.4), which a 22M GELU model reached after 2,558 steps ([design note](docs/design/metal-resident.md#known-failure-found-by-soak-and-its-fix)). Dropout masks are bitwise identical to the CPU's, the same function of (seed, stream, position). Results are not bitwise equal to the CPU's, because reductions sum in a different order, but they are deterministic: the same run twice gives the same bits. On the test models, CPU and Metal training losses agree within 2e-6 per micro-batch over 8 steps; over a full 8,000-step 22M run with dropout they drift apart as rounding noise does and end at the same loss (val 4.5613 on Metal, 4.5621 on the CPU). `benchmarks/metal_soak.sh` runs that comparison for any preset.

**Requirements and knobs.** An Apple GPU of family 7 or later (M1 onward). Select the device before building tensors, as the CLI does; Metal-mode tensors stay readable from CPU code. `GRAD_METAL_COMMIT` (dispatches per command buffer, default 32) and `GRAD_METAL_MAX_IN_FLIGHT` (command buffers the CPU may run ahead, default 16, which bounds the memory held by frees awaiting the GPU) are tuning knobs for the measurements.

## Tests

```bash
ctest --test-dir build --output-on-failure
```

The test suite checks the parts that are easiest to get silently wrong. Every check counts failures and fails the process; nothing only prints.

- **Gradient checking**: analytical gradients from the autograd engine compared against central-difference numerical gradients, for individual ops through full attention blocks and the whole model, including attention with dropout active
- **Architecture behaviors**: attention bias, weight tying, dropout statistics and mask independence across threads
- **Integration checks**: tiny-sequence overfitting, parity between full-sequence and KV-cached inference for both architectures, the data loader, and rejection of truncated or corrupt checkpoints, token files and tokenizer caches
- **Tokenizers**: tiktoken parity for both encodings over random bytes, invalid UTF-8, whitespace runs and special tokens; the pre-tokenizer patterns and special-token handling; rejection of every truncation of a tokenizer file; the native cache round trip
- **Packaging**: CI builds a small consumer project against the installed `grad::core` CMake package
- **Metal-resident mode**: every GPU kernel against the CPU implementation (dropout masks bit for bit), the stream's waiting and deferred-reuse rules, gradient checks through GPU ops, KV-cached decoding against the GPU forward, and tiny GPT-2 and modern models trained on both devices from one seed: losses agree, a second Metal run is bitwise identical, and a Metal step waits for the GPU once; activations through their saturation range, where a fast-math `tanh` once produced NaN; and a soak script for long runs on both devices (`benchmarks/metal_soak.sh`)
- **Hardware-aware results**: Metal tests are reported as skipped, not passed, when no Metal device is exposed

CI builds with warnings as errors (`-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast`, and Clang's stricter `-Wshadow-all`) on macOS and Linux, runs the suite, a training smoke test and the package consumer, and runs the suite again under AddressSanitizer and UndefinedBehaviorSanitizer. A `lint` job checks formatting and runs clang-tidy (see Development).

## Development

**Build types.** The default is `Release` (`-O3`, tuned with `-march=native`; pass `-DGRAD_NATIVE_ARCH=OFF` for a binary you intend to copy to another machine). `-DCMAKE_BUILD_TYPE=Debug` builds `-O0 -g`, and `RelWithDebInfo` is what the sanitizer build uses.

**Warnings.** Every target builds with `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast` (`-Wshadow-all` under Clang). `-DGRAD_WARNINGS_AS_ERRORS=ON` adds `-Werror`, as CI does; use it locally before sending a change.

**Tests.** `ctest --test-dir build --output-on-failure` runs everything; `-L unit` or `-L integration` selects one group.

**Sanitizers.** The CI sanitizer job, reproduced locally (Linux or macOS):

```bash
cmake -S . -B build-sanitize -DBUILD_TESTS=ON -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
cmake --build build-sanitize -j
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 \
      ctest --test-dir build-sanitize --output-on-failure
```

(Apple clang does not support LeakSanitizer; drop `detect_leaks=1` on macOS.)

**Formatting and static analysis.** `.clang-format` and `.clang-tidy` hold the configuration, and `tools/lint.sh` runs them the way CI's `lint` job does. The versions are pinned because other releases format and diagnose differently:

```bash
pip install clang-format==19.1.7 clang-tidy==19.1.0   # into a venv is fine

tools/lint.sh format          # check; `format --fix` rewrites in place
cmake -S . -B build -DBUILD_TESTS=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
tools/lint.sh tidy build      # clang-tidy over every C++ translation unit the build compiles
```

On Linux, configure that build with `CC=clang CXX=clang++`: the GCC flags (`-flto=auto`, `-ffat-lto-objects`) are not Clang's, and clang-tidy reads them from the compilation database.

Set `CLANG_FORMAT` / `CLANG_TIDY` to use binaries that are not on `PATH`, and `JOBS` to change the parallelism (default 4). On macOS, `TIDY_OBJCXX=1` also analyzes the Metal backend. `.clang-tidy` lists each disabled check with its reason; a deliberate exception in code carries a `NOLINT` naming the one check, with the reason beside it. The tree was reformatted in one commit, listed in `.git-blame-ignore-revs`; run `git config blame.ignoreRevsFile .git-blame-ignore-revs` once so `git blame` skips it.

## Design notes

- **Explicitness over abstraction.** Every forward and backward pass is readable C++, with no expression templates and no code generation. The autograd graph is a DAG of `Variable` nodes holding closures for their backward functions; `backward()` topologically sorts and walks it.
- **Numerics matter.** Softmax and log-softmax use the max-subtraction trick; the loss path computes log-softmax + NLL rather than softmax + log; gradient checks catch regressions.
- **Performance where it counts.** Profiling showed matmul dominating, so it delegates to BLAS (`blas_wrapper.h`); everything else stays simple.
- **The training loop is honest.** Loss decreases because the math is right, not because a framework fixed it. The 70M run above took 37 hours on an M3 Pro, and its complete per-step record is [committed](docs/runs/2026-09-tinystories-70m/metrics.csv).

## Repository layout

```
include/grad/, src/   grad::core (headers install to <prefix>/include/grad/)
  transformer/   tensor, variable (autograd), attention, layer_norm,
                 feedforward, embeddings, transformer_block, gpt_model,
                 optimizer, inference (KV cache), text_gen, device selection,
                 Metal backend (stream, allocator, kernels, graph dispatch)
  tokenizer/     tiktoken encodings (cl100k_base, o200k_base) and their cache format
  data/          datasets, memory-mapped token files, batching dataloader
  training/      trainer (loop, evaluation, checkpointing, resume)
  utils/         metrics log, terminal dashboard, training helpers
include/cli/, src/cli/, src/main.cpp   the grad executable (not installed)
tests/
  unit/          gradient checks and component tests
  integration/   end-to-end sanity and file-format tests
  package/       consumer project for the installed CMake package
benchmarks/      PyTorch baseline for head-to-head comparisons
docs/runs/       run reports with their full metrics
docs/design/     design notes (Metal-resident execution)
tools/           plot_run.py (metrics CSV to SVG), lint.sh (clang-format, clang-tidy),
                 gen_unicode_tables.py (the pre-tokenizer's Unicode classes)
train_supervised.sh, training_health.sh   self-resuming run supervisor + health monitor
Dockerfile, docker-compose.yml   long-running training container (restart + resume)
data/            Tiny Shakespeare corpus (~1.1MB)
```

## Limitations and roadmap

- **The historical 70M checkpoints use the removed v1/v2 tokenizers**, which drop whitespace structure or use a different vocabulary; those files need the earlier tokenizer code to load. New runs use `cl100k` (default) or `o200k`.
- **Metal-resident mode trades memory for speed and is not yet profiled per kernel.** It holds a flat 5.1GB at 70M (its buffer pool keeps its high-water mark). The next optimization targets are attention (a simple tiled GEMM with full S×S scores) and the per-parameter AdamW dispatches, pending an Xcode Metal capture. A CUDA port was attempted earlier and rolled back (see git history).
- **The `Tensor` type special-cases 2D and 3D** instead of carrying a general shape and strides, and evaluation still builds an autograd graph that it immediately discards (no no-grad mode yet).
- Scope: this is a training and inference stack built to be read and measured, not a production serving engine.

## License

MIT
