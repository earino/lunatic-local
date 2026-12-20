# Recipe: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) on Apple Silicon (`>= 96 GiB` UMA)

Run **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, `95.2B` total / `6.7B` active)** directly from Mistral's native consolidated checkpoint (`consolidated-00001..00004.safetensors` + `params.json` + `tekken.json`, zero conversion step) on **Apple Silicon (`>= 96 GiB` unified memory, Metal 4 / Metal 3)** using MXFP4 routed experts, MXFP8 dense projections, `fp8_ds_mla` sparse KV cache, built-in depth-3 MTP speculative decoding, and Metal 4 `RecordedCmd` graph replay.

---

## 1. Build `lunatic-local` for Apple Silicon Metal

Requires Xcode / Command Line Tools targeting macOS 15+:

```bash
DEVELOPER_DIR=/Library/Developer/CommandLineTools MACOSX_DEPLOYMENT_TARGET=15.0 \
  cargo build --release --locked --features metal \
  -p lunatic-local --bin lunatic-local --bin perf_nemochonk
```

---

## 2. Download Checkpoint (`~58.9 GiB`)

Ensure the checkpoint directory contains Mistral's 7 consolidated files:

```text
NemoChonk-Nano-95B-A7B-Preview/
├── consolidated-00001-of-00004.safetensors
├── consolidated-00002-of-00004.safetensors
├── consolidated-00003-of-00004.safetensors
├── consolidated-00004-of-00004.safetensors
├── consolidated.safetensors.index.json
├── params.json
└── tekken.json
```

Inspect the Metal working-set budget before serving:

```bash
./target/release/lunatic-local info /path/to/NemoChonk-Nano-95B-A7B-Preview --ctx 131072
./target/release/lunatic-local probe
```

On a **128 GiB Apple M4 Max**, `--ctx 131072` reports `53.49 GiB / 107.52 GiB GPU heap` (`weights 51.93 GiB`, `kv 0.79 GiB`, `state 0.03 GiB`, `fixed 0.76 GiB`).

---

## 3. Start the HTTP Server

```bash
./target/release/lunatic-local serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 131072 \
  --chunk 512
```

- **Direct non-thinking responses**: pass `"reasoning_effort": "none"`.
- **Mistral v15 `[THINK]...[/THINK]` reasoning**: pass `"reasoning_effort": "low" | "high" | "max"`.
- **Code / file edits (`BurstEdit`)**: pass `"prediction": {"type": "content", "content": "<existing file text>"}`.
- **Anthropic Messages & Decisions**: `/v1/messages` and `/v1/systemone` are supported on the same server.

---

## 4. Direct Silicon Benchmarks (`Apple M4 Max`, 128 GiB)

Directly measured on **Apple M4 Max (128 GiB UMA, macOS 27.2)** with `chunk=512`, `recorded=true`, `kv=fp8_ds_mla`, `w=mxfp4+mxfp8`:

- **Load time**: `22.52–24.93 s` (`weights=51.93 GiB`, `total_alloc=52.89 GiB` @ 32K ctx, `53.51 GiB` @ 128K ctx)
- **Prefill (`--runs 3 --warmup 1`)**:
  - `pp512`: **`649.7 tok/s`** median (`788.02 / 787.63 / 788.92 ms`, **3.19×** vs `chunk=128` baseline `203.4 tok/s`)
  - `pp2048` *(pre-final sweep)*: **`561.6 tok/s`** median (`3,646.76 / 3,646.76 / 3,644.11 ms`)
  - `pp4096` *(pre-final sweep)*: **`495.4 tok/s`** median (`8,024.39 / 8,267.24 / 8,481.23 ms`)
- **Decode & 256-token Greedy Parity (`--n-gen 256 --verify-parity --runs 3 --warmup 1`)**:
  - Depth-3 MTP (`recorded=true`): **`43.7 tok/s`** median (`45.0 / 43.7 / 43.7 tok/s`, `1.97 tok/verify`, `draft=6.86 ms/rnd`, `verify=38.40 ms/rnd`, **+20.7%** over plain `M=1`)
  - Plain `M=1` (no draft): **`36.2 tok/s`**
  - SHA-256 greedy parity across all 256 tokens: `08bc1c7e48dc00ddea97c11b0681189a3dc359d3e976add7daa84ff07b14fd5c` (exact match between recorded MTP and plain `M=1`; prior sweep also matched `LUNATIC_NEMOCHONK_NO_RECORD=1` and `LUNATIC_NEMOCHONK_MPP=0`)
- **Multi-turn Agentic Prefix Cache *(pre-final sweep, `--ctx 131072 --agentic-bench 4096,16384,32768,65536 --n-gen 64`)* **:
  - `4,095`: cold `8,304.2 ms` (`493.1 tok/s`) -> warm **`181.5 ms`** (`45.8×` faster, `99.7%` cached)
  - `16,354`: cold `36,752.4 ms` (`445.0 tok/s`) -> warm **`183.1 ms`** (`200.7×` faster, `99.9%` cached)
  - `32,754`: cold `84,679.6 ms` (`386.8 tok/s`) -> warm **`185.8 ms`** (`455.8×` faster, `100.0%` cached)
  - `65,513`: cold `182,123.6 ms` (`359.7 tok/s`) -> warm **`188.7 ms`** (`965.1×` faster, `100.0%` cached)
- **Needle-in-a-Haystack (`--ctx 131072`)**:
  - `32,768` tokens: **exact pass** (`"73918426"`, TTFT `76.3 s`, clean EOS stop)
  - `65,551` tokens *(pre-final sweep)*: **exact pass** (`"73918426"`, TTFT `158.7 s`)

```bash
# 512-token prefill + 256-token MTP decode + 100% SHA-256 parity check vs plain M=1
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 32768 \
  --chunk 512 \
  --pp 512 \
  --n-gen 256 \
  --verify-parity \
  --runs 3 --warmup 1

# Multi-turn Cold vs Warm Append-Hit sweep (4K..64K)
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 131072 \
  --chunk 512 \
  --n-gen 64 \
  --agentic-bench 4096,16384,32768,65536

# 32K / 64K Needle-in-a-Haystack retrieval test
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 131072 \
  --chunk 512 \
  --niah 65536
```

### Hardware Notes & Diagnostics
- Requires `>= 96 GiB` unified memory (not runnable on 64 GiB or smaller Macs).
- On M5 Max (`Apple10` / NAX), Metal 4 MPP paths in `OP 10`/`OP 12` use `SUB_M=16, SUB_N=16` and `(N, M)` cooperative tensor output coordinates; M5 hardware itself has not yet been benchmarked.
- Diagnostic env vars: `LUNATIC_NEMOCHONK_NO_RECORD=1` (disable `RecordedCmd` graph replay), `LUNATIC_NEMOCHONK_MPP=0|1` (force `simdgroup_float8x8` vs Metal 4 MPP), `LUNATIC_NEMOCHONK_PROFILE=1` (per-stage GPU timing breakdown).
