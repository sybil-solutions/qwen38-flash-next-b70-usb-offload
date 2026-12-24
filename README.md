# qwen38-flash-next-b70-usb-offload

Bare-metal three-tier EXL3 inference engine for **Qwen3.8-Flash-Next (4.05 bpw, ~100 GB)** on an **Apple Mac mini M4 (16 GiB unified RAM)** paired with an **Intel Arc Pro B70 (32 GiB VRAM, Battlemage BMG-G31 / Xe2)** over a **tinygrad Chestnut ASM2464 USB4 PCIe dock**.

Zero expert dropping, zero model repacking (direct safetensors reads), zero external GPU driver stack on macOS, full **131,072-token** context window, lossless **MTP speculative decoding** (top-32 stochastic rejection sampling), **C=1..4** continuous batching, and **>1,000 tok/s** cold unique-filler prefill at 32K–120K context.

## Three-Tier Exact Architecture

1. **Tier 1 — Intel Arc Pro B70 (32 GiB VRAM over Chestnut USB4, `libb70native.dylib`)**
   - Bare-metal userspace MMIO / GGTT / PPGTT / CCS0 Lite-Restore FIFO ring driver over `libusb-1.0` (`b70_native.c`).
   - Holds all **48 dense layers** (36 Gated DeltaNet + 12 Qwen Sparse Attention with block-4 sparse indexer, mHC hyper-connections, shared experts, routers), PLE dense weights, LM head, whole-resident **MTP** draft layer (`mtp.layers.0` + all 512 MTP experts + zero-copy rollback buffers), **Q8_0** 128K KV cache (`MAX_SLOTS=4` continuous batching), Layer-Major prefill arena, and the **9,470 hottest routed experts** (~21.85 GiB).
   - 165 compiled zero-spill `grf_count=128` Xe2 ESIMD XMX DPAS + OpenCL ZEBin kernels (`b70_qwen_kernels.bin`, `b70_batch_kernels.bin`, `esimd_bins128/`, `dpas_bins128/`).

2. **Tier 2 — Apple M4 Unified RAM + Metal GPU + BF16 SME (`libexl3metal_k4.dylib`, `exl3_amx_k4.h`)**
   - **3,800 mlocked cold routed experts** (~8.82 GiB) managed by a frequency-gated Segmented LRU (SLRU with 384-slot probation zone + reverse-priority pre-warm) disjoint from B70 VRAM.
   - During decode/MTP/multi-slot, runs **3-way parallel overlap**: B70 Xe2 XMX DPAS (hot experts + shared expert) `||` Apple M4 Metal GPU (RAM-hit cold experts) `||` 8-thread `IOPOL_IMPORTANT` NVMe/page-cache pool (misses).
   - During Layer-Major cold prefill, splits cold expert compute dynamically between Apple M4 Metal `simdgroup_matrix` (`~65%`) and 7-worker Apple M4 CPU BF16->FP32 BNNS SME (`~35%`) over double-buffered `F_NOCACHE` NVMe streaming rings with Q4_0 USB transport (`xport4`).

3. **Tier 3 — Internal NVMe SSD (Zero Duplicate Storage)**
   - Reads cold tail experts, token embeddings, and the 39 GB hashed n-gram PLE table directly from the Hugging Face `safetensors` shards (`turboderp/Qwen3.8-Flash-Next-exl3`) with zero packed duplicate store.

## Requirements

- Apple Silicon Mac (tested on Mac mini M4, 16 GiB RAM, 256 GB NVMe SSD, macOS 26 / Xcode Command Line Tools).
- Intel Arc Pro B70 32 GB in a tinygrad Chestnut ASM2464 USB4 dock (Gen3 x4 link).
- `libusb-1.0.dylib` (Homebrew `brew install libusb`, or set `LIBUSB_PATH`).
- Python 3.11+ with `requirements.txt` (`fastapi`, `uvicorn`, `pydantic`, `jinja2`, `tokenizers`, `numpy`).
- Weights: `turboderp/Qwen3.8-Flash-Next-exl3` at revision `55a732e0c4c3d4614bc42b68493bb930d9b02c0a` (~100 GB).

## Build & Run

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Build libb70native.dylib, libexl3metal_k4.dylib, libqwen38.dylib, and qwen38_manifest.bin
./scripts/build.sh /path/to/Qwen3.8-Flash-Next-exl3

# 3. Start the OpenAI-compatible server (128K context, C=1..4 continuous batching, MTP K=3)
python3 serve_b70.py \
  --model-dir /path/to/Qwen3.8-Flash-Next-exl3 \
  --b70-dir "$(pwd)" \
  --b70-experts -1 \
  --ram-slots 3800 \
  --max-ctx 131072 \
  --mtp-k 3 \
  --reasoning-effort low \
  --host 127.0.0.1 \
  --port 8080
```

## Endpoints

- `GET /health` — live readiness, VRAM/RAM slot counts, tier hit rates, MTP accept length, and per-stage `ms` telemetry.
- `GET /v1/models` — served model listing (`qwen3.8-flash-next`).
- `POST /tokenize` — exact tokenizer counting.
- `POST /v1/chat/completions` — streaming & non-streaming OpenAI chat API with `chat_template.jinja`, `<think>...</think>` -> `reasoning_content` separation, and Qwen3.8 XML `<tool_call>` -> OpenAI `tool_calls` parsing.
- `POST /v1/completions` — raw text completions.

## Benchmarking

```bash
# Single-stream (temp=0.0/0.6/0.8) + concurrent C=2 & C=4 streaming benchmark
python3 bench_concurrency.py --endpoint http://127.0.0.1:8080 --max-tokens 200

# Cold 106K needle-in-a-haystack prefill + 3x 30s prose decode gate check
python3 verify_gates.py --endpoint http://127.0.0.1:8080
```

## License

MIT
