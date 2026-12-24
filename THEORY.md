# Theory & Hardware Ceilings: Qwen3.8-Flash-Next on Mac mini M4 + Intel Arc Pro B70 (USB4)

## Hardware & Memory Hierarchy

| Tier | Device | Capacity (Usable) | Spec / Measured BW | Latency | Role |
|---|---|---|---|---|---|
| **Tier 1** | Intel Arc Pro B70 (BMG-G31, 32 DSS / 2048 threads) | 31.99 GiB VRAM | 456–608 GB/s spec / 177.8 GB/s initial scalar read | ~90 µs USB4 RTT | 48 dense layers (3.62 GiB) + LM head (0.48 GiB) + GDN states + KV cache + hottest ~10,500–10,900 routed experts (~25.5 GiB) |
| **Tier 2** | Mac mini M4 Unified RAM + M4 Metal GPU | 16 GiB RAM (~9.5–11 GiB LRU) | 120 GB/s spec / 19.4 GB/s initial Metal K4 | ~0.25 ms Metal CB | Disjoint cold routed-expert LRU (~4,000–4,600 experts), executed in parallel with B70 MoE |
| **Tier 3** | Mac mini Internal NVMe SSD | 228 GiB (22 GiB free) | ~2.5 GB/s seq / ~1.5–2.0 GB/s 2.48 MB random `F_NOCACHE` | ~0.8–1.5 ms / expert | Coldest experts via direct `pread` from safetensors (zero disk duplication) + `embed_tokens` + 39.1 GB PLE n-gram table |
| **Link** | Chestnut ASM2464 USB4 Dock (Gen3 x4) | 384 KiB on-bridge SRAM | 720–800 MB/s SRAM bulk / 3.9 MB/s BAR2 wr / 1.3 MB/s BAR2 rd | ~90 µs / USB op | Control + activation exchange (router logits, `x_mlp`, `y_cold`) + startup weight load |

## Per-Token Working Set (Decode, M=1)

- **Dense layers (48 layers: 36 GDN + 12 QSA + 48×2 GatedResidual + 48 shared K=6 experts + 48 routers):** `3.624 GB`
- **LM head (EXL3 K=6, `[2560 -> 248320]`):** `0.477 GB`
- **Active routed experts (48 layers × top-10 × 2,476,812 B):** `1.189 GB` total
  - Split dynamically across B70 (hot), M4 RAM LRU (warm), NVMe (miss).
  - At steady-state ~78% B70 / ~14% RAM / ~8% NVMe:
    - B70 reads: `4.101 + 0.927 = 5.028 GB/tok`
    - M4 Metal reads: `0.262 GB/tok` (overlapped with B70 shared + hot experts!)
    - NVMe reads: `0.095 GB/tok` (~38 experts/tok) + 16 × 122 B PLE n-grams + 5 KB embed

## Component Ceilings (M=1 Decode)

1. **B70 Compute Ceiling:**
   - Current OpenCL scalar `uint` EXL3 kernels (~80–120 GB/s effective): ~50–80 ms/tok
   - Target ESIMD `dp4a` + `block_load` + fused Hadamard (`trellis-serve/xpu/csrc/exl3_esimd.h`, measured 29.2 ms/tok on native B70): **~25–35 ms/tok** (after checking B70 GT clock / memory clock).
2. **USB4 Control & Activation Ceiling:**
   - Naive sync BAR2 `vread`/`vwrite` + full execlist reload (`b70_native.c` v1): ~96 submits × 1.73 ms + 48 × ~8 ms BAR2 = **~550 ms/tok**.
   - Target async `libusb` + persistent CCS0 ring + SRAM `0xF2` D2H/H2D + whole-resident layers (0 USB trips for whole layers): **~15–25 ms/tok**.
3. **Cold Lane (M4 Metal + NVMe, overlapped with B70 MoE):**
   - Naive unvectorized Metal K=4 (19.4 GB/s) + unaligned NVMe misses: ~40–100 ms/tok.
   - Vectorized Metal K=4 (`uint4` + `0x6400` fp16 bit trick, ~70–90 GB/s): ~3–5 ms/tok GPU, ~15–25 ms/tok dispatch + NVMe tail (mostly hidden behind B70!).
4. **Combined End-to-End Decode Ceiling:**
   - **M=1 standard decode:** `~50–75 ms/tok` (**13–20 tok/s**).
   - **With MTP speculative decoding (`mtp.layers.0`, 2–4 token verify window):** amortizes dense weights, USB round-trips, and expert reads across ~2–2.5 accepted tokens/pass -> **22–38 tok/s** ceiling!
5. **Prefill Ceiling (batched M=32..64 with XMX DPAS on B70 + batched Metal K=4):**
   - B70 XMX DPAS EXL3 (`exl3_esimd.h` measured 67.7 ms at M=64 = 945 tok/s on B70 dense!) limited by NVMe/RAM cold expert streaming -> target **150–400+ tok/s** prefill.

## Ordered Speed-Climb Levers

1. **Lever 1 (USB4 Transport):** Async `libusb` command batching (`0xF0` mode 0 pokes), persistent CCS0 ring, pipelined SRAM H2D (600+ MB/s -> ~45s startup) & SRAM D2H (`0xF2 | 0x8000` for router + `x_mlp`).
2. **Lever 2 (B70 Compute & Clocks):** Verify B70 GT/memory clocks (RPSTAT/RPNSWREQ) and port/compile ESIMD `dp4a` + `block_load` + fused Hadamard EXL3 K=4/K=6 kernels via `icpx` on `sero-omarchy`.
3. **Lever 3 (Whole-Resident Layers + On-GPU Top-10 Router):** Keep hottest layers 100% resident in B70 VRAM with on-GPU top-10 routing so consecutive whole layers chain in a SINGLE B70 batch with ZERO USB trips.
4. **Lever 4 (Apple M4 Metal K=4 + RAM LRU):** Vectorize `exl3_metal_k4.mm` (`uint4` loads + `0x6400` fp16 bit trick -> 70+ GB/s), maximize safe M4 RAM LRU slots without swap, align NVMe `pread`.
5. **Lever 5 (PLE on B70):** Move PLE `key_proj`, `value_proj`, `conv1d`, and norms to B70 VRAM (eliminate 40 KB `streams` round-trip at Layer 1).
6. **Lever 6 (Batched Prefill + QSA Sparse Indexer):** Multi-token batched prefill on B70 (DPAS XMX) + M4 Metal + QSA block-4 top-512 indexer for long contexts (>2K).
7. **Lever 7 (MTP Speculative Decoding):** Wire `mtp.layers.0` for 2–4 token draft+verify windows.
8. **Lever 8 (Dense Kernel Fusion):** Fuse QKV+Z+A+B, GatedResidual norm+down+inject, `moe_k4_down_combine` + `gr_apply`, tune LM head split-K.
