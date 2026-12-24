// qwen38_engine.cpp - Native C++17 three-tier Qwen3.8-Flash-Next (EXL3 4.05 bpw) inference engine
// Tier 1: Intel Arc Pro B70 (32 GiB VRAM over Chestnut USB4 via libb70native.dylib)
//         -> ALL 48 dense layers (GDN, QSA, shared experts, mHC, routers) + LM head + KV cache + GDN states + hottest ~10,500 routed experts
// Tier 2: Mac mini M4 (16 GiB RAM + Apple M4 Metal via libexl3metal_k4.dylib)
//         -> Cold routed-expert RAM LRU (~4,000+ experts, disjoint from B70 VRAM), computed in parallel with B70!
// Tier 3: NVMe SSD (zero extra disk space! direct F_NOCACHE pread from model-0000*.safetensors + ngram_embedding.safetensors)
//         -> Coldest experts + embed_tokens + 39 GB hashed n-gram PLE table!

#include "b70_native.h"
#include "exl3_amx_k4.h"
#include <Accelerate/Accelerate.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// External Metal K=4 cold-expert API (libexl3metal_k4.dylib)
extern "C" {
typedef struct Exl3MetalK4 Exl3MetalK4;
Exl3MetalK4 *exl3m_k4_create(void *arena_ptr, size_t arena_bytes, size_t slot_stride, int max_jobs, int max_rows);
const char  *exl3m_k4_device_name(Exl3MetalK4 *ctx);
int          exl3m_k4_submit_async(Exl3MetalK4 *ctx, const uint16_t *x_fp16, int m_rows,
                                   int n_jobs, const uint32_t *slot_idx, const uint32_t *row_idx, const float *weights);
int          exl3m_k4_wait(Exl3MetalK4 *ctx, float *y_out_fp32, double *gpu_ms_out);
int          exl3m_k4_run(Exl3MetalK4 *ctx, const uint16_t *x_fp16, int m_rows,
                          int n_jobs, const uint32_t *slot_idx, const uint32_t *row_idx, const float *weights,
                          float *y_out_fp32, double *gpu_ms_out);
int          exl3m_k4_register_extra(Exl3MetalK4 *ctx, void *base, size_t len);
int          exl3m_k4_pf_begin(Exl3MetalK4 *ctx, const void *x_in, int n_tok, int is_q8);
int          exl3m_k4_pf_wait_begin(Exl3MetalK4 *ctx, double *gpu_ms_out);
const uint16_t *exl3m_k4_pf_x_ptr(Exl3MetalK4 *ctx);
float       *exl3m_k4_pf_y_ptr(Exl3MetalK4 *ctx);
int          exl3m_k4_pf_wait_slot(Exl3MetalK4 *ctx, int tbl_slot, double *gpu_ms_out);
int          exl3m_k4_pf_submit_batch(Exl3MetalK4 *ctx, int tbl_slot, int n_units, const void *const *unit_ptrs,
                                      int n_pairs, const int32_t *pair_u, const int32_t *pair_row, const float *pair_w);
int          exl3m_k4_pf_wait_compute(Exl3MetalK4 *ctx, double *gpu_ms_out);
int          exl3m_k4_pf_pack_out(Exl3MetalK4 *ctx, void *y_out, int is_q8, double *gpu_ms_out);
int          exl3m_k4_pf_finish(Exl3MetalK4 *ctx, void *y_out, int is_q8, double *gpu_ms_out);
void         exl3m_k4_destroy(Exl3MetalK4 *ctx);
}

static constexpr int N_LAYERS = 48;
static constexpr int N_EXPERT = 512;
static constexpr int TOPK     = 10;
static constexpr int H_DIM    = 2560;
static constexpr int FF_DIM   = 640;
static constexpr int HC_M     = 4;
static constexpr int HC_DIM   = 10240;
static constexpr int HC_R     = 320;
static constexpr int VOCAB    = 248320;
static constexpr int EOS_ID   = 248044;

static constexpr size_t EXPERT_BLOB_BYTES  = 2476812;
static constexpr size_t B70_EXPERT_STRIDE  = 2477056; // 256-byte aligned in B70 VRAM
static constexpr size_t RAM_EXPERT_STRIDE  = 2490368; // 16 KiB aligned for Apple M4 Metal NoCopy

static double now_ms() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t f32_u64(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  return (uint64_t)u;
}

static inline float fp16_to_f32(uint16_t h) {
  __fp16 x;
  memcpy(&x, &h, 2);
  return (float)x;
}

static inline uint16_t f32_to_fp16(float f) {
  __fp16 x = (__fp16)f;
  uint16_t h;
  memcpy(&h, &x, 2);
  return h;
}

static inline float bf16_to_f32(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// Bit-exact MUL1 codebook LUT (65536 fp16 values -> float) for PLE ngram decoding
static float g_mul1_lut[65536];
static void init_mul1_lut() {
  static bool done = false;
  if (done) return;
  float c1 = fp16_to_f32(0x1EEE);
  float c2 = fp16_to_f32(0xC931);
  for (uint32_t s = 0; s < 65536; ++s) {
    uint32_t x = s * 0x83DCD12Du;
    uint32_t bsum = (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + ((x >> 24) & 0xFFu);
    float h = (float)(1024u + bsum);
    g_mul1_lut[s] = fp16_to_f32(f32_to_fp16(h * c1 + c2));
  }
  done = true;
}

struct TensorLoc {
  uint32_t shard;
  uint64_t offset;
  uint64_t nbytes;
};

struct Exl3MatVA {
  uint64_t trellis, suh, svh;
  int K_dim, N_dim;
};

struct HcWeightsVA {
  uint64_t hc_norm, down, up, inject;
};

struct LayerVA {
  bool is_qsa;
  HcWeightsVA attn_hc, mlp_hc;
  // GDN
  Exl3MatVA gdn_qkv, gdn_z, gdn_out;
  uint64_t  gdn_a, gdn_b, gdn_conv, gdn_alog, gdn_dtbias, gdn_norm;
  uint64_t  gdn_conv_state, gdn_S;
  uint64_t  gdn_conv_state_vram, gdn_S_vram;
  // QSA
  Exl3MatVA qsa_q, qsa_k, qsa_v, qsa_o;
  uint64_t  qsa_qnorm, qsa_knorm;
  uint64_t  kv_k, kv_v;
  // QSA Block-4 Sparse Indexer (for >2048 context!)
  Exl3MatVA qsa_idx_qk;
  uint64_t  qsa_idx_qln, qsa_idx_kln;
  uint64_t  idx_k_raw, idx_k_pool;
  // MoE
  uint64_t  router, shared_gate;
  Exl3MatVA sh_gate, sh_up, sh_down;
};

// O(1) Doubly-linked LRU for Mac mini M4 Metal RAM cold experts
struct RamLru {
  int n_slots = 0;
  uint8_t *arena = nullptr;
  size_t arena_bytes = 0;
  std::vector<int> slot_key;     // slot -> expert_gid (-1 if empty)
  std::vector<uint16_t> slot_hits; // frequency/second-chance counter (protects warm experts from 1-hit wonders!)
  std::vector<int> prev, next;
  int head = -1, tail = -1;
  std::unordered_map<int, int> key_to_slot;

  void init(int slots) {
    n_slots = slots;
    arena_bytes = (size_t)slots * RAM_EXPERT_STRIDE;
    arena = (uint8_t *)mmap(nullptr, arena_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (arena == MAP_FAILED) {
      fprintf(stderr, "qwen38: mmap %zu bytes for RAM LRU failed!\n", arena_bytes);
      exit(1);
    }
    // Best-effort chunked mlock (256 MiB chunks so macOS wires as much of the LRU as vm.user_wire_limit allows!)
    size_t locked = 0;
    const size_t CH = 256ULL << 20;
    for (size_t off = 0; off < arena_bytes; off += CH) {
      size_t n = (arena_bytes - off < CH) ? (arena_bytes - off) : CH;
      if (mlock(arena + off, n) == 0) locked += n;
      else break;
    }
    fprintf(stderr, "qwen38: RAM LRU mlocked %.2f / %.2f GiB\n",
            locked / (1024.0*1024.0*1024.0), arena_bytes / (1024.0*1024.0*1024.0));
    slot_key.assign(slots, -1);
    slot_hits.assign(slots, 0);
    prev.assign(slots, -1);
    next.assign(slots, -1);
    for (int i = 0; i < slots; ++i) {
      prev[i] = i - 1;
      next[i] = (i + 1 < slots) ? (i + 1) : -1;
    }
    head = 0;
    tail = slots - 1;
    key_to_slot.reserve(slots * 2);
  }

  void touch(int s) {
    if (s == head) return;
    int p = prev[s], n = next[s];
    if (p >= 0) next[p] = n;
    if (n >= 0) prev[n] = p;
    if (s == tail) tail = p;
    prev[s] = -1;
    next[s] = head;
    if (head >= 0) prev[head] = s;
    head = s;
    if (tail < 0) tail = s;
  }

  // Insert a newly-missed cold expert into a 384-slot probation zone before tail (SLRU),
  // so 1-hit wonders & rejected speculative draft experts never evict warm protected experts!
  void move_to_probation(int s, int prob_depth = 384) {
    if (n_slots <= 2) { touch(s); return; }
    // Unlink s first
    int p = prev[s], n = next[s];
    if (p >= 0) next[p] = n; else head = n;
    if (n >= 0) prev[n] = p; else tail = p;
    // Walk up prob_depth from tail
    int cur = tail;
    int steps = std::min(prob_depth, n_slots - 2);
    for (int i = 0; i < steps && cur >= 0 && prev[cur] >= 0; ++i) cur = prev[cur];
    if (cur < 0) {
      prev[s] = next[s] = -1;
      head = tail = s;
      return;
    }
    // Insert s immediately BEFORE cur
    int cp = prev[cur];
    prev[s] = cp;
    next[s] = cur;
    prev[cur] = s;
    if (cp >= 0) next[cp] = s; else head = s;
  }

  // Frequency-gated SLRU: protects warm experts from 1-hit wonders & rejected drafts!
  int lookup_or_evict(int gid, bool &hit, const std::vector<int> &protect_slots, uint16_t init_hits = 0) {
    auto it = key_to_slot.find(gid);
    if (it != key_to_slot.end()) {
      int s = it->second;
      if (slot_hits[s] < 255) slot_hits[s]++;
      touch(s);
      hit = true;
      return s;
    }
    hit = false;
    int best_s = -1;
    uint16_t best_h = 65535;
    int s = tail;
    int scanned = 0;
    while (s >= 0 && scanned < 64) {
      if (std::find(protect_slots.begin(), protect_slots.end(), s) == protect_slots.end()) {
        uint16_t h = (slot_key[s] < 0) ? 0 : slot_hits[s];
        if (h < best_h) {
          best_h = h;
          best_s = s;
          if (h == 0) break;
        }
        if (slot_key[s] >= 0 && slot_hits[s] > 0) slot_hits[s]--;
        scanned++;
      }
      s = prev[s];
    }
    if (best_s < 0) {
      best_s = tail;
      while (best_s >= 0 && std::find(protect_slots.begin(), protect_slots.end(), best_s) != protect_slots.end()) {
        best_s = prev[best_s];
      }
      if (best_s < 0) best_s = tail;
    }
    if (slot_key[best_s] >= 0) key_to_slot.erase(slot_key[best_s]);
    slot_key[best_s] = gid;
    slot_hits[best_s] = init_hits;
    key_to_slot[gid] = best_s;
    if (init_hits > 0) touch(best_s);
    else               move_to_probation(best_s, std::max(384, n_slots / 3));
    return best_s;
  }

  // Free a RAM slot when an expert is promoted into B70 VRAM (keeps VRAM & RAM 100% non-duplicated!)
  void invalidate_gid(int gid) {
    auto it = key_to_slot.find(gid);
    if (it == key_to_slot.end()) return;
    int s = it->second;
    key_to_slot.erase(it);
    slot_key[s] = -1;
    slot_hits[s] = 0;
    if (s != tail) {
      int p = prev[s], n = next[s];
      if (p >= 0) next[p] = n;
      if (n >= 0) prev[n] = p;
      if (s == head) head = n;
      next[s] = -1;
      prev[s] = tail;
      if (tail >= 0) next[tail] = s;
      tail = s;
      if (head < 0) head = s;
    }
  }

  int contains(int gid) const {
    auto it = key_to_slot.find(gid);
    return (it != key_to_slot.end()) ? it->second : -1;
  }

  void destroy() {
    if (arena && arena != MAP_FAILED) {
      munlock(arena, arena_bytes);
      munmap(arena, arena_bytes);
      arena = nullptr;
    }
  }
};

// PLE n-gram lookup on Mac mini CPU (only 16 tiny 122B NVMe preads -> fp16[2560], ~0.15 ms!)
// All dense PLE projections (key_proj, val_proj, norms, dilated conv1d) execute on B70 VRAM inside Layer 1!
struct PleCpu {
  int ngram_fd = -1;
  uint64_t trellis_off = 0;
  std::vector<int64_t> head_offsets;      // [16]
  std::vector<int64_t> head_vocab_sizes;  // [16]
  std::vector<int64_t> layer_mults;       // [3]
  std::vector<float>   head_bias;         // [16, 160]
  int64_t tok_hist[2] = {EOS_ID, EOS_ID}; // [prev2, prev1]

  void reset() {
    tok_hist[0] = EOS_ID;
    tok_hist[1] = EOS_ID;
  }

  void lookup_ngram_f16_s012(int64_t s0, int64_t s1, int64_t s2, uint16_t *out_f16) const {
    int64_t m2 = (s0 * layer_mults[0]) ^ (s1 * layer_mults[1]);
    int64_t m3 = m2 ^ (s2 * layer_mults[2]);
    uint16_t raw[61];
    for (int h = 0; h < 16; ++h) {
      int64_t mx = (h < 8) ? m2 : m3;
      int64_t sz = head_vocab_sizes[h];
      int64_t rem = mx % sz;
      if (rem < 0) rem += sz;
      int64_t uid = rem + head_offsets[h];
      ssize_t r = pread(ngram_fd, raw, 61 * 2, (off_t)(trellis_off + (uint64_t)uid * 122ULL));
      (void)r;
      float scale = fp16_to_f32(raw[0]);
      uint32_t sym[160];
      for (int i = 0; i < 160; ++i) {
        int bit = i * 6;
        int w = bit >> 4;
        int w1 = (w + 1 == 60) ? 0 : (w + 1);
        uint32_t win = (uint32_t)raw[1 + w] | ((uint32_t)raw[1 + w1] << 16);
        sym[i] = (win >> (bit & 15)) & 63u;
      }
      uint16_t *dst = &out_f16[h * 160];
      const float *bias = &head_bias[h * 160];
      for (int i = 0; i < 160; ++i) {
        uint32_t st = (sym[i] | (sym[(i + 159) % 160] << 6) | (sym[(i + 158) % 160] << 12)) & 0xFFFFu;
        dst[i] = f32_to_fp16(g_mul1_lut[st] * scale + bias[i]);
      }
    }
  }

  void lookup_ngram_f16(int64_t cur_tok, uint16_t *out_f16) {
    int64_t s0 = cur_tok;
    int64_t s1 = (tok_hist[1] == EOS_ID) ? EOS_ID : tok_hist[1];
    int64_t s2 = (tok_hist[1] == EOS_ID || tok_hist[0] == EOS_ID) ? EOS_ID : tok_hist[0];
    tok_hist[0] = tok_hist[1];
    tok_hist[1] = cur_tok;
    lookup_ngram_f16_s012(s0, s1, s2, out_f16);
  }

  // Deduplicated, NVMe-sequential, 16-head parallel batch PLE lookup (bit-exact to lookup_ngram_f16_s012!)
  void lookup_ngram_f16_batch(const std::array<int64_t, 3> *s012, int T, uint16_t *out_f16) const {
    if (T <= 0) return;
    std::atomic<int> next_h{0};
    int nthr = std::min(8, 16);
    std::vector<std::thread> ths;
    ths.reserve((size_t)nthr);
    for (int ti = 0; ti < nthr; ++ti) {
      ths.emplace_back([&]() {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
        std::vector<std::pair<int64_t, int>> pairs((size_t)T);
        uint16_t raw[61];
        uint32_t sym[160];
        uint16_t dec[160];
        for (;;) {
          int h = next_h.fetch_add(1);
          if (h >= 16) break;
          const int64_t sz = head_vocab_sizes[h];
          const int64_t off_h = head_offsets[h];
          const float *bias = &head_bias[h * 160];
          const int64_t m0 = layer_mults[0], m1 = layer_mults[1], m2 = layer_mults[2];
          for (int t = 0; t < T; ++t) {
            int64_t mx = (s012[t][0] * m0) ^ (s012[t][1] * m1);
            if (h >= 8) mx ^= (s012[t][2] * m2);
            int64_t rem = mx % sz;
            if (rem < 0) rem += sz;
            pairs[t] = {rem + off_h, t};
          }
          std::sort(pairs.begin(), pairs.end());
          int i = 0;
          while (i < T) {
            int64_t uid = pairs[i].first;
            int j = i + 1;
            while (j < T && pairs[j].first == uid) ++j;
            ssize_t r = pread(ngram_fd, raw, 61 * 2, (off_t)(trellis_off + (uint64_t)uid * 122ULL));
            (void)r;
            float scale = fp16_to_f32(raw[0]);
            for (int k = 0; k < 160; ++k) {
              int bit = k * 6;
              int w = bit >> 4;
              int w1 = (w + 1 == 60) ? 0 : (w + 1);
              uint32_t win = (uint32_t)raw[1 + w] | ((uint32_t)raw[1 + w1] << 16);
              sym[k] = (win >> (bit & 15)) & 63u;
            }
            for (int k = 0; k < 160; ++k) {
              uint32_t st = (sym[k] | (sym[(k + 159) % 160] << 6) | (sym[(k + 158) % 160] << 12)) & 0xFFFFu;
              dec[k] = f32_to_fp16(g_mul1_lut[st] * scale + bias[k]);
            }
            for (int p = i; p < j; ++p) {
              memcpy(out_f16 + (size_t)pairs[p].second * H_DIM + (size_t)h * 160ULL, dec, 160 * 2);
            }
            i = j;
          }
        }
      });
    }
    for (auto &th : ths) th.join();
  }
};

struct Top32Pkt {
  int32_t ids[32];
  float   vals[32];
};

typedef int (*q38_tok_cb)(int tok_id, void *user);

static inline uint64_t xorshift64s(uint64_t &s) {
  if (s == 0) s = 0x9e3779b97f4a7c15ULL;
  s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
  return s * 0x2545F4914F6CDD1DULL;
}

static inline float rand_u01(uint64_t &s) {
  return (float)((xorshift64s(s) >> 40) * (1.0 / 16777216.0));
}

static inline int build_top32_dist(const Top32Pkt &pkt, float temperature, float top_p, int top_k,
                                   int ids_out[32], float probs_out[32]) {
  if (temperature <= 0.0f) {
    ids_out[0] = pkt.ids[0];
    probs_out[0] = 1.0f;
    return 1;
  }
  int kmax = (top_k > 0 && top_k < 32) ? top_k : 32;
  float inv_t = 1.0f / std::max(temperature, 1e-5f);
  float max_v = pkt.vals[0];
  float sum = 0.0f;
  for (int i = 0; i < kmax; ++i) {
    ids_out[i] = pkt.ids[i];
    float e = expf((pkt.vals[i] - max_v) * inv_t);
    probs_out[i] = e;
    sum += e;
  }
  float inv_s = 1.0f / std::max(sum, 1e-30f);
  for (int i = 0; i < kmax; ++i) probs_out[i] *= inv_s;
  int n = kmax;
  if (top_p > 0.0f && top_p < 1.0f) {
    float cdf = 0.0f;
    for (int i = 0; i < kmax; ++i) {
      cdf += probs_out[i];
      if (cdf >= top_p) { n = i + 1; break; }
    }
    if (n < 1) n = 1;
    float s2 = 0.0f;
    for (int i = 0; i < n; ++i) s2 += probs_out[i];
    float inv2 = 1.0f / std::max(s2, 1e-30f);
    for (int i = 0; i < n; ++i) probs_out[i] *= inv2;
  }
  return n;
}

static inline int sample_dist(const int *ids, const float *probs, int n, uint64_t &rng) {
  if (n <= 1) return ids[0];
  float u = rand_u01(rng);
  float c = 0.0f;
  for (int i = 0; i < n - 1; ++i) {
    c += probs[i];
    if (u < c) return ids[i];
  }
  return ids[n - 1];
}

static inline float lookup_prob(const int *ids, const float *probs, int n, int tok) {
  for (int i = 0; i < n; ++i) if (ids[i] == tok) return probs[i];
  return 0.0f;
}

struct Qwen38Stats {
  uint64_t tokens_done = 0;
  uint64_t b70_hits = 0, ram_hits = 0, nvme_misses = 0;
  double   ms_total = 0.0, ms_b70_attn = 0.0, ms_b70_moe = 0.0, ms_metal = 0.0, ms_nvme = 0.0, ms_ple = 0.0, ms_lmhead = 0.0, ms_usb = 0.0;
  double   ms_metal_gpu = 0.0;
  uint64_t mtp_steps = 0, mtp_accepted = 0;
  double   ms_mtp_draft = 0.0, ms_mtp_verify = 0.0, ms_mtp_rollback = 0.0;
};

struct Qwen38Engine {
  B70Ctx *b70 = nullptr;
  Exl3MetalK4 *metal = nullptr;
  Exl3AmxK4Pf amx_pf;
  bool amx_inited = false;
  RamLru lru;
  PleCpu ple;

  std::vector<int> shard_fds;
  std::vector<int> decode_shard_fds;
  std::vector<std::string> shard_paths;
  std::unordered_map<std::string, TensorLoc> named;
  std::vector<std::pair<uint32_t, uint64_t>> expert_locs; // 24576 -> (shard, off)
  std::vector<uint32_t> prior;

  // B70 kernels
  std::unordered_map<std::string, B70Kernel> K;
  B70Kernel *k_copy, *k_had, *k_k4, *k_k6, *k_red;
  B70Kernel *k_m_had, *k_m_gu, *k_m_sw, *k_m_dn, *k_m_comb;
  B70Kernel *k_sh_sw, *k_gemv_f32, *k_gemv_f16;
  B70Kernel *k_gr_norm, *k_gr_silu, *k_gr_up, *k_gr_apply;
  B70Kernel *k_gdn_conv, *k_gdn_step, *k_qsa_nr, *k_qsa_attn;
  B70Kernel *k_am1, *k_am2;
  B70Kernel *k_init_sram, *k_pack_d2h, *k_qsa_nr_dyn, *k_qsa_attn_dyn, *k_m_comb_dyn;
  B70Kernel *k_init_sram_ple, *k_ple_gate, *k_ple_conv, *k_router_whole;
  B70Kernel *k_gr_up_coal, *k_m_comb_apply_dyn;
  B70Kernel *k_gemv_f32_act, *k_m_hot_sh_comb, *k_add_cold_apply;
  B70Kernel *k_es_had = nullptr, *k_es_k6 = nullptr, *k_es_k4 = nullptr, *k_es_red = nullptr;
  B70Kernel *k_es_m_gu = nullptr, *k_es_m_dn = nullptr;
  // Lever 8+9 Batched OpenCL + Xe2 XMX DPAS ESIMD kernels
  B70Kernel *k_b_init = nullptr, *k_b_pack_d2h = nullptr;
  B70Kernel *k_b_gemm_f32_act = nullptr, *k_b_gemm_f16 = nullptr;
  B70Kernel *k_b_gr_norm = nullptr, *k_b_gr_up = nullptr, *k_b_gr_apply = nullptr;
  B70Kernel *k_b_ple_gate = nullptr, *k_b_ple_conv = nullptr;
  B70Kernel *k_b_gdn_conv = nullptr, *k_b_gdn_step = nullptr;
  B70Kernel *k_b_qsa_nr = nullptr, *k_b_qsa_attn = nullptr;
  B70Kernel *k_b_idx_qk = nullptr, *k_b_idx_pool = nullptr, *k_b_idx_score = nullptr, *k_b_idx_top512 = nullptr;
  B70Kernel *k_b_sh_sw = nullptr, *k_b_m_had = nullptr, *k_b_m_sw = nullptr, *k_b_m_comb = nullptr, *k_b_rt_whole = nullptr;
  B70Kernel *k_b_am1 = nullptr, *k_b_am2 = nullptr;
  B70Kernel *k_es_had_b = nullptr, *k_es_red_b = nullptr;
  B70Kernel *k_es_dpas_k6 = nullptr, *k_es_dpas_k4 = nullptr;
  B70Kernel *k_es_dpas_k6_m8 = nullptr, *k_es_dpas_k4_m8 = nullptr;
  B70Kernel *k_es_dpas_m_gu = nullptr, *k_es_dpas_m_dn = nullptr;
  // Lever 9 + 9C MTP, Zero-Copy Rollback, 4-Row Weight-Reuse GEMM & Hoisted Batched Combine kernels
  B70Kernel *k_mtp_norms_1 = nullptr, *k_mtp_norms_sh = nullptr, *k_mtp_add_1 = nullptr, *k_mtp_add_b = nullptr;
  B70Kernel *k_b_had_row = nullptr, *k_b_k5 = nullptr;
  B70Kernel *k_b_qsa_kv_only = nullptr, *k_b_idx_k_only = nullptr;
  B70Kernel *k_ple_replay = nullptr, *k_gdn_conv_rep = nullptr, *k_gdn_delta_rep = nullptr;
  B70Kernel *k_b_gemm_f32_b4 = nullptr, *k_b_gemm_f16_b4 = nullptr, *k_b_gr_up_b4 = nullptr;
  B70Kernel *k_b_m_hot_sh_comb = nullptr, *k_b_add_cold_apply = nullptr;
  B70Kernel *k_b_gdn_fast = nullptr, *k_b_gdn_norm = nullptr;
  // Lever 10: Layer-Major Large-Chunk Prefill (>1,000 tok/s!) + 128K Q8 KV + Multi-Slot Concurrency!
  B70Kernel *k_es_dpas_k6_m16 = nullptr, *k_es_dpas_k4_m16 = nullptr, *k_es_f16_gemm = nullptr;
  B70Kernel *k_es_dpas_k6_m64 = nullptr, *k_es_dpas_k4_m64 = nullptr, *k_es_dpas_k6_m32 = nullptr, *k_es_dpas_k5_m16 = nullptr;
  B70Kernel *k_es_f16_gemm16 = nullptr, *k_es_f16_gemm32 = nullptr, *k_es_f16_gemm64 = nullptr, *k_es_red_act32 = nullptr, *k_es_red_act16 = nullptr, *k_es_gr_up32 = nullptr, *k_es_gdn_delta_pf = nullptr;
  B70Kernel *k_es_f16_2d32 = nullptr, *k_es_f16_2d64 = nullptr, *k_es_red_silu_f16 = nullptr, *k_es_gr_up_2d32 = nullptr, *k_es_gdn_delta_pf8 = nullptr, *k_es_idx_score16 = nullptr, *k_es_idx_score8h4 = nullptr, *k_es_idx_score8h4_f16 = nullptr;
  B70Kernel *k_es_gdn_delta_pf4f = nullptr, *k_es_qsa_gqa12 = nullptr, *k_es_qsa_dpas_g2 = nullptr, *k_es_qsa_dpas_g4 = nullptr;
  B70Kernel *k_pf_gdn_conv = nullptr, *k_pf_gdn_conv_save = nullptr, *k_pf_gdn_pre_norm = nullptr;
  B70Kernel *k_pf_gr_norm_f16 = nullptr, *k_pf_gr_up_h16 = nullptr, *k_pf_gemm_f16_act_b4 = nullptr;
  B70Kernel *k_es_dpas_m_gu16 = nullptr, *k_es_dpas_m_dn16 = nullptr;
  B70Kernel *k_es_dpas_m_gu64 = nullptr, *k_es_dpas_m_dn64 = nullptr;
  B70Kernel *k_pf_init_vram = nullptr, *k_pf_gr_up_add = nullptr, *k_pf_router_pk = nullptr;
  B70Kernel *k_pf_x8_pack = nullptr, *k_pf_x8_unpack_apply = nullptr, *k_pf_sh_init_y = nullptr;
  B70Kernel *k_pf_x4_pack = nullptr, *k_pf_x4_unpack_apply = nullptr;
  B70Kernel *k_pf_m_had16 = nullptr, *k_pf_m_sw16 = nullptr, *k_pf_m_acc16 = nullptr;
  B70Kernel *k_pf_m_had64 = nullptr, *k_pf_m_sw64 = nullptr, *k_pf_m_acc64 = nullptr;
  B70Kernel *k_b_qsa_nr_q8 = nullptr, *k_b_qsa_kv_only_q8 = nullptr, *k_b_qsa_attn_q8 = nullptr, *k_b_qsa_attn_q8_gqa2 = nullptr;
  B70Kernel *k_b_qsa_gqa4_dp4a = nullptr, *k_b_qsa_gqa4_dp4a_v2 = nullptr;
  B70Kernel *k_pf_gr_apply_norm = nullptr, *k_pf_x4_apply_norm = nullptr;
  B70Kernel *k_pf_gather_emb = nullptr, *k_zero_u4 = nullptr;
  B70Kernel *k_b_tk32_1 = nullptr, *k_b_tk32_2 = nullptr;

  // Persistent high-priority NVMe pread pool (sorts by (fd, off) for sequential SSD reads at ~5.2 GB/s!)
  struct NvmeReq { int fd; uint64_t off; void *dst; size_t len; };
  struct NvmePool {
    int n_threads = 10;
    std::vector<std::thread> workers;
    std::mutex call_mtx, mtx;
    std::condition_variable cv, done_cv;
    bool stop = false;
    uint64_t gen = 0;
    int done_cnt = 0;
    std::atomic<int> next_idx{0};
    std::vector<NvmeReq> cur_reqs;

    void init(int nt = 10) {
      n_threads = std::max(1, nt);
      stop = false; gen = 0;
      for (int i = 0; i < n_threads; ++i) {
        workers.emplace_back([this]() {
          pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
          setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_IMPORTANT);
          uint64_t seen = 0;
          for (;;) {
            {
              std::unique_lock<std::mutex> lk(mtx);
              cv.wait(lk, [&]() { return gen != seen || stop; });
              if (stop) return;
              seen = gen;
            }
            const int N = (int)cur_reqs.size();
            for (;;) {
              int i = next_idx.fetch_add(1, std::memory_order_relaxed);
              if (i >= N) break;
              const NvmeReq &r = cur_reqs[(size_t)i];
              uint8_t *p = (uint8_t *)r.dst;
              size_t got = 0;
              while (got < r.len) {
                ssize_t n = pread(r.fd, p + got, r.len - got, (off_t)(r.off + got));
                if (n <= 0) { fprintf(stderr, "qwen38: nvme_pool pread failed at off=%llu\n", (unsigned long long)(r.off + got)); exit(1); }
                got += (size_t)n;
              }
            }
            {
              std::lock_guard<std::mutex> lk(mtx);
              if (++done_cnt == n_threads) done_cv.notify_one();
            }
          }
        });
      }
    }

    void read_batch(std::vector<NvmeReq> &&reqs) {
      if (reqs.empty()) return;
      std::lock_guard<std::mutex> call_lk(call_mtx);
      if (reqs.size() > 1) {
        std::sort(reqs.begin(), reqs.end(), [](const NvmeReq &a, const NvmeReq &b) {
          return (a.fd != b.fd) ? (a.fd < b.fd) : (a.off < b.off);
        });
      }
      {
        std::lock_guard<std::mutex> lk(mtx);
        cur_reqs = std::move(reqs);
        next_idx.store(0, std::memory_order_relaxed);
        done_cnt = 0;
        gen++;
      }
      cv.notify_all();
      {
        std::unique_lock<std::mutex> lk(mtx);
        done_cv.wait(lk, [&]() { return done_cnt == n_threads; });
      }
    }

    void destroy() {
      if (workers.empty()) return;
      {
        std::lock_guard<std::mutex> lk(mtx);
        stop = true;
      }
      cv.notify_all();
      for (auto &w : workers) if (w.joinable()) w.join();
      workers.clear();
    }
  } nvme_pool;
  B70Kernel *k_b_idx_qk_ring = nullptr, *k_b_idx_pool_ring = nullptr, *k_b_idx_score_off = nullptr, *k_b_idx_top512_fast = nullptr, *k_b_idx_top512_f16 = nullptr;
  B70Kernel *k_m_ple_conv = nullptr, *k_m_gdn_conv = nullptr, *k_m_gdn_delta = nullptr;
  B70Kernel *k_m_qsa_nr_q8 = nullptr, *k_m_qsa_attn_q8 = nullptr;
  bool use_esimd = true;
  bool has_batch_dpas = false;
  bool has_mtp = false;
  bool use_q8_kv = false;
  bool has_pf_lm = false;
  bool has_multi_slot = false;
  static constexpr int MAX_SLOTS = 4;
  struct SlotState {
    int pos = 0;
    int kv_base = 0;
    int64_t ple_hist[2] = {EOS_ID, EOS_ID};
    bool active = false;
  };
  SlotState slots[MAX_SLOTS];
  int  pf_t_max = 35840;
  // Persistent host prefill scratch buffers (eliminates per-group zero-init page faults!)
  std::vector<uint16_t> pf_host_ple_f16;
  std::vector<std::array<int64_t, 3>> pf_ple_s012;
  std::vector<uint8_t>  pf_host_x_q8;
  std::vector<uint8_t>  pf_host_y_cold_q8;
  std::vector<uint8_t>  pf_host_topk;
  std::vector<uint8_t>  pf_d2h_pack_buf;
  static constexpr int PF_C = 512;
  static constexpr int PF_MOE_G = 128;
  static constexpr int NVME_RING_HALF  = 320; // 2x320 alternating full-layer ping-pong buffers + 64-slot overflow = 704 slots (1.63 GiB)
  static constexpr int NVME_RING_OV    = 64;
  static constexpr int NVME_RING_SLOTS = NVME_RING_HALF * 2 + NVME_RING_OV;
  B70Buf b_pf_streams, b_pf_y_hot, b_pf_x_mlp, b_pf_post4_mlp, b_pf_sh_gate, b_pf_topk, b_pf_work;
  uint8_t *nvme_ring = nullptr;
  size_t   nvme_ring_bytes = 0;
  int  mtp_k = 3;
  int  gdn_idx[N_LAYERS] = {};

  // Pre-recorded VRAM command buffers (Lever 1/5: M=1 decode; Lever 8/9: Batched M=16 prefill & M=4 verify!)
  B70Recorded rec_batchA[N_LAYERS];
  B70Recorded rec_batchB[N_LAYERS][TOPK + 1];
  B70Recorded rec_lmhead;
  B70Recorded rec_lmhead_tk32;
  B70Recorded rec_final_only;

  static constexpr int MAX_M = 16;
  static constexpr int MAX_G = 160;
  static constexpr int N_GRP_BUCKETS = 6;
  struct BatchedPlan {
    int M = 0;
    int Mp = 0;
    int bucket_G[N_GRP_BUCKETS] = {0};
    B70Recorded batchA[N_LAYERS];
    B70Recorded batchB[N_LAYERS][N_GRP_BUCKETS];
    B70Recorded final_only;
    B70Recorded final_lmhead_all;  // argmax for all M tokens (M <= 8)
    B70Recorded final_lmhead_tk32; // top-32 (ids+logits = 256 B/row) for all M tokens!
  };
  BatchedPlan plan16, plan8, plan6, plan4;
  BatchedPlan plan_multi[MAX_SLOTS + 1]; // M = 1..4 multi-slot continuous batching!
  B70Buf      b_multi_meta;              // 256 B: +0 slot_arr[4], +16 pos_arr[4], +32 kv_base_arr[4]
  B70Buf      b_pos_cur; // [16] i32 (pos_ptr[0] = cur_pos)
  bool        is_whole[N_LAYERS];
  B70Buf      layer_exp_va_buf[N_LAYERS]; // [512] u64 expert VAs for whole-resident layers
  int         n_whole_layers = 0;

  // PLE weights & scratch on B70 VRAM (runs inside Layer 1 — ZERO USB round-trip!)
  uint64_t ple_key_proj = 0, ple_val_proj = 0, ple_norm_key = 0, ple_norm_query = 0, ple_norm_conv = 0, ple_conv_w = 0;
  B70Buf   b_ple_emb, b_ple_key, b_ple_val, b_ple_gated, b_ple_normed_c, b_ple_conv_state;

  // Model weights in B70 VRAM
  LayerVA layers[N_LAYERS];
  HcWeightsVA final_hc;
  Exl3MatVA lm_head;
  int max_ctx = 16384;
  int cur_pos = 0;

  // Hot experts in B70 VRAM: expert_b70_va[gid] = VA if resident, else 0
  // Lever 11B: Online Same-Layer B70 VRAM Expert Promotion (true dynamic 3-tier hierarchical LRU!)
  struct B70VramSlot { uint64_t va; int gid; uint64_t last_tick; };
  std::vector<uint64_t>    expert_b70_va;
  std::vector<B70VramSlot> b70_layer_slots[N_LAYERS];
  std::vector<int>         b70_slot_idx;
  std::vector<uint32_t>    ram_dec_hits;
  std::vector<uint64_t>    router_tot_counts;
  uint64_t                 b70_lru_tick   = 0;
  uint64_t                 b70_promotions = 0;
  int                      promo_thresh   = 16;
  int                      promo_max_step = 0;
  int                      promo_pin_pct  = 90; // pin top 90% of each layer's initial B70 experts so 128K prefill NEVER regresses!
  int n_b70_experts = 0;
  int n_ram_slots   = 0;

  // B70 scratch buffers (persistent VA/VRAM)
  B70Buf b_streams;    // [4, 2560] fp32
  B70Buf b_normed;     // [10240] fp32
  B70Buf b_t320;       // [320] fp32
  B70Buf b_post4;      // [4] fp32 (attn or mlp)
  B70Buf b_post4_mlp;  // [4] fp32 (kept across split)
  B70Buf b_x_sub;      // [2560] fp16 (attn or mlp input)
  B70Buf b_xh;         // [6144] fp16 (input hadamard scratch)
  B70Buf b_part;       // [32 * 248320] fp32? wait: for lm_head P=4 -> 4*248320*4 = 3.97 MB! For dense P=16*12288*4 = 786 KB!
  B70Buf b_y_sub;      // [2560] fp32
  // GDN / QSA scratch
  B70Buf b_qkv_raw, b_qkv_conv, b_z_raw, b_a48, b_b48, b_gdn_out16;
  B70Buf b_qg_raw, b_k_raw, b_v_raw, b_q_rot, b_g_rot, b_qsa_out16;
  // MoE / Shared scratch
  B70Buf b_router_out; // [512] fp32
  B70Buf b_sh_gate_val;// [1] fp32
  B70Buf b_sh_g, b_sh_u, b_sh_xhd, b_sh_y;
  B70Buf b_hot_ptrs;   // [16] u64
  B70Buf b_hot_ws;     // [16] f32
  B70Buf b_moe_xhgu;   // [10 * 2 * 2560] fp16
  B70Buf b_moe_pgu;    // [10 * 2 * 16 * 640] fp32
  B70Buf b_moe_xhd;    // [10 * 640] fp16
  B70Buf b_moe_pd;     // [10 * 8 * 2560] fp32
  B70Buf b_y_cold;     // [2560] fp32
  // Batched Grouped MoE + QSA Sparse Indexer scratch
  B70Buf b_grp_meta;   // 8192 B: +0 n_grps, +64 ptrs[160], +1344 toks[640], +3904 ws[640], +6464 cnt[160]
  B70Buf b_exp_map;    // 4096 B: [528] i32
  B70Buf b_moe_xhgu_m, b_moe_pgu_m, b_moe_xhd_m, b_moe_pd_m;
  B70Buf b_idx_qk_m, b_idx_q_m, b_idx_scores_m, b_idx_sel_m;
  // LM head & argmax scratch
  B70Buf b_logits;     // [248320] fp32
  B70Buf b_am_val;     // [256] fp32
  B70Buf b_am_idx;     // [256] i32
  B70Buf b_am_out;     // [1] i32

  // Lever 9: Whole-Resident MTP (mtp.layers.0) + Exact Zero-Copy GDN/PLE Rollback
  uint64_t    mtp_enorm = 0, mtp_hnorm = 0;
  Exl3MatVA   mtp_fc_emb, mtp_fc_hid;
  HcWeightsVA mtp_final_hc;
  LayerVA     mtp_L0;
  B70Buf      mtp_exp_arena, mtp_exp_va_buf;
  B70Buf      b_tok_emb_m, b_mtp_pending_h, b_mtp_streams;
  B70Buf      b_mtp_enorm, b_mtp_hnorm, b_mtp_fe, b_mtp_fh, b_mtp_xh_k5, b_mtp_pos;
  B70Buf      b_ckpt_gdn_S, b_ckpt_gdn_conv, b_ckpt_ple_conv;
  B70Buf      b_save_gdn_qkv, b_save_gdn_a, b_save_gdn_b, b_save_ple_nc;
  B70Recorded rec_ckpt_save, rec_ckpt_replay[8];
  B70Recorded rec_mtp_draft_first, rec_mtp_draft_next;
  B70Recorded rec_mtp_draft_first_tk32, rec_mtp_draft_next_tk32;
  B70Recorded rec_mtp_catchup_1, rec_mtp_catchup_4, rec_mtp_catchup_8, rec_mtp_catchup_16;
  B70Recorded rec_mtp_post_verify[9];

  // Reusable host staging buffer for loading weights
  std::vector<uint8_t> load_tmp;
  // Previous layer pending combine state (fused into start of next layer's Batch A!)
  bool pending_combine = false;
  int  pending_n_hot = 0;
  bool pending_has_cold = false;
  float pending_sh_gate = 0.0f;

  Qwen38Stats stats;

  void read_file_exact(int fd, void *dst, size_t n, uint64_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0;
    while (got < n) {
      ssize_t r = pread(fd, p + got, n - got, (off_t)(off + got));
      if (r <= 0) { fprintf(stderr, "qwen38: pread failed at off=%llu\n", (unsigned long long)(off + got)); exit(1); }
      got += (size_t)r;
    }
  }

  // Upload a tensor from safetensors into a contiguous dense VRAM arena (sub-allocated from a large 2MiB buffer!)
  B70Buf dense_arena;
  uint64_t dense_off = 0;
  uint64_t upload_dense(const std::string &name) {
    const TensorLoc &tl = named.at(name);
    uint64_t aligned_off = (dense_off + 255ULL) & ~255ULL;
    if (aligned_off + tl.nbytes > dense_arena.size) {
      fprintf(stderr, "qwen38: dense_arena overflow at %s!\n", name.c_str()); exit(1);
    }
    if (load_tmp.size() < tl.nbytes) load_tmp.resize(tl.nbytes);
    read_file_exact(shard_fds[tl.shard], load_tmp.data(), tl.nbytes, tl.offset);
    if (tl.nbytes >= 16384) {
      if (b70_h2d_fast(b70, dense_arena.va + aligned_off, load_tmp.data(), tl.nbytes) != 0) {
        fprintf(stderr, "qwen38: h2d_fast failed on %s!\n", name.c_str()); exit(1);
      }
    } else {
      b70_vwrite(b70, dense_arena.vram + aligned_off, load_tmp.data(), tl.nbytes);
    }
    dense_off = aligned_off + tl.nbytes;
    return dense_arena.va + aligned_off;
  }

  Exl3MatVA upload_exl3(const std::string &pfx, int K_dim, int N_dim) {
    Exl3MatVA m;
    m.trellis = upload_dense(pfx + ".trellis");
    m.suh     = upload_dense(pfx + ".suh");
    m.svh     = upload_dense(pfx + ".svh");
    m.K_dim = K_dim; m.N_dim = N_dim;
    return m;
  }

  // Helpers: decomposed EXL3 K=6 matvec stages so independent GEMVs (qkv||z, q||k||v, sh_gate||sh_up||routed) run CONCURRENTLY!
  int exl3_k6_pe(const Exl3MatVA &m, int P) const {
    if (!use_esimd || !k_es_k6) return P;
    if (m.N_dim == 10240 || m.N_dim == 12288 || m.N_dim == 6144) return 16;
    if (m.N_dim == 512) return 32;
    return P;
  }

  void emit_exl3_k6_had(uint64_t x_va, const Exl3MatVA &m, uint64_t xh_va, int flush_after) {
    uint64_t a_had[3] = {x_va, m.suh, xh_va};
    if (use_esimd && k_es_k6) {
      b70_batch_dispatch(b70, k_es_had, m.K_dim / 128, 1, 1, 1, 1, 1, a_had, 3, flush_after);
    } else {
      b70_batch_dispatch(b70, k_had, m.K_dim / 128, 1, 1, 32, 1, 1, a_had, 3, flush_after);
    }
  }

  void emit_exl3_k6_sk(uint64_t xh_va, const Exl3MatVA &m, uint64_t part_va, int P, int flush_after) {
    int Pe = exl3_k6_pe(m, P);
    uint64_t a_sk[6] = {xh_va, m.trellis, part_va, (uint64_t)m.K_dim, (uint64_t)m.N_dim, (uint64_t)Pe};
    if (use_esimd && k_es_k6) {
      uint32_t tot = (uint32_t)((m.N_dim / 64) * Pe);
      uint32_t lx  = (tot % 8u == 0u) ? 8u : 1u;
      b70_batch_dispatch(b70, k_es_k6, tot / lx, 1, 1, lx, 1, 1, a_sk, 6, flush_after);
    } else {
      b70_batch_dispatch(b70, k_k6, m.N_dim / 128, Pe, 1, 32, 1, 1, a_sk, 6, flush_after);
    }
  }

  void emit_exl3_k6_red(uint64_t part_va, const Exl3MatVA &m, uint64_t y_va, int P, int flush_after) {
    int Pe = exl3_k6_pe(m, P);
    uint64_t a_red[5] = {part_va, m.svh, y_va, (uint64_t)m.N_dim, (uint64_t)Pe};
    if (use_esimd && k_es_k6) {
      b70_batch_dispatch(b70, k_es_red, m.N_dim / 128, 1, 1, 1, 1, 1, a_red, 5, flush_after);
    } else {
      b70_batch_dispatch(b70, k_red, m.N_dim / 128, 1, 1, 32, 1, 1, a_red, 5, flush_after);
    }
  }

  void emit_exl3_k6(uint64_t x_va, const Exl3MatVA &m, uint64_t y_va, int P) {
    emit_exl3_k6_had(x_va, m, b_xh.va, 1);
    emit_exl3_k6_sk(b_xh.va, m, b_part.va, P, 1);
    emit_exl3_k6_red(b_part.va, m, y_va, P, 1);
  }

  void emit_exl3_k4_had(uint64_t x_va, const Exl3MatVA &m, uint64_t xh_va, int flush_after) {
    emit_exl3_k6_had(x_va, m, xh_va, flush_after);
  }
  void emit_exl3_k4_sk(uint64_t xh_va, const Exl3MatVA &m, uint64_t part_va, int P, int flush_after) {
    uint64_t a_sk[6] = {xh_va, m.trellis, part_va, (uint64_t)m.K_dim, (uint64_t)m.N_dim, (uint64_t)P};
    if (use_esimd && k_es_k4) {
      uint32_t tot = (uint32_t)((m.N_dim / 64) * P);
      uint32_t lx  = (tot % 8u == 0u) ? 8u : 1u;
      b70_batch_dispatch(b70, k_es_k4, tot / lx, 1, 1, lx, 1, 1, a_sk, 6, flush_after);
    } else {
      b70_batch_dispatch(b70, k_k4, m.N_dim / 128, P, 1, 32, 1, 1, a_sk, 6, flush_after);
    }
  }
  void emit_exl3_k4_red(uint64_t part_va, const Exl3MatVA &m, uint64_t y_va, int P, int flush_after) {
    uint64_t a_red[5] = {part_va, m.svh, y_va, (uint64_t)m.N_dim, (uint64_t)P};
    if (use_esimd && k_es_red) {
      b70_batch_dispatch(b70, k_es_red, m.N_dim / 128, 1, 1, 1, 1, 1, a_red, 5, flush_after);
    } else {
      b70_batch_dispatch(b70, k_red, m.N_dim / 128, 1, 1, 32, 1, 1, a_red, 5, flush_after);
    }
  }

  // Batched Xe2 XMX DPAS EXL3 K=6 / K=4 helpers (M <= 16, Mp = align4(M)!)
  void emit_dpas_had(uint64_t x_va, const Exl3MatVA &m, uint64_t xh_blk_va, int M, int Mp, int flush_after) {
    uint64_t a[6] = {x_va, m.suh, xh_blk_va, (uint64_t)M, (uint64_t)m.K_dim, (uint64_t)Mp};
    b70_batch_dispatch(b70, k_es_had_b, (uint32_t)(Mp * (m.K_dim / 128)), 1, 1, 1, 1, 1, a, 6, flush_after);
  }
  void emit_dpas_sk(uint64_t xh_blk_va, const Exl3MatVA &m, uint64_t part_va, int M, int Mp, int P, int is_k4, int flush_after) {
    bool use_m8 = ((Mp % 8) == 0) && (is_k4 ? (k_es_dpas_k4_m8 != nullptr) : (k_es_dpas_k6_m8 != nullptr));
    int mb = use_m8 ? 8 : 4;
    uint32_t tot = (uint32_t)((m.N_dim / 32) * (Mp / mb) * P);
    uint32_t lx  = (tot % 8u == 0u) ? 8u : 1u;
    uint64_t a[8] = {xh_blk_va, m.trellis, part_va, (uint64_t)M, (uint64_t)m.K_dim, (uint64_t)m.N_dim, (uint64_t)P, (uint64_t)Mp};
    B70Kernel *kern = use_m8 ? (is_k4 ? k_es_dpas_k4_m8 : k_es_dpas_k6_m8)
                             : (is_k4 ? k_es_dpas_k4    : k_es_dpas_k6);
    b70_batch_dispatch(b70, kern, tot / lx, 1, 1, lx, 1, 1, a, 8, flush_after);
  }
  void emit_dpas_red(uint64_t part_va, const Exl3MatVA &m, uint64_t y_va, int M, int P, int flush_after) {
    uint64_t a[6] = {part_va, m.svh, y_va, (uint64_t)M, (uint64_t)m.N_dim, (uint64_t)P};
    b70_batch_dispatch(b70, k_es_red_b, (uint32_t)(M * (m.N_dim / 128)), 1, 1, 1, 1, 1, a, 6, flush_after);
  }
  void emit_dpas_k6(uint64_t x_va, const Exl3MatVA &m, uint64_t y_va, int M, int Mp, int P) {
    emit_dpas_had(x_va, m, b_xh.va, M, Mp, 1);
    emit_dpas_sk(b_xh.va, m, b_part.va, M, Mp, P, 0, 1);
    emit_dpas_red(b_part.va, m, y_va, M, P, 1);
  }

  // Helper: enqueue GatedResidual mix into current B70 batch (fused SiLU + 2*sigmoid -> ZERO gr_silu_post!)
  void emit_gr_mix_src(uint64_t streams_va, const HcWeightsVA &hc, uint64_t post_va, uint64_t mixed_va, int has_post) {
    uint64_t a_n[3] = {streams_va, hc.hc_norm, b_normed.va};
    b70_batch_dispatch(b70, k_gr_norm, HC_M, 1, 1, 32, 1, 1, a_n, 3, 1);
    uint64_t a_dn[6] = {hc.down, b_normed.va, b_t320.va, HC_DIM, f32_u64(0.25f), 1ULL}; // act_mode=1: SiLU
    b70_batch_dispatch(b70, k_gemv_f32_act, HC_R, 1, 1, 32, 1, 1, a_dn, 6, has_post ? 0 : 1);
    if (has_post) {
      uint64_t a_in[6] = {hc.inject, b_normed.va, post_va, HC_DIM, f32_u64(0.25f), 2ULL}; // act_mode=2: 2*sigmoid
      b70_batch_dispatch(b70, k_gemv_f32_act, HC_M, 1, 1, 32, 1, 1, a_in, 6, 1);
    }
    uint64_t a_up[4] = {hc.up, b_t320.va, b_normed.va, mixed_va};
    b70_batch_dispatch(b70, k_gr_up_coal, H_DIM, 1, 1, 32, 1, 1, a_up, 4, 1);
  }
  void emit_gr_mix(const HcWeightsVA &hc, uint64_t post_va, uint64_t mixed_va, int has_post) {
    emit_gr_mix_src(b_streams.va, hc, post_va, mixed_va, has_post);
  }

  void emit_final_hc(const HcWeightsVA &hc, uint64_t mixed_va) {
    emit_gr_mix(hc, b_post4.va, mixed_va, 0);
  }

  void flush_pending_combine_in_batch() {
    if (!pending_combine) return;
    uint64_t a_c[8] = {
      b_moe_pd.va, b_hot_ptrs.va, b_hot_ws.va,
      b_sh_y.va, pending_has_cold ? b_y_cold.va : 0ULL,
      b_y_sub.va, (uint64_t)pending_n_hot, f32_u64(pending_sh_gate)
    };
    b70_batch_dispatch(b70, k_m_comb, H_DIM / 128, 1, 1, 32, 1, 1, a_c, 8, 1);
    uint64_t a_ap[3] = {b_streams.va, b_y_sub.va, b_post4_mlp.va};
    b70_batch_dispatch(b70, k_gr_apply, H_DIM / 32, 1, 1, 32, 1, 1, a_ap, 3, 1);
    pending_combine = false;
  }

  void reset_slot(int slot, int kv_base = 0) {
    if (slot < 0 || slot >= MAX_SLOTS) return;
    slots[slot].pos = 0;
    slots[slot].kv_base = kv_base;
    slots[slot].ple_hist[0] = EOS_ID;
    slots[slot].ple_hist[1] = EOS_ID;
    slots[slot].active = true;
    if (k_zero_u4) {
      b70_batch_begin(b70);
      auto emit_z = [&](uint64_t va, size_t nbytes) {
        uint32_t nu4 = (uint32_t)(nbytes / 16ULL);
        uint64_t az[2] = {va, (uint64_t)nu4};
        b70_batch_dispatch(b70, k_zero_u4, (nu4 + 255u) / 256u, 1, 1, 256, 1, 1, az, 2, 0);
      };
      emit_z(b_ple_conv_state.va + (uint64_t)slot * (9ULL * HC_DIM * 4ULL), 9ULL * HC_DIM * 4ULL);
      if (slot == 0 && has_mtp) emit_z(b_mtp_pending_h.va, HC_DIM * 4ULL);
      for (int l = 0; l < N_LAYERS; ++l) {
        if (!layers[l].is_qsa) {
          emit_z(layers[l].gdn_conv_state + (uint64_t)slot * (3ULL * 10240ULL * 4ULL), 3ULL * 10240ULL * 4ULL);
          emit_z(layers[l].gdn_S          + (uint64_t)slot * (48ULL * 128ULL * 128ULL * 4ULL), 48ULL * 128ULL * 128ULL * 4ULL);
        }
      }
      b70_batch_submit(b70, 10.0);
    } else {
      std::vector<uint8_t> zeros(3 * 1024 * 1024, 0);
      b70_h2d_fast(b70, b_ple_conv_state.va + (uint64_t)slot * (9ULL * HC_DIM * 4ULL), zeros.data(), 9 * HC_DIM * 4);
      if (slot == 0 && has_mtp) b70_h2d_fast(b70, b_mtp_pending_h.va, zeros.data(), HC_DIM * 4);
      for (int l = 0; l < N_LAYERS; ++l) {
        if (!layers[l].is_qsa) {
          b70_h2d_fast(b70, layers[l].gdn_conv_state + (uint64_t)slot * (3ULL * 10240ULL * 4ULL), zeros.data(), 3 * 10240 * 4);
          b70_h2d_fast(b70, layers[l].gdn_S          + (uint64_t)slot * (48ULL * 128ULL * 128ULL * 4ULL), zeros.data(), 48 * 128 * 128 * 4);
        }
      }
    }
    if (slot == 0) {
      cur_pos = 0;
      pending_combine = false;
      ple.reset();
    }
  }

  // Promote hottest repeated RAM-LRU experts into same-layer coldest dynamic B70 VRAM slots (called when B70 GPU is idle!)
  void promote_decode_candidates(std::vector<std::pair<uint32_t, int>> &cands) {
    if (promo_max_step <= 0 || cands.empty() || n_b70_experts <= 0) return;
    std::sort(cands.begin(), cands.end(), [](const auto &a, const auto &b) { return a.first > b.first; });
    int promoted = 0;
    for (const auto &[cnt, gid] : cands) {
      if (promoted >= promo_max_step) break;
      if (expert_b70_va[gid] != 0ULL) continue;
      int l = gid / N_EXPERT;
      if (is_whole[l] || b70_layer_slots[l].empty()) continue;
      auto it = lru.key_to_slot.find(gid);
      if (it == lru.key_to_slot.end()) continue;
      int ram_slot = it->second;
      // Pick least-recently-used B70 slot in the tail dynamic zone of layer `l` (top promo_pin_pct% stays pinned for 128K prefill!)
      auto &ls = b70_layer_slots[l];
      int n_ls = (int)ls.size();
      int start_i = (n_ls * promo_pin_pct) / 100;
      if (start_i >= n_ls) continue;
      int vic_i = start_i;
      uint64_t min_tk = ls[start_i].last_tick;
      for (int i = start_i + 1; i < n_ls; ++i) {
        if (ls[i].last_tick < min_tk) { min_tk = ls[i].last_tick; vic_i = i; }
      }
      // Anti-thrash: never evict a B70 expert used in the last 40 decode steps!
      if (min_tk + 40ULL >= b70_lru_tick) continue;
      uint64_t dst_va = ls[vic_i].va;
      int old_gid = ls[vic_i].gid;
      if (b70_h2d_fast_nowait(b70, dst_va, lru.arena + (size_t)ram_slot * RAM_EXPERT_STRIDE, EXPERT_BLOB_BYTES) != 0) {
        break;
      }
      expert_b70_va[old_gid] = 0ULL;
      b70_slot_idx[old_gid]  = -1;
      ram_dec_hits[old_gid]  = 0;
      expert_b70_va[gid]     = dst_va;
      b70_slot_idx[gid]      = vic_i;
      ls[vic_i].gid          = gid;
      ls[vic_i].last_tick    = b70_lru_tick;
      ram_dec_hits[gid]      = 0;
      lru.invalidate_gid(gid);
      promoted++;
      b70_promotions++;
    }
    if (promoted > 0) {
      b70_batch_wait(b70, 10.0);
    }
  }

  void reset_kv_and_state() {
    reset_slot(0, 0);
  }

  bool init(const char *manifest_path, const char *libusb_path,
            int req_b70_experts, int req_ram_slots, int req_max_ctx, int whole_layers) {
    init_mul1_lut();
    max_ctx = req_max_ctx;
    double t_start = now_ms();

    // 1. Parse binary manifest
    FILE *fp = fopen(manifest_path, "rb");
    if (!fp) { fprintf(stderr, "qwen38: cannot open %s\n", manifest_path); return false; }
    char magic[4]; uint32_t ver, n_shards, n_named, n_kerns;
    fread(magic, 1, 4, fp);
    fread(&ver, 4, 1, fp); fread(&n_shards, 4, 1, fp); fread(&n_named, 4, 1, fp); fread(&n_kerns, 4, 1, fp);
    if (memcmp(magic, "Q38M", 4) != 0) { fprintf(stderr, "bad manifest magic\n"); fclose(fp); return false; }
    for (uint32_t i = 0; i < n_shards; ++i) {
      uint32_t sl; fread(&sl, 4, 1, fp);
      std::string s(sl, '\0'); fread(&s[0], 1, sl, fp);
      shard_paths.push_back(s);
      int fd = open(s.c_str(), O_RDONLY);
      if (fd < 0) { fprintf(stderr, "qwen38: cannot open shard %s\n", s.c_str()); fclose(fp); return false; }
      // Keep F_NOCACHE on model weight shards (avoid polluting page cache with 2.4MB expert blobs),
      // but allow OS page cache on ngram_embedding.safetensors (hot vocab n-grams are only a few MB -> ple 2.8ms -> 0.3ms!)
      if (s.find("ngram_embedding") == std::string::npos) fcntl(fd, F_NOCACHE, 1);
      shard_fds.push_back(fd);
      // Separate decode-only fd with OS page cache enabled (default) so free unified RAM acts as a
      // zero-mlock Tier 2.5 cache for cold decode tail experts while prefill stays strictly F_NOCACHE=1!
      int dfd = open(s.c_str(), O_RDONLY);
      if (dfd < 0) dfd = fd;
      else {
        const char *dnc = getenv("B70_DEC_NOCACHE");
        if (dnc && dnc[0] == '1' && s.find("ngram_embedding") == std::string::npos) fcntl(dfd, F_NOCACHE, 1);
      }
      decode_shard_fds.push_back(dfd);
    }
    for (uint32_t i = 0; i < n_named; ++i) {
      uint32_t nl, sid; uint64_t off, nb;
      fread(&nl, 4, 1, fp); fread(&sid, 4, 1, fp); fread(&off, 8, 1, fp); fread(&nb, 8, 1, fp);
      std::string nm(nl, '\0'); fread(&nm[0], 1, nl, fp);
      named[nm] = TensorLoc{sid, off, nb};
    }
    expert_locs.resize(24576);
    for (int i = 0; i < 24576; ++i) {
      uint32_t sid; uint64_t off;
      fread(&sid, 4, 1, fp); fread(&off, 8, 1, fp);
      expert_locs[i] = {sid, off};
    }
    prior.resize(24576);
    fread(prior.data(), 4, 24576, fp);

    // 2. Open B70 & upload .data.const + all 23 kernels
    b70 = b70_open(libusb_path, 1);
    if (!b70) { fclose(fp); return false; }
    uint32_t clen; fread(&clen, 4, 1, fp);
    uint64_t const_va = 0;
    if (clen) {
      std::vector<uint8_t> cd(clen); fread(cd.data(), 1, clen, fp);
      B70Buf cb = b70_alloc(b70, clen, 1, 0);
      b70_vwrite(b70, cb.vram, cd.data(), clen);
      const_va = cb.va;
    }
    for (uint32_t i = 0; i < n_kerns; ++i) {
      uint32_t kl; fread(&kl, 4, 1, fp);
      std::string kn(kl, '\0'); fread(&kn[0], 1, kl, fp);
      B70Kernel bk; memset(&bk, 0, sizeof(bk));
      strncpy(bk.name, kn.c_str(), sizeof(bk.name) - 1);
      bk.const_va = const_va;
      uint32_t np, ilen;
      fread(&bk.simd, 4, 1, fp); fread(&bk.inline_size, 4, 1, fp); fread(&bk.skip, 4, 1, fp);
      fread(&bk.local_channels, 4, 1, fp); fread(&bk.ct_size, 4, 1, fp);
      fread(&np, 4, 1, fp); fread(&ilen, 4, 1, fp);
      bk.n_payload = (int)np;
      for (uint32_t j = 0; j < np; ++j) {
        fread(&bk.payload[j].arg_type, 4, 1, fp);
        fread(&bk.payload[j].arg_index, 4, 1, fp);
        fread(&bk.payload[j].offset, 4, 1, fp);
        fread(&bk.payload[j].size, 4, 1, fp);
        fread(&bk.payload[j].source_offset, 4, 1, fp);
      }
      std::vector<uint8_t> isa(ilen); fread(isa.data(), 1, ilen, fp);
      b70_register_kernel(b70, &bk, isa.data(), ilen);
      K[kn] = bk;
    }
    fclose(fp);

    k_copy = &K.at("copy_u4"); b70_set_copy_kernel(b70, k_copy);
    k_had = &K.at("exl3_had_in"); k_k4 = &K.at("exl3_k4_splitk"); k_k6 = &K.at("exl3_k6_splitk"); k_red = &K.at("exl3_reduce_fwht");
    k_m_had = &K.at("moe_k4_had_gu"); k_m_gu = &K.at("moe_k4_gu_splitk"); k_m_sw = &K.at("moe_k4_swiglu_hadd");
    k_m_dn = &K.at("moe_k4_down_splitk"); k_m_comb = &K.at("moe_k4_down_combine");
    k_sh_sw = &K.at("shared_swiglu_hadd"); k_gemv_f32 = &K.at("f16_gemv_f32in"); k_gemv_f16 = &K.at("f16_gemv_f16in");
    k_gr_norm = &K.at("gr_rmsnorm"); k_gr_silu = &K.at("gr_silu_post"); k_gr_up = &K.at("gr_up_mix"); k_gr_apply = &K.at("gr_apply");
    k_gdn_conv = &K.at("gdn_conv_silu"); k_gdn_step = &K.at("gdn_delta_norm_step");
    k_qsa_nr = &K.at("qsa_norm_rope_kv"); k_qsa_attn = &K.at("qsa_decode_attn");
    k_am1 = &K.at("argmax_stage1"); k_am2 = &K.at("argmax_stage2");
    k_init_sram = &K.at("init_streams_from_sram");
    k_pack_d2h = &K.at("pack_batchA_d2h");
    k_qsa_nr_dyn = &K.at("qsa_norm_rope_kv_dyn");
    k_qsa_attn_dyn = &K.at("qsa_decode_attn_dyn");
    k_m_comb_dyn = &K.at("moe_k4_down_combine_dyn");
    k_init_sram_ple = &K.at("init_streams_and_ple");
    k_ple_gate = &K.at("ple_gate_norm");
    k_ple_conv = &K.at("ple_dilated_conv_add");
    k_router_whole = &K.at("router_topk10_whole");
    k_gr_up_coal = &K.at("gr_up_mix_coal");
    k_m_comb_apply_dyn = &K.at("moe_k4_down_combine_apply_dyn");
    k_gemv_f32_act = &K.at("f16_gemv_f32in_act");
    k_m_hot_sh_comb = &K.at("moe_k4_hot_shared_combine");
    k_add_cold_apply = &K.at("add_cold_and_gr_apply");
    const char *eenv = getenv("B70_ESIMD");
    use_esimd = !(eenv && eenv[0] == '0');
    if (K.count("esimd_k6_splitk")) {
      k_es_had  = &K.at("esimd_had_in");
      k_es_k6   = &K.at("esimd_k6_splitk");
      k_es_k4   = &K.at("esimd_k4_splitk");
      k_es_red  = &K.at("esimd_reduce_fwht");
      k_es_m_gu = &K.at("esimd_moe_gu");
      k_es_m_dn = &K.at("esimd_moe_down");
    } else {
      use_esimd = false;
    }
    if (K.count("esimd_Dpas_k6") && K.count("esimd_Dpas_moe_gu") && K.count("gdn_delta_norm_batch")) {
      k_b_init         = &K.at("init_streams_and_ple_batch");
      k_b_pack_d2h     = &K.at("pack_batchA_d2h_batch");
      k_b_gemm_f32_act = &K.at("f16_gemm_f32in_act_batch");
      k_b_gemm_f16     = &K.at("f16_gemm_f16in_batch");
      k_b_gr_norm      = &K.at("gr_rmsnorm_batch");
      k_b_gr_up        = &K.at("gr_up_mix_coal_batch");
      k_b_gr_apply     = &K.at("gr_apply_batch");
      k_b_ple_gate     = &K.at("ple_gate_norm_batch");
      k_b_ple_conv     = &K.at("ple_dilated_conv_add_batch");
      k_b_gdn_conv     = &K.at("gdn_conv_silu_batch");
      k_b_gdn_step     = &K.at("gdn_delta_norm_batch");
      k_b_qsa_nr       = &K.at("qsa_norm_rope_kv_batch");
      k_b_qsa_attn     = &K.at("qsa_causal_attn_batch");
      k_b_idx_qk       = &K.at("qsa_idx_qk_update");
      k_b_idx_pool     = &K.at("qsa_idx_pool_blocks");
      k_b_idx_score    = &K.at("qsa_idx_score_blocks");
      k_b_idx_top512   = &K.at("qsa_idx_select_top512");
      k_b_sh_sw        = &K.at("shared_swiglu_hadd_batch_blk");
      k_b_m_had        = &K.at("moe_k4_had_gu_grp");
      k_b_m_sw         = &K.at("moe_k4_swiglu_hadd_grp");
      k_b_m_comb       = &K.at("moe_k4_combine_apply_grp_batch");
      k_b_rt_whole     = &K.at("router_topk10_group_whole_batch");
      k_b_am1          = &K.at("argmax_stage1_batch");
      k_b_am2          = &K.at("argmax_stage2_batch");
      k_es_had_b       = &K.at("esimd_had_in_batch");
      k_es_red_b       = &K.at("esimd_reduce_fwht_batch");
      k_es_dpas_k6     = &K.at("esimd_Dpas_k6");
      k_es_dpas_k4     = &K.at("esimd_Dpas_k4");
      if (K.count("esimd_Dpas_k6_m8")) k_es_dpas_k6_m8 = &K.at("esimd_Dpas_k6_m8");
      if (K.count("esimd_Dpas_k4_m8")) k_es_dpas_k4_m8 = &K.at("esimd_Dpas_k4_m8");
      k_es_dpas_m_gu   = &K.at("esimd_Dpas_moe_gu");
      k_es_dpas_m_dn   = &K.at("esimd_Dpas_moe_dn");
      has_batch_dpas   = true;
    }
    if (has_batch_dpas && K.count("exl3_k5_splitk_batch") && K.count("gdn_delta_replay_batch")) {
      k_mtp_norms_1   = &K.at("mtp_pre_fc_norms");
      k_mtp_norms_sh  = &K.at("mtp_pre_fc_norms_shifted");
      k_mtp_add_1     = &K.at("mtp_add_eh");
      k_mtp_add_b     = &K.at("mtp_add_eh_batch");
      k_b_had_row     = &K.at("exl3_had_in_row_batch");
      k_b_k5          = &K.at("exl3_k5_splitk_batch");
      k_b_qsa_kv_only = &K.at("qsa_kv_only_batch");
      k_b_idx_k_only  = &K.at("qsa_idx_k_only_batch");
      k_ple_replay    = &K.at("ple_conv_replay_only");
      k_gdn_conv_rep  = &K.at("gdn_conv_replay_batch");
      k_gdn_delta_rep = &K.at("gdn_delta_replay_batch");
    }
    if (K.count("f16_gemm_f32in_act_b4") && K.count("add_cold_and_gr_apply_batch")) {
      k_b_gemm_f32_b4     = &K.at("f16_gemm_f32in_act_b4");
      k_b_gemm_f16_b4     = &K.at("f16_gemm_f16in_b4");
      k_b_gr_up_b4        = &K.at("gr_up_mix_coal_b4");
      k_b_m_hot_sh_comb   = &K.at("moe_k4_hot_shared_combine_grp_batch");
      k_b_add_cold_apply  = &K.at("add_cold_and_gr_apply_batch");
    }
    if (K.count("gdn_delta_norm_batch_fast") && K.count("gdn_rmsnorm_gate_batch")) {
      k_b_gdn_fast = &K.at("gdn_delta_norm_batch_fast");
      k_b_gdn_norm = &K.at("gdn_rmsnorm_gate_batch");
    }
    if (K.count("qsa_norm_rope_kv_q8_batch") && K.count("qsa_causal_attn_q8_batch") &&
        K.count("qsa_kv_only_q8_batch") && K.count("qsa_idx_qk_update_ring") &&
        K.count("qsa_idx_pool_blocks_ring") && K.count("qsa_idx_score_blocks_off") &&
        K.count("qsa_idx_select_top512_fast")) {
      k_b_qsa_nr_q8       = &K.at("qsa_norm_rope_kv_q8_batch");
      k_b_qsa_kv_only_q8  = &K.at("qsa_kv_only_q8_batch");
      k_b_qsa_attn_q8     = &K.at("qsa_causal_attn_q8_batch");
      if (K.count("qsa_causal_attn_q8_gqa2")) {
        const char *ge = getenv("B70_PF_GQA2");
        if (!(ge && ge[0] == '0')) k_b_qsa_attn_q8_gqa2 = &K.at("qsa_causal_attn_q8_gqa2");
      }
      if (K.count("qsa_causal_attn_q8_gqa4_dp4a")) {
        const char *gd = getenv("B70_PF_DP4A");
        if (!(gd && gd[0] == '0')) k_b_qsa_gqa4_dp4a = &K.at("qsa_causal_attn_q8_gqa4_dp4a");
      }
      if (K.count("qsa_causal_attn_q8_gqa4_dp4a_v2")) {
        const char *gv2 = getenv("B70_PF_DP4A_V2");
        if (!(gv2 && gv2[0] == '0')) k_b_qsa_gqa4_dp4a_v2 = &K.at("qsa_causal_attn_q8_gqa4_dp4a_v2");
      }
      if (K.count("topk32_stage1_batch") && K.count("topk32_stage2_batch")) {
        k_b_tk32_1 = &K.at("topk32_stage1_batch");
        k_b_tk32_2 = &K.at("topk32_stage2_batch");
      }
      k_b_idx_qk_ring     = &K.at("qsa_idx_qk_update_ring");
      k_b_idx_pool_ring   = &K.at("qsa_idx_pool_blocks_ring");
      k_b_idx_score_off   = &K.at("qsa_idx_score_blocks_off");
      k_b_idx_top512_fast = &K.at("qsa_idx_select_top512_fast");
      if (K.count("qsa_idx_select_top512_f16")) {
        const char *if16 = getenv("B70_PF_IDX_F16");
        if (!(if16 && if16[0] == '0')) k_b_idx_top512_f16 = &K.at("qsa_idx_select_top512_f16");
      }
      if (K.count("gather_emb_bf16_batch")) {
        const char *ge = getenv("B70_PF_GATHER_EMB");
        if (!(ge && ge[0] == '0')) k_pf_gather_emb = &K.at("gather_emb_bf16_batch");
      }
      if (K.count("zero_u4")) k_zero_u4 = &K.at("zero_u4");
      const char *q8env = getenv("B70_Q8_KV");
      use_q8_kv = !(q8env && q8env[0] == '0');
    }
    if (K.count("ple_dilated_conv_add_multi") && K.count("gdn_conv_silu_multi") &&
        K.count("gdn_delta_norm_multi") && K.count("qsa_norm_rope_kv_q8_multi") &&
        K.count("qsa_causal_attn_q8_multi")) {
      k_m_ple_conv    = &K.at("ple_dilated_conv_add_multi");
      k_m_gdn_conv    = &K.at("gdn_conv_silu_multi");
      k_m_gdn_delta   = &K.at("gdn_delta_norm_multi");
      k_m_qsa_nr_q8   = &K.at("qsa_norm_rope_kv_q8_multi");
      k_m_qsa_attn_q8 = &K.at("qsa_causal_attn_q8_multi");
      const char *msenv = getenv("B70_MULTI_SLOT");
      has_multi_slot = use_q8_kv && has_batch_dpas && !(msenv && msenv[0] == '0');
    }
    if (K.count("esimd_Dpas_k6_m16") && K.count("esimd_Dpas_k4_m16") && K.count("esimd_f16_gemm_dpas") &&
        K.count("esimd_Dpas_moe_gu16") && K.count("esimd_Dpas_moe_dn16") &&
        K.count("init_streams_from_vram_batch") && K.count("xport8_pack_f16_to_q8") &&
        K.count("moe_k4_accum_grp16_csr")) {
      k_es_dpas_k6_m16     = &K.at("esimd_Dpas_k6_m16");
      k_es_dpas_k4_m16     = &K.at("esimd_Dpas_k4_m16");
      k_es_f16_gemm        = &K.at("esimd_f16_gemm_dpas");
      k_es_dpas_m_gu16     = &K.at("esimd_Dpas_moe_gu16");
      k_es_dpas_m_dn16     = &K.at("esimd_Dpas_moe_dn16");
      k_pf_init_vram       = &K.at("init_streams_from_vram_batch");
      k_pf_gr_up_add       = &K.at("gr_up_add_normed_f16");
      k_pf_router_pk       = &K.at("router_topk10_pack");
      k_pf_x8_pack         = &K.at("xport8_pack_f16_to_q8");
      k_pf_x8_unpack_apply = &K.at("xport8_unpack_add_gr_apply");
      k_pf_sh_init_y       = &K.at("shared_gate_mul_init_y");
      k_pf_m_had16         = &K.at("moe_k4_had_gu_grp16");
      k_pf_m_sw16          = &K.at("moe_k4_swiglu_hadd_grp16");
      k_pf_m_acc16         = &K.at("moe_k4_accum_grp16_csr");
      if (K.count("xport4_pack_f16_to_q4") && K.count("xport4_unpack_add_gr_apply")) {
        k_pf_x4_pack         = &K.at("xport4_pack_f16_to_q4");
        k_pf_x4_unpack_apply = &K.at("xport4_unpack_add_gr_apply");
      }
      const char *fge = getenv("B70_PF_FUSE_GR");
      if (!(fge && fge[0] == '0')) {
        if (K.count("gr_apply_and_rmsnorm_f16"))         k_pf_gr_apply_norm = &K.at("gr_apply_and_rmsnorm_f16");
        if (K.count("xport4_unpack_apply_gr_norm_f16"))  k_pf_x4_apply_norm = &K.at("xport4_unpack_apply_gr_norm_f16");
      }
      if (K.count("esimd_Dpas_moe_gu64") && K.count("esimd_Dpas_moe_dn64") &&
          K.count("moe_k4_had_gu_grp64") && K.count("moe_k4_swiglu_hadd_grp64") && K.count("moe_k4_accum_grp64_csr")) {
        const char *m64e = getenv("B70_PF_MOE64");
        if (!(m64e && m64e[0] == '0')) {
          k_es_dpas_m_gu64 = &K.at("esimd_Dpas_moe_gu64");
          k_es_dpas_m_dn64 = &K.at("esimd_Dpas_moe_dn64");
          k_pf_m_had64     = &K.at("moe_k4_had_gu_grp64");
          k_pf_m_sw64      = &K.at("moe_k4_swiglu_hadd_grp64");
          k_pf_m_acc64     = &K.at("moe_k4_accum_grp64_csr");
        }
      }
      if (K.count("esimd_Dpas_k6_m64") && K.count("esimd_gdn_delta_pf") && K.count("esimd_f16_gemm_Dpas16")) {
        auto env_on = [](const char *k) { const char *v = getenv(k); return !(v && v[0] == '0'); };
        if (env_on("B70_PF_M64")) {
          k_es_dpas_k6_m64 = &K.at("esimd_Dpas_k6_m64");
          k_es_dpas_k4_m64 = &K.at("esimd_Dpas_k4_m64");
          k_es_dpas_k6_m32 = &K.at("esimd_Dpas_k6_m32");
        }
        if (env_on("B70_PF_K5M16"))  k_es_dpas_k5_m16 = &K.at("esimd_Dpas_k5_m16");
        if (env_on("B70_PF_F16D16")) {
          k_es_f16_gemm16  = &K.at("esimd_f16_gemm_Dpas16");
          k_es_red_act32   = &K.at("esimd_reduce_act32");
          if (K.count("esimd_f16_gemm_Dpas32") && env_on("B70_PF_F16D32")) {
            k_es_f16_gemm32 = &K.at("esimd_f16_gemm_Dpas32");
          }
          if (K.count("esimd_f16_gemm_Dpas64") && K.count("esimd_reduce_act16") && env_on("B70_PF_F16D64")) {
            k_es_f16_gemm64 = &K.at("esimd_f16_gemm_Dpas64");
            k_es_red_act16  = &K.at("esimd_reduce_act16");
          }
          const char *ge32 = getenv("B70_PF_GRUP32");
          if (K.count("esimd_gr_up_mix32") && ge32 && ge32[0] == '1') {
            k_es_gr_up32 = &K.at("esimd_gr_up_mix32");
          }
        }
        if (K.count("gdn_conv_silu_pf") && K.count("gdn_conv_state_save") && env_on("B70_PF_CONV_PF")) {
          k_pf_gdn_conv      = &K.at("gdn_conv_silu_pf");
          k_pf_gdn_conv_save = &K.at("gdn_conv_state_save");
        }
        if (env_on("B70_PF_L10D")) {
          if (env_on("B70_PF_2D") && K.count("esimd_f16_2d_Dpas32") && K.count("esimd_f16_2d_Dpas64") &&
              K.count("esimd_reduce_silu_f16") && K.count("esimd_gr_up_2d_Dpas32")) {
            k_es_f16_2d32     = &K.at("esimd_f16_2d_Dpas32");
            k_es_f16_2d64     = &K.at("esimd_f16_2d_Dpas64");
            k_es_red_silu_f16 = &K.at("esimd_reduce_silu_f16");
            k_es_gr_up_2d32   = &K.at("esimd_gr_up_2d_Dpas32");
          }
          const char *g8e = getenv("B70_PF_GDN8");
          if (g8e && g8e[0] == '1' && K.count("esimd_gdn_delta_pf8") && K.count("gdn_pre_norm_ab_pf")) {
            k_es_gdn_delta_pf8 = &K.at("esimd_gdn_delta_pf8");
            k_pf_gdn_pre_norm  = &K.at("gdn_pre_norm_ab_pf");
          }
          if (env_on("B70_PF_GDN4F") && K.count("esimd_gdn_delta_pf4f") && K.count("gdn_pre_norm_ab_pf")) {
            k_es_gdn_delta_pf4f = &K.at("esimd_gdn_delta_pf4f");
            k_pf_gdn_pre_norm   = &K.at("gdn_pre_norm_ab_pf");
          }
          const char *q12e = getenv("B70_PF_QSA12");
          if (q12e && q12e[0] == '1' && K.count("esimd_qsa_attn_gqa12_Dpas")) {
            k_es_qsa_gqa12 = &K.at("esimd_qsa_attn_gqa12_Dpas");
          }
          const char *q2e = getenv("B70_PF_QSA_DPAS");
          if (q2e && q2e[0] == '1' && K.count("esimd_qsa_dpas_g2")) {
            k_es_qsa_dpas_g2 = &K.at("esimd_qsa_dpas_g2");
          }
          const char *q4e = getenv("B70_PF_QSA_DPAS4");
          if (q4e && q4e[0] == '1' && K.count("esimd_qsa_dpas_g4")) {
            k_es_qsa_dpas_g4 = &K.at("esimd_qsa_dpas_g4");
          }
          if (env_on("B70_PF_IDX_DPAS") && K.count("esimd_idx_score_Dpas16")) {
            k_es_idx_score16 = &K.at("esimd_idx_score_Dpas16");
          }
          if (env_on("B70_PF_IDX_H4") && K.count("esimd_idx_score_Dpas8h4")) {
            k_es_idx_score8h4 = &K.at("esimd_idx_score_Dpas8h4");
          }
          if (env_on("B70_PF_IDX_F16") && K.count("esimd_idx_score_Dpas8h4_f16")) {
            k_es_idx_score8h4_f16 = &K.at("esimd_idx_score_Dpas8h4_f16");
          }
        }
        if (env_on("B70_PF_GDN_ES")) k_es_gdn_delta_pf = &K.at("esimd_gdn_delta_pf");
        if (env_on("B70_PF_GR16")) {
          k_pf_gr_norm_f16     = &K.at("gr_rmsnorm_f16_batch");
          k_pf_gr_up_h16       = &K.at("gr_up_add_normed_h16");
          k_pf_gemm_f16_act_b4 = &K.at("f16_gemm_f16in_act_b4");
        }
      }
      const char *pfenv = getenv("B70_PF_LM");
      has_pf_lm = use_q8_kv && !(pfenv && pfenv[0] == '0');
      if (const char *te = getenv("B70_PF_TMAX")) {
        int tv = atoi(te);
        if (tv >= 512 && tv <= 49152) pf_t_max = tv;
      }
      if (pf_t_max > max_ctx) pf_t_max = max_ctx;
    }
    if (K.count("ple_dilated_conv_add_multi") && K.count("gdn_delta_norm_multi") && K.count("qsa_causal_attn_q8_multi")) {
      k_m_ple_conv   = &K.at("ple_dilated_conv_add_multi");
      k_m_gdn_conv   = &K.at("gdn_conv_silu_multi");
      k_m_gdn_delta  = &K.at("gdn_delta_norm_multi");
      k_m_qsa_nr_q8  = &K.at("qsa_norm_rope_kv_q8_multi");
      k_m_qsa_attn_q8= &K.at("qsa_causal_attn_q8_multi");
    }
    const char *menv = getenv("B70_MTP");
    bool want_mtp = (k_b_k5 != nullptr) && named.count("mtp.pre_fc_norm_embedding") && !(menv && menv[0] == '0');
    fprintf(stderr, "qwen38: EXL3=%s | KV=%s(%d) | LayerMajorPrefill=%s(T=%d) | MTP=%s\n",
            use_esimd ? "Xe2-ESIMD" : "OpenCL",
            use_q8_kv ? "Q8_0" : "FP16", max_ctx,
            has_pf_lm ? "ON" : "OFF", has_pf_lm ? pf_t_max : 0,
            want_mtp ? "ON" : "OFF");

    // 3. Load tiny PLE n-gram hash metadata on CPU (all 66 MiB PLE dense weights run on B70 VRAM!)
    fprintf(stderr, "qwen38: loading PLE n-gram table metadata (PLE dense weights -> B70 VRAM)...\n");
    auto load_f16_as_f32 = [&](const std::string &nm, float add_bias = 0.0f) -> std::vector<float> {
      const TensorLoc &tl = named.at(nm);
      std::vector<uint16_t> raw(tl.nbytes / 2);
      read_file_exact(shard_fds[tl.shard], raw.data(), tl.nbytes, tl.offset);
      std::vector<float> out(raw.size());
      for (size_t i = 0; i < raw.size(); ++i) out[i] = fp16_to_f32(raw[i]) + add_bias;
      return out;
    };
    auto load_i64 = [&](const std::string &nm) -> std::vector<int64_t> {
      const TensorLoc &tl = named.at(nm);
      std::vector<int64_t> out(tl.nbytes / 8);
      read_file_exact(shard_fds[tl.shard], out.data(), tl.nbytes, tl.offset);
      return out;
    };
    ple.ngram_fd         = shard_fds[named.at("ngram.trellis").shard];
    ple.trellis_off      = named.at("ngram.trellis").offset;
    ple.head_offsets     = load_i64("ngram.head_offsets");
    ple.head_vocab_sizes = load_i64("ngram.head_vocab_sizes");
    ple.layer_mults      = load_i64("ngram.layer_multipliers");
    ple.head_bias        = load_f16_as_f32("ngram.head_bias");

    // 4. Allocate B70 VRAM scratch buffers (sized for MAX_M=16 so M=1 decode & M=16/M=4 batched share row 0!)
    b_streams    = b70_alloc(b70, (uint64_t)MAX_M * HC_DIM * 4, 1, 0);
    b_normed     = b70_alloc(b70, (uint64_t)MAX_M * HC_DIM * 4, 1, 0);
    b_t320       = b70_alloc(b70, (uint64_t)MAX_M * HC_R * 4, 1, 0);
    b_post4      = b70_alloc(b70, (uint64_t)MAX_M * 64, 1, 0);
    b_post4_mlp  = b70_alloc(b70, (uint64_t)MAX_M * 64, 1, 0);
    b_x_sub      = b70_alloc(b70, (uint64_t)MAX_M * H_DIM * 2, 1, 0);
    b_xh         = b70_alloc(b70, 4ULL * MAX_M * 6144 * 2, 1, 0); // 4 disjoint slots (192 KiB each) for concurrent had_in!
    b_part       = b70_alloc(b70, 12ULL << 20, 1, 1);             // 12 MiB large-page scratch (fits M=16 concurrent DPAS + M=5 LM head!)
    b_y_sub      = b70_alloc(b70, (uint64_t)MAX_M * H_DIM * 4, 1, 0);
    b_qkv_raw    = b70_alloc(b70, (uint64_t)MAX_M * 10240 * 4, 1, 0);
    b_qkv_conv   = b70_alloc(b70, (uint64_t)MAX_M * 10240 * 4, 1, 0);
    b_z_raw      = b70_alloc(b70, (uint64_t)MAX_M * 6144 * 4, 1, 0);
    b_a48        = b70_alloc(b70, (uint64_t)MAX_M * 48 * 4, 1, 0);
    b_b48        = b70_alloc(b70, (uint64_t)MAX_M * 48 * 4, 1, 0);
    b_gdn_out16  = b70_alloc(b70, (uint64_t)MAX_M * 6144 * 2, 1, 0);
    b_qg_raw     = b70_alloc(b70, (uint64_t)MAX_M * 12288 * 4, 1, 0);
    b_k_raw      = b70_alloc(b70, (uint64_t)MAX_M * 512 * 4, 1, 0);
    b_v_raw      = b70_alloc(b70, (uint64_t)MAX_M * 512 * 4, 1, 0);
    b_q_rot      = b70_alloc(b70, (uint64_t)MAX_M * 6144 * 4, 1, 0);
    b_g_rot      = b70_alloc(b70, (uint64_t)MAX_M * 6144 * 4, 1, 0);
    b_qsa_out16  = b70_alloc(b70, (uint64_t)MAX_M * 6144 * 2, 1, 0);
    b_router_out = b70_alloc(b70, (uint64_t)MAX_M * N_EXPERT * 4, 1, 0);
    b_sh_gate_val= b70_alloc(b70, (uint64_t)MAX_M * 64, 1, 0);
    b_sh_g       = b70_alloc(b70, (uint64_t)MAX_M * FF_DIM * 4, 1, 0);
    b_sh_u       = b70_alloc(b70, (uint64_t)MAX_M * FF_DIM * 4, 1, 0);
    b_sh_xhd     = b70_alloc(b70, (uint64_t)MAX_M * FF_DIM * 2, 1, 0);
    b_sh_y       = b70_alloc(b70, (uint64_t)MAX_M * H_DIM * 4, 1, 0);
    b_hot_ptrs   = b70_alloc(b70, 512, 1, 0);          // M=1 +0: hot_ptrs[10], +128: hot_ws[10]
    b_hot_ws     = b70_alloc(b70, 64, 1, 0);
    b_moe_xhgu   = b70_alloc(b70, TOPK * 2 * H_DIM * 2, 1, 0);
    b_moe_pgu    = b70_alloc(b70, TOPK * 2 * 16 * FF_DIM * 4, 1, 0);
    b_moe_xhd    = b70_alloc(b70, TOPK * FF_DIM * 2, 1, 0);
    b_moe_pd     = b70_alloc(b70, TOPK * 8 * H_DIM * 4, 1, 0);
    b_y_cold     = b70_alloc(b70, 16384, 1, 0);
    // Batched Grouped MoE + QSA Sparse Indexer scratch (~57 MiB)
    b_grp_meta     = b70_alloc(b70, 8192, 1, 0);
    b_exp_map      = b70_alloc(b70, 4096, 1, 0);
    b_moe_xhgu_m   = b70_alloc(b70, (uint64_t)MAX_G * 2ULL * 160ULL * 4ULL * 16ULL * 2ULL, 1, 1);
    b_moe_pgu_m    = b70_alloc(b70, (uint64_t)MAX_G * 2ULL * 8ULL * 4ULL * FF_DIM * 4ULL, 1, 1);
    b_moe_xhd_m    = b70_alloc(b70, (uint64_t)MAX_G * 40ULL * 4ULL * 16ULL * 2ULL, 1, 0);
    b_moe_pd_m     = b70_alloc(b70, (uint64_t)MAX_G * 4ULL * 4ULL * H_DIM * 4ULL, 1, 1);
    b_idx_qk_m     = b70_alloc(b70, (uint64_t)MAX_M * 640ULL * 4ULL, 1, 0);
    b_idx_q_m      = b70_alloc(b70, (uint64_t)MAX_M * 512ULL * 2ULL, 1, 0);
    b_idx_scores_m = b70_alloc(b70, (uint64_t)MAX_M * (uint64_t)(max_ctx / 4) * 4ULL, 1, 0);
    b_idx_sel_m    = b70_alloc(b70, (uint64_t)MAX_M * 512ULL * 4ULL, 1, 0);

    b_logits     = b70_alloc(b70, 8ULL << 20, 1, 1); // fits up to 8 rows of VOCAB=248320 fp32 (M=8 MTP verify!)
    b_am_val     = b70_alloc(b70, (uint64_t)MAX_M * 3072ULL * 4ULL, 1, 0);
    b_am_idx     = b70_alloc(b70, (uint64_t)MAX_M * 3072ULL * 4ULL, 1, 0);
    b_am_out     = b70_alloc(b70, (uint64_t)MAX_M * 256ULL, 1, 0);
    b_pos_cur    = b70_alloc(b70, 64, 1, 0);
    b_multi_meta = b70_alloc(b70, 256, 1, 0);
    // PLE scratch on B70 VRAM (slot 0 at offset 0; MAX_SLOTS=4 when multi-slot enabled!)
    int n_state_slots = has_multi_slot ? MAX_SLOTS : 1;
    b_ple_emb        = b70_alloc(b70, (uint64_t)MAX_M * H_DIM * 2, 1, 0);
    b_ple_key        = b70_alloc(b70, (uint64_t)MAX_M * HC_DIM * 4, 1, 0);
    b_ple_val        = b70_alloc(b70, (uint64_t)MAX_M * H_DIM * 4, 1, 0);
    b_ple_gated      = b70_alloc(b70, (uint64_t)MAX_M * HC_DIM * 4, 1, 0);
    b_ple_normed_c   = b70_alloc(b70, (uint64_t)MAX_M * HC_DIM * 4, 1, 0);
    b_ple_conv_state = b70_alloc(b70, (uint64_t)n_state_slots * 9ULL * HC_DIM * 4ULL, 1, 0);

    // 5. Upload ALL 48 dense layers + PLE (66 MiB) + final_hc + lm_head (+ MTP dense ~72 MiB) into 2MiB-mapped B70 VRAM!
    dense_arena = b70_alloc(b70, 4100ULL << 20, 1, 1);
    dense_off = 0;
    double td0 = now_ms();
    fprintf(stderr, "qwen38: uploading 48 dense layers + LM head to Intel Arc Pro B70...\n");
    int gdn_ctr = 0;
    for (int l = 0; l < N_LAYERS; ++l) {
      LayerVA &L = layers[l];
      L.is_qsa = (l % 4 == 3);
      gdn_idx[l] = L.is_qsa ? -1 : gdn_ctr++;
      std::string p = "L" + std::to_string(l);
      L.attn_hc = {
        upload_dense(p + ".attn_hyper_connection.hc_norm"),
        upload_dense(p + ".attn_hyper_connection.down"),
        upload_dense(p + ".attn_hyper_connection.up"),
        upload_dense(p + ".attn_hyper_connection.inject"),
      };
      L.mlp_hc = {
        upload_dense(p + ".mlp_hyper_connection.hc_norm"),
        upload_dense(p + ".mlp_hyper_connection.down"),
        upload_dense(p + ".mlp_hyper_connection.up"),
        upload_dense(p + ".mlp_hyper_connection.inject"),
      };
      if (!L.is_qsa) {
        L.gdn_qkv = upload_exl3(p + ".gdn.in_proj_qkv", H_DIM, 10240);
        L.gdn_z   = upload_exl3(p + ".gdn.in_proj_z",   H_DIM, 6144);
        L.gdn_out = upload_exl3(p + ".gdn.out_proj",    6144,  H_DIM);
        L.gdn_a      = upload_dense(p + ".gdn.in_proj_a.weight");
        L.gdn_b      = upload_dense(p + ".gdn.in_proj_b.weight");
        L.gdn_conv   = upload_dense(p + ".gdn.conv1d.weight");
        L.gdn_alog   = upload_dense(p + ".gdn.A_log");
        L.gdn_dtbias = upload_dense(p + ".gdn.dt_bias");
        L.gdn_norm   = upload_dense(p + ".gdn.norm.weight");
        B70Buf cs = b70_alloc(b70, (uint64_t)n_state_slots * 3ULL * 10240ULL * 4ULL, 1, 0);
        B70Buf st = b70_alloc(b70, (uint64_t)n_state_slots * 48ULL * 128ULL * 128ULL * 4ULL, 1, 1);
        L.gdn_conv_state = cs.va; L.gdn_conv_state_vram = cs.vram;
        L.gdn_S          = st.va; L.gdn_S_vram          = st.vram;
      } else {
        L.qsa_q = upload_exl3(p + ".qsa.q_proj", H_DIM, 12288);
        L.qsa_k = upload_exl3(p + ".qsa.k_proj", H_DIM, 512);
        L.qsa_v = upload_exl3(p + ".qsa.v_proj", H_DIM, 512);
        L.qsa_o = upload_exl3(p + ".qsa.o_proj", 6144,  H_DIM);
        L.qsa_qnorm = upload_dense(p + ".qsa.q_norm");
        L.qsa_knorm = upload_dense(p + ".qsa.k_norm");
        if (named.count(p + ".qsa.idx_qk.trellis")) {
          L.qsa_idx_qk  = upload_exl3(p + ".qsa.idx_qk", H_DIM, 640);
          L.qsa_idx_qln = upload_dense(p + ".qsa.idx_qln");
          L.qsa_idx_kln = upload_dense(p + ".qsa.idx_kln");
          uint64_t raw_sz = use_q8_kv ? (2048ULL * 128ULL * 2ULL) : ((uint64_t)max_ctx * 128ULL * 2ULL);
          L.idx_k_raw   = b70_alloc(b70, raw_sz, 1, 0).va;
          L.idx_k_pool  = b70_alloc(b70, (uint64_t)(max_ctx / 4) * 128ULL * 2ULL, 1, 1).va;
        }
        uint64_t kv_sz = use_q8_kv ? ((uint64_t)max_ctx * 2ULL * 272ULL) : ((uint64_t)max_ctx * 2ULL * 256ULL * 2ULL);
        L.kv_k = b70_alloc(b70, kv_sz, 1, 1).va;
        L.kv_v = b70_alloc(b70, kv_sz, 1, 1).va;
      }
      L.router      = upload_dense(p + ".router");
      L.shared_gate = upload_dense(p + ".shared_gate");
      L.sh_gate     = upload_exl3(p + ".shared.gate_proj", H_DIM, FF_DIM);
      L.sh_up       = upload_exl3(p + ".shared.up_proj",   H_DIM, FF_DIM);
      L.sh_down     = upload_exl3(p + ".shared.down_proj", FF_DIM, H_DIM);
      if ((l + 1) % 12 == 0) {
        fprintf(stderr, "  dense layer %d/48 uploaded (%.2f GiB, %.1f s)\n", l + 1, dense_off / 1073741824.0, (now_ms() - td0) / 1000.0);
      }
    }
    final_hc = {
      upload_dense("final_hc.hc_norm"),
      upload_dense("final_hc.down"),
      upload_dense("final_hc.up"),
      0ULL,
    };
    lm_head = upload_exl3("lm_head", H_DIM, VOCAB);
    ple_key_proj   = upload_dense("ple.key_proj.weight");
    ple_val_proj   = upload_dense("ple.value_proj.weight");
    ple_norm_key   = upload_dense("ple.norm_key.weight");
    ple_norm_query = upload_dense("ple.norm_query.weight");
    ple_norm_conv  = upload_dense("ple.norm_conv.weight");
    ple_conv_w     = upload_dense("ple.conv1d.weight");
    fprintf(stderr, "qwen38: dense + PLE + LM head done: %.2f GiB in %.1f s (%.1f MB/s)\n",
            dense_off / 1073741824.0, (now_ms() - td0) / 1000.0,
            (dense_off / 1e6) / ((now_ms() - td0) / 1000.0));

    // 5b. Upload Whole-Resident MTP (mtp.layers.0 dense + 512 routed experts + KV + exact rollback buffers ~1.41 GiB)!
    if (want_mtp) {
      double tm0 = now_ms();
      mtp_enorm = upload_dense("mtp.pre_fc_norm_embedding");
      mtp_hnorm = upload_dense("mtp.pre_fc_norm_hidden");
      mtp_fc_emb = upload_exl3("mtp.fc_embedding", H_DIM, H_DIM);
      mtp_fc_hid = upload_exl3("mtp.fc_hidden",    H_DIM, H_DIM);
      mtp_final_hc = {
        upload_dense("mtp.final_hc.hc_norm"),
        upload_dense("mtp.final_hc.down"),
        upload_dense("mtp.final_hc.up"),
        0ULL,
      };
      mtp_L0.is_qsa = true;
      mtp_L0.attn_hc = {
        upload_dense("mtp.L0.attn_hyper_connection.hc_norm"),
        upload_dense("mtp.L0.attn_hyper_connection.down"),
        upload_dense("mtp.L0.attn_hyper_connection.up"),
        upload_dense("mtp.L0.attn_hyper_connection.inject"),
      };
      mtp_L0.mlp_hc = {
        upload_dense("mtp.L0.mlp_hyper_connection.hc_norm"),
        upload_dense("mtp.L0.mlp_hyper_connection.down"),
        upload_dense("mtp.L0.mlp_hyper_connection.up"),
        upload_dense("mtp.L0.mlp_hyper_connection.inject"),
      };
      mtp_L0.qsa_q = upload_exl3("mtp.L0.qsa.q_proj", H_DIM, 12288);
      mtp_L0.qsa_k = upload_exl3("mtp.L0.qsa.k_proj", H_DIM, 512);
      mtp_L0.qsa_v = upload_exl3("mtp.L0.qsa.v_proj", H_DIM, 512);
      mtp_L0.qsa_o = upload_exl3("mtp.L0.qsa.o_proj", 6144,  H_DIM);
      mtp_L0.qsa_qnorm   = upload_dense("mtp.L0.qsa.q_norm");
      mtp_L0.qsa_knorm   = upload_dense("mtp.L0.qsa.k_norm");
      mtp_L0.qsa_idx_qk  = upload_exl3("mtp.L0.qsa.idx_qk", H_DIM, 640);
      mtp_L0.qsa_idx_qln = upload_dense("mtp.L0.qsa.idx_qln");
      mtp_L0.qsa_idx_kln = upload_dense("mtp.L0.qsa.idx_kln");
      mtp_L0.idx_k_raw   = b70_alloc(b70, use_q8_kv ? (2048ULL * 128ULL * 2ULL) : ((uint64_t)max_ctx * 128ULL * 2ULL), 1, 0).va;
      mtp_L0.idx_k_pool  = b70_alloc(b70, (uint64_t)(max_ctx / 4) * 128ULL * 2ULL, 1, 1).va;
      uint64_t kv_sz     = use_q8_kv ? ((uint64_t)max_ctx * 2ULL * 272ULL) : ((uint64_t)max_ctx * 2ULL * 256ULL * 2ULL);
      mtp_L0.kv_k        = b70_alloc(b70, kv_sz, 1, 1).va;
      mtp_L0.kv_v        = b70_alloc(b70, kv_sz, 1, 1).va;
      mtp_L0.router      = upload_dense("mtp.L0.router");
      mtp_L0.shared_gate = upload_dense("mtp.L0.shared_gate");
      mtp_L0.sh_gate     = upload_exl3("mtp.L0.shared.gate_proj", H_DIM, FF_DIM);
      mtp_L0.sh_up       = upload_exl3("mtp.L0.shared.up_proj",   H_DIM, FF_DIM);
      mtp_L0.sh_down     = upload_exl3("mtp.L0.shared.down_proj", FF_DIM, H_DIM);

      // Upload all 512 MTP routed experts contiguously (1.18 GiB, whole-resident!)
      mtp_exp_arena = b70_alloc(b70, (uint64_t)N_EXPERT * B70_EXPERT_STRIDE, 1, 1);
      uint64_t mtp_tbl[N_EXPERT];
      load_tmp.resize(EXPERT_BLOB_BYTES);
      for (int e = 0; e < N_EXPERT; ++e) {
        const TensorLoc &tl = named.at("mtp.E" + std::to_string(e));
        read_file_exact(shard_fds[tl.shard], load_tmp.data(), EXPERT_BLOB_BYTES, tl.offset);
        uint64_t va = mtp_exp_arena.va + (uint64_t)e * B70_EXPERT_STRIDE;
        if (b70_h2d_fast(b70, va, load_tmp.data(), EXPERT_BLOB_BYTES) != 0) {
          fprintf(stderr, "qwen38: MTP expert %d upload failed!\n", e); return false;
        }
        mtp_tbl[e] = va;
      }
      mtp_exp_va_buf = b70_alloc(b70, sizeof(mtp_tbl), 1, 0);
      b70_vwrite(b70, mtp_exp_va_buf.vram, mtp_tbl, sizeof(mtp_tbl));

      // Allocate MTP scratch + Exact GDN/PLE Rollback checkpoint & save buffers (~121 MiB)
      b_tok_emb_m     = b70_alloc(b70, (uint64_t)MAX_M * H_DIM * 2ULL, 1, 0);
      b_mtp_pending_h = b70_alloc(b70, (uint64_t)HC_DIM * 4ULL, 1, 0);
      b_mtp_streams   = b70_alloc(b70, (uint64_t)MAX_M * HC_DIM * 4ULL, 1, 0);
      b_mtp_enorm     = b70_alloc(b70, (uint64_t)MAX_M * H_DIM * 2ULL, 1, 0);
      b_mtp_hnorm     = b70_alloc(b70, (uint64_t)MAX_M * HC_DIM * 2ULL, 1, 0);
      b_mtp_fe        = b70_alloc(b70, (uint64_t)MAX_M * H_DIM * 4ULL, 1, 0);
      b_mtp_fh        = b70_alloc(b70, (uint64_t)MAX_M * HC_DIM * 4ULL, 1, 0);
      b_mtp_xh_k5     = b70_alloc(b70, (uint64_t)(MAX_M + MAX_M * HC_M) * H_DIM * 2ULL, 1, 0);
      b_mtp_pos       = b70_alloc(b70, 64, 1, 0);

      b_ckpt_gdn_S    = b70_alloc(b70, 36ULL * 48ULL * 128ULL * 128ULL * 4ULL, 1, 1);
      b_ckpt_gdn_conv = b70_alloc(b70, 36ULL * 3ULL * 10240ULL * 4ULL, 1, 1);
      b_ckpt_ple_conv = b70_alloc(b70, 9ULL * HC_DIM * 4ULL, 1, 0);
      b_save_gdn_qkv  = b70_alloc(b70, 36ULL * 8ULL * 10240ULL * 4ULL, 1, 1);
      b_save_gdn_a    = b70_alloc(b70, 36ULL * 8ULL * 48ULL * 4ULL, 1, 0);
      b_save_gdn_b    = b70_alloc(b70, 36ULL * 8ULL * 48ULL * 4ULL, 1, 0);
      b_save_ple_nc   = b70_alloc(b70, 8ULL * HC_DIM * 4ULL, 1, 0);
      has_mtp = true;
      fprintf(stderr, "qwen38: uploaded whole-resident MTP (mtp.layers.0 + 512 experts + rollback buffers) in %.1f s\n",
              (now_ms() - tm0) / 1000.0);
    }

    // 5c. Allocate Permanent Layer-Major Large-Chunk Prefill Arena (~1.05 GiB for T=16,384, C=512)!
    if (has_pf_lm) {
      b_pf_streams   = b70_alloc(b70, (uint64_t)pf_t_max * HC_DIM * 4ULL, 1, 1);
      b_pf_y_hot     = b70_alloc(b70, (uint64_t)pf_t_max * H_DIM * 4ULL,  1, 1);
      b_pf_x_mlp     = b70_alloc(b70, (uint64_t)pf_t_max * H_DIM * 2ULL,  1, 1);
      b_pf_post4_mlp = b70_alloc(b70, (uint64_t)pf_t_max * 16ULL,         1, 0);
      b_pf_sh_gate   = b70_alloc(b70, (uint64_t)pf_t_max * 4ULL,          1, 0);
      b_pf_topk      = b70_alloc(b70, (uint64_t)pf_t_max * 64ULL,         1, 0);
      b_pf_work      = b70_alloc(b70, 200ULL << 20,                        1, 1);
      uint32_t z0 = 0u;
      b70_vwrite(b70, b_pf_work.vram + (186ULL << 20), &z0, 4);
      fprintf(stderr, "qwen38: allocated Layer-Major Prefill Arena (T=%d, C=%d, %.2f GiB VRAM)\n",
              pf_t_max, PF_C,
              (b_pf_streams.size + b_pf_y_hot.size + b_pf_x_mlp.size + b_pf_post4_mlp.size +
               b_pf_sh_gate.size + b_pf_topk.size + b_pf_work.size) / 1073741824.0);
    }

    // 6. Determine exact B70 hot-expert capacity from remaining VRAM (keep proven 128 MiB top-of-VRAM headroom!)
    uint64_t v_used = 0, v_usable = 0;
    b70_info(b70, nullptr, nullptr, nullptr, &v_used, &v_usable);
    uint64_t v_avail = (v_usable > v_used + (128ULL << 20)) ? (v_usable - v_used - (128ULL << 20)) : 0;
    int max_b70_ex = (int)(v_avail / B70_EXPERT_STRIDE);
    n_b70_experts = (req_b70_experts < 0) ? max_b70_ex : std::min(req_b70_experts, max_b70_ex);
    expert_b70_va.assign(24576, 0ULL);
    b70_slot_idx.assign(24576, -1);
    ram_dec_hits.assign(24576, 0u);
    router_tot_counts.assign(24576, 0ULL);
    for (int l = 0; l < N_LAYERS; ++l) b70_layer_slots[l].clear();
    if (const char *pte = getenv("B70_PROMO_THRESH"))  promo_thresh   = std::clamp(atoi(pte), 1, 100);
    if (const char *pme = getenv("B70_PROMO_MAX"))     promo_max_step = std::clamp(atoi(pme), 0, 64);
    if (const char *ppe = getenv("B70_PROMO_PIN_PCT")) promo_pin_pct  = std::clamp(atoi(ppe), 0, 95);
    b70_lru_tick = 1000ULL;

    // Build expert placement order:
    //   - B70 VRAM [0 .. n_b70_experts-1]: optional whole layers, then decode-prior order with QSA cap
    //     (B70_QSA_CAP, default 96/layer: M4 has ~350 ms/layer free slack on the 12 QSA layers during prefill,
    //     so shifting ~600 QSA tail experts to the 36 GDN layers eliminates the GDN M4/NVMe stall!)
    //   - M4 RAM LRU [n_b70_experts ..]: PURE original decode-prior order, so ALL displaced hot QSA experts
    //     land IMMEDIATELY at the top of the 2,900-slot RAM LRU (preserving decode speed!).
    std::vector<int> placement;
    placement.reserve(24576);
    std::vector<uint8_t> used(24576, 0);
    int layer_b70_cnt[N_LAYERS] = {};
    static const int flat_order[24] = {0, 13, 2, 1, 10, 18, 6, 12, 21, 5, 7, 8, 26, 22, 19, 29, 3, 4, 9, 11, 14, 15, 16, 17};
    int req_w = (whole_layers >= 0) ? std::min(whole_layers, 22) : std::min(-whole_layers, 22);
    for (int wi = 0; wi < req_w; ++wi) {
      int wl = (whole_layers >= 0) ? wi : flat_order[wi];
      for (int e = 0; e < N_EXPERT; ++e) {
        int gid = wl * N_EXPERT + e;
        if (!used[gid]) { used[gid] = 1; placement.push_back(gid); layer_b70_cnt[wl]++; }
      }
    }
    int qsa_cap = 96;
    if (const char *qce = getenv("B70_QSA_CAP")) qsa_cap = std::clamp(atoi(qce), 0, N_EXPERT);
    std::vector<int> deferred_qsa;
    deferred_qsa.reserve(4096);
    for (uint32_t gid : prior) {
      if ((int)placement.size() >= n_b70_experts) break;
      if (used[gid]) continue;
      int l = (int)(gid / N_EXPERT);
      if (qsa_cap > 0 && layers[l].is_qsa && layer_b70_cnt[l] >= qsa_cap) {
        deferred_qsa.push_back((int)gid);
        continue;
      }
      used[gid] = 1;
      placement.push_back((int)gid);
      layer_b70_cnt[l]++;
    }
    for (int gid : deferred_qsa) {
      if ((int)placement.size() >= n_b70_experts) break;
      if (!used[gid]) { used[gid] = 1; placement.push_back(gid); layer_b70_cnt[gid / N_EXPERT]++; }
    }
    // Fill remaining [n_b70_experts .. 24575] in PURE decode prior order for M4 RAM LRU -> NVMe!
    for (uint32_t gid : prior) {
      if (!used[gid]) { used[gid] = 1; placement.push_back((int)gid); }
    }
    {
      int gdn_tot = 0, qsa_tot = 0;
      for (int l = 0; l < N_LAYERS; ++l) (layers[l].is_qsa ? qsa_tot : gdn_tot) += layer_b70_cnt[l];
      fprintf(stderr, "qwen38: B70 placement (qsa_cap=%d): GDN=%d (avg %.1f/L), QSA=%d (avg %.1f/L)\n",
              qsa_cap, gdn_tot, gdn_tot / 36.0, qsa_tot, qsa_tot / 12.0);
    }

    if (n_b70_experts > 0) {
      uint64_t hot_bytes = (uint64_t)n_b70_experts * B70_EXPERT_STRIDE;
      B70Buf hot_arena = b70_alloc(b70, hot_bytes, 1, 1);
      double th0 = now_ms();
      fprintf(stderr, "qwen38: uploading %d hottest routed experts (%.2f GiB) to Intel Arc Pro B70 VRAM...\n",
              n_b70_experts, hot_bytes / 1073741824.0);
      load_tmp.resize(EXPERT_BLOB_BYTES);
      for (int i = 0; i < n_b70_experts; ++i) {
        int gid = placement[i];
        auto [sid, off] = expert_locs[gid];
        read_file_exact(shard_fds[sid], load_tmp.data(), EXPERT_BLOB_BYTES, off);
        uint64_t va = hot_arena.va + (uint64_t)i * B70_EXPERT_STRIDE;
        if (b70_h2d_fast(b70, va, load_tmp.data(), EXPERT_BLOB_BYTES) != 0) {
          fprintf(stderr, "qwen38: hot expert %d upload failed!\n", i); return false;
        }
        expert_b70_va[gid] = va;
        int l = gid / N_EXPERT;
        b70_slot_idx[gid] = (int)b70_layer_slots[l].size();
        // Initial slots start with tick=0 (cold relative to live step clock >= 1000) so tail slots promote cleanly!
        b70_layer_slots[l].push_back({va, gid, 0ULL});
        if ((i + 1) % 1000 == 0 || i + 1 == n_b70_experts) {
          double el = (now_ms() - th0) / 1000.0;
          fprintf(stderr, "  B70 experts %d/%d (%.2f GiB, %.1f MB/s, %.1f s)\n",
                  i + 1, n_b70_experts, ((uint64_t)(i + 1) * EXPERT_BLOB_BYTES) / 1073741824.0,
                  ((uint64_t)(i + 1) * EXPERT_BLOB_BYTES / 1e6) / el, el);
        }
      }
    }

    // Detect all whole-resident layers (all 512 experts in B70 VRAM) and upload their 4 KiB VA lookup tables!
    n_whole_layers = 0;
    for (int l = 0; l < N_LAYERS; ++l) {
      bool all_in = true;
      uint64_t tbl[N_EXPERT];
      for (int e = 0; e < N_EXPERT; ++e) {
        tbl[e] = expert_b70_va[l * N_EXPERT + e];
        if (tbl[e] == 0ULL) { all_in = false; break; }
      }
      is_whole[l] = all_in;
      if (all_in) {
        layer_exp_va_buf[l] = b70_alloc(b70, sizeof(tbl), 1, 0);
        b70_vwrite(b70, layer_exp_va_buf[l].vram, tbl, sizeof(tbl));
        n_whole_layers++;
      }
    }
    fprintf(stderr, "qwen38: detected %d whole-resident B70 layers (on-GPU router_topk10_whole, ZERO USB/Metal!)\n", n_whole_layers);

    // 7. Allocate Mac mini M4 Metal RAM LRU (Async Metal + auto-idling AGX keep-awake -> ~0.33 ms/layer overlapped with USB!)
    n_ram_slots = req_ram_slots;
    lru.init(n_ram_slots);
    metal = exl3m_k4_create(lru.arena, lru.arena_bytes, RAM_EXPERT_STRIDE, 256, 32);
    if (!metal) { fprintf(stderr, "qwen38: Metal K=4 init failed!\n"); return false; }
    if (has_pf_lm) {
      nvme_ring_bytes = (size_t)NVME_RING_SLOTS * RAM_EXPERT_STRIDE;
      if (posix_memalign((void **)&nvme_ring, 16384, nvme_ring_bytes) != 0 ||
          exl3m_k4_register_extra(metal, nvme_ring, nvme_ring_bytes) != 0) {
        fprintf(stderr, "qwen38: NVMe streaming ring init failed!\n"); return false;
      }
      int amx_w = 6;
      if (const char *aw = getenv("B70_AMX_WORKERS")) amx_w = std::clamp(atoi(aw), 1, 10);
      amx_pf.init(amx_w);
      amx_inited = true;
    }
    int nv_t = 8;
    if (const char *nt = getenv("B70_NVME_THREADS")) nv_t = std::clamp(atoi(nt), 1, 16);
    nvme_pool.init(nv_t);
    fprintf(stderr, "qwen38: Metal cold-expert tier ready on %s (async + keepawake, %d slots = %.2f GiB)\n",
            exl3m_k4_device_name(metal), n_ram_slots, lru.arena_bytes / 1073741824.0);

    int n_warm = std::min(n_ram_slots, 24576 - n_b70_experts);
    double tr0 = now_ms();
    std::vector<int> no_prot;
    // Pre-warm in REVERSE priority order (coldest first -> hottest last at MRU head!)
    // so the hottest displaced QSA & prior cold experts stay protected at head!
    for (int i = n_warm - 1; i >= 0; --i) {
      int gid = placement[n_b70_experts + i];
      bool hit = false;
      int slot = lru.lookup_or_evict(gid, hit, no_prot, 3);
      auto [sid, off] = expert_locs[gid];
      read_file_exact(shard_fds[sid], lru.arena + (size_t)slot * RAM_EXPERT_STRIDE, EXPERT_BLOB_BYTES, off);
    }
    fprintf(stderr, "qwen38: pre-warmed %d RAM LRU cold experts (%.2f GiB) from NVMe in %.2f s (%.0f MB/s)\n",
            n_warm, ((uint64_t)n_warm * EXPERT_BLOB_BYTES) / 1073741824.0,
            (now_ms() - tr0) / 1000.0,
            ((uint64_t)n_warm * EXPERT_BLOB_BYTES / 1e6) / ((now_ms() - tr0) / 1000.0));

    reset_kv_and_state();
    record_all_batches();
    b70_info(b70, nullptr, nullptr, nullptr, &v_used, &v_usable);
    fprintf(stderr, "qwen38: READY! B70 VRAM=%.2f/%.2f GiB (%d hot experts), M4 RAM LRU=%.2f GiB (%d cold experts), NVMe=%d experts | startup=%.1f s\n",
            v_used / 1073741824.0, v_usable / 1073741824.0, n_b70_experts,
            lru.arena_bytes / 1073741824.0, n_ram_slots,
            24576 - n_b70_experts - n_ram_slots, (now_ms() - t_start) / 1000.0);
    return true;
  }

  void record_all_batches() {
    double tr0 = now_ms();
    const uint64_t SRAM_D2H  = b70_sram_va(0);
    const uint64_t SRAM_HOT  = b70_sram_va(1);             // slot 16: +0 hot_ptrs[10], +128 hot_ws[10]
    const uint64_t SRAM_COLD = b70_sram_va(1) + 0x4000ULL; // slot 17: +0 meta[3], +64 y_cold[2560]
    const uint64_t SRAM_IN   = b70_sram_va(1) + 0x8000ULL; // slot 18: +0 cur_pos, +64 emb_bf16, +5184 ple_emb_f16

    auto emit_split_cold_apply = [&]() {
      // Thin 1-walker critical-path Cold-Add + GR apply (hot+shared combine already hoisted into Batch B!)
      uint64_t a_ac[4] = {b_y_sub.va, SRAM_COLD, b_streams.va, b_post4_mlp.va};
      b70_batch_dispatch(b70, k_add_cold_apply, H_DIM / 128, 1, 1, 32, 1, 1, a_ac, 4, 1);
    };

    auto emit_whole_combine_apply = [&]() {
      uint64_t a_ca[7] = {b_moe_pd.va, b_hot_ptrs.va, b_hot_ptrs.va + 128ULL, b_sh_y.va, b_y_cold.va, b_streams.va, b_post4_mlp.va};
      b70_batch_dispatch(b70, k_m_comb_apply_dyn, H_DIM / 128, 1, 1, 32, 1, 1, a_ca, 7, 1);
    };

    auto emit_ple_b70 = [&]() {
      uint64_t a_pk[5] = {ple_key_proj, b_ple_emb.va, b_ple_key.va, H_DIM, f32_u64(1.0f)};
      uint64_t a_pv[5] = {ple_val_proj, b_ple_emb.va, b_ple_val.va, H_DIM, f32_u64(1.0f)};
      b70_batch_dispatch(b70, k_gemv_f16, HC_DIM, 1, 1, 32, 1, 1, a_pk, 5, 0);
      b70_batch_dispatch(b70, k_gemv_f16, H_DIM,  1, 1, 32, 1, 1, a_pv, 5, 1);
      uint64_t a_pg[8] = {b_streams.va, b_ple_key.va, b_ple_val.va, ple_norm_key, ple_norm_query, ple_norm_conv, b_ple_gated.va, b_ple_normed_c.va};
      b70_batch_dispatch(b70, k_ple_gate, HC_M, 1, 1, 32, 1, 1, a_pg, 8, 1);
      uint64_t a_pc[5] = {b_ple_gated.va, b_ple_normed_c.va, b_ple_conv_state.va, ple_conv_w, b_streams.va};
      b70_batch_dispatch(b70, k_ple_conv, HC_DIM / 32, 1, 1, 32, 1, 1, a_pc, 5, 1);
    };

    auto emit_layer_attn_and_router = [&](int l) {
      const LayerVA &L = layers[l];
      emit_gr_mix(L.attn_hc, b_post4.va, b_x_sub.va, 1);
      if (!L.is_qsa) {
        // Concurrent GDN projections: (qkv || z || a || b) in 3 barriers instead of 7!
        emit_exl3_k6_had(b_x_sub.va, L.gdn_qkv, b_xh.va + 0ULL,     0);
        emit_exl3_k6_had(b_x_sub.va, L.gdn_z,   b_xh.va + 12288ULL, 0);
        uint64_t a_a[5] = {L.gdn_a, b_x_sub.va, b_a48.va, H_DIM, f32_u64(1.0f)};
        uint64_t a_b[5] = {L.gdn_b, b_x_sub.va, b_b48.va, H_DIM, f32_u64(1.0f)};
        b70_batch_dispatch(b70, k_gemv_f16, 48, 1, 1, 32, 1, 1, a_a, 5, 0);
        b70_batch_dispatch(b70, k_gemv_f16, 48, 1, 1, 32, 1, 1, a_b, 5, 1);

        emit_exl3_k6_sk(b_xh.va + 0ULL,     L.gdn_qkv, b_part.va + 0ULL,          8, 0);
        emit_exl3_k6_sk(b_xh.va + 12288ULL, L.gdn_z,   b_part.va + (1ULL << 20),  8, 1);

        emit_exl3_k6_red(b_part.va + 0ULL,         L.gdn_qkv, b_qkv_raw.va, 8, 0);
        emit_exl3_k6_red(b_part.va + (1ULL << 20), L.gdn_z,   b_z_raw.va,   8, 1);

        uint64_t a_cv[4] = {b_qkv_raw.va, L.gdn_conv_state, L.gdn_conv, b_qkv_conv.va};
        b70_batch_dispatch(b70, k_gdn_conv, 10240 / 32, 1, 1, 32, 1, 1, a_cv, 4, 1);
        if (k_b_gdn_fast) {
          uint64_t a_gf[8] = {b_qkv_conv.va, b_b48.va, b_a48.va, L.gdn_dtbias, L.gdn_alog, L.gdn_S, b_qkv_raw.va, 1ULL};
          b70_batch_dispatch(b70, k_b_gdn_fast, 48, 4, 1, 32, 1, 1, a_gf, 8, 1);
          uint64_t a_gn[4] = {b_qkv_raw.va, b_z_raw.va, L.gdn_norm, b_gdn_out16.va};
          b70_batch_dispatch(b70, k_b_gdn_norm, 48, 1, 1, 32, 1, 1, a_gn, 4, 1);
        } else {
          uint64_t a_st[9] = {b_qkv_conv.va, b_z_raw.va, b_b48.va, b_a48.va, L.gdn_dtbias, L.gdn_alog, L.gdn_norm, L.gdn_S, b_gdn_out16.va};
          b70_batch_dispatch(b70, k_gdn_step, 48, 1, 1, 32, 1, 1, a_st, 9, 1);
        }
        emit_exl3_k6(b_gdn_out16.va, L.gdn_out, b_y_sub.va, 16);
      } else {
        // Concurrent QSA projections: (q || k || v || idx_qk) in 3 barriers!
        bool use_idx = (L.idx_k_raw != 0ULL && has_batch_dpas);
        emit_exl3_k6_had(b_x_sub.va, L.qsa_q, b_xh.va + 0ULL,     0);
        emit_exl3_k6_had(b_x_sub.va, L.qsa_k, b_xh.va + 12288ULL, 0);
        emit_exl3_k6_had(b_x_sub.va, L.qsa_v, b_xh.va + 24576ULL, use_idx ? 0 : 1);
        if (use_idx) emit_exl3_k4_had(b_x_sub.va, L.qsa_idx_qk, b_xh.va + 36864ULL, 1);

        emit_exl3_k6_sk(b_xh.va + 0ULL,     L.qsa_q, b_part.va + 0ULL,            8, 0);
        emit_exl3_k6_sk(b_xh.va + 12288ULL, L.qsa_k, b_part.va + (1ULL << 20),   16, 0);
        emit_exl3_k6_sk(b_xh.va + 24576ULL, L.qsa_v, b_part.va + (3ULL << 19),   16, use_idx ? 0 : 1);
        if (use_idx) emit_exl3_k4_sk(b_xh.va + 36864ULL, L.qsa_idx_qk, b_part.va + (2ULL << 20), 16, 1);

        emit_exl3_k6_red(b_part.va + 0ULL,          L.qsa_q, b_qg_raw.va,  8, 0);
        emit_exl3_k6_red(b_part.va + (1ULL << 20),  L.qsa_k, b_k_raw.va,  16, 0);
        emit_exl3_k6_red(b_part.va + (3ULL << 19),  L.qsa_v, b_v_raw.va,  16, use_idx ? 0 : 1);
        if (use_idx) emit_exl3_k4_red(b_part.va + (2ULL << 20), L.qsa_idx_qk, b_idx_qk_m.va, 16, 1);

        if (use_q8_kv) {
          uint64_t a_nr[11] = {b_qg_raw.va, b_k_raw.va, b_v_raw.va, L.qsa_qnorm, L.qsa_knorm,
                               b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_pos_cur.va, 0ULL};
          b70_batch_dispatch(b70, k_b_qsa_nr_q8, 26, 1, 1, 32, 1, 1, a_nr, 11, use_idx ? 0 : 1);
          if (use_idx) {
            uint64_t a_iqk[7] = {b_idx_qk_m.va, L.qsa_idx_qln, L.qsa_idx_kln, b_idx_q_m.va, L.idx_k_raw, b_pos_cur.va, 0ULL};
            b70_batch_dispatch(b70, k_b_idx_qk_ring, 5, 1, 1, 32, 1, 1, a_iqk, 7, 1);
            uint64_t a_ip[6] = {L.idx_k_raw, L.qsa_idx_kln, L.idx_k_pool, b_pos_cur.va, 0ULL, 1ULL};
            b70_batch_dispatch(b70, k_b_idx_pool_ring, 2, 1, 1, 32, 1, 1, a_ip, 6, 1);
            int max_blk = max_ctx / 4;
            uint64_t a_is[7] = {b_idx_q_m.va, L.idx_k_pool, b_idx_scores_m.va, b_pos_cur.va, 0ULL, 0ULL, (uint64_t)max_blk};
            b70_batch_dispatch(b70, k_b_idx_score_off, 64u, 1, 1, 32, 1, 1, a_is, 7, 1);
            uint64_t a_it[5] = {b_idx_scores_m.va, b_idx_sel_m.va, b_pos_cur.va, 0ULL, (uint64_t)max_blk};
            b70_batch_dispatch(b70, k_b_idx_top512_fast, 1, 1, 1, 32, 1, 1, a_it, 5, 1);
            uint64_t a_at[10] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_idx_sel_m.va, b_qsa_out16.va, b_pos_cur.va, 0ULL, 0ULL, 1ULL};
            if (k_b_qsa_gqa4_dp4a_v2) b70_batch_dispatch(b70, k_b_qsa_gqa4_dp4a_v2, 6, 1, 1, 32, 1, 1, a_at, 10, 1);
            else                      b70_batch_dispatch(b70, k_b_qsa_attn_q8, 24, 1, 1, 32, 1, 1, a_at, 10, 1);
          } else {
            uint64_t a_at[10] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, 0ULL, b_qsa_out16.va, b_pos_cur.va, 0ULL, 0ULL, 0ULL};
            if (k_b_qsa_gqa4_dp4a_v2) b70_batch_dispatch(b70, k_b_qsa_gqa4_dp4a_v2, 6, 1, 1, 32, 1, 1, a_at, 10, 1);
            else                      b70_batch_dispatch(b70, k_b_qsa_attn_q8, 24, 1, 1, 32, 1, 1, a_at, 10, 1);
          }
        } else {
          uint64_t a_nr[10] = {b_qg_raw.va, b_k_raw.va, b_v_raw.va, L.qsa_qnorm, L.qsa_knorm,
                               b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_pos_cur.va};
          b70_batch_dispatch(b70, k_qsa_nr_dyn, 26, 1, 1, 32, 1, 1, a_nr, 10, use_idx ? 0 : 1);
          if (use_idx) {
            uint64_t a_iqk[7] = {b_idx_qk_m.va, L.qsa_idx_qln, L.qsa_idx_kln, b_idx_q_m.va, L.idx_k_raw, L.idx_k_pool, b_pos_cur.va};
            b70_batch_dispatch(b70, k_b_idx_qk, 5, 1, 1, 32, 1, 1, a_iqk, 7, 1);
            uint64_t a_ip[5] = {L.idx_k_raw, L.qsa_idx_kln, L.idx_k_pool, b_pos_cur.va, 1ULL};
            b70_batch_dispatch(b70, k_b_idx_pool, 5, 1, 1, 32, 1, 1, a_ip, 5, 1);
            int max_blk = max_ctx / 4;
            uint64_t a_is[5] = {b_idx_q_m.va, L.idx_k_pool, b_idx_scores_m.va, b_pos_cur.va, (uint64_t)max_blk};
            b70_batch_dispatch(b70, k_b_idx_score, 64u, 1, 1, 32, 1, 1, a_is, 5, 1);
            uint64_t a_it[4] = {b_idx_scores_m.va, b_idx_sel_m.va, b_pos_cur.va, (uint64_t)max_blk};
            b70_batch_dispatch(b70, k_b_idx_top512, 1, 1, 1, 32, 1, 1, a_it, 4, 1);
            uint64_t a_at[8] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_idx_sel_m.va, b_qsa_out16.va, b_pos_cur.va, 1ULL};
            b70_batch_dispatch(b70, k_b_qsa_attn, 24, 1, 1, 32, 1, 1, a_at, 8, 1);
          } else {
            uint64_t a_at[6] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_qsa_out16.va, b_pos_cur.va};
            b70_batch_dispatch(b70, k_qsa_attn_dyn, 24, 1, 1, 32, 1, 1, a_at, 6, 1);
          }
        }
        emit_exl3_k6(b_qsa_out16.va, L.qsa_o, b_y_sub.va, 16);
      }
      uint64_t a_ap[3] = {b_streams.va, b_y_sub.va, b_post4.va};
      b70_batch_dispatch(b70, k_gr_apply, H_DIM / 32, 1, 1, 32, 1, 1, a_ap, 3, 1);
      emit_gr_mix(L.mlp_hc, b_post4_mlp.va, b_x_sub.va, 1);
      uint64_t a_rt[5] = {L.router, b_x_sub.va, b_router_out.va, H_DIM, f32_u64(1.0f)};
      uint64_t a_sg[5] = {L.shared_gate, b_x_sub.va, b_sh_gate_val.va, H_DIM, f32_u64(1.0f)};
      b70_batch_dispatch(b70, k_gemv_f16, N_EXPERT, 1, 1, 32, 1, 1, a_rt, 5, 0);
      b70_batch_dispatch(b70, k_gemv_f16, 1, 1, 1, 32, 1, 1, a_sg, 5, 1);
    };

    // Concurrent Shared-Expert || Routed-Experts MoE body (6 barriers instead of 13 + hides 100% of shared expert!)
    auto emit_layer_moe_body = [&](int l, int nh, bool copy_hot_from_sram, bool hoist_combine) {
      const LayerVA &L = layers[l];
      // Stage 1: copy SRAM_HOT (if split) || had_in(sh_gate) || had_in(sh_up)
      if (nh > 0 && copy_hot_from_sram) {
        uint64_t a_cp_h[3] = {SRAM_HOT, b_hot_ptrs.va, 16};
        b70_batch_dispatch(b70, k_copy, 1, 1, 1, 256, 1, 1, a_cp_h, 3, 0);
      }
      emit_exl3_k6_had(b_x_sub.va, L.sh_gate, b_xh.va + 0ULL,     0);
      emit_exl3_k6_had(b_x_sub.va, L.sh_up,   b_xh.va + 12288ULL, 1);

      // Stage 2: moe_k4_had_gu || k6_sk(sh_gate) || k6_sk(sh_up)
      if (nh > 0) {
        uint64_t a_mh[3] = {b_x_sub.va, b_hot_ptrs.va, b_moe_xhgu.va};
        b70_batch_dispatch(b70, k_m_had, H_DIM / 128, 2, nh, 32, 1, 1, a_mh, 3, 0);
      }
      emit_exl3_k6_sk(b_xh.va + 0ULL,     L.sh_gate, b_part.va + 0ULL,        16, 0);
      emit_exl3_k6_sk(b_xh.va + 12288ULL, L.sh_up,   b_part.va + 131072ULL,   16, 1);

      // Stage 3: moe_k4_gu_splitk || red(sh_gate) || red(sh_up)
      if (nh > 0) {
        uint64_t a_mg[3] = {b_moe_xhgu.va, b_hot_ptrs.va, b_moe_pgu.va};
        if (use_esimd && k_es_m_gu) {
          uint32_t tot_gu = (uint32_t)(nh * 2 * 16 * 10);
          b70_batch_dispatch(b70, k_es_m_gu, tot_gu / 8u, 1, 1, 8, 1, 1, a_mg, 3, 0);
        } else {
          b70_batch_dispatch(b70, k_m_gu, FF_DIM / 128, 2, nh * 16, 32, 1, 1, a_mg, 3, 0);
        }
      }
      emit_exl3_k6_red(b_part.va + 0ULL,      L.sh_gate, b_sh_g.va, 16, 0);
      emit_exl3_k6_red(b_part.va + 131072ULL, L.sh_up,   b_sh_u.va, 16, 1);

      // Stage 4: moe_k4_swiglu_hadd || shared_swiglu_hadd
      if (nh > 0) {
        uint64_t a_ms[3] = {b_moe_pgu.va, b_hot_ptrs.va, b_moe_xhd.va};
        b70_batch_dispatch(b70, k_m_sw, FF_DIM / 128, nh, 1, 32, 1, 1, a_ms, 3, 0);
      }
      uint64_t a_ssw[4] = {b_sh_g.va, b_sh_u.va, L.sh_down.suh, b_sh_xhd.va};
      b70_batch_dispatch(b70, k_sh_sw, FF_DIM / 128, 1, 1, 32, 1, 1, a_ssw, 4, 1);

      // Stage 5: moe_k4_down_splitk || k6_sk(sh_down)
      if (nh > 0) {
        uint64_t a_md[3] = {b_moe_xhd.va, b_hot_ptrs.va, b_moe_pd.va};
        if (use_esimd && k_es_m_dn) {
          uint32_t tot_dn = (uint32_t)(nh * 8 * 40);
          b70_batch_dispatch(b70, k_es_m_dn, tot_dn / 8u, 1, 1, 8, 1, 1, a_md, 3, 0);
        } else {
          b70_batch_dispatch(b70, k_m_dn, H_DIM / 128, nh * 8, 1, 32, 1, 1, a_md, 3, 0);
        }
      }
      emit_exl3_k6_sk(b_sh_xhd.va, L.sh_down, b_part.va + 0ULL, 8, 1);

      // Stage 6: red(sh_down)
      emit_exl3_k6_red(b_part.va + 0ULL, L.sh_down, b_sh_y.va, 8, 1);

      // Stage 7: Hoisted Hot+Shared combine (split layers: runs in Batch B overlapped with Metal+USB!)
      if (hoist_combine) {
        uint64_t a_hc[7] = {b_moe_pd.va, b_hot_ptrs.va, b_hot_ptrs.va + 128ULL,
                            b_sh_y.va, b_sh_gate_val.va, b_y_sub.va, (uint64_t)nh};
        b70_batch_dispatch(b70, k_m_hot_sh_comb, H_DIM / 128, 1, 1, 32, 1, 1, a_hc, 7, 0);
      }
    };

    auto emit_whole_layer = [&](int l) {
      if (l == 1) emit_ple_b70();
      emit_layer_attn_and_router(l);
      uint64_t a_rw[6] = {b_router_out.va, b_sh_gate_val.va, layer_exp_va_buf[l].va,
                          b_hot_ptrs.va, b_hot_ptrs.va + 128ULL, b_y_cold.va};
      b70_batch_dispatch(b70, k_router_whole, 1, 1, 1, 32, 1, 1, a_rw, 6, 1);
      emit_layer_moe_body(l, TOPK, false, false);
      emit_whole_combine_apply();
    };

    // Walk all 48 layers: chain consecutive whole-resident layers into ONE pre-recorded mega-batch ending at each split layer!
    int n_rec = 0;
    int l = 0;
    int tail_seg_start = N_LAYERS;
    while (l < N_LAYERS) {
      int seg_start = l;
      int seg_end = l;
      while (seg_end < N_LAYERS && is_whole[seg_end]) seg_end++;
      if (seg_end == N_LAYERS) {
        tail_seg_start = seg_start;
        break;
      }
      // Record Mega-Batch A ending at split layer `seg_end`!
      b70_batch_begin_record(b70);
      if (seg_start == 0) {
        uint64_t a_in[4] = {SRAM_IN, b_streams.va, b_pos_cur.va, b_ple_emb.va};
        b70_batch_dispatch(b70, k_init_sram_ple, H_DIM / 32, 1, 1, 32, 1, 1, a_in, 4, 1);
      } else {
        emit_split_cold_apply();
      }
      for (int wl = seg_start; wl < seg_end; ++wl) emit_whole_layer(wl);
      if (seg_end == 1) emit_ple_b70();
      emit_layer_attn_and_router(seg_end);
      {
        uint64_t a_pk[4] = {b_router_out.va, b_sh_gate_val.va, b_x_sub.va, SRAM_D2H};
        b70_batch_dispatch(b70, k_pack_d2h, H_DIM / 32, 1, 1, 32, 1, 1, a_pk, 4, 0);
      }
      rec_batchA[seg_end] = b70_batch_end_record(b70, 1);
      n_rec++;

      // Record Batch B[seg_end][0..TOPK] (with hoisted hot+shared combine!)
      for (int nh = 0; nh <= TOPK; ++nh) {
        b70_batch_begin_record(b70);
        emit_layer_moe_body(seg_end, nh, true, true);
        rec_batchB[seg_end][nh] = b70_batch_end_record(b70, 0);
        n_rec++;
      }
      l = seg_end + 1;
    }

    // Final Combine (+ any tail whole-resident layers) + Final hyper_connection_mixer + LM Head (+ CQ-triggered argmax D2H)
    b70_batch_begin_record(b70);
    if (tail_seg_start == 0) {
      uint64_t a_in[4] = {SRAM_IN, b_streams.va, b_pos_cur.va, b_ple_emb.va};
      b70_batch_dispatch(b70, k_init_sram_ple, H_DIM / 32, 1, 1, 32, 1, 1, a_in, 4, 1);
    } else {
      emit_split_cold_apply();
    }
    for (int wl = tail_seg_start; wl < N_LAYERS; ++wl) emit_whole_layer(wl);
    emit_final_hc(final_hc, b_x_sub.va);
    emit_exl3_k6(b_x_sub.va, lm_head, b_logits.va, 4);
    {
      uint64_t a_am1[4] = {b_logits.va, b_am_val.va, b_am_idx.va, VOCAB};
      b70_batch_dispatch(b70, k_am1, 128, 1, 1, 32, 1, 1, a_am1, 4, 1);
      uint64_t a_am2[4] = {b_am_val.va, b_am_idx.va, b_am_out.va, 128};
      b70_batch_dispatch(b70, k_am2, 1, 1, 1, 32, 1, 1, a_am2, 4, 1);
      uint64_t a_cp[3] = {b_am_out.va, SRAM_D2H, 4}; // 64 bytes -> SRAM_D2H
      b70_batch_dispatch(b70, k_copy, 1, 1, 1, 256, 1, 1, a_cp, 3, 0);
    }
    rec_lmhead = b70_batch_end_record(b70, 1);
    n_rec++;

    if (k_b_tk32_1 && k_b_tk32_2) {
      b70_batch_begin_record(b70);
      if (tail_seg_start == 0) {
        uint64_t a_in[4] = {SRAM_IN, b_streams.va, b_pos_cur.va, b_ple_emb.va};
        b70_batch_dispatch(b70, k_init_sram_ple, H_DIM / 32, 1, 1, 32, 1, 1, a_in, 4, 1);
      } else {
        emit_split_cold_apply();
      }
      for (int wl = tail_seg_start; wl < N_LAYERS; ++wl) emit_whole_layer(wl);
      emit_final_hc(final_hc, b_x_sub.va);
      emit_exl3_k6(b_x_sub.va, lm_head, b_logits.va, 4);
      {
        uint64_t a_t1[4] = {b_logits.va, b_am_val.va, b_am_idx.va, VOCAB};
        b70_batch_dispatch(b70, k_b_tk32_1, 32, 1, 1, 32, 1, 1, a_t1, 4, 1);
        uint64_t a_t2[3] = {b_am_val.va, b_am_idx.va, b_am_out.va};
        b70_batch_dispatch(b70, k_b_tk32_2, 1, 1, 1, 32, 1, 1, a_t2, 3, 1);
        uint64_t a_cp[3] = {b_am_out.va, SRAM_D2H, 16}; // 256 bytes -> SRAM_D2H
        b70_batch_dispatch(b70, k_copy, 1, 1, 1, 256, 1, 1, a_cp, 3, 0);
      }
      rec_lmhead_tk32 = b70_batch_end_record(b70, 1);
      n_rec++;
    }

    b70_batch_begin_record(b70);
    if (tail_seg_start == 0) {
      uint64_t a_in[4] = {SRAM_IN, b_streams.va, b_pos_cur.va, b_ple_emb.va};
      b70_batch_dispatch(b70, k_init_sram_ple, H_DIM / 32, 1, 1, 32, 1, 1, a_in, 4, 1);
    } else {
      emit_split_cold_apply();
    }
    for (int wl = tail_seg_start; wl < N_LAYERS; ++wl) emit_whole_layer(wl);
    rec_final_only = b70_batch_end_record(b70, 0);
    n_rec++;

    fprintf(stderr, "qwen38: pre-recorded %d M=1 VRAM command buffers (%d split layers, %d chained whole layers) in %.2f s\n",
            n_rec, N_LAYERS - n_whole_layers, n_whole_layers, (now_ms() - tr0) / 1000.0);

    if (has_batch_dpas) {
      record_batched_plan(plan16, 16, false, false);
      record_batched_plan(plan8,  8,  true,  false);
      record_batched_plan(plan6,  6,  true,  false);
      record_batched_plan(plan4,  4,  true,  false);
    }
    if (has_multi_slot) {
      for (int m = 1; m <= MAX_SLOTS; ++m) record_batched_plan(plan_multi[m], m, true, true);
    }
    if (has_mtp) {
      record_mtp_batches();
    }
  }

  // Pre-record a complete ZERO-BAR2 Batched Multi-Token VRAM Plan (M=16 prefill, M=4/6/8 MTP verify, or M=1..4 multi-slot!)
  void record_batched_plan(BatchedPlan &plan, int M, bool with_all_lmhead, bool multi_slot = false) {
    double tr0 = now_ms();
    int Mp = (M >= 6) ? (((M + 7) / 8) * 8) : (((M + 3) / 4) * 4);
    int mg4 = (M + 3) / 4;
    bool use_b4 = (M >= 8) && (k_b_gemm_f32_b4 != nullptr);
    bool use_hoist = (k_b_m_hot_sh_comb != nullptr && k_b_add_cold_apply != nullptr);
    plan.M = M;
    plan.Mp = Mp;
    int step_g = (M * TOPK) / 5; // M=16 -> 32; M=4 -> 8
    plan.bucket_G[0] = 0;
    for (int bi = 1; bi < N_GRP_BUCKETS; ++bi) plan.bucket_G[bi] = bi * step_g;

    const uint64_t SRAM_D2H  = b70_sram_va(0);
    const uint64_t SRAM_HOT  = b70_sram_va(1);             // slot 16 (16 KiB): 7,168 B grp_meta
    const uint64_t SRAM_COLD = b70_sram_va(1) + 0x4000ULL; // slots 17..27 (176 KiB): +0 has_cold, +64 y_cold[M,2560]
    const uint64_t SRAM_IN   = b70_sram_va(1);             // slots 16..26 (164 KiB, only read before L0!)

    const uint64_t GRP_N    = b_grp_meta.va + 0ULL;
    const uint64_t GRP_PTRS = b_grp_meta.va + 64ULL;
    const uint64_t GRP_TOKS = b_grp_meta.va + 1344ULL;
    const uint64_t GRP_WS   = b_grp_meta.va + 3904ULL;
    const uint64_t GRP_CNT  = b_grp_meta.va + 6464ULL;

    const uint64_t XH_SL = 196608ULL; // 192 KiB per had_in slot (fits M=16 * K=6144 * 2B!)

    auto emit_gr_mix_b = [&](const HcWeightsVA &hc, uint64_t post_va, uint64_t mixed_va, int has_post) {
      uint64_t a_n[3] = {b_streams.va, hc.hc_norm, b_normed.va};
      b70_batch_dispatch(b70, k_b_gr_norm, HC_M, (uint32_t)M, 1, 32, 1, 1, a_n, 3, 1);
      if (use_b4) {
        uint64_t a_dn[8] = {hc.down, b_normed.va, b_t320.va, HC_DIM, HC_R, f32_u64(0.25f), 1ULL, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_gemm_f32_b4, HC_R, (uint32_t)mg4, 1, 32, 1, 1, a_dn, 8, has_post ? 0 : 1);
        if (has_post) {
          uint64_t a_in[8] = {hc.inject, b_normed.va, post_va, HC_DIM, HC_M, f32_u64(0.25f), 2ULL, (uint64_t)M};
          b70_batch_dispatch(b70, k_b_gemm_f32_b4, HC_M, (uint32_t)mg4, 1, 32, 1, 1, a_in, 8, 1);
        }
        uint64_t a_up[5] = {hc.up, b_t320.va, b_normed.va, mixed_va, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_gr_up_b4, H_DIM, (uint32_t)mg4, 1, 32, 1, 1, a_up, 5, 1);
      } else {
        uint64_t a_dn[7] = {hc.down, b_normed.va, b_t320.va, HC_DIM, HC_R, f32_u64(0.25f), 1ULL};
        b70_batch_dispatch(b70, k_b_gemm_f32_act, HC_R, (uint32_t)M, 1, 32, 1, 1, a_dn, 7, has_post ? 0 : 1);
        if (has_post) {
          uint64_t a_in[7] = {hc.inject, b_normed.va, post_va, HC_DIM, HC_M, f32_u64(0.25f), 2ULL};
          b70_batch_dispatch(b70, k_b_gemm_f32_act, HC_M, (uint32_t)M, 1, 32, 1, 1, a_in, 7, 1);
        }
        uint64_t a_up[4] = {hc.up, b_t320.va, b_normed.va, mixed_va};
        b70_batch_dispatch(b70, k_b_gr_up, H_DIM, (uint32_t)M, 1, 32, 1, 1, a_up, 4, 1);
      }
    };

    auto emit_ple_b = [&]() {
      if (use_b4) {
        uint64_t a_pk[7] = {ple_key_proj, b_ple_emb.va, b_ple_key.va, H_DIM, HC_DIM, f32_u64(1.0f), (uint64_t)M};
        uint64_t a_pv[7] = {ple_val_proj, b_ple_emb.va, b_ple_val.va, H_DIM, H_DIM,  f32_u64(1.0f), (uint64_t)M};
        b70_batch_dispatch(b70, k_b_gemm_f16_b4, HC_DIM, (uint32_t)mg4, 1, 32, 1, 1, a_pk, 7, 0);
        b70_batch_dispatch(b70, k_b_gemm_f16_b4, H_DIM,  (uint32_t)mg4, 1, 32, 1, 1, a_pv, 7, 1);
      } else {
        uint64_t a_pk[6] = {ple_key_proj, b_ple_emb.va, b_ple_key.va, H_DIM, HC_DIM, f32_u64(1.0f)};
        uint64_t a_pv[6] = {ple_val_proj, b_ple_emb.va, b_ple_val.va, H_DIM, H_DIM,  f32_u64(1.0f)};
        b70_batch_dispatch(b70, k_b_gemm_f16, HC_DIM, (uint32_t)M, 1, 32, 1, 1, a_pk, 6, 0);
        b70_batch_dispatch(b70, k_b_gemm_f16, H_DIM,  (uint32_t)M, 1, 32, 1, 1, a_pv, 6, 1);
      }
      uint64_t a_pg[8] = {b_streams.va, b_ple_key.va, b_ple_val.va, ple_norm_key, ple_norm_query, ple_norm_conv, b_ple_gated.va, b_ple_normed_c.va};
      b70_batch_dispatch(b70, k_b_ple_gate, HC_M, (uint32_t)M, 1, 32, 1, 1, a_pg, 8, 1);
      if (!multi_slot && (M == 4 || M == 6 || M == 8) && has_mtp) {
        uint32_t nu4 = (uint32_t)(M * HC_DIM / 4);
        uint64_t a_sv[3] = {b_ple_normed_c.va, b_save_ple_nc.va, (uint64_t)nu4};
        b70_batch_dispatch(b70, k_copy, (nu4 + 255u) / 256u, 1, 1, 256, 1, 1, a_sv, 3, 0);
      }
      if (multi_slot) {
        uint64_t a_pc[7] = {b_ple_gated.va, b_ple_normed_c.va, b_ple_conv_state.va, ple_conv_w, b_streams.va, b_multi_meta.va, (uint64_t)M};
        b70_batch_dispatch(b70, k_m_ple_conv, HC_DIM / 32, 1, 1, 32, 1, 1, a_pc, 7, 1);
      } else {
        uint64_t a_pc[6] = {b_ple_gated.va, b_ple_normed_c.va, b_ple_conv_state.va, ple_conv_w, b_streams.va, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_ple_conv, HC_DIM / 32, 1, 1, 32, 1, 1, a_pc, 6, 1);
      }
    };

    auto emit_layer_attn_router_b = [&](int l) {
      const LayerVA &L = layers[l];
      emit_gr_mix_b(L.attn_hc, b_post4.va, b_x_sub.va, 1);
      if (!L.is_qsa) {
        int Pq = (M >= 8) ? 4 : 8;
        emit_dpas_had(b_x_sub.va, L.gdn_qkv, b_xh.va + 0ULL,  M, Mp, 0);
        emit_dpas_had(b_x_sub.va, L.gdn_z,   b_xh.va + XH_SL, M, Mp, 0);
        if (use_b4) {
          uint64_t a_a[7] = {L.gdn_a, b_x_sub.va, b_a48.va, H_DIM, 48ULL, f32_u64(1.0f), (uint64_t)M};
          uint64_t a_b[7] = {L.gdn_b, b_x_sub.va, b_b48.va, H_DIM, 48ULL, f32_u64(1.0f), (uint64_t)M};
          b70_batch_dispatch(b70, k_b_gemm_f16_b4, 48, (uint32_t)mg4, 1, 32, 1, 1, a_a, 7, 0);
          b70_batch_dispatch(b70, k_b_gemm_f16_b4, 48, (uint32_t)mg4, 1, 32, 1, 1, a_b, 7, 1);
        } else {
          uint64_t a_a[6] = {L.gdn_a, b_x_sub.va, b_a48.va, H_DIM, 48ULL, f32_u64(1.0f)};
          uint64_t a_b[6] = {L.gdn_b, b_x_sub.va, b_b48.va, H_DIM, 48ULL, f32_u64(1.0f)};
          b70_batch_dispatch(b70, k_b_gemm_f16, 48, (uint32_t)M, 1, 32, 1, 1, a_a, 6, 0);
          b70_batch_dispatch(b70, k_b_gemm_f16, 48, (uint32_t)M, 1, 32, 1, 1, a_b, 6, 1);
        }

        emit_dpas_sk(b_xh.va + 0ULL,  L.gdn_qkv, b_part.va + 0ULL,         M, Mp, Pq, 0, 0);
        emit_dpas_sk(b_xh.va + XH_SL, L.gdn_z,   b_part.va + (3ULL << 20), M, Mp, Pq, 0, 1);

        emit_dpas_red(b_part.va + 0ULL,         L.gdn_qkv, b_qkv_raw.va, M, Pq, 0);
        emit_dpas_red(b_part.va + (3ULL << 20), L.gdn_z,   b_z_raw.va,   M, Pq, 1);

        if (!multi_slot && (M == 4 || M == 6 || M == 8) && has_mtp) {
          int g = gdn_idx[l];
          uint32_t nu4_qkv = (uint32_t)(M * 10240 / 4);
          uint32_t nu4_ab  = (uint32_t)(M * 48 / 4);
          uint64_t a_sq[3] = {b_qkv_raw.va, b_save_gdn_qkv.va + (uint64_t)g * 8ULL * 10240ULL * 4ULL, (uint64_t)nu4_qkv};
          uint64_t a_sa[3] = {b_a48.va,     b_save_gdn_a.va   + (uint64_t)g * 8ULL * 48ULL * 4ULL,    (uint64_t)nu4_ab};
          uint64_t a_sb[3] = {b_b48.va,     b_save_gdn_b.va   + (uint64_t)g * 8ULL * 48ULL * 4ULL,    (uint64_t)nu4_ab};
          b70_batch_dispatch(b70, k_copy, (nu4_qkv + 255u) / 256u, 1, 1, 256, 1, 1, a_sq, 3, 0);
          b70_batch_dispatch(b70, k_copy, 1, 1, 1, 256, 1, 1, a_sa, 3, 0);
          b70_batch_dispatch(b70, k_copy, 1, 1, 1, 256, 1, 1, a_sb, 3, 0);
        }
        if (multi_slot) {
          uint64_t a_cv[6] = {b_qkv_raw.va, L.gdn_conv_state, L.gdn_conv, b_qkv_conv.va, b_multi_meta.va, (uint64_t)M};
          b70_batch_dispatch(b70, k_m_gdn_conv, 10240 / 32, 1, 1, 32, 1, 1, a_cv, 6, 1);
          uint64_t a_gf[9] = {b_qkv_conv.va, b_b48.va, b_a48.va, L.gdn_dtbias, L.gdn_alog, L.gdn_S, b_qkv_raw.va, b_multi_meta.va, (uint64_t)M};
          b70_batch_dispatch(b70, k_m_gdn_delta, 48, 4, 1, 32, 1, 1, a_gf, 9, 1);
          uint64_t a_gn[4] = {b_qkv_raw.va, b_z_raw.va, L.gdn_norm, b_gdn_out16.va};
          b70_batch_dispatch(b70, k_b_gdn_norm, 48, (uint32_t)M, 1, 32, 1, 1, a_gn, 4, 1);
        } else {
          uint64_t a_cv[5] = {b_qkv_raw.va, L.gdn_conv_state, L.gdn_conv, b_qkv_conv.va, (uint64_t)M};
          b70_batch_dispatch(b70, k_b_gdn_conv, 10240 / 32, 1, 1, 32, 1, 1, a_cv, 5, 1);
          if (k_b_gdn_fast) {
            uint64_t a_gf[8] = {b_qkv_conv.va, b_b48.va, b_a48.va, L.gdn_dtbias, L.gdn_alog, L.gdn_S, b_qkv_raw.va, (uint64_t)M};
            b70_batch_dispatch(b70, k_b_gdn_fast, 48, 4, 1, 32, 1, 1, a_gf, 8, 1);
            uint64_t a_gn[4] = {b_qkv_raw.va, b_z_raw.va, L.gdn_norm, b_gdn_out16.va};
            b70_batch_dispatch(b70, k_b_gdn_norm, 48, (uint32_t)M, 1, 32, 1, 1, a_gn, 4, 1);
          } else {
            uint64_t a_st[10] = {b_qkv_conv.va, b_z_raw.va, b_b48.va, b_a48.va, L.gdn_dtbias, L.gdn_alog, L.gdn_norm, L.gdn_S, b_gdn_out16.va, (uint64_t)M};
            b70_batch_dispatch(b70, k_b_gdn_step, 48, 1, 1, 32, 1, 1, a_st, 10, 1);
          }
        }
        emit_dpas_k6(b_gdn_out16.va, L.gdn_out, b_y_sub.va, M, Mp, 8);
      } else {
        bool use_idx = (!multi_slot) && (L.idx_k_raw != 0ULL);
        int Pq = (M >= 8) ? 4 : 8;
        int Pkv = 16;
        emit_dpas_had(b_x_sub.va, L.qsa_q, b_xh.va + 0ULL,      M, Mp, 0);
        emit_dpas_had(b_x_sub.va, L.qsa_k, b_xh.va + XH_SL,     M, Mp, 0);
        emit_dpas_had(b_x_sub.va, L.qsa_v, b_xh.va + 2 * XH_SL, M, Mp, use_idx ? 0 : 1);
        if (use_idx) emit_dpas_had(b_x_sub.va, L.qsa_idx_qk, b_xh.va + 3 * XH_SL, M, Mp, 1);

        emit_dpas_sk(b_xh.va + 0ULL,      L.qsa_q, b_part.va + 0ULL,         M, Mp, Pq,  0, 0);
        emit_dpas_sk(b_xh.va + XH_SL,     L.qsa_k, b_part.va + (4ULL << 20), M, Mp, Pkv, 0, 0);
        emit_dpas_sk(b_xh.va + 2 * XH_SL, L.qsa_v, b_part.va + (5ULL << 20), M, Mp, Pkv, 0, use_idx ? 0 : 1);
        if (use_idx) emit_dpas_sk(b_xh.va + 3 * XH_SL, L.qsa_idx_qk, b_part.va + (6ULL << 20), M, Mp, Pkv, 1, 1);

        emit_dpas_red(b_part.va + 0ULL,         L.qsa_q, b_qg_raw.va, M, Pq,  0);
        emit_dpas_red(b_part.va + (4ULL << 20), L.qsa_k, b_k_raw.va,  M, Pkv, 0);
        emit_dpas_red(b_part.va + (5ULL << 20), L.qsa_v, b_v_raw.va,  M, Pkv, use_idx ? 0 : 1);
        if (use_idx) emit_dpas_red(b_part.va + (6ULL << 20), L.qsa_idx_qk, b_idx_qk_m.va, M, Pkv, 1);

        if (multi_slot) {
          uint64_t a_nr[11] = {b_qg_raw.va, b_k_raw.va, b_v_raw.va, L.qsa_qnorm, L.qsa_knorm,
                               b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_multi_meta.va + 16ULL, b_multi_meta.va + 32ULL};
          b70_batch_dispatch(b70, k_m_qsa_nr_q8, 26, (uint32_t)M, 1, 32, 1, 1, a_nr, 11, 1);
          uint64_t a_at[7] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_qsa_out16.va, b_multi_meta.va + 16ULL, b_multi_meta.va + 32ULL};
          b70_batch_dispatch(b70, k_m_qsa_attn_q8, 24, (uint32_t)M, 1, 32, 1, 1, a_at, 7, 1);
        } else if (use_q8_kv) {
          uint64_t a_nr[11] = {b_qg_raw.va, b_k_raw.va, b_v_raw.va, L.qsa_qnorm, L.qsa_knorm,
                               b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_pos_cur.va, 0ULL};
          b70_batch_dispatch(b70, k_b_qsa_nr_q8, 26, (uint32_t)M, 1, 32, 1, 1, a_nr, 11, use_idx ? 0 : 1);
          if (use_idx) {
            uint64_t a_iqk[7] = {b_idx_qk_m.va, L.qsa_idx_qln, L.qsa_idx_kln, b_idx_q_m.va, L.idx_k_raw, b_pos_cur.va, 0ULL};
            b70_batch_dispatch(b70, k_b_idx_qk_ring, 5, (uint32_t)M, 1, 32, 1, 1, a_iqk, 7, 1);
            uint64_t a_ip[6] = {L.idx_k_raw, L.qsa_idx_kln, L.idx_k_pool, b_pos_cur.va, 0ULL, (uint64_t)M};
            b70_batch_dispatch(b70, k_b_idx_pool_ring, 5, 1, 1, 32, 1, 1, a_ip, 6, 1);
            int max_blk = max_ctx / 4;
            uint64_t a_is[7] = {b_idx_q_m.va, L.idx_k_pool, b_idx_scores_m.va, b_pos_cur.va, 0ULL, 0ULL, (uint64_t)max_blk};
            b70_batch_dispatch(b70, k_b_idx_score_off, 64u, (uint32_t)M, 1, 32, 1, 1, a_is, 7, 1);
            uint64_t a_it[5] = {b_idx_scores_m.va, b_idx_sel_m.va, b_pos_cur.va, 0ULL, (uint64_t)max_blk};
            b70_batch_dispatch(b70, k_b_idx_top512_fast, (uint32_t)M, 1, 1, 32, 1, 1, a_it, 5, 1);
            uint64_t a_at[10] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_idx_sel_m.va, b_qsa_out16.va, b_pos_cur.va, 0ULL, 0ULL, 1ULL};
            if (k_b_qsa_gqa4_dp4a_v2) b70_batch_dispatch(b70, k_b_qsa_gqa4_dp4a_v2, 6, (uint32_t)M, 1, 32, 1, 1, a_at, 10, 1);
            else                      b70_batch_dispatch(b70, k_b_qsa_attn_q8, 24, (uint32_t)M, 1, 32, 1, 1, a_at, 10, 1);
          } else {
            uint64_t a_at[10] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, 0ULL, b_qsa_out16.va, b_pos_cur.va, 0ULL, 0ULL, 0ULL};
            if (k_b_qsa_gqa4_dp4a_v2) b70_batch_dispatch(b70, k_b_qsa_gqa4_dp4a_v2, 6, (uint32_t)M, 1, 32, 1, 1, a_at, 10, 1);
            else                      b70_batch_dispatch(b70, k_b_qsa_attn_q8, 24, (uint32_t)M, 1, 32, 1, 1, a_at, 10, 1);
          }
        } else {
          uint64_t a_nr[10] = {b_qg_raw.va, b_k_raw.va, b_v_raw.va, L.qsa_qnorm, L.qsa_knorm,
                               b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_pos_cur.va};
          b70_batch_dispatch(b70, k_b_qsa_nr, 26, (uint32_t)M, 1, 32, 1, 1, a_nr, 10, use_idx ? 0 : 1);
          if (use_idx) {
            uint64_t a_iqk[7] = {b_idx_qk_m.va, L.qsa_idx_qln, L.qsa_idx_kln, b_idx_q_m.va, L.idx_k_raw, L.idx_k_pool, b_pos_cur.va};
            b70_batch_dispatch(b70, k_b_idx_qk, 5, (uint32_t)M, 1, 32, 1, 1, a_iqk, 7, 1);
            uint64_t a_ip[5] = {L.idx_k_raw, L.qsa_idx_kln, L.idx_k_pool, b_pos_cur.va, (uint64_t)M};
            b70_batch_dispatch(b70, k_b_idx_pool, 5, 1, 1, 32, 1, 1, a_ip, 5, 1);
            int max_blk = max_ctx / 4;
            uint64_t a_is[5] = {b_idx_q_m.va, L.idx_k_pool, b_idx_scores_m.va, b_pos_cur.va, (uint64_t)max_blk};
            b70_batch_dispatch(b70, k_b_idx_score, 64u, (uint32_t)M, 1, 32, 1, 1, a_is, 5, 1);
            uint64_t a_it[4] = {b_idx_scores_m.va, b_idx_sel_m.va, b_pos_cur.va, (uint64_t)max_blk};
            b70_batch_dispatch(b70, k_b_idx_top512, (uint32_t)M, 1, 1, 32, 1, 1, a_it, 4, 1);
            uint64_t a_at[8] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_idx_sel_m.va, b_qsa_out16.va, b_pos_cur.va, 1ULL};
            b70_batch_dispatch(b70, k_b_qsa_attn, 24, (uint32_t)M, 1, 32, 1, 1, a_at, 8, 1);
          } else {
            uint64_t a_at[8] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, 0ULL, b_qsa_out16.va, b_pos_cur.va, 0ULL};
            b70_batch_dispatch(b70, k_b_qsa_attn, 24, (uint32_t)M, 1, 32, 1, 1, a_at, 8, 1);
          }
        }
        emit_dpas_k6(b_qsa_out16.va, L.qsa_o, b_y_sub.va, M, Mp, 8);
      }
      uint64_t a_ap[3] = {b_streams.va, b_y_sub.va, b_post4.va};
      b70_batch_dispatch(b70, k_b_gr_apply, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, a_ap, 3, 1);
      emit_gr_mix_b(L.mlp_hc, b_post4_mlp.va, b_x_sub.va, 1);
      if (use_b4) {
        uint64_t a_rt[7] = {L.router, b_x_sub.va, b_router_out.va, H_DIM, N_EXPERT, f32_u64(1.0f), (uint64_t)M};
        uint64_t a_sg[7] = {L.shared_gate, b_x_sub.va, b_sh_gate_val.va, H_DIM, 1ULL, f32_u64(1.0f), (uint64_t)M};
        b70_batch_dispatch(b70, k_b_gemm_f16_b4, N_EXPERT, (uint32_t)mg4, 1, 32, 1, 1, a_rt, 7, 0);
        b70_batch_dispatch(b70, k_b_gemm_f16_b4, 1,        (uint32_t)mg4, 1, 32, 1, 1, a_sg, 7, 1);
      } else {
        uint64_t a_rt[6] = {L.router, b_x_sub.va, b_router_out.va, H_DIM, N_EXPERT, f32_u64(1.0f)};
        uint64_t a_sg[6] = {L.shared_gate, b_x_sub.va, b_sh_gate_val.va, H_DIM, 1ULL, f32_u64(1.0f)};
        b70_batch_dispatch(b70, k_b_gemm_f16, N_EXPERT, (uint32_t)M, 1, 32, 1, 1, a_rt, 6, 0);
        b70_batch_dispatch(b70, k_b_gemm_f16, 1,        (uint32_t)M, 1, 32, 1, 1, a_sg, 6, 1);
      }
    };

    auto emit_layer_moe_body_b = [&](int l, int max_G, bool copy_hot_from_sram, int flush_end, bool hoist_combine) {
      const LayerVA &L = layers[l];
      // Stage 1: copy SRAM_HOT -> b_grp_meta || had(sh_gate) || had(sh_up)
      if (copy_hot_from_sram) {
        uint32_t nu4 = (max_G > 0) ? 448u : 4u; // 7,168 B or 64 B (zeros n_grps=0!)
        uint64_t a_cp[3] = {SRAM_HOT, b_grp_meta.va, (uint64_t)nu4};
        b70_batch_dispatch(b70, k_copy, (nu4 + 255u) / 256u, 1, 1, 256, 1, 1, a_cp, 3, 0);
      }
      emit_dpas_had(b_x_sub.va, L.sh_gate, b_xh.va + 0ULL,  M, Mp, 0);
      emit_dpas_had(b_x_sub.va, L.sh_up,   b_xh.va + XH_SL, M, Mp, 1);

      // Stage 2: moe_k4_had_gu_grp || dpas_k6(sh_gate) || dpas_k6(sh_up)
      if (max_G > 0) {
        uint64_t a_mh[7] = {b_x_sub.va, GRP_PTRS, GRP_TOKS, GRP_CNT, b_moe_xhgu_m.va, GRP_N, 0ULL};
        b70_batch_dispatch(b70, k_b_m_had, H_DIM / 128, 2, (uint32_t)max_G, 32, 1, 1, a_mh, 7, 0);
      }
      emit_dpas_sk(b_xh.va + 0ULL,  L.sh_gate, b_part.va + 0ULL,         M, Mp, 16, 0, 0);
      emit_dpas_sk(b_xh.va + XH_SL, L.sh_up,   b_part.va + (1ULL << 20), M, Mp, 16, 0, 1);

      // Stage 3: EsimdMoeDpasK4Gu || red(sh_gate) || red(sh_up)
      if (max_G > 0) {
        uint32_t tot_gu = (uint32_t)max_G * 2u * 8u * 20u;
        uint64_t a_mg[6] = {b_moe_xhgu_m.va, GRP_PTRS, GRP_CNT, b_moe_pgu_m.va, GRP_N, 0ULL};
        b70_batch_dispatch(b70, k_es_dpas_m_gu, tot_gu / 8u, 1, 1, 8, 1, 1, a_mg, 6, 0);
      }
      emit_dpas_red(b_part.va + 0ULL,         L.sh_gate, b_sh_g.va, M, 16, 0);
      emit_dpas_red(b_part.va + (1ULL << 20), L.sh_up,   b_sh_u.va, M, 16, 1);

      // Stage 4: moe_k4_swiglu_hadd_grp || shared_swiglu_hadd_batch_blk
      if (max_G > 0) {
        uint64_t a_ms[6] = {b_moe_pgu_m.va, GRP_PTRS, GRP_CNT, b_moe_xhd_m.va, GRP_N, 0ULL};
        b70_batch_dispatch(b70, k_b_m_sw, FF_DIM / 128, (uint32_t)max_G, 1, 32, 1, 1, a_ms, 6, 0);
      }
      uint64_t a_ssw[6] = {b_sh_g.va, b_sh_u.va, L.sh_down.suh, b_sh_xhd.va, (uint64_t)M, (uint64_t)Mp};
      b70_batch_dispatch(b70, k_b_sh_sw, FF_DIM / 128, (uint32_t)Mp, 1, 32, 1, 1, a_ssw, 6, 1);

      // Stage 5: EsimdMoeDpasK4Down || dpas_k6(sh_down)
      if (max_G > 0) {
        uint32_t tot_dn = (uint32_t)max_G * 4u * 80u;
        uint64_t a_md[6] = {b_moe_xhd_m.va, GRP_PTRS, GRP_CNT, b_moe_pd_m.va, GRP_N, 0ULL};
        b70_batch_dispatch(b70, k_es_dpas_m_dn, tot_dn / 8u, 1, 1, 8, 1, 1, a_md, 6, 0);
      }
      emit_dpas_sk(b_sh_xhd.va, L.sh_down, b_part.va + 0ULL, M, Mp, 4, 0, 1);

      // Stage 6: red(sh_down) (+ optional Hoisted Hot+Shared Combine inside Batch B overlapped with Metal+USB!)
      if (hoist_combine && use_hoist) {
        emit_dpas_red(b_part.va + 0ULL, L.sh_down, b_sh_y.va, M, 4, 1);
        uint64_t a_hc[10] = {b_moe_pd_m.va, GRP_PTRS, GRP_TOKS, GRP_WS, GRP_CNT,
                             b_sh_y.va, b_sh_gate_val.va, b_y_sub.va, GRP_N, 0ULL};
        b70_batch_dispatch(b70, k_b_m_hot_sh_comb, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, a_hc, 10, flush_end);
      } else {
        emit_dpas_red(b_part.va + 0ULL, L.sh_down, b_sh_y.va, M, 4, flush_end);
      }
    };

    auto emit_combine_apply_b = [&](uint64_t cold_va) {
      if (cold_va != 0ULL && use_hoist) {
        uint64_t a_ac[4] = {b_y_sub.va, cold_va, b_streams.va, b_post4_mlp.va};
        b70_batch_dispatch(b70, k_b_add_cold_apply, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, a_ac, 4, 1);
      } else {
        uint64_t a_c[12] = {b_moe_pd_m.va, GRP_PTRS, GRP_TOKS, GRP_WS, GRP_CNT,
                            b_sh_y.va, b_sh_gate_val.va, cold_va, b_streams.va, b_post4_mlp.va, GRP_N, 0ULL};
        b70_batch_dispatch(b70, k_b_m_comb, H_DIM / 128, (uint32_t)M, 1, 32, 1, 1, a_c, 12, 1);
      }
    };

    auto emit_whole_layer_b = [&](int l) {
      if (l == 1) emit_ple_b();
      emit_layer_attn_router_b(l);
      uint64_t a_rw[9] = {b_router_out.va, layer_exp_va_buf[l].va, b_exp_map.va,
                          GRP_PTRS, GRP_TOKS, GRP_WS, GRP_CNT, GRP_N, (uint64_t)M};
      b70_batch_dispatch(b70, k_b_rt_whole, 1, 1, 1, 32, 1, 1, a_rw, 9, 1);
      emit_layer_moe_body_b(l, M * TOPK, false, 1, false);
      emit_combine_apply_b(0ULL);
    };

    int n_rec = 0;
    int l = 0;
    int tail_seg_start = N_LAYERS;
    while (l < N_LAYERS) {
      int seg_start = l, seg_end = l;
      while (seg_end < N_LAYERS && is_whole[seg_end]) seg_end++;
      if (seg_end == N_LAYERS) { tail_seg_start = seg_start; break; }

      b70_batch_begin_record(b70);
      if (seg_start == 0) {
        if (multi_slot) {
          uint64_t a_mm[3] = {SRAM_IN, b_multi_meta.va, 4ULL};
          b70_batch_dispatch(b70, k_copy, 1, 1, 1, 256, 1, 1, a_mm, 3, 0);
        }
        uint64_t a_in[6] = {SRAM_IN, b_streams.va, b_pos_cur.va, b_ple_emb.va, (!multi_slot && has_mtp) ? b_tok_emb_m.va : 0ULL, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_init, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, a_in, 6, 1);
      } else {
        emit_combine_apply_b(SRAM_COLD);
      }
      for (int wl = seg_start; wl < seg_end; ++wl) emit_whole_layer_b(wl);
      if (seg_end == 1) emit_ple_b();
      emit_layer_attn_router_b(seg_end);
      {
        uint64_t a_pk[5] = {b_router_out.va, b_sh_gate_val.va, b_x_sub.va, SRAM_D2H, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_pack_d2h, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, a_pk, 5, 0);
      }
      plan.batchA[seg_end] = b70_batch_end_record(b70, 1);
      n_rec++;

      for (int bi = 0; bi < N_GRP_BUCKETS; ++bi) {
        b70_batch_begin_record(b70);
        emit_layer_moe_body_b(seg_end, plan.bucket_G[bi], true, 0, true);
        plan.batchB[seg_end][bi] = b70_batch_end_record(b70, 0);
        n_rec++;
      }
      l = seg_end + 1;
    }

    // Final flush only (no logits — used for prefill chunks!)
    b70_batch_begin_record(b70);
    if (tail_seg_start == 0) {
      uint64_t a_in[6] = {SRAM_IN, b_streams.va, b_pos_cur.va, b_ple_emb.va, has_mtp ? b_tok_emb_m.va : 0ULL, (uint64_t)M};
      b70_batch_dispatch(b70, k_b_init, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, a_in, 6, 1);
    } else {
      emit_combine_apply_b(SRAM_COLD);
    }
    for (int wl = tail_seg_start; wl < N_LAYERS; ++wl) emit_whole_layer_b(wl);
    plan.final_only = b70_batch_end_record(b70, 0);
    n_rec++;

    // Final flush + LM head + batched argmax for ALL M tokens (used for M=4 & M=8 MTP verify!)
    if (with_all_lmhead && M <= 8) {
      b70_batch_begin_record(b70);
      if (tail_seg_start == 0) {
        uint64_t a_in[6] = {SRAM_IN, b_streams.va, b_pos_cur.va, b_ple_emb.va, has_mtp ? b_tok_emb_m.va : 0ULL, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_init, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, a_in, 6, 1);
      } else {
        emit_combine_apply_b(SRAM_COLD);
      }
      for (int wl = tail_seg_start; wl < N_LAYERS; ++wl) emit_whole_layer_b(wl);
      emit_gr_mix_b(final_hc, b_post4.va, b_x_sub.va, 0);
      int Plm = (M <= 4) ? 2 : 1;
      emit_dpas_k6(b_x_sub.va, lm_head, b_logits.va, M, Mp, Plm);
      {
        uint64_t a_am1[4] = {b_logits.va, b_am_val.va, b_am_idx.va, VOCAB};
        b70_batch_dispatch(b70, k_b_am1, 128, (uint32_t)M, 1, 32, 1, 1, a_am1, 4, 1);
        uint64_t a_am2[4] = {b_am_val.va, b_am_idx.va, b_am_out.va, 128};
        b70_batch_dispatch(b70, k_b_am2, (uint32_t)M, 1, 1, 32, 1, 1, a_am2, 4, 1);
        uint64_t a_cp[3] = {b_am_out.va, SRAM_D2H, 4};
        b70_batch_dispatch(b70, k_copy, 1, 1, 1, 256, 1, 1, a_cp, 3, 0);
      }
      plan.final_lmhead_all = b70_batch_end_record(b70, 1);
      n_rec++;

      if (k_b_tk32_1 && k_b_tk32_2) {
        b70_batch_begin_record(b70);
        if (tail_seg_start == 0) {
          uint64_t a_in[6] = {SRAM_IN, b_streams.va, b_pos_cur.va, b_ple_emb.va, (!multi_slot && has_mtp) ? b_tok_emb_m.va : 0ULL, (uint64_t)M};
          b70_batch_dispatch(b70, k_b_init, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, a_in, 6, 1);
        } else {
          emit_combine_apply_b(SRAM_COLD);
        }
        for (int wl = tail_seg_start; wl < N_LAYERS; ++wl) emit_whole_layer_b(wl);
        emit_gr_mix_b(final_hc, b_post4.va, b_x_sub.va, 0);
        emit_dpas_k6(b_x_sub.va, lm_head, b_logits.va, M, Mp, Plm);
        {
          uint64_t a_t1[4] = {b_logits.va, b_am_val.va, b_am_idx.va, VOCAB};
          b70_batch_dispatch(b70, k_b_tk32_1, 32, (uint32_t)M, 1, 32, 1, 1, a_t1, 4, 1);
          uint64_t a_t2[3] = {b_am_val.va, b_am_idx.va, b_am_out.va};
          b70_batch_dispatch(b70, k_b_tk32_2, (uint32_t)M, 1, 1, 32, 1, 1, a_t2, 3, 1);
          uint64_t a_cp[3] = {b_am_out.va, SRAM_D2H, (uint64_t)(M * 16)};
          b70_batch_dispatch(b70, k_copy, ((uint32_t)(M * 16) + 255u) / 256u, 1, 1, 256, 1, 1, a_cp, 3, 0);
        }
        plan.final_lmhead_tk32 = b70_batch_end_record(b70, 1);
        n_rec++;
      }
    }

    fprintf(stderr, "qwen38: pre-recorded %d %s M=%d XMX DPAS VRAM command buffers in %.2f s\n",
            n_rec, multi_slot ? "multi-slot" : "batched", M, (now_ms() - tr0) / 1000.0);
  }

  // Pre-record ALL Lever 9 Whole-Resident MTP + Exact Zero-Copy Rollback VRAM Command Buffers!
  void record_mtp_batches() {
    double tr0 = now_ms();
    const uint64_t SRAM_D2H = b70_sram_va(0);
    const uint64_t SRAM_IN  = b70_sram_va(1) + 0x8000ULL; // slot 18: +0 mtp_pos, +64 emb_bf16[2560]
    const uint64_t XH_SL    = 196608ULL;
    int n_rec = 0;

    // 1. rec_ckpt_save: concurrently copy PLE conv_state + all 36 GDN conv_states + all 36 GDN S -> ckpt buffers (~0.45 ms!)
    b70_batch_begin_record(b70);
    {
      uint32_t nu4_ple = (uint32_t)(9 * HC_DIM / 4);
      uint64_t a_pl[3] = {b_ple_conv_state.va, b_ckpt_ple_conv.va, (uint64_t)nu4_ple};
      b70_batch_dispatch(b70, k_copy, (nu4_ple + 255u) / 256u, 1, 1, 256, 1, 1, a_pl, 3, 0);
      uint32_t nu4_gc = (uint32_t)(3 * 10240 / 4);
      uint32_t nu4_gs = (uint32_t)(48 * 128 * 128 / 4);
      for (int l = 0; l < N_LAYERS; ++l) {
        int g = gdn_idx[l];
        if (g < 0) continue;
        uint64_t a_c[3] = {layers[l].gdn_conv_state, b_ckpt_gdn_conv.va + (uint64_t)g * 3ULL * 10240ULL * 4ULL, (uint64_t)nu4_gc};
        uint64_t a_s[3] = {layers[l].gdn_S,          b_ckpt_gdn_S.va    + (uint64_t)g * 48ULL * 128ULL * 128ULL * 4ULL, (uint64_t)nu4_gs};
        b70_batch_dispatch(b70, k_copy, (nu4_gc + 255u) / 256u, 1, 1, 256, 1, 1, a_c, 3, 0);
        b70_batch_dispatch(b70, k_copy, (nu4_gs + 255u) / 256u, 1, 1, 256, 1, 1, a_s, 3, 0);
      }
    }
    rec_ckpt_save = b70_batch_end_record(b70, 0);
    n_rec++;

    // 2. rec_ckpt_replay[1..7]: exact zero-copy-restore rollback directly from ckpt -> live state (~0.6-1.5 ms!)
    for (int na = 1; na <= 7; ++na) {
      b70_batch_begin_record(b70);
      uint64_t a_pr[4] = {b_save_ple_nc.va, b_ckpt_ple_conv.va, b_ple_conv_state.va, (uint64_t)na};
      b70_batch_dispatch(b70, k_ple_replay, HC_DIM / 32, 1, 1, 32, 1, 1, a_pr, 4, 0);
      for (int l = 0; l < N_LAYERS; ++l) {
        int g = gdn_idx[l];
        if (g < 0) continue;
        const LayerVA &L = layers[l];
        uint64_t a_cr[6] = {
          b_save_gdn_qkv.va  + (uint64_t)g * 8ULL * 10240ULL * 4ULL,
          b_ckpt_gdn_conv.va + (uint64_t)g * 3ULL * 10240ULL * 4ULL,
          L.gdn_conv, L.gdn_conv_state, b_qkv_conv.va, (uint64_t)na
        };
        b70_batch_dispatch(b70, k_gdn_conv_rep, 10240 / 32, 1, 1, 32, 1, 1, a_cr, 6, 1);
        uint64_t a_dr[8] = {
          b_qkv_conv.va,
          b_save_gdn_b.va + (uint64_t)g * 8ULL * 48ULL * 4ULL,
          b_save_gdn_a.va + (uint64_t)g * 8ULL * 48ULL * 4ULL,
          L.gdn_dtbias, L.gdn_alog,
          b_ckpt_gdn_S.va + (uint64_t)g * 48ULL * 128ULL * 128ULL * 4ULL,
          L.gdn_S, (uint64_t)na
        };
        b70_batch_dispatch(b70, k_gdn_delta_rep, 48, 1, 1, 32, 1, 1, a_dr, 8, 1);
      }
      rec_ckpt_replay[na] = b70_batch_end_record(b70, 0);
      n_rec++;
    }

    // Helper: emit K=5 fc_embedding (M rows) || fc_hidden (4*M rows) -> mtp_add_eh_batch -> b_mtp_streams!
    auto emit_mtp_fc_eh = [&](int M, int Pe, int Ph) {
      uint64_t xh_e = b_mtp_xh_k5.va;
      uint64_t xh_h = b_mtp_xh_k5.va + (uint64_t)MAX_M * H_DIM * 2ULL;
      uint64_t a_he[4] = {b_mtp_enorm.va, mtp_fc_emb.suh, xh_e, H_DIM};
      uint64_t a_hh[4] = {b_mtp_hnorm.va, mtp_fc_hid.suh, xh_h, H_DIM};
      b70_batch_dispatch(b70, k_b_had_row, H_DIM / 128, (uint32_t)M,     1, 32, 1, 1, a_he, 4, 0);
      b70_batch_dispatch(b70, k_b_had_row, H_DIM / 128, (uint32_t)(M*4), 1, 32, 1, 1, a_hh, 4, 1);

      uint64_t a_ke[7] = {xh_e, mtp_fc_emb.trellis, b_part.va,                H_DIM, H_DIM, (uint64_t)Pe, (uint64_t)M};
      uint64_t a_kh[7] = {xh_h, mtp_fc_hid.trellis, b_part.va + (2ULL << 20), H_DIM, H_DIM, (uint64_t)Ph, (uint64_t)(M*4)};
      b70_batch_dispatch(b70, k_b_k5, H_DIM / 128, (uint32_t)Pe, (uint32_t)M,     32, 1, 1, a_ke, 7, 0);
      b70_batch_dispatch(b70, k_b_k5, H_DIM / 128, (uint32_t)Ph, (uint32_t)(M*4), 32, 1, 1, a_kh, 7, 1);

      emit_dpas_red(b_part.va,                mtp_fc_emb, b_mtp_fe.va, M,     Pe, 0);
      emit_dpas_red(b_part.va + (2ULL << 20), mtp_fc_hid, b_mtp_fh.va, M * 4, Ph, 1);

      uint64_t a_add[3] = {b_mtp_fe.va, b_mtp_fh.va, b_mtp_streams.va};
      b70_batch_dispatch(b70, k_mtp_add_b, H_DIM / 32, (uint32_t)M, 1, 32, 1, 1, a_add, 3, 1);
    };

    // 3. rec_mtp_draft_first & rec_mtp_draft_next (+ top-32 stochastic variants!)
    auto record_draft_one = [&](bool is_first, bool use_tk32) -> B70Recorded {
      b70_batch_begin_record(b70);
      const LayerVA &L = mtp_L0;
      uint64_t h_in = is_first ? b_mtp_pending_h.va : b_mtp_streams.va;
      uint64_t a_nm[8] = {SRAM_IN, h_in, mtp_enorm, mtp_hnorm, b_mtp_enorm.va, b_mtp_hnorm.va, b_mtp_pos.va, f32_u64(1.0f)};
      b70_batch_dispatch(b70, k_mtp_norms_1, 5, 1, 1, 32, 1, 1, a_nm, 8, 1);
      emit_mtp_fc_eh(1, 16, 8);

      // mtp.L0 QSA Attention (with Block-4 Sparse Indexer!)
      emit_gr_mix_src(b_mtp_streams.va, L.attn_hc, b_post4.va, b_x_sub.va, 1);
      emit_exl3_k6_had(b_x_sub.va, L.qsa_q,      b_xh.va + 0ULL,     0);
      emit_exl3_k6_had(b_x_sub.va, L.qsa_k,      b_xh.va + 12288ULL, 0);
      emit_exl3_k6_had(b_x_sub.va, L.qsa_v,      b_xh.va + 24576ULL, 0);
      emit_exl3_k4_had(b_x_sub.va, L.qsa_idx_qk, b_xh.va + 36864ULL, 1);
      emit_exl3_k6_sk(b_xh.va + 0ULL,     L.qsa_q,      b_part.va + 0ULL,          8,  0);
      emit_exl3_k6_sk(b_xh.va + 12288ULL, L.qsa_k,      b_part.va + (1ULL << 20), 16,  0);
      emit_exl3_k6_sk(b_xh.va + 24576ULL, L.qsa_v,      b_part.va + (3ULL << 19), 16,  0);
      emit_exl3_k4_sk(b_xh.va + 36864ULL, L.qsa_idx_qk, b_part.va + (2ULL << 20), 16,  1);
      emit_exl3_k6_red(b_part.va + 0ULL,          L.qsa_q,      b_qg_raw.va,    8,  0);
      emit_exl3_k6_red(b_part.va + (1ULL << 20),  L.qsa_k,      b_k_raw.va,    16,  0);
      emit_exl3_k6_red(b_part.va + (3ULL << 19),  L.qsa_v,      b_v_raw.va,    16,  0);
      emit_exl3_k4_red(b_part.va + (2ULL << 20),  L.qsa_idx_qk, b_idx_qk_m.va, 16,  1);

      if (use_q8_kv) {
        uint64_t a_nr[11] = {b_qg_raw.va, b_k_raw.va, b_v_raw.va, L.qsa_qnorm, L.qsa_knorm,
                             b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_mtp_pos.va, 0ULL};
        b70_batch_dispatch(b70, k_b_qsa_nr_q8, 26, 1, 1, 32, 1, 1, a_nr, 11, 0);
        uint64_t a_iqk[7] = {b_idx_qk_m.va, L.qsa_idx_qln, L.qsa_idx_kln, b_idx_q_m.va, L.idx_k_raw, b_mtp_pos.va, 0ULL};
        b70_batch_dispatch(b70, k_b_idx_qk_ring, 5, 1, 1, 32, 1, 1, a_iqk, 7, 1);
        uint64_t a_ip[6] = {L.idx_k_raw, L.qsa_idx_kln, L.idx_k_pool, b_mtp_pos.va, 0ULL, 1ULL};
        b70_batch_dispatch(b70, k_b_idx_pool_ring, 2, 1, 1, 32, 1, 1, a_ip, 6, 1);
        int max_blk = max_ctx / 4;
        uint64_t a_is[7] = {b_idx_q_m.va, L.idx_k_pool, b_idx_scores_m.va, b_mtp_pos.va, 0ULL, 0ULL, (uint64_t)max_blk};
        b70_batch_dispatch(b70, k_b_idx_score_off, 64u, 1, 1, 32, 1, 1, a_is, 7, 1);
        uint64_t a_it[5] = {b_idx_scores_m.va, b_idx_sel_m.va, b_mtp_pos.va, 0ULL, (uint64_t)max_blk};
        b70_batch_dispatch(b70, k_b_idx_top512_fast, 1, 1, 1, 32, 1, 1, a_it, 5, 1);
        uint64_t a_at[10] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_idx_sel_m.va, b_qsa_out16.va, b_mtp_pos.va, 0ULL, 0ULL, 1ULL};
        if (k_b_qsa_gqa4_dp4a_v2) b70_batch_dispatch(b70, k_b_qsa_gqa4_dp4a_v2, 6, 1, 1, 32, 1, 1, a_at, 10, 1);
        else                      b70_batch_dispatch(b70, k_b_qsa_attn_q8, 24, 1, 1, 32, 1, 1, a_at, 10, 1);
      } else {
        uint64_t a_nr[10] = {b_qg_raw.va, b_k_raw.va, b_v_raw.va, L.qsa_qnorm, L.qsa_knorm,
                             b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_mtp_pos.va};
        b70_batch_dispatch(b70, k_qsa_nr_dyn, 26, 1, 1, 32, 1, 1, a_nr, 10, 0);
        uint64_t a_iqk[7] = {b_idx_qk_m.va, L.qsa_idx_qln, L.qsa_idx_kln, b_idx_q_m.va, L.idx_k_raw, L.idx_k_pool, b_mtp_pos.va};
        b70_batch_dispatch(b70, k_b_idx_qk, 5, 1, 1, 32, 1, 1, a_iqk, 7, 1);
        uint64_t a_ip[5] = {L.idx_k_raw, L.qsa_idx_kln, L.idx_k_pool, b_mtp_pos.va, 1ULL};
        b70_batch_dispatch(b70, k_b_idx_pool, 5, 1, 1, 32, 1, 1, a_ip, 5, 1);
        int max_blk = max_ctx / 4;
        uint64_t a_is[5] = {b_idx_q_m.va, L.idx_k_pool, b_idx_scores_m.va, b_mtp_pos.va, (uint64_t)max_blk};
        b70_batch_dispatch(b70, k_b_idx_score, 64u, 1, 1, 32, 1, 1, a_is, 5, 1);
        uint64_t a_it[4] = {b_idx_scores_m.va, b_idx_sel_m.va, b_mtp_pos.va, (uint64_t)max_blk};
        b70_batch_dispatch(b70, k_b_idx_top512, 1, 1, 1, 32, 1, 1, a_it, 4, 1);
        uint64_t a_at[8] = {b_q_rot.va, b_g_rot.va, L.kv_k, L.kv_v, b_idx_sel_m.va, b_qsa_out16.va, b_mtp_pos.va, 1ULL};
        b70_batch_dispatch(b70, k_b_qsa_attn, 24, 1, 1, 32, 1, 1, a_at, 8, 1);
      }
      emit_exl3_k6(b_qsa_out16.va, L.qsa_o, b_y_sub.va, 16);
      uint64_t a_ap[3] = {b_mtp_streams.va, b_y_sub.va, b_post4.va};
      b70_batch_dispatch(b70, k_gr_apply, H_DIM / 32, 1, 1, 32, 1, 1, a_ap, 3, 1);

      // mtp.L0 Whole-Resident MoE (all 512 experts in B70 VRAM!)
      emit_gr_mix_src(b_mtp_streams.va, L.mlp_hc, b_post4_mlp.va, b_x_sub.va, 1);
      uint64_t a_rt[5] = {L.router, b_x_sub.va, b_router_out.va, H_DIM, f32_u64(1.0f)};
      uint64_t a_sg[5] = {L.shared_gate, b_x_sub.va, b_sh_gate_val.va, H_DIM, f32_u64(1.0f)};
      b70_batch_dispatch(b70, k_gemv_f16, N_EXPERT, 1, 1, 32, 1, 1, a_rt, 5, 0);
      b70_batch_dispatch(b70, k_gemv_f16, 1,        1, 1, 32, 1, 1, a_sg, 5, 1);
      uint64_t a_rw[6] = {b_router_out.va, b_sh_gate_val.va, mtp_exp_va_buf.va,
                          b_hot_ptrs.va, b_hot_ptrs.va + 128ULL, b_y_cold.va};
      b70_batch_dispatch(b70, k_router_whole, 1, 1, 1, 32, 1, 1, a_rw, 6, 1);

      // Concurrent Shared || 10 Routed Experts
      emit_exl3_k6_had(b_x_sub.va, L.sh_gate, b_xh.va + 0ULL,     0);
      emit_exl3_k6_had(b_x_sub.va, L.sh_up,   b_xh.va + 12288ULL, 1);
      uint64_t a_mh[3] = {b_x_sub.va, b_hot_ptrs.va, b_moe_xhgu.va};
      b70_batch_dispatch(b70, k_m_had, H_DIM / 128, 2, TOPK, 32, 1, 1, a_mh, 3, 0);
      emit_exl3_k6_sk(b_xh.va + 0ULL,     L.sh_gate, b_part.va + 0ULL,      16, 0);
      emit_exl3_k6_sk(b_xh.va + 12288ULL, L.sh_up,   b_part.va + 131072ULL, 16, 1);
      uint64_t a_mg[3] = {b_moe_xhgu.va, b_hot_ptrs.va, b_moe_pgu.va};
      b70_batch_dispatch(b70, k_es_m_gu, (uint32_t)(TOPK * 2 * 16 * 10) / 8u, 1, 1, 8, 1, 1, a_mg, 3, 0);
      emit_exl3_k6_red(b_part.va + 0ULL,      L.sh_gate, b_sh_g.va, 16, 0);
      emit_exl3_k6_red(b_part.va + 131072ULL, L.sh_up,   b_sh_u.va, 16, 1);
      uint64_t a_ms[3] = {b_moe_pgu.va, b_hot_ptrs.va, b_moe_xhd.va};
      b70_batch_dispatch(b70, k_m_sw, FF_DIM / 128, TOPK, 1, 32, 1, 1, a_ms, 3, 0);
      uint64_t a_ssw[4] = {b_sh_g.va, b_sh_u.va, L.sh_down.suh, b_sh_xhd.va};
      b70_batch_dispatch(b70, k_sh_sw, FF_DIM / 128, 1, 1, 32, 1, 1, a_ssw, 4, 1);
      uint64_t a_md[3] = {b_moe_xhd.va, b_hot_ptrs.va, b_moe_pd.va};
      b70_batch_dispatch(b70, k_es_m_dn, (uint32_t)(TOPK * 8 * 40) / 8u, 1, 1, 8, 1, 1, a_md, 3, 0);
      emit_exl3_k6_sk(b_sh_xhd.va, L.sh_down, b_part.va + 0ULL, 8, 1);
      emit_exl3_k6_red(b_part.va + 0ULL, L.sh_down, b_sh_y.va, 8, 1);
      uint64_t a_ca[7] = {b_moe_pd.va, b_hot_ptrs.va, b_hot_ptrs.va + 128ULL, b_sh_y.va, b_y_cold.va, b_mtp_streams.va, b_post4_mlp.va};
      b70_batch_dispatch(b70, k_m_comb_apply_dyn, H_DIM / 128, 1, 1, 32, 1, 1, a_ca, 7, 1);

      // mtp_final_hc (read-only on b_mtp_streams, leaving h_nextn intact for next draft!) -> lm_head -> argmax -> CQ D2H 4B
      emit_gr_mix_src(b_mtp_streams.va, mtp_final_hc, b_post4.va, b_x_sub.va, 0);
      emit_exl3_k6(b_x_sub.va, lm_head, b_logits.va, 4);
      if (use_tk32) {
        uint64_t a_t1[4] = {b_logits.va, b_am_val.va, b_am_idx.va, VOCAB};
        b70_batch_dispatch(b70, k_b_tk32_1, 32, 1, 1, 32, 1, 1, a_t1, 4, 1);
        uint64_t a_t2[3] = {b_am_val.va, b_am_idx.va, b_am_out.va};
        b70_batch_dispatch(b70, k_b_tk32_2, 1, 1, 1, 32, 1, 1, a_t2, 3, 1);
        uint64_t a_cp[3] = {b_am_out.va, SRAM_D2H, 16};
        b70_batch_dispatch(b70, k_copy, 1, 1, 1, 256, 1, 1, a_cp, 3, 0);
      } else {
        uint64_t a_am1[4] = {b_logits.va, b_am_val.va, b_am_idx.va, VOCAB};
        b70_batch_dispatch(b70, k_am1, 128, 1, 1, 32, 1, 1, a_am1, 4, 1);
        uint64_t a_am2[4] = {b_am_val.va, b_am_idx.va, b_am_out.va, 128};
        b70_batch_dispatch(b70, k_am2, 1, 1, 1, 32, 1, 1, a_am2, 4, 1);
        uint64_t a_cp[3] = {b_am_out.va, SRAM_D2H, 4};
        b70_batch_dispatch(b70, k_copy, 1, 1, 1, 256, 1, 1, a_cp, 3, 0);
      }
      return b70_batch_end_record(b70, 1);
    };
    rec_mtp_draft_first = record_draft_one(true,  false); n_rec++;
    rec_mtp_draft_next  = record_draft_one(false, false); n_rec++;
    if (k_b_tk32_1 && k_b_tk32_2) {
      rec_mtp_draft_first_tk32 = record_draft_one(true,  true); n_rec++;
      rec_mtp_draft_next_tk32  = record_draft_one(false, true); n_rec++;
    }

    // 4. Ultra-fast KV-only MTP catchup helper (skips q_proj, attention, o_proj, MoE, lm_head — ~0.15 ms!)
    auto record_kv_catchup = [&](int M, int mode, uint64_t emb_src_va, int last_h_row) -> B70Recorded {
      b70_batch_begin_record(b70);
      const LayerVA &L = mtp_L0;
      uint64_t a_nm[10] = {emb_src_va, b_mtp_pending_h.va, b_streams.va, mtp_enorm, mtp_hnorm,
                           b_mtp_enorm.va, b_mtp_hnorm.va, b_pos_cur.va, b_mtp_pos.va, (uint64_t)mode};
      b70_batch_dispatch(b70, k_mtp_norms_sh, 5, (uint32_t)M, 1, 32, 1, 1, a_nm, 10, 1);

      int Pe = (M == 1) ? 16 : ((M <= 4) ? 8 : 4);
      int Ph = (M == 1) ? 8  : 4;
      emit_mtp_fc_eh(M, Pe, Ph);

      // mtp.L0.attn_hc (M rows, 4-row weight reuse!) -> b_x_sub
      uint64_t a_gn[3] = {b_mtp_streams.va, L.attn_hc.hc_norm, b_normed.va};
      b70_batch_dispatch(b70, k_b_gr_norm, HC_M, (uint32_t)M, 1, 32, 1, 1, a_gn, 3, 1);
      if (k_b_gemm_f32_b4) {
        int mg4 = (M + 3) / 4;
        uint64_t a_dn[8] = {L.attn_hc.down, b_normed.va, b_t320.va, HC_DIM, HC_R, f32_u64(0.25f), 1ULL, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_gemm_f32_b4, HC_R, (uint32_t)mg4, 1, 32, 1, 1, a_dn, 8, 1);
        uint64_t a_up[5] = {L.attn_hc.up, b_t320.va, b_normed.va, b_x_sub.va, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_gr_up_b4, H_DIM, (uint32_t)mg4, 1, 32, 1, 1, a_up, 5, 1);
      } else {
        uint64_t a_dn[7] = {L.attn_hc.down, b_normed.va, b_t320.va, HC_DIM, HC_R, f32_u64(0.25f), 1ULL};
        b70_batch_dispatch(b70, k_b_gemm_f32_act, HC_R, (uint32_t)M, 1, 32, 1, 1, a_dn, 7, 1);
        uint64_t a_up[4] = {L.attn_hc.up, b_t320.va, b_normed.va, b_x_sub.va};
        b70_batch_dispatch(b70, k_b_gr_up, H_DIM, (uint32_t)M, 1, 32, 1, 1, a_up, 4, 1);
      }

      // Concurrent k_proj (512) || v_proj (512) || idx_qk (640) ONLY!
      if (M == 1) {
        emit_exl3_k6_had(b_x_sub.va, L.qsa_k,      b_xh.va + 0ULL,     0);
        emit_exl3_k6_had(b_x_sub.va, L.qsa_v,      b_xh.va + 12288ULL, 0);
        emit_exl3_k4_had(b_x_sub.va, L.qsa_idx_qk, b_xh.va + 24576ULL, 1);
        emit_exl3_k6_sk(b_xh.va + 0ULL,     L.qsa_k,      b_part.va + 0ULL,          16, 0);
        emit_exl3_k6_sk(b_xh.va + 12288ULL, L.qsa_v,      b_part.va + (1ULL << 19),  16, 0);
        emit_exl3_k4_sk(b_xh.va + 24576ULL, L.qsa_idx_qk, b_part.va + (1ULL << 20),  16, 1);
        emit_exl3_k6_red(b_part.va + 0ULL,          L.qsa_k,      b_k_raw.va,    16, 0);
        emit_exl3_k6_red(b_part.va + (1ULL << 19),  L.qsa_v,      b_v_raw.va,    16, 0);
        emit_exl3_k4_red(b_part.va + (1ULL << 20),  L.qsa_idx_qk, b_idx_qk_m.va, 16, 1);
      } else {
        int Mp = ((M + 3) / 4) * 4;
        emit_dpas_had(b_x_sub.va, L.qsa_k,      b_xh.va + 0ULL,      M, Mp, 0);
        emit_dpas_had(b_x_sub.va, L.qsa_v,      b_xh.va + XH_SL,     M, Mp, 0);
        emit_dpas_had(b_x_sub.va, L.qsa_idx_qk, b_xh.va + 2 * XH_SL, M, Mp, 1);
        emit_dpas_sk(b_xh.va + 0ULL,      L.qsa_k,      b_part.va + 0ULL,         M, Mp, 16, 0, 0);
        emit_dpas_sk(b_xh.va + XH_SL,     L.qsa_v,      b_part.va + (1ULL << 20), M, Mp, 16, 0, 0);
        emit_dpas_sk(b_xh.va + 2 * XH_SL, L.qsa_idx_qk, b_part.va + (2ULL << 20), M, Mp, 16, 1, 1);
        emit_dpas_red(b_part.va + 0ULL,         L.qsa_k,      b_k_raw.va,    M, 16, 0);
        emit_dpas_red(b_part.va + (1ULL << 20), L.qsa_v,      b_v_raw.va,    M, 16, 0);
        emit_dpas_red(b_part.va + (2ULL << 20), L.qsa_idx_qk, b_idx_qk_m.va, M, 16, 1);
      }

      if (use_q8_kv) {
        uint64_t a_kv[7] = {b_k_raw.va, b_v_raw.va, L.qsa_knorm, L.kv_k, L.kv_v, b_mtp_pos.va, 0ULL};
        b70_batch_dispatch(b70, k_b_qsa_kv_only_q8, 2, (uint32_t)M, 1, 32, 1, 1, a_kv, 7, 0);
        uint64_t a_ik[3] = {b_idx_qk_m.va, L.idx_k_raw, b_mtp_pos.va};
        b70_batch_dispatch(b70, k_b_idx_k_only,  1, (uint32_t)M, 1, 32, 1, 1, a_ik, 3, 1);
        uint64_t a_ip[6] = {L.idx_k_raw, L.qsa_idx_kln, L.idx_k_pool, b_mtp_pos.va, 0ULL, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_idx_pool_ring, 5, 1, 1, 32, 1, 1, a_ip, 6, 0);
      } else {
        uint64_t a_kv[6] = {b_k_raw.va, b_v_raw.va, L.qsa_knorm, L.kv_k, L.kv_v, b_mtp_pos.va};
        b70_batch_dispatch(b70, k_b_qsa_kv_only, 2, (uint32_t)M, 1, 32, 1, 1, a_kv, 6, 0);
        uint64_t a_ik[3] = {b_idx_qk_m.va, L.idx_k_raw, b_mtp_pos.va};
        b70_batch_dispatch(b70, k_b_idx_k_only,  1, (uint32_t)M, 1, 32, 1, 1, a_ik, 3, 1);
        uint64_t a_ip[5] = {L.idx_k_raw, L.qsa_idx_kln, L.idx_k_pool, b_mtp_pos.va, (uint64_t)M};
        b70_batch_dispatch(b70, k_b_idx_pool, 5, 1, 1, 32, 1, 1, a_ip, 5, 0);
      }

      // Save b_streams[last_h_row] -> b_mtp_pending_h!
      uint32_t nu4_h = (uint32_t)(HC_DIM / 4); // 2560 u4 = 40 KiB
      uint64_t a_ph[3] = {b_streams.va + (uint64_t)last_h_row * HC_DIM * 4ULL, b_mtp_pending_h.va, (uint64_t)nu4_h};
      b70_batch_dispatch(b70, k_copy, (nu4_h + 255u) / 256u, 1, 1, 256, 1, 1, a_ph, 3, 0);
      return b70_batch_end_record(b70, 0);
    };

    rec_mtp_catchup_1  = record_kv_catchup(1,  0, SRAM_IN + 64ULL, 0);  n_rec++;
    rec_mtp_catchup_4  = record_kv_catchup(4,  0, b_tok_emb_m.va,  3);  n_rec++;
    rec_mtp_catchup_8  = record_kv_catchup(8,  0, b_tok_emb_m.va,  7);  n_rec++;
    rec_mtp_catchup_16 = record_kv_catchup(16, 0, b_tok_emb_m.va,  15); n_rec++;

    // Post-verify catchup[1..8]: pos0 already exact from draft 0; catch up pos0+1..pos0+n_acc-1 and save h_tgt[n_acc-1]!
    b70_batch_begin_record(b70);
    {
      uint32_t nu4_h = (uint32_t)(HC_DIM / 4);
      uint64_t a_ph[3] = {b_streams.va, b_mtp_pending_h.va, (uint64_t)nu4_h};
      b70_batch_dispatch(b70, k_copy, (nu4_h + 255u) / 256u, 1, 1, 256, 1, 1, a_ph, 3, 0);
    }
    rec_mtp_post_verify[1] = b70_batch_end_record(b70, 0); n_rec++;
    for (int na = 2; na <= 8; ++na) {
      rec_mtp_post_verify[na] = record_kv_catchup(na - 1, 1, b_tok_emb_m.va, na - 1);
      n_rec++;
    }

    fprintf(stderr, "qwen38: pre-recorded %d MTP draft/catchup/rollback VRAM command buffers in %.2f s\n",
            n_rec, (now_ms() - tr0) / 1000.0);
  }

  // Forward ONE token through all 48 layers (PLE on B70 + chained whole layers + overlapped SRAM_COLD!)
  int step_token(int token_id, bool compute_logits, float *logits_out = nullptr, bool sync_mtp = false, Top32Pkt *tk32_out = nullptr) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_IMPORTANT);
    double t_tok0 = now_ms();
    if (compute_logits) b70_lru_tick++;
    std::vector<std::pair<uint32_t, int>> promo_cands;

    // 1. Read embed_tokens[token_id] (5 KB) + 16-head PLE ngram lookup (~0.15 ms) -> ONE 10,304 B SRAM write!
    const TensorLoc &emb_loc = named.at("embed_tokens");
    alignas(64) uint8_t init_pkt[64 + H_DIM * 2 + H_DIM * 2];
    memset(init_pkt, 0, 64);
    memcpy(init_pkt, &cur_pos, 4);
    read_file_exact(shard_fds[emb_loc.shard], init_pkt + 64, H_DIM * 2, emb_loc.offset + (uint64_t)token_id * H_DIM * 2ULL);
    double tp0 = now_ms();
    ple.lookup_ngram_f16((int64_t)token_id, (uint16_t *)(init_pkt + 64 + H_DIM * 2));
    stats.ms_ple += now_ms() - tp0;

    double tu0 = now_ms();
    b70_sram_write(b70, 18, init_pkt, sizeof(init_pkt));
    stats.ms_usb += now_ms() - tu0;

    // 2. Run all 48 layers (whole-resident layers are already chained inside the next split layer's Batch A!)
    alignas(64) uint8_t d2h_pkt[7232]; // [0..2047] router_logits, [2048..2051] sh_gate, [2112..7231] x_sub
    alignas(64) uint8_t hot_pkt[256];  // [0..79] hot_ptrs, [128..167] hot_ws
    alignas(64) uint8_t cold_pkt[64 + H_DIM * 4]; // [0..11] meta, [64..10303] y_cold

    for (int l = 0; l < N_LAYERS; ++l) {
      if (is_whole[l]) {
        stats.b70_hits += TOPK;
        continue;
      }

      // --- Mega-Batch A[l] (executes any preceding chained whole layers + PLE + L[l] attn/router) + CQ D2H ---
      double ta0 = now_ms();
      if (b70_submit_recorded_and_d2h(b70, &rec_batchA[l], d2h_pkt, sizeof(d2h_pkt), 10.0) < 0) {
        fprintf(stderr, "Batch A timeout at L%d\n", l); return -1;
      }
      stats.ms_b70_attn += now_ms() - ta0;

      const float    *router_logits = (const float *)(d2h_pkt);
      float           sh_gate_raw   = *(const float *)(d2h_pkt + 2048);
      const uint16_t *x_mlp_host    = (const uint16_t *)(d2h_pkt + 2112);

      // Exact top-10 routing (top-10 on fp32 logits, softmax over top-10)
      int top_idx[TOPK];
      float top_val[TOPK];
      for (int k = 0; k < TOPK; ++k) { top_idx[k] = -1; top_val[k] = -1e30f; }
      for (int e = 0; e < N_EXPERT; ++e) {
        float v = router_logits[e];
        if (v > top_val[TOPK - 1]) {
          int p = TOPK - 1;
          while (p > 0 && v > top_val[p - 1]) {
            top_val[p] = top_val[p - 1]; top_idx[p] = top_idx[p - 1]; --p;
          }
          top_val[p] = v; top_idx[p] = e;
        }
      }
      float max_v = top_val[0], sum_e = 0.0f;
      float top_w[TOPK];
      for (int k = 0; k < TOPK; ++k) { top_w[k] = expf(top_val[k] - max_v); sum_e += top_w[k]; }
      for (int k = 0; k < TOPK; ++k) top_w[k] /= (sum_e + 1e-20f);

      // Partition into HOT (B70 VRAM) vs COLD (Mac mini M4 Metal RAM LRU / NVMe)
      uint64_t hot_ptrs[TOPK]; float hot_ws[TOPK]; int n_hot = 0;
      int cold_gids[TOPK]; float cold_ws[TOPK]; int n_cold = 0;
      for (int k = 0; k < TOPK; ++k) {
        int gid = l * N_EXPERT + top_idx[k];
        router_tot_counts[gid]++;
        if (expert_b70_va[gid] != 0ULL) {
          hot_ptrs[n_hot] = expert_b70_va[gid];
          hot_ws[n_hot]   = top_w[k];
          n_hot++;
          stats.b70_hits++;
          int si = b70_slot_idx[gid];
          if (si >= 0) b70_layer_slots[l][si].last_tick = b70_lru_tick;
        } else {
          cold_gids[n_cold] = gid;
          cold_ws[n_cold]   = top_w[k];
          n_cold++;
          if (compute_logits && promo_max_step > 0) {
            uint32_t hc = ++ram_dec_hits[gid];
            if ((int)hc >= promo_thresh) promo_cands.push_back({hc, gid});
          }
        }
      }

      // --- PARALLEL EXECUTION: Async M4 Metal (keep-awake!) || USB SRAM_HOT + B70 Batch B ---
      double tm0 = now_ms();
      float *y_cold_dst = (float *)(cold_pkt + 64);
      uint32_t cold_slots[TOPK], cold_rows[TOPK];
      bool metal_inflight = false;

      if (n_cold > 0) {
        std::vector<int> protect;
        std::vector<std::pair<int, int>> misses;
        for (int ci = 0; ci < n_cold; ++ci) {
          bool hit = false;
          int slot = lru.lookup_or_evict(cold_gids[ci], hit, protect);
          protect.push_back(slot);
          cold_slots[ci] = (uint32_t)slot;
          cold_rows[ci]  = 0;
          if (hit) stats.ram_hits++;
          else { stats.nvme_misses++; misses.push_back({cold_gids[ci], slot}); }
        }
        if (misses.empty()) {
          // ZERO-STALL OVERLAP: submit Metal CB (~0.04 ms) BEFORE USB SRAM_HOT + Batch B submit (~0.45 ms)!
          // With M4 keep-awake (~0.33 ms total Metal wall), Metal finishes WHILE USB submits Batch B!
          double tmt0 = now_ms();
          exl3m_k4_submit_async(metal, x_mlp_host, 1, n_cold, cold_slots, cold_rows, cold_ws);
          stats.ms_metal += now_ms() - tmt0;
          metal_inflight = true;
        } else {
          // Kick B70 Batch B FIRST so NVMe preads overlap with B70 compute!
          if (n_hot > 0) {
            double tu1 = now_ms();
            memcpy(hot_pkt,       hot_ptrs, (size_t)n_hot * 8);
            memcpy(hot_pkt + 128, hot_ws,   (size_t)n_hot * 4);
            b70_sram_write(b70, 16, hot_pkt, 256);
            stats.ms_usb += now_ms() - tu1;
          }
          b70_submit_recorded_async(b70, &rec_batchB[l][n_hot]);
          double tnv0 = now_ms();
          if (misses.size() == 1) {
            auto [gid, slot] = misses[0];
            auto [sid, off] = expert_locs[gid];
            read_file_exact(decode_shard_fds[sid], lru.arena + (size_t)slot * RAM_EXPERT_STRIDE, EXPERT_BLOB_BYTES, off);
          } else {
            std::vector<NvmeReq> reqs;
            reqs.reserve(misses.size());
            for (const auto &[gid, slot] : misses) {
              auto [sid, off] = expert_locs[gid];
              reqs.push_back({decode_shard_fds[sid], off, lru.arena + (size_t)slot * RAM_EXPERT_STRIDE, EXPERT_BLOB_BYTES});
            }
            nvme_pool.read_batch(std::move(reqs));
          }
          stats.ms_nvme += now_ms() - tnv0;
          double tmt0 = now_ms();
          double gpu_ms = 0.0;
          exl3m_k4_run(metal, x_mlp_host, 1, n_cold, cold_slots, cold_rows, cold_ws, y_cold_dst, &gpu_ms);
          stats.ms_metal += now_ms() - tmt0;
          stats.ms_metal_gpu += gpu_ms;
          goto after_cold_lane;
        }
      }

      if (n_hot > 0) {
        double tu1 = now_ms();
        memcpy(hot_pkt,       hot_ptrs, (size_t)n_hot * 8);
        memcpy(hot_pkt + 128, hot_ws,   (size_t)n_hot * 4);
        b70_sram_write(b70, 16, hot_pkt, 256); // 1 sector = 512 B (~0.18 ms!)
        stats.ms_usb += now_ms() - tu1;
      }
      // Kick pre-recorded Batch B[l][n_hot] ASYNCHRONOUSLY!
      b70_submit_recorded_async(b70, &rec_batchB[l][n_hot]);

      if (metal_inflight) {
        double tmt0 = now_ms();
        double gpu_ms = 0.0;
        exl3m_k4_wait(metal, y_cold_dst, &gpu_ms);
        stats.ms_metal += now_ms() - tmt0;
        stats.ms_metal_gpu += gpu_ms;
      }

    after_cold_lane:
      // OVERLAPPED SRAM_COLD WRITE: write slot 17 WHILE B70 finishes Batch B (Batch B never touches slot 17!)
      double tu3 = now_ms();
      int has_cold = (n_cold > 0) ? 1 : 0;
      float sh_g = 1.0f / (1.0f + expf(-sh_gate_raw));
      memcpy(cold_pkt + 0, &n_hot, 4);
      memcpy(cold_pkt + 4, &has_cold, 4);
      memcpy(cold_pkt + 8, &sh_g, 4);
      size_t cold_bytes = has_cold ? (64 + H_DIM * 4) : 64;
      b70_sram_write(b70, 17, cold_pkt, cold_bytes);
      stats.ms_usb += now_ms() - tu3;

      // With persistent CCS0 Lite-Restore FIFO ring (B70_RING_FIFO=1), hardware executes Batch B -> next Batch A
      // strictly in FIFO order, so NO b70_batch_wait() is needed between Batch B and Batch A!
      static int skip_b_wait = -1;
      if (skip_b_wait < 0) {
        const char *e1 = getenv("B70_RING_FIFO");
        const char *e2 = getenv("B70_SKIP_B_WAIT");
        skip_b_wait = ((e1 && e1[0] == '0') || (e2 && e2[0] == '0')) ? 0 : 1;
      }
      if (!skip_b_wait) {
        if (b70_batch_wait(b70, 10.0) < 0) { fprintf(stderr, "Batch B timeout at L%d\n", l); return -1; }
      }
      stats.ms_b70_moe += now_ms() - tm0;
    }

    // 3. Flush Layer 47 combine + Final hyper_connection_mixer + LM Head (+ CQ-triggered argmax D2H!)
    int next_tok = 0;
    double tl0 = now_ms();
    if (compute_logits) {
      if (tk32_out && k_b_tk32_1 && k_b_tk32_2) {
        if (b70_submit_recorded_and_d2h(b70, &rec_lmhead_tk32, tk32_out, sizeof(Top32Pkt), 15.0) < 0) {
          fprintf(stderr, "LM head tk32 batch timeout!\n"); return -1;
        }
        next_tok = tk32_out->ids[0];
      } else {
        if (b70_submit_recorded_and_d2h(b70, &rec_lmhead, &next_tok, 4, 15.0) < 0) {
          fprintf(stderr, "LM head batch timeout!\n"); return -1;
        }
      }
      if (logits_out) b70_vread(b70, b_logits.vram, logits_out, VOCAB * sizeof(float));
    } else {
      if (b70_submit_recorded(b70, &rec_final_only, 10.0) < 0) {
        fprintf(stderr, "Final flush batch timeout!\n"); return -1;
      }
    }
    stats.ms_lmhead += now_ms() - tl0;

    if (sync_mtp && has_mtp) {
      if (b70_submit_recorded(b70, &rec_mtp_catchup_1, 10.0) < 0) {
        fprintf(stderr, "MTP M=1 catchup timeout!\n"); return -1;
      }
    }
    if (compute_logits && !promo_cands.empty()) promote_decode_candidates(promo_cands);

    cur_pos++;
    stats.tokens_done++;
    stats.ms_total += now_ms() - t_tok0;
    return next_tok;
  }

  // Forward a full pre-recorded batch of M tokens (M=16 prefill, M=4/6/8 MTP verify, or M=1..4 multi-slot!)
  // Uses Xe2 XMX DPAS dense + Grouped XMX DPAS MoE + Batched Apple M4 Metal + ZERO BAR2!
  int step_batch(const BatchedPlan &plan, const int *token_ids, bool compute_all_logits, int *out_ids,
                 bool sync_mtp = false, Top32Pkt *tk32_out = nullptr,
                 const int *slot_ids = nullptr, const int *pos_arr = nullptr, const int *kv_base_arr = nullptr) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_IMPORTANT);
    const int M = plan.M;
    double t_b0 = now_ms();
    const bool track_promo = compute_all_logits && (M <= 8) && (promo_max_step > 0);
    if (track_promo) b70_lru_tick++;
    std::vector<std::pair<uint32_t, int>> promo_cands;

    // 1. Pack header (cur_pos or multi-slot [slot_arr, pos_arr, kv_base_arr]) + M*emb_bf16 + M*ple_emb_f16 -> ONE SRAM write!
    const TensorLoc &emb_loc = named.at("embed_tokens");
    size_t in_bytes = 64ULL + (size_t)M * H_DIM * 2ULL * 2ULL;
    std::vector<uint8_t> init_pkt(in_bytes, 0);
    if (slot_ids) {
      memcpy(init_pkt.data() + 0,  slot_ids,    (size_t)M * 4ULL);
      memcpy(init_pkt.data() + 16, pos_arr,     (size_t)M * 4ULL);
      memcpy(init_pkt.data() + 32, kv_base_arr, (size_t)M * 4ULL);
    } else {
      memcpy(init_pkt.data(), &cur_pos, 4);
    }
    uint8_t  *emb_dst = init_pkt.data() + 64ULL;
    uint16_t *ple_dst = (uint16_t *)(init_pkt.data() + 64ULL + (size_t)M * H_DIM * 2ULL);
    double tp0 = now_ms();
    for (int m = 0; m < M; ++m) {
      read_file_exact(shard_fds[emb_loc.shard], emb_dst + (size_t)m * H_DIM * 2ULL,
                      H_DIM * 2ULL, emb_loc.offset + (uint64_t)token_ids[m] * H_DIM * 2ULL);
      if (slot_ids) {
        SlotState &st = slots[slot_ids[m]];
        int64_t s0 = (int64_t)token_ids[m];
        int64_t s1 = (st.ple_hist[1] == EOS_ID) ? EOS_ID : st.ple_hist[1];
        int64_t s2 = (st.ple_hist[1] == EOS_ID || st.ple_hist[0] == EOS_ID) ? EOS_ID : st.ple_hist[0];
        st.ple_hist[0] = st.ple_hist[1];
        st.ple_hist[1] = s0;
        ple.lookup_ngram_f16_s012(s0, s1, s2, ple_dst + (size_t)m * H_DIM);
      } else {
        ple.lookup_ngram_f16((int64_t)token_ids[m], ple_dst + (size_t)m * H_DIM);
      }
    }
    stats.ms_ple += now_ms() - tp0;
    double tu0 = now_ms();
    b70_sram_write(b70, 16, init_pkt.data(), in_bytes);
    stats.ms_usb += now_ms() - tu0;

    // 2. Run all 48 layers (chained whole layers run on-GPU with ZERO USB/Metal!)
    size_t off_x = ((size_t)M * 2048ULL + (size_t)M * 4ULL + 63ULL) & ~63ULL;
    size_t d2h_bytes = off_x + (size_t)M * H_DIM * 2ULL;
    std::vector<uint8_t> d2h_pkt(d2h_bytes);
    alignas(64) uint8_t hot_grp_pkt[7168];
    size_t cold_max_bytes = 64ULL + (size_t)M * H_DIM * 4ULL;
    std::vector<uint8_t> cold_pkt(cold_max_bytes);
    std::vector<float> y_miss_buf((size_t)M * H_DIM);

    static int skip_b_wait = -1;
    if (skip_b_wait < 0) {
      const char *e1 = getenv("B70_RING_FIFO");
      const char *e2 = getenv("B70_SKIP_B_WAIT");
      skip_b_wait = ((e1 && e1[0] == '0') || (e2 && e2[0] == '0')) ? 0 : 1;
    }

    for (int l = 0; l < N_LAYERS; ++l) {
      if (is_whole[l]) {
        stats.b70_hits += (uint64_t)M * TOPK;
        continue;
      }

      double ta0 = now_ms();
      if (b70_submit_recorded_and_d2h(b70, &plan.batchA[l], d2h_pkt.data(), d2h_bytes, 25.0) < 0) {
        fprintf(stderr, "Batched M=%d Batch A timeout at L%d\n", M, l); return -1;
      }
      stats.ms_b70_attn += now_ms() - ta0;

      const float    *router_all = (const float *)(d2h_pkt.data());
      const uint16_t *x_mlp_all  = (const uint16_t *)(d2h_pkt.data() + off_x);

      // Exact top-10 routing for all M tokens + deduplicate HOT experts into <=4-token XMX DPAS groups!
      int exp_to_grp[N_EXPERT];
      memset(exp_to_grp, -1, sizeof(exp_to_grp));
      uint32_t n_grps = 0;
      uint64_t *g_ptrs = (uint64_t *)(hot_grp_pkt + 64);
      uint32_t *g_toks = (uint32_t *)(hot_grp_pkt + 1344);
      float    *g_ws   = (float    *)(hot_grp_pkt + 3904);
      uint32_t *g_cnt  = (uint32_t *)(hot_grp_pkt + 6464);

      uint32_t cold_slots[MAX_M * TOPK], cold_rows[MAX_M * TOPK];
      float    cold_ws[MAX_M * TOPK];
      int      cold_gids[MAX_M * TOPK];
      int      n_cold = 0;

      for (int m = 0; m < M; ++m) {
        const float *rl = router_all + (size_t)m * N_EXPERT;
        int top_idx[TOPK]; float top_val[TOPK];
        for (int k = 0; k < TOPK; ++k) { top_idx[k] = -1; top_val[k] = -1e30f; }
        for (int e = 0; e < N_EXPERT; ++e) {
          float v = rl[e];
          if (v > top_val[TOPK - 1]) {
            int p = TOPK - 1;
            while (p > 0 && v > top_val[p - 1]) { top_val[p] = top_val[p - 1]; top_idx[p] = top_idx[p - 1]; --p; }
            top_val[p] = v; top_idx[p] = e;
          }
        }
        float max_v = top_val[0], sum_e = 0.0f;
        float top_w[TOPK];
        for (int k = 0; k < TOPK; ++k) { top_w[k] = expf(top_val[k] - max_v); sum_e += top_w[k]; }
        for (int k = 0; k < TOPK; ++k) top_w[k] /= (sum_e + 1e-20f);

        for (int k = 0; k < TOPK; ++k) {
          int e = top_idx[k];
          int gid = l * N_EXPERT + e;
          router_tot_counts[gid]++;
          if (expert_b70_va[gid] != 0ULL) {
            int g = exp_to_grp[e];
            if (g < 0 || g_cnt[g] >= 4u) {
              g = (int)n_grps++;
              g_ptrs[g] = expert_b70_va[gid];
              g_cnt[g] = 0u;
              exp_to_grp[e] = g;
            }
            uint32_t t = g_cnt[g]++;
            g_toks[g * 4 + t] = (uint32_t)m;
            g_ws[g * 4 + t]   = top_w[k];
            stats.b70_hits++;
            if (track_promo) {
              int si = b70_slot_idx[gid];
              if (si >= 0) b70_layer_slots[l][si].last_tick = b70_lru_tick;
            }
          } else {
            cold_gids[n_cold] = gid;
            cold_rows[n_cold] = (uint32_t)m;
            cold_ws[n_cold]   = top_w[k];
            n_cold++;
            if (track_promo) {
              uint32_t hc = ++ram_dec_hits[gid];
              if ((int)hc >= promo_thresh) promo_cands.push_back({hc, gid});
            }
          }
        }
      }
      memset(hot_grp_pkt, 0, 64);
      memcpy(hot_grp_pkt, &n_grps, 4);
      int bucket = 0;
      while (bucket + 1 < N_GRP_BUCKETS && (int)n_grps > plan.bucket_G[bucket]) bucket++;

      // --- 3-WAY PARALLEL EXECUTION: Apple M4 Metal (RAM hits) || B70 XMX DPAS (hot MoE) || NVMe/pagecache (misses)! ---
      double tm0 = now_ms();
      float *y_cold_dst = (float *)(cold_pkt.data() + 64);
      bool metal_inflight = false;

      if (n_cold > 0) {
        std::vector<int> protect;
        protect.reserve(n_cold);
        std::vector<std::pair<int, int>> misses; // unique (gid, slot) to read
        uint32_t hit_slots[MAX_M * TOPK], hit_rows[MAX_M * TOPK];
        float    hit_ws[MAX_M * TOPK];
        int      n_hits = 0;
        uint32_t miss_slots[MAX_M * TOPK], miss_rows[MAX_M * TOPK];
        float    miss_ws[MAX_M * TOPK];
        int      n_miss_e = 0;

        for (int ci = 0; ci < n_cold; ++ci) {
          bool hit = false;
          int slot = lru.lookup_or_evict(cold_gids[ci], hit, protect);
          protect.push_back(slot);
          // Guard: if an earlier token in THIS same batch missed on this exact gid, lru.lookup_or_evict
          // sees it already inserted in lru.table (hit=true), but its bytes aren't read from NVMe yet!
          bool pending_miss = false;
          for (const auto &pr : misses) {
            if (pr.second == slot) { pending_miss = true; break; }
          }
          if (hit && !pending_miss) {
            stats.ram_hits++;
            hit_slots[n_hits] = (uint32_t)slot;
            hit_rows[n_hits]  = cold_rows[ci];
            hit_ws[n_hits]    = cold_ws[ci];
            n_hits++;
          } else {
            if (!pending_miss) {
              stats.nvme_misses++;
              misses.push_back({cold_gids[ci], slot});
            } else {
              stats.ram_hits++; // coalesced second token reusing the same NVMe read!
            }
            miss_slots[n_miss_e] = (uint32_t)slot;
            miss_rows[n_miss_e]  = cold_rows[ci];
            miss_ws[n_miss_e]    = cold_ws[ci];
            n_miss_e++;
          }
        }

        // 1) Launch M4 Metal IMMEDIATELY on all already-resident RAM hits!
        if (n_hits > 0) {
          double tmt0 = now_ms();
          exl3m_k4_submit_async(metal, x_mlp_all, M, n_hits, hit_slots, hit_rows, hit_ws);
          stats.ms_metal += now_ms() - tmt0;
          metal_inflight = true;
        }

        // 2) Kick B70 Batch B NOW so B70 XMX DPAS runs in parallel with BOTH Metal AND NVMe!
        {
          double tu1 = now_ms();
          b70_sram_write(b70, 16, hot_grp_pkt, (n_grps > 0) ? sizeof(hot_grp_pkt) : 64);
          stats.ms_usb += now_ms() - tu1;
          b70_submit_recorded_async(b70, &plan.batchB[l][bucket]);
        }

        // 3) Read unique NVMe/page-cache misses while B70 + Metal RAM-hits execute concurrently!
        if (!misses.empty()) {
          double tnv0 = now_ms();
          int n_miss = (int)misses.size();
          if (n_miss == 1) {
            auto [gid, slot] = misses[0];
            auto [sid, off] = expert_locs[gid];
            read_file_exact(decode_shard_fds[sid], lru.arena + (size_t)slot * RAM_EXPERT_STRIDE, EXPERT_BLOB_BYTES, off);
          } else {
            std::vector<NvmeReq> reqs;
            reqs.reserve((size_t)n_miss);
            for (const auto &[gid, slot] : misses) {
              auto [sid, off] = expert_locs[gid];
              reqs.push_back({decode_shard_fds[sid], off, lru.arena + (size_t)slot * RAM_EXPERT_STRIDE, EXPERT_BLOB_BYTES});
            }
            nvme_pool.read_batch(std::move(reqs));
          }
          stats.ms_nvme += now_ms() - tnv0;
        }

        // 4) Collect Metal RAM-hit results (often already completed behind NVMe + B70!)
        if (metal_inflight) {
          double tmt0 = now_ms();
          double gpu_ms = 0.0;
          exl3m_k4_wait(metal, y_cold_dst, &gpu_ms);
          stats.ms_metal += now_ms() - tmt0;
          stats.ms_metal_gpu += gpu_ms;
          metal_inflight = false;
        }

        // 5) Compute ONLY the newly-loaded misses on Metal and accumulate into y_cold_dst!
        if (n_miss_e > 0) {
          double tmt0 = now_ms();
          double gpu_ms = 0.0;
          if (n_hits == 0) {
            exl3m_k4_run(metal, x_mlp_all, M, n_miss_e, miss_slots, miss_rows, miss_ws, y_cold_dst, &gpu_ms);
          } else {
            exl3m_k4_run(metal, x_mlp_all, M, n_miss_e, miss_slots, miss_rows, miss_ws, y_miss_buf.data(), &gpu_ms);
            vDSP_vadd(y_cold_dst, 1, y_miss_buf.data(), 1, y_cold_dst, 1, (vDSP_Length)((size_t)M * H_DIM));
          }
          stats.ms_metal += now_ms() - tmt0;
          stats.ms_metal_gpu += gpu_ms;
        }
        goto after_cold_batch;
      }

      {
        double tu1 = now_ms();
        b70_sram_write(b70, 16, hot_grp_pkt, (n_grps > 0) ? sizeof(hot_grp_pkt) : 64);
        stats.ms_usb += now_ms() - tu1;
        b70_submit_recorded_async(b70, &plan.batchB[l][bucket]);
      }

      if (metal_inflight) {
        double tmt0 = now_ms();
        double gpu_ms = 0.0;
        exl3m_k4_wait(metal, y_cold_dst, &gpu_ms);
        stats.ms_metal += now_ms() - tmt0;
        stats.ms_metal_gpu += gpu_ms;
      }

    after_cold_batch:
      double tu3 = now_ms();
      int has_cold = (n_cold > 0) ? 1 : 0;
      memset(cold_pkt.data(), 0, 64);
      memcpy(cold_pkt.data(), &has_cold, 4);
      size_t cold_bytes = has_cold ? cold_max_bytes : 64ULL;
      b70_sram_write(b70, 17, cold_pkt.data(), cold_bytes);
      stats.ms_usb += now_ms() - tu3;

      if (!skip_b_wait) {
        if (b70_batch_wait(b70, 25.0) < 0) { fprintf(stderr, "Batched M=%d Batch B timeout at L%d\n", M, l); return -1; }
      }
      stats.ms_b70_moe += now_ms() - tm0;
    }

    // 3. Final flush (+ optional all-M LM head argmax or top-32 for MTP verify / multi-slot!)
    double tl0 = now_ms();
    if (compute_all_logits) {
      if (tk32_out && k_b_tk32_1 && k_b_tk32_2) {
        if (b70_submit_recorded_and_d2h(b70, &plan.final_lmhead_tk32, tk32_out, (size_t)M * sizeof(Top32Pkt), 25.0) < 0) {
          fprintf(stderr, "Batched M=%d LM head tk32 timeout!\n", M); return -1;
        }
        if (out_ids) for (int m = 0; m < M; ++m) out_ids[m] = tk32_out[m].ids[0];
      } else {
        if (b70_submit_recorded_and_d2h(b70, &plan.final_lmhead_all, out_ids, (size_t)M * 4ULL, 25.0) < 0) {
          fprintf(stderr, "Batched M=%d LM head timeout!\n", M); return -1;
        }
      }
    } else {
      if (b70_submit_recorded(b70, &plan.final_only, 25.0) < 0) {
        fprintf(stderr, "Batched M=%d Final flush timeout!\n", M); return -1;
      }
    }
    stats.ms_lmhead += now_ms() - tl0;

    if (!slot_ids && sync_mtp && has_mtp && !compute_all_logits) {
      const B70Recorded *rc = (M == 16) ? &rec_mtp_catchup_16 : ((M == 8) ? &rec_mtp_catchup_8 : &rec_mtp_catchup_4);
      if (skip_b_wait) b70_submit_recorded_async(b70, rc);
      else if (b70_submit_recorded(b70, rc, 15.0) < 0) { fprintf(stderr, "MTP M=%d catchup timeout!\n", M); return -1; }
    }

    if (track_promo && !promo_cands.empty()) {
      promote_decode_candidates(promo_cands);
    }

    if (slot_ids) {
      for (int m = 0; m < M; ++m) slots[slot_ids[m]].pos++;
    } else {
      cur_pos += M;
    }
    stats.tokens_done += (uint64_t)M;
    stats.ms_total += now_ms() - t_b0;
    return 0;
  }

  // High-Throughput Layer-Major Large-Chunk Streaming Prefill (>1,000 tok/s COLD, up to 128K context!)
  // Processes tokens in Layer-Major Groups of T <= pf_t_max (16,384):
  //   - Each B70 dense weight & hot expert is read ONCE per layer pass (EsimdDpasK6MB16 + EsimdF16GemmDpas + EsimdMoeDpasK4*MB16, P=1!)
  //   - Each cold NVMe expert is read AT MOST ONCE per 16K group (128-slot double-buffered NoCopy Metal ring, ZERO decode LRU pollution!)
  //   - Phase 1 (USB xport8 H2D+D2H + B70 Attn/GDN/QSA) overlaps with Layer l's NVMe Half-0 prefetch!
  //   - Phase 2 (B70 Hot MoE MB=16) overlaps with Apple M4 simdgroup_matrix Metal Cold MoE + streaming NVMe!
  int prefill_layer_major(const int *token_ids, int limit) {
    if (limit <= 0) return 0;
    // Pin main B70 USB/submit thread to highest priority so AMX/NVMe background workers never preempt USB staging!
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    setiopolicy_np(IOPOL_TYPE_DISK, IOPOL_SCOPE_THREAD, IOPOL_IMPORTANT);
    const bool prof = (getenv("B70_PF_PROFILE") != nullptr && getenv("B70_PF_PROFILE")[0] != '0');
    const TensorLoc &emb_loc = named.at("embed_tokens");
    const uint64_t W = b_pf_work.va;
    // Phase 1 union workspace offsets (total 194 MiB <= 200 MiB)
    const uint64_t w_normed   = W + (0ULL   << 20);
    const uint64_t w_t320     = W + (20ULL  << 20);
    const uint64_t w_post4    = W + (21ULL  << 20);
    const uint64_t w_x_sub    = W + (22ULL  << 20);
    const uint64_t w_y_sub    = W + (28ULL  << 20);
    const uint64_t w_xh0      = W + (34ULL  << 20);
    const uint64_t w_xh1      = W + (40ULL  << 20);
    const uint64_t w_part     = W + (46ULL  << 20);
    const uint64_t w_qkv_raw  = W + (72ULL  << 20);
    const uint64_t w_qkv_conv = W + (98ULL  << 20);
    const uint64_t w_z_raw    = W + (124ULL << 20);
    const uint64_t w_a48      = W + (138ULL << 20);
    const uint64_t w_b48      = W + (139ULL << 20);
    const uint64_t w_out16    = W + (140ULL << 20);
    const uint64_t w_idx_qk   = W + (146ULL << 20);
    const uint64_t w_idx_q    = W + (148ULL << 20);
    const uint64_t w_idx_sc   = W + (149ULL << 20);
    const uint64_t w_idx_sel  = W + (170ULL << 20);
    const uint64_t w_router   = W + (171ULL << 20);
    const uint64_t w_io_in[2] = {W + (172ULL << 20), W + (174ULL << 20)};
    const uint64_t w_io_q8    = w_io_in[0];
    const uint64_t w_sh_g     = W + (176ULL << 20);
    const uint64_t w_sh_u     = W + (178ULL << 20);
    const uint64_t w_sh_y     = W + (180ULL << 20);
    const uint64_t w_pos_zero = W + (186ULL << 20);
    const uint64_t w_io_out[2]= {W + (188ULL << 20), W + (190ULL << 20)};
    const uint64_t w_ple_in   = W + (192ULL << 20);
    // Phase 2 Hot MoE union workspace offsets (total 55 MiB <= 200 MiB)
    const uint64_t m_xh_gu    = W + (0ULL  << 20);
    const uint64_t m_out_gu   = W + (20ULL << 20);
    const uint64_t m_xh_d     = W + (30ULL << 20);
    const uint64_t m_out_d    = W + (34ULL << 20);
    const uint64_t m_meta     = W + (54ULL << 20);

    auto emit_f16_gemm_pf = [&](uint64_t W_va, uint64_t X_va, uint64_t Y_va,
                                int C, int K, int N, int x_is_f32, int act_mode, float scale, int flush,
                                int P_split = 1, uint64_t part_va = 0ULL) {
      if (part_va == 0ULL) part_va = w_part;
      B70Kernel *k32 = k_es_f16_2d32 ? k_es_f16_2d32 : k_es_f16_gemm32;
      B70Kernel *k64 = (!x_is_f32 && k_es_f16_2d64) ? k_es_f16_2d64 : k_es_f16_gemm64;
      if (k32 && C >= 32 && (K % 32 == 0) && (N % 32 == 0)) {
        uint32_t nt = (uint32_t)(N / 32);
        uint32_t mb = (uint32_t)((C + 31) / 32);
        uint32_t tot = nt * mb * (uint32_t)P_split;
        uint32_t lx = (tot % 4u == 0u) ? 4u : 1u;
        uint64_t dst = (P_split > 1) ? part_va : Y_va;
        uint64_t a[10] = {W_va, X_va, dst, (uint64_t)C, (uint64_t)K, (uint64_t)N,
                          (uint64_t)x_is_f32, (uint64_t)act_mode, f32_u64(scale), (uint64_t)P_split};
        b70_batch_dispatch(b70, k32, tot / lx, 1, 1, lx, 1, 1, a, 10, (P_split > 1) ? 1 : flush);
        if (P_split > 1) {
          uint32_t rtot = (uint32_t)(C * (N / 32));
          uint32_t rlx  = (rtot % 4u == 0u) ? 4u : 1u;
          uint64_t ar[7] = {part_va, Y_va, (uint64_t)C, (uint64_t)N, (uint64_t)P_split, (uint64_t)act_mode, f32_u64(scale)};
          b70_batch_dispatch(b70, k_es_red_act32, rtot / rlx, 1, 1, rlx, 1, 1, ar, 7, flush);
        }
      } else if (k64 && C >= 64 && (K % 32 == 0) && (N % 32 != 0) && (N % 16 == 0)) {
        uint32_t nt = (uint32_t)((N + 15) / 16);
        uint32_t mb = (uint32_t)((C + 63) / 64);
        uint32_t tot = nt * mb * (uint32_t)P_split;
        uint32_t lx = (tot % 4u == 0u) ? 4u : 1u;
        uint64_t dst = (P_split > 1) ? part_va : Y_va;
        if (k64 == k_es_f16_2d64) {
          uint64_t a[9] = {W_va, X_va, dst, (uint64_t)C, (uint64_t)K, (uint64_t)N,
                           (uint64_t)act_mode, f32_u64(scale), (uint64_t)P_split};
          b70_batch_dispatch(b70, k64, tot / lx, 1, 1, lx, 1, 1, a, 9, (P_split > 1) ? 1 : flush);
        } else {
          uint64_t a[10] = {W_va, X_va, dst, (uint64_t)C, (uint64_t)K, (uint64_t)N,
                            (uint64_t)x_is_f32, (uint64_t)act_mode, f32_u64(scale), (uint64_t)P_split};
          b70_batch_dispatch(b70, k64, tot / lx, 1, 1, lx, 1, 1, a, 10, (P_split > 1) ? 1 : flush);
        }
        if (P_split > 1) {
          uint32_t rtot = (uint32_t)(C * (N / 16));
          uint32_t rlx  = (rtot % 4u == 0u) ? 4u : 1u;
          uint64_t ar[7] = {part_va, Y_va, (uint64_t)C, (uint64_t)N, (uint64_t)P_split, (uint64_t)act_mode, f32_u64(scale)};
          b70_batch_dispatch(b70, k_es_red_act16, rtot / rlx, 1, 1, rlx, 1, 1, ar, 7, flush);
        }
      } else if (k_es_f16_gemm16 && (K % 32 == 0) && (P_split == 1 || (N % 32 == 0))) {
        uint32_t nt = (uint32_t)((N + 31) / 32);
        uint32_t mb = (uint32_t)((C + 15) / 16);
        uint32_t tot = nt * mb * (uint32_t)P_split;
        uint32_t lx = (tot % 4u == 0u) ? 4u : 1u;
        uint64_t dst = (P_split > 1) ? part_va : Y_va;
        uint64_t a[10] = {W_va, X_va, dst, (uint64_t)C, (uint64_t)K, (uint64_t)N,
                          (uint64_t)x_is_f32, (uint64_t)act_mode, f32_u64(scale), (uint64_t)P_split};
        b70_batch_dispatch(b70, k_es_f16_gemm16, tot / lx, 1, 1, lx, 1, 1, a, 10, (P_split > 1) ? 1 : flush);
        if (P_split > 1) {
          uint32_t rtot = (uint32_t)(C * (N / 32));
          uint32_t rlx  = (rtot % 4u == 0u) ? 4u : 1u;
          uint64_t ar[7] = {part_va, Y_va, (uint64_t)C, (uint64_t)N, (uint64_t)P_split, (uint64_t)act_mode, f32_u64(scale)};
          b70_batch_dispatch(b70, k_es_red_act32, rtot / rlx, 1, 1, rlx, 1, 1, ar, 7, flush);
        }
      } else {
        uint32_t nt = (uint32_t)((N + 15) / 16);
        uint32_t mb = (uint32_t)((C + 15) / 16);
        uint32_t tot = nt * mb;
        uint32_t lx = (tot % 4u == 0u) ? 4u : 1u;
        uint64_t a[9] = {W_va, X_va, Y_va, (uint64_t)C, (uint64_t)K, (uint64_t)N,
                         (uint64_t)x_is_f32, (uint64_t)act_mode, f32_u64(scale)};
        b70_batch_dispatch(b70, k_es_f16_gemm, tot / lx, 1, 1, lx, 1, 1, a, 9, flush);
      }
    };

    auto emit_exl3_pf_had = [&](uint64_t x_va, const Exl3MatVA &m, uint64_t xh_va, int C, int Cp_use, int flush) {
      uint32_t tot = (uint32_t)(Cp_use * (m.K_dim / 128));
      uint32_t lx  = (tot % 4u == 0u) ? 4u : 1u;
      uint64_t ah[6] = {x_va, m.suh, xh_va, (uint64_t)C, (uint64_t)m.K_dim, (uint64_t)Cp_use};
      b70_batch_dispatch(b70, k_es_had_b, tot / lx, 1, 1, lx, 1, 1, ah, 6, flush);
    };
    auto emit_exl3_pf_dpas = [&](uint64_t xh_va, const Exl3MatVA &m, uint64_t part_va, int C, int Cp_use, int P, int is_k4, int use_m64, int flush) {
      uint32_t tot = use_m64 ? (uint32_t)((m.N_dim / 16) * (Cp_use / 64) * P)
                             : (uint32_t)((m.N_dim / 32) * (Cp_use / 16) * P);
      uint32_t lx  = (tot % 4u == 0u) ? 4u : 1u;
      uint64_t ad[8] = {xh_va, m.trellis, part_va, (uint64_t)C, (uint64_t)m.K_dim, (uint64_t)m.N_dim, (uint64_t)P, (uint64_t)Cp_use};
      B70Kernel *kern = use_m64 ? (is_k4 ? k_es_dpas_k4_m64 : k_es_dpas_k6_m64)
                                : (is_k4 ? k_es_dpas_k4_m16 : k_es_dpas_k6_m16);
      b70_batch_dispatch(b70, kern, tot / lx, 1, 1, lx, 1, 1, ad, 8, flush);
    };
    auto emit_exl3_pf_red = [&](uint64_t part_va, const Exl3MatVA &m, uint64_t y_va, int C, int P, int flush) {
      uint32_t tot = (uint32_t)(C * (m.N_dim / 128));
      uint32_t lx  = (tot % 4u == 0u) ? 4u : 1u;
      uint64_t ar[6] = {part_va, m.svh, y_va, (uint64_t)C, (uint64_t)m.N_dim, (uint64_t)P};
      b70_batch_dispatch(b70, k_es_red_b, tot / lx, 1, 1, lx, 1, 1, ar, 6, flush);
    };

    auto emit_exl3_pf = [&](uint64_t x_va, const Exl3MatVA &m, uint64_t y_va, int C, int Cp, int is_k4, int flush) {
      bool use_m64 = (k_es_dpas_k6_m64 != nullptr && C >= 64);
      int Cp_use = use_m64 ? (((C + 63) / 64) * 64) : Cp;
      int P = (Cp_use >= 256) ? ((m.N_dim <= 2560) ? 2 : 1) : ((Cp_use >= 128) ? 2 : 4);
      emit_exl3_pf_had(x_va, m, w_xh0, C, Cp_use, 1);
      emit_exl3_pf_dpas(w_xh0, m, w_part, C, Cp_use, P, is_k4, use_m64 ? 1 : 0, 1);
      emit_exl3_pf_red(w_part, m, y_va, C, P, flush);
    };

    auto emit_gr_mix_pf = [&](uint64_t streams_c, const HcWeightsVA &hc, uint64_t post_c, uint64_t mixed_c, int C, int has_post, bool skip_norm = false) {
      if (k_pf_gr_norm_f16 && k_es_f16_2d32 && k_es_red_silu_f16 && k_es_gr_up_2d32 && C >= 32) {
        // Lever 10D/10G/10H 100% Hardware lsc_load_2d VNNI GatedResidual (optional fused norm already in w_normed!)
        if (!skip_norm) {
          uint64_t a_n[3] = {streams_c, hc.hc_norm, w_normed};
          b70_batch_dispatch(b70, k_pf_gr_norm_f16, HC_M, (uint32_t)C, 1, 32, 1, 1, a_n, 3, 1);
        }
        int Pdn = (C >= 128) ? 4 : 4;
        if (k_es_f16_2d64 && C >= 64) {
          uint32_t tot_dn = (uint32_t)((HC_R / 16) * ((C + 63) / 64) * Pdn);
          uint32_t lx_dn  = (tot_dn % 4u == 0u) ? 4u : 1u;
          uint64_t a_dn[9] = {hc.down, w_normed, w_part, (uint64_t)C, HC_DIM, HC_R, 1ULL, f32_u64(0.25f), (uint64_t)Pdn};
          b70_batch_dispatch(b70, k_es_f16_2d64, tot_dn / lx_dn, 1, 1, lx_dn, 1, 1, a_dn, 9, has_post ? 0 : 1);
        } else {
          Pdn = (C >= 128) ? 8 : 4;
          uint32_t tot_dn = (uint32_t)((HC_R / 32) * ((C + 31) / 32) * Pdn);
          uint32_t lx_dn  = (tot_dn % 4u == 0u) ? 4u : 1u;
          uint64_t a_dn[10] = {hc.down, w_normed, w_part, (uint64_t)C, HC_DIM, HC_R, 0ULL, 1ULL, f32_u64(0.25f), (uint64_t)Pdn};
          b70_batch_dispatch(b70, k_es_f16_2d32, tot_dn / lx_dn, 1, 1, lx_dn, 1, 1, a_dn, 10, has_post ? 0 : 1);
        }
        if (has_post) {
          int mg4 = (C + 3) / 4;
          uint64_t a_in[8] = {hc.inject, w_normed, post_c, HC_DIM, HC_M, f32_u64(0.25f), 2ULL, (uint64_t)C};
          b70_batch_dispatch(b70, k_pf_gemm_f16_act_b4, HC_M, (uint32_t)mg4, 1, 32, 1, 1, a_in, 8, 1);
        }
        uint32_t rtot = (uint32_t)(C * (HC_R / 32));
        uint32_t rlx  = (rtot % 4u == 0u) ? 4u : 1u;
        uint64_t a_red[6] = {w_part, w_t320, (uint64_t)C, HC_R, (uint64_t)Pdn, f32_u64(0.25f)};
        b70_batch_dispatch(b70, k_es_red_silu_f16, rtot / rlx, 1, 1, rlx, 1, 1, a_red, 6, 1);
        uint32_t tot_up = (uint32_t)(160 * ((C + 31) / 32));
        uint32_t lx_up  = (tot_up % 4u == 0u) ? 4u : 1u;
        uint64_t a_up[5] = {hc.up, w_t320, w_normed, mixed_c, (uint64_t)C};
        b70_batch_dispatch(b70, k_es_gr_up_2d32, tot_up / lx_up, 1, 1, lx_up, 1, 1, a_up, 5, 1);
      } else if (k_pf_gr_norm_f16 && (k_es_f16_2d32 || k_es_f16_gemm32 || k_es_f16_gemm16)) {
        uint64_t a_n[3] = {streams_c, hc.hc_norm, w_normed};
        b70_batch_dispatch(b70, k_pf_gr_norm_f16, HC_M, (uint32_t)C, 1, 32, 1, 1, a_n, 3, 1);
        int Pdn = (C >= 128) ? 8 : 4;
        emit_f16_gemm_pf(hc.down, w_normed, w_t320, C, HC_DIM, HC_R, 0, 1, 0.25f, has_post ? 0 : 1, Pdn);
        if (has_post) {
          int mg4 = (C + 3) / 4;
          uint64_t a_in[8] = {hc.inject, w_normed, post_c, HC_DIM, HC_M, f32_u64(0.25f), 2ULL, (uint64_t)C};
          b70_batch_dispatch(b70, k_pf_gemm_f16_act_b4, HC_M, (uint32_t)mg4, 1, 32, 1, 1, a_in, 8, 1);
        }
        if (k_es_gr_up32) {
          uint32_t tot = (uint32_t)(160 * ((C + 31) / 32));
          uint32_t lx  = (tot % 16u == 0u) ? 16u : 8u;
          uint64_t a_gu[5] = {hc.up, w_t320, w_normed, mixed_c, (uint64_t)C};
          b70_batch_dispatch(b70, k_es_gr_up32, tot / lx, 1, 1, lx, 1, 1, a_gu, 5, 1);
        } else {
          emit_f16_gemm_pf(hc.up, w_t320, w_qkv_raw, C, HC_R, HC_DIM, 1, 2, 1.0f, 1, 1);
          uint64_t a_up[4] = {w_qkv_raw, w_normed, mixed_c, (uint64_t)C};
          b70_batch_dispatch(b70, k_pf_gr_up_h16, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, a_up, 4, 1);
        }
      } else {
        uint64_t a_n[3] = {streams_c, hc.hc_norm, w_normed};
        b70_batch_dispatch(b70, k_b_gr_norm, HC_M, (uint32_t)C, 1, 32, 1, 1, a_n, 3, 1);
        emit_f16_gemm_pf(hc.down, w_normed, w_t320, C, HC_DIM, HC_R, 1, 1, 0.25f, has_post ? 0 : 1);
        if (has_post) {
          int mg4 = (C + 3) / 4;
          uint64_t a_in[8] = {hc.inject, w_normed, post_c, HC_DIM, HC_M, f32_u64(0.25f), 2ULL, (uint64_t)C};
          b70_batch_dispatch(b70, k_b_gemm_f32_b4, HC_M, (uint32_t)mg4, 1, 32, 1, 1, a_in, 8, 1);
        }
        emit_f16_gemm_pf(hc.up, w_t320, w_qkv_raw, C, HC_R, HC_DIM, 1, 2, 1.0f, 1);
        uint64_t a_up[4] = {w_qkv_raw, w_normed, mixed_c, (uint64_t)C};
        b70_batch_dispatch(b70, k_pf_gr_up_add, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, a_up, 4, 1);
      }
    };

    int pf_c = 320;
    if (const char *ce = getenv("B70_PF_C")) {
      int cv = atoi(ce);
      if (cv >= 64 && cv <= PF_C && (cv % 64) == 0) pf_c = cv;
    }

    // Default F_NOCACHE=1 to avoid 16 GiB macOS page-cache eviction thrashing on 30+ GB reads;
    // B70_PF_NOCACHE=0 allows opting into buffered page-cache reads for testing.
    const char *pf_nc_env = getenv("B70_PF_NOCACHE");
    const bool pf_drop_nocache = (pf_nc_env && pf_nc_env[0] == '0');
    struct NocacheGuard {
      const std::vector<int> &fds;
      const std::vector<std::string> &paths;
      bool active;
      NocacheGuard(const std::vector<int> &f, const std::vector<std::string> &p, bool a) : fds(f), paths(p), active(a) {
        if (active) for (size_t i = 0; i < fds.size(); ++i)
          if (paths[i].find("ngram_embedding") == std::string::npos) fcntl(fds[i], F_NOCACHE, 0);
      }
      ~NocacheGuard() {
        if (active) for (size_t i = 0; i < fds.size(); ++i)
          if (paths[i].find("ngram_embedding") == std::string::npos) fcntl(fds[i], F_NOCACHE, 1);
      }
    } nocache_guard(shard_fds, shard_paths, pf_drop_nocache);

    int n_grps = (limit + pf_t_max - 1) / pf_t_max;
    int grp_step = (limit + n_grps - 1) / n_grps;
    for (int g0 = 0; g0 < limit; g0 += grp_step) {
      const int T = std::min(grp_step, limit - g0);
      const int base_pos = cur_pos;
      double t_grp0 = now_ms();
      const char *xpe = getenv("B70_PF_XPORT");
      const bool use_x4 = (k_pf_x4_pack != nullptr && k_pf_x4_unpack_apply != nullptr && !(xpe && xpe[0] == '8'));
      const int xport_mode = use_x4 ? 2 : 1;
      const size_t xport_stride = use_x4 ? 1440ULL : 2720ULL;
      B70Kernel *k_xpack   = use_x4 ? k_pf_x4_pack         : k_pf_x8_pack;
      B70Kernel *k_xunpack = use_x4 ? k_pf_x4_unpack_apply : k_pf_x8_unpack_apply;
      int amx_pct_x10 = (T >= 24000) ? 330 : 270;
      if (const char *ae = getenv("B70_PF_AMX_PCT")) { amx_pct_x10 = std::clamp(atoi(ae), 0, 100) * 10; }
      const bool use_amx = amx_inited && (amx_pct_x10 > 0) && (T >= 1024);
      const bool use_moe64 = (k_es_dpas_m_gu64 != nullptr) && (T >= 1024);
      const bool subprof = (getenv("B70_PF_SUBPROF") != nullptr && getenv("B70_PF_SUBPROF")[0] != '0');
      const char *ovle = getenv("B70_PF_OVL_H2D");
      const bool use_ovl_h2d = !subprof && !(ovle && ovle[0] == '0');
      const char *ppe = getenv("B70_PF_PP");
      const bool use_pp = (T >= 2048) && !subprof && !(ppe && ppe[0] == '0');

      double pf_ms_emb = 0, pf_ms_ple_wait = 0, pf_ms_p1_h2d = 0, pf_ms_p1_attn = 0, pf_ms_p1_d2h = 0;
      double pf_ms_p2_wall = 0, pf_ms_p2_b70 = 0, pf_ms_p2_metal_gpu = 0, pf_ms_p2_amx = 0, pf_ms_p2_nvme = 0, pf_ms_mtp = 0, pf_ms_l47 = 0;

      // 0. Deduplicated unique-token NVMe read + on-GPU BF16 embedding expand (cuts USB emb upload 5-15x & saves 190 MiB RAM!)
      double te0 = now_ms();
      if (pf_host_ple_f16.size()  < (size_t)T * H_DIM)        pf_host_ple_f16.resize((size_t)T * H_DIM);
      if (pf_ple_s012.size()      < (size_t)T)                pf_ple_s012.resize((size_t)T);
      auto &host_ple_f16  = pf_host_ple_f16;
      auto &ple_s012      = pf_ple_s012;
      std::vector<int> uniq_toks;
      uniq_toks.reserve((size_t)T);
      for (int t = 0; t < T; ++t) {
        int tok = token_ids[g0 + t];
        uniq_toks.push_back(tok);
        int64_t s1 = (ple.tok_hist[1] == EOS_ID) ? EOS_ID : ple.tok_hist[1];
        int64_t s2 = (ple.tok_hist[1] == EOS_ID || ple.tok_hist[0] == EOS_ID) ? EOS_ID : ple.tok_hist[0];
        ple_s012[t] = {(int64_t)tok, s1, s2};
        ple.tok_hist[0] = ple.tok_hist[1];
        ple.tok_hist[1] = (int64_t)tok;
      }
      std::sort(uniq_toks.begin(), uniq_toks.end());
      uniq_toks.erase(std::unique(uniq_toks.begin(), uniq_toks.end()), uniq_toks.end());
      const int U = (int)uniq_toks.size();
      std::vector<int32_t> tok_uidx((size_t)T);
      {
        const int *tids = token_ids + g0;
        const int *ut_p = uniq_toks.data();
        for (int t = 0; t < T; ++t) {
          tok_uidx[t] = (int32_t)(std::lower_bound(ut_p, ut_p + U, tids[t]) - ut_p);
        }
      }
      std::vector<uint8_t> uniq_emb((size_t)U * H_DIM * 2ULL);
      {
        int nthr = std::min(8, std::max(1, U / 32));
        std::atomic<int> next_u{0};
        std::vector<std::thread> ths;
        for (int ti = 0; ti < nthr; ++ti) {
          ths.emplace_back([&]() {
            for (;;) {
              int u0 = next_u.fetch_add(32);
              if (u0 >= U) break;
              int u1 = std::min(U, u0 + 32);
              for (int u = u0; u < u1; ++u) {
                read_file_exact(shard_fds[emb_loc.shard],
                                uniq_emb.data() + (size_t)u * H_DIM * 2ULL,
                                H_DIM * 2ULL, emb_loc.offset + (uint64_t)uniq_toks[u] * H_DIM * 2ULL);
              }
            }
          });
        }
        for (auto &th : ths) th.join();
      }
      std::thread ple_thr([&]() {
        ple.lookup_ngram_f16_batch(ple_s012.data(), T, host_ple_f16.data());
      });
      auto upload_and_gather_emb = [&](uint64_t emb_out_va, uint64_t streams_out_va) -> int {
        const size_t u_bytes = (size_t)U * H_DIM * 2ULL;
        if (k_pf_gather_emb && u_bytes <= (160ULL << 20)) {
          const uint64_t u_va   = W;
          const uint64_t idx_va = W + (164ULL << 20);
          if (b70_h2d_fast_nowait(b70, u_va,   uniq_emb.data(), u_bytes) != 0) return -1;
          if (b70_h2d_fast_nowait(b70, idx_va, tok_uidx.data(), (size_t)T * 4ULL) != 0) return -1;
          b70_batch_begin(b70);
          for (int t0 = 0; t0 < T; t0 += 4096) {
            int C = std::min(4096, T - t0);
            uint64_t e_dst = emb_out_va     ? (emb_out_va     + (uint64_t)t0 * H_DIM * 2ULL)  : 0ULL;
            uint64_t s_dst = streams_out_va ? (streams_out_va + (uint64_t)t0 * HC_DIM * 4ULL) : 0ULL;
            uint64_t a_ge[5] = {u_va, idx_va + (uint64_t)t0 * 4ULL, e_dst, s_dst, (uint64_t)C};
            b70_batch_dispatch(b70, k_pf_gather_emb, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, a_ge, 5, (t0 + C >= T) ? 1 : 0);
          }
          if (b70_batch_submit_async(b70) != 0) return -1;
          if (b70_batch_wait(b70, 20.0) < 0) return -1;
          return 0;
        }
        // Fallback when U > 32,768 or gather kernel disabled (zero 190 MiB persistent host buffer!)
        std::vector<uint8_t> chunk_emb((size_t)pf_c * H_DIM * 2ULL);
        for (int c0 = 0; c0 < T; c0 += pf_c) {
          int C = std::min(pf_c, T - c0);
          for (int i = 0; i < C; ++i) {
            memcpy(chunk_emb.data() + (size_t)i * H_DIM * 2ULL,
                   uniq_emb.data() + (size_t)tok_uidx[c0 + i] * H_DIM * 2ULL, H_DIM * 2ULL);
          }
          uint64_t dst_e = (emb_out_va ? emb_out_va : b_pf_x_mlp.va) + (uint64_t)c0 * H_DIM * 2ULL;
          if (b70_h2d_fast_nowait(b70, dst_e, chunk_emb.data(), (size_t)C * H_DIM * 2ULL) != 0) return -1;
          if (streams_out_va) {
            b70_batch_begin(b70);
            uint64_t a_in[3] = {dst_e, streams_out_va + (uint64_t)c0 * HC_DIM * 4ULL, (uint64_t)C};
            b70_batch_dispatch(b70, k_pf_init_vram, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, a_in, 3, 0);
            if (b70_batch_submit_async(b70) != 0) return -1;
          }
        }
        if (b70_batch_wait(b70, 20.0) < 0) return -1;
        return 0;
      };
      if (upload_and_gather_emb(0ULL, b_pf_streams.va) != 0) {
        if (ple_thr.joinable()) ple_thr.join(); return -1;
      }
      pf_ms_emb = now_ms() - te0;
      stats.ms_ple += pf_ms_emb;

      if (pf_host_x_q8.size()      < (size_t)T * xport_stride) pf_host_x_q8.resize((size_t)T * xport_stride);
      if (pf_host_y_cold_q8.size() < (size_t)T * xport_stride) pf_host_y_cold_q8.resize((size_t)T * xport_stride);
      if (pf_host_topk.size()      < (size_t)T * 64ULL)        pf_host_topk.resize((size_t)T * 64ULL);
      if (pf_d2h_pack_buf.size()   < (size_t)pf_c * xport_stride + 64ULL + (size_t)pf_c * 64ULL)
        pf_d2h_pack_buf.resize((size_t)pf_c * xport_stride + 64ULL + (size_t)pf_c * 64ULL);
      auto &host_x_q8      = pf_host_x_q8;
      auto &host_y_cold_q8 = pf_host_y_cold_q8;
      auto &host_topk      = pf_host_topk;
      auto &d2h_pack_buf   = pf_d2h_pack_buf;

      struct SliceCold {
        std::vector<std::vector<std::pair<uint32_t, float>>> ram_by_e;
        std::vector<std::vector<std::pair<uint32_t, float>>> nvme_by_e;
        int n_ram_pairs = 0, n_nvme_pairs = 0;
        SliceCold() : ram_by_e(N_EXPERT), nvme_by_e(N_EXPERT) {}
        void clear() {
          for (int e = 0; e < N_EXPERT; ++e) { ram_by_e[e].clear(); nvme_by_e[e].clear(); }
          n_ram_pairs = 0; n_nvme_pairs = 0;
        }
      };

      // Helper A: Phase 1 on B70 for token slice [s_off .. s_off + s_len - 1]
      // Lever 10E Full-Duplex Zero-Bubble USB H2D+D2H Pipeline:
      //   - Packs y_cold[ci+1] + BB[ci+1] + IND[ci+1] (<= 512 KiB) into 2-bank SRAM H2D WHILE compute(ci) runs!
      //   - Submits d2h_rec(ci) + compute(ci+1) in ONE control batch BEFORE u_bulk(0x81), so B70 runs compute(ci+1)
      //     IN PARALLEL WITH USB Bulk IN (0x81), hiding 100% of H2D and 100% of D2H!
      const char *fde = getenv("B70_PF_FULLDUP");
      const bool allow_fulldup = use_x4 && use_ovl_h2d && !subprof && (pf_c <= 320) && !(fde && fde[0] == '0');
      auto run_phase1_slice = [&](int l, int s_off, int s_len, bool prev_has_cold) -> int {
        const LayerVA &L = layers[l];
        const bool whole_l = is_whole[l];
        const bool need_h2d_cold = (l > 0 && prev_has_cold);
        const bool use_fulldup = allow_fulldup && (l != 1) && (s_len > 0);

        auto emit_phase1_chunk = [&](int c0, int C, uint64_t io_in_va, uint64_t io_out_va, double &t_sp) {
          const int Cp = ((C + 15) / 16) * 16;
          uint64_t str_c  = b_pf_streams.va   + (uint64_t)c0 * HC_DIM * 4ULL;
          uint64_t yhot_c = b_pf_y_hot.va     + (uint64_t)c0 * H_DIM * 4ULL;
          uint64_t xmlp_c = b_pf_x_mlp.va     + (uint64_t)c0 * H_DIM * 2ULL;
          uint64_t p4m_c  = b_pf_post4_mlp.va + (uint64_t)c0 * 16ULL;
          uint64_t shg_c  = b_pf_sh_gate.va   + (uint64_t)c0 * 4ULL;

          auto sp_mark = [&](const char *label) {
            if (!subprof || (l != 0 && l != 3) || !(c0 == 0 || (l == 3 && c0 == 2560))) return;
            b70_batch_submit(b70, 30.0);
            double now = now_ms();
            fprintf(stderr, "  [SUBPROF L%d c0=%d C=%d] %-16s = %6.2f ms\n", l, c0, C, label, now - t_sp);
            t_sp = now;
            b70_batch_begin(b70);
          };

          const bool can_fuse_2d = (k_pf_gr_norm_f16 && k_es_f16_2d32 && k_es_red_silu_f16 && k_es_gr_up_2d32 && C >= 32);
          bool attn_norm_fused = false;
          if (l >= 2 && use_x4 && k_pf_x4_apply_norm && can_fuse_2d) {
            uint64_t a_xan[7] = {yhot_c, io_in_va, str_c, p4m_c, L.attn_hc.hc_norm, w_normed, (uint64_t)(prev_has_cold ? 1 : 0)};
            b70_batch_dispatch(b70, k_pf_x4_apply_norm, HC_M, (uint32_t)C, 1, 32, 1, 1, a_xan, 7, 1);
            attn_norm_fused = true;
            sp_mark("xunpack_norm");
          } else if (l > 0) {
            uint64_t a_ap[5] = {yhot_c, io_in_va, str_c, p4m_c, (uint64_t)(prev_has_cold ? 1 : 0)};
            b70_batch_dispatch(b70, k_xunpack, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, a_ap, 5, 1);
            sp_mark("xunpack_apply");
          }
          if (l == 1) {
            emit_f16_gemm_pf(ple_key_proj, w_ple_in, w_qkv_raw, C, H_DIM, HC_DIM, 0, 0, 1.0f, 0);
            emit_f16_gemm_pf(ple_val_proj, w_ple_in, w_y_sub,   C, H_DIM, H_DIM,  0, 0, 1.0f, 1);
            uint64_t a_pg[8] = {str_c, w_qkv_raw, w_y_sub, ple_norm_key, ple_norm_query, ple_norm_conv, w_qkv_conv, w_part};
            b70_batch_dispatch(b70, k_b_ple_gate, HC_M, (uint32_t)C, 1, 32, 1, 1, a_pg, 8, 1);
            uint64_t a_pc[6] = {w_qkv_conv, w_part, b_ple_conv_state.va, ple_conv_w, str_c, (uint64_t)C};
            b70_batch_dispatch(b70, k_b_ple_conv, HC_DIM / 32, 1, 1, 32, 1, 1, a_pc, 6, 1);
          }

          // Attention / GDN block
          emit_gr_mix_pf(str_c, L.attn_hc, w_post4, w_x_sub, C, 1, attn_norm_fused);
          sp_mark("gr_attn");
          if (!L.is_qsa) {
            if (!subprof && k_es_dpas_k6_m64 && C >= 64) {
              int Cp64 = ((C + 63) / 64) * 64;
              int Pq = (Cp64 >= 256) ? 1 : ((Cp64 >= 128) ? 2 : 4);
              B70Kernel *k64 = k_es_f16_2d64 ? k_es_f16_2d64 : k_es_f16_gemm64;
              int Pab = k64 ? 8 : 1;
              emit_exl3_pf_had(w_x_sub, L.gdn_qkv, w_xh0, C, Cp64, 0);
              emit_exl3_pf_had(w_x_sub, L.gdn_z,   w_xh1, C, Cp64, 1);
              emit_exl3_pf_dpas(w_xh0, L.gdn_qkv, w_qkv_conv, C, Cp64, Pq, 0, 1, 0);
              emit_exl3_pf_dpas(w_xh1, L.gdn_z,   w_part,     C, Cp64, Pq, 0, 1, 0);
              if (Pab > 1) {
                uint32_t nt = 3u, mb = (uint32_t)((C + 63) / 64);
                uint32_t tot = nt * mb * (uint32_t)Pab;
                uint32_t lx  = (tot % 4u == 0u) ? 4u : 1u;
                if (k64 == k_es_f16_2d64) {
                  uint64_t aa[9] = {L.gdn_a, w_x_sub, w_part + (16ULL << 20), (uint64_t)C, H_DIM, 48ULL, 0ULL, f32_u64(1.0f), (uint64_t)Pab};
                  uint64_t ab[9] = {L.gdn_b, w_x_sub, w_part + (18ULL << 20), (uint64_t)C, H_DIM, 48ULL, 0ULL, f32_u64(1.0f), (uint64_t)Pab};
                  b70_batch_dispatch(b70, k64, tot / lx, 1, 1, lx, 1, 1, aa, 9, 0);
                  b70_batch_dispatch(b70, k64, tot / lx, 1, 1, lx, 1, 1, ab, 9, 1);
                } else {
                  uint64_t aa[10] = {L.gdn_a, w_x_sub, w_part + (16ULL << 20), (uint64_t)C, H_DIM, 48ULL, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Pab};
                  uint64_t ab[10] = {L.gdn_b, w_x_sub, w_part + (18ULL << 20), (uint64_t)C, H_DIM, 48ULL, 0ULL, 0ULL, f32_u64(1.0f), (uint64_t)Pab};
                  b70_batch_dispatch(b70, k64, tot / lx, 1, 1, lx, 1, 1, aa, 10, 0);
                  b70_batch_dispatch(b70, k64, tot / lx, 1, 1, lx, 1, 1, ab, 10, 1);
                }
              } else {
                emit_f16_gemm_pf(L.gdn_a, w_x_sub, w_a48, C, H_DIM, 48, 0, 0, 1.0f, 0);
                emit_f16_gemm_pf(L.gdn_b, w_x_sub, w_b48, C, H_DIM, 48, 0, 0, 1.0f, 1);
              }
              emit_exl3_pf_red(w_qkv_conv, L.gdn_qkv, w_qkv_raw, C, Pq, 0);
              emit_exl3_pf_red(w_part,     L.gdn_z,   w_z_raw,   C, Pq, (Pab > 1) ? 0 : 1);
              if (Pab > 1) {
                uint32_t rtot = (uint32_t)(C * 3);
                uint32_t rlx  = (rtot % 4u == 0u) ? 4u : 1u;
                uint64_t ara[7] = {w_part + (16ULL << 20), w_a48, (uint64_t)C, 48ULL, (uint64_t)Pab, 0ULL, f32_u64(1.0f)};
                uint64_t arb[7] = {w_part + (18ULL << 20), w_b48, (uint64_t)C, 48ULL, (uint64_t)Pab, 0ULL, f32_u64(1.0f)};
                b70_batch_dispatch(b70, k_es_red_act16, rtot / rlx, 1, 1, rlx, 1, 1, ara, 7, 0);
                b70_batch_dispatch(b70, k_es_red_act16, rtot / rlx, 1, 1, rlx, 1, 1, arb, 7, 1);
              }
            } else {
              emit_exl3_pf(w_x_sub, L.gdn_qkv, w_qkv_raw, C, Cp, 0, 1);
              sp_mark("gdn_qkv");
              emit_exl3_pf(w_x_sub, L.gdn_z,   w_z_raw,   C, Cp, 0, 1);
              sp_mark("gdn_z");
              int Pab = (k_es_f16_gemm64 && C >= 64) ? 8 : 1;
              emit_f16_gemm_pf(L.gdn_a, w_x_sub, w_a48, C, H_DIM, 48, 0, 0, 1.0f, 1, Pab, w_part);
              emit_f16_gemm_pf(L.gdn_b, w_x_sub, w_b48, C, H_DIM, 48, 0, 0, 1.0f, 1, Pab, w_part + (2ULL << 20));
              sp_mark("gdn_ab");
            }
            if (k_pf_gdn_conv && k_pf_gdn_conv_save && C >= 16) {
              uint64_t a_cv[5] = {w_qkv_raw, L.gdn_conv_state, L.gdn_conv, w_qkv_conv, (uint64_t)C};
              b70_batch_dispatch(b70, k_pf_gdn_conv, 10240 / 32, (uint32_t)((C + 15) / 16), 1, 32, 1, 1, a_cv, 5, 0);
              uint64_t a_cs[3] = {w_qkv_raw, L.gdn_conv_state, (uint64_t)C};
              b70_batch_dispatch(b70, k_pf_gdn_conv_save, 10240 / 32, 1, 1, 32, 1, 1, a_cs, 3, 1);
            } else {
              uint64_t a_cv[5] = {w_qkv_raw, L.gdn_conv_state, L.gdn_conv, w_qkv_conv, (uint64_t)C};
              b70_batch_dispatch(b70, k_b_gdn_conv, 10240 / 32, 1, 1, 32, 1, 1, a_cv, 5, 1);
            }
            sp_mark("gdn_conv");
            if (k_es_gdn_delta_pf4f && k_pf_gdn_pre_norm) {
              uint64_t a_pn[5] = {w_qkv_conv, w_b48, w_a48, L.gdn_dtbias, L.gdn_alog};
              b70_batch_dispatch(b70, k_pf_gdn_pre_norm, 34, (uint32_t)C, 1, 32, 1, 1, a_pn, 5, 1);
              uint64_t a_g4[6] = {w_qkv_conv, w_b48, w_a48, L.gdn_S, w_qkv_raw, (uint64_t)C};
              b70_batch_dispatch(b70, k_es_gdn_delta_pf4f, (48u * 32u) / 8u, 1, 1, 8, 1, 1, a_g4, 6, 1);
            } else if (k_es_gdn_delta_pf8 && k_pf_gdn_pre_norm) {
              uint64_t a_pn[5] = {w_qkv_conv, w_b48, w_a48, L.gdn_dtbias, L.gdn_alog};
              b70_batch_dispatch(b70, k_pf_gdn_pre_norm, 34, (uint32_t)C, 1, 32, 1, 1, a_pn, 5, 1);
              uint64_t a_g8[6] = {w_qkv_conv, w_b48, w_a48, L.gdn_S, w_qkv_raw, (uint64_t)C};
              b70_batch_dispatch(b70, k_es_gdn_delta_pf8, (48u * 16u) / 8u, 1, 1, 8, 1, 1, a_g8, 6, 1);
            } else {
              uint64_t a_gf[8] = {w_qkv_conv, w_b48, w_a48, L.gdn_dtbias, L.gdn_alog, L.gdn_S, w_qkv_raw, (uint64_t)C};
              if (k_es_gdn_delta_pf) {
                b70_batch_dispatch(b70, k_es_gdn_delta_pf, (48u * 32u) / 8u, 1, 1, 8, 1, 1, a_gf, 8, 1);
              } else {
                b70_batch_dispatch(b70, k_b_gdn_fast, 48, 4, 1, 32, 1, 1, a_gf, 8, 1);
              }
            }
            sp_mark("gdn_delta");
            uint64_t a_gn[4] = {w_qkv_raw, w_z_raw, L.gdn_norm, w_out16};
            b70_batch_dispatch(b70, k_b_gdn_norm, 48, (uint32_t)C, 1, 32, 1, 1, a_gn, 4, 1);
            sp_mark("gdn_norm");
            emit_exl3_pf(w_out16, L.gdn_out, w_y_sub, C, Cp, 0, 1);
            sp_mark("gdn_out");
          } else {
            bool use_idx = (L.idx_k_raw != 0ULL);
            if (!subprof && k_es_dpas_k6_m64 && C >= 64) {
              int Cp64 = ((C + 63) / 64) * 64;
              int Pq  = (Cp64 >= 256) ? 1 : ((Cp64 >= 128) ? 2 : 4);
              int Pkv = (Cp64 >= 256) ? 2 : 4;
              uint64_t xh_q = w_xh0;
              uint64_t xh_k = w_xh0 + (3ULL << 20);
              uint64_t xh_v = w_xh1;
              uint64_t xh_i = w_xh1 + (3ULL << 20);
              emit_exl3_pf_had(w_x_sub, L.qsa_q, xh_q, C, Cp64, 0);
              emit_exl3_pf_had(w_x_sub, L.qsa_k, xh_k, C, Cp64, 0);
              emit_exl3_pf_had(w_x_sub, L.qsa_v, xh_v, C, Cp64, use_idx ? 0 : 1);
              if (use_idx) emit_exl3_pf_had(w_x_sub, L.qsa_idx_qk, xh_i, C, Cp64, 1);

              emit_exl3_pf_dpas(xh_q, L.qsa_q, w_part,                 C, Cp64, Pq,  0, 1, 0);
              emit_exl3_pf_dpas(xh_k, L.qsa_k, w_z_raw,                C, Cp64, Pkv, 0, 1, 0);
              emit_exl3_pf_dpas(xh_v, L.qsa_v, w_z_raw + (4ULL << 20), C, Cp64, Pkv, 0, 1, use_idx ? 0 : 1);
              if (use_idx) emit_exl3_pf_dpas(xh_i, L.qsa_idx_qk, w_z_raw + (8ULL << 20), C, Cp64, Pkv, 1, 1, 1);

              emit_exl3_pf_red(w_part,                 L.qsa_q, w_qkv_raw, C, Pq,  0);
              emit_exl3_pf_red(w_z_raw,                L.qsa_k, w_a48,     C, Pkv, 0);
              emit_exl3_pf_red(w_z_raw + (4ULL << 20), L.qsa_v, w_b48,     C, Pkv, use_idx ? 0 : 1);
              if (use_idx) emit_exl3_pf_red(w_z_raw + (8ULL << 20), L.qsa_idx_qk, w_idx_qk, C, Pkv, 1);
            } else {
              emit_exl3_pf(w_x_sub, L.qsa_q, w_qkv_raw, C, Cp, 0, 1);
              sp_mark("qsa_q");
              emit_exl3_pf(w_x_sub, L.qsa_k, w_a48,     C, Cp, 0, 1);
              emit_exl3_pf(w_x_sub, L.qsa_v, w_b48,     C, Cp, 0, 1);
              if (use_idx) emit_exl3_pf(w_x_sub, L.qsa_idx_qk, w_idx_qk, C, Cp, 1, 1);
              sp_mark("qsa_kv_idx");
            }

            uint64_t q_rot_va = w_qkv_conv;
            uint64_t g_rot_va = w_qkv_conv + (12ULL << 20);
            uint64_t a_nr[11] = {w_qkv_raw, w_a48, w_b48, L.qsa_qnorm, L.qsa_knorm,
                                 q_rot_va, g_rot_va, L.kv_k, L.kv_v, w_pos_zero, (uint64_t)(base_pos + c0)};
            b70_batch_dispatch(b70, k_b_qsa_nr_q8, 26, (uint32_t)C, 1, 32, 1, 1, a_nr, 11, use_idx ? 0 : 1);
            if (use_idx) {
              uint64_t a_iqk[7] = {w_idx_qk, L.qsa_idx_qln, L.qsa_idx_kln, w_idx_q, L.idx_k_raw, w_pos_zero, (uint64_t)(base_pos + c0)};
              b70_batch_dispatch(b70, k_b_idx_qk_ring, 5, (uint32_t)C, 1, 32, 1, 1, a_iqk, 7, 1);
              uint32_t nb_pool = (uint32_t)((C + 7) / 4);
              uint64_t a_ip[6] = {L.idx_k_raw, L.qsa_idx_kln, L.idx_k_pool, w_pos_zero, (uint64_t)(base_pos + c0), (uint64_t)C};
              b70_batch_dispatch(b70, k_b_idx_pool_ring, nb_pool, 1, 1, 32, 1, 1, a_ip, 6, 1);
            }
            sp_mark("qsa_nr_pool");
            int max_blk = max_ctx / 4;
            const bool use_idx_f16 = (k_es_idx_score8h4_f16 != nullptr && k_b_idx_top512_f16 != nullptr);
            const int q_step = use_idx_f16 ? 320 : 128;
            for (int q_off = 0; q_off < C; q_off += q_step) {
              int ms = std::min(q_step, C - q_off);
              int p_start = base_pos + c0 + q_off;
              bool need_sp = use_idx && ((p_start + ms - 1) / 4 > 512);
              if (need_sp) {
                if (use_idx_f16) {
                  int n_blk_max = (p_start + ms - 1) / 4;
                  uint32_t tot_is = (uint32_t)(((n_blk_max + 15) / 16) * ((ms + 7) / 8));
                  uint32_t lx_is  = (tot_is % 4u == 0u) ? 4u : 1u;
                  uint64_t a_is[7] = {w_idx_q, L.idx_k_pool, w_idx_sc, (uint64_t)ms, (uint64_t)q_off, (uint64_t)n_blk_max, (uint64_t)max_blk};
                  b70_batch_dispatch(b70, k_es_idx_score8h4_f16, tot_is / lx_is, 1, 1, lx_is, 1, 1, a_is, 7, 1);
                  uint64_t a_it[5] = {w_idx_sc, w_idx_sel, w_pos_zero, (uint64_t)p_start, (uint64_t)max_blk};
                  b70_batch_dispatch(b70, k_b_idx_top512_f16, (uint32_t)ms, 1, 1, 32, 1, 1, a_it, 5, 1);
                } else {
                  if (k_es_idx_score8h4) {
                    int n_blk_max = (p_start + ms - 1) / 4;
                    uint32_t tot_is = (uint32_t)(((n_blk_max + 15) / 16) * ((ms + 7) / 8));
                    uint32_t lx_is  = (tot_is % 4u == 0u) ? 4u : 1u;
                    uint64_t a_is[7] = {w_idx_q, L.idx_k_pool, w_idx_sc, (uint64_t)ms, (uint64_t)q_off, (uint64_t)n_blk_max, (uint64_t)max_blk};
                    b70_batch_dispatch(b70, k_es_idx_score8h4, tot_is / lx_is, 1, 1, lx_is, 1, 1, a_is, 7, 1);
                  } else if (k_es_idx_score16) {
                    int n_blk_max = (p_start + ms - 1) / 4;
                    uint32_t tot_is = (uint32_t)(((n_blk_max + 15) / 16) * ((ms + 15) / 16));
                    uint32_t lx_is  = (tot_is % 4u == 0u) ? 4u : 1u;
                    uint64_t a_is[7] = {w_idx_q, L.idx_k_pool, w_idx_sc, (uint64_t)ms, (uint64_t)q_off, (uint64_t)n_blk_max, (uint64_t)max_blk};
                    b70_batch_dispatch(b70, k_es_idx_score16, tot_is / lx_is, 1, 1, lx_is, 1, 1, a_is, 7, 1);
                  } else {
                    uint64_t a_is[7] = {w_idx_q, L.idx_k_pool, w_idx_sc, w_pos_zero, (uint64_t)p_start, (uint64_t)q_off, (uint64_t)max_blk};
                    b70_batch_dispatch(b70, k_b_idx_score_off, 64u, (uint32_t)ms, 1, 32, 1, 1, a_is, 7, 1);
                  }
                  uint64_t a_it[5] = {w_idx_sc, w_idx_sel, w_pos_zero, (uint64_t)p_start, (uint64_t)max_blk};
                  b70_batch_dispatch(b70, k_b_idx_top512_fast, (uint32_t)ms, 1, 1, 32, 1, 1, a_it, 5, 1);
                }
              }
              if (k_es_qsa_dpas_g4) {
                uint32_t tot_q4 = (uint32_t)(6 * ms);
                uint32_t lx_q4  = (tot_q4 % 4u == 0u) ? 4u : 1u;
                uint64_t a_at4[11] = {q_rot_va, g_rot_va, L.kv_k, L.kv_v, need_sp ? w_idx_sel : 0ULL,
                                      w_out16, w_pos_zero, (uint64_t)p_start, (uint64_t)q_off,
                                      (uint64_t)(use_idx ? 1 : 0), (uint64_t)ms};
                b70_batch_dispatch(b70, k_es_qsa_dpas_g4, tot_q4 / lx_q4, 1, 1, lx_q4, 1, 1, a_at4, 11, 1);
              } else if (k_es_qsa_dpas_g2) {
                uint32_t tot_q2 = (uint32_t)(12 * ms);
                uint32_t lx_q2  = (tot_q2 % 4u == 0u) ? 4u : 1u;
                uint64_t a_at2[11] = {q_rot_va, g_rot_va, L.kv_k, L.kv_v, need_sp ? w_idx_sel : 0ULL,
                                      w_out16, w_pos_zero, (uint64_t)p_start, (uint64_t)q_off,
                                      (uint64_t)(use_idx ? 1 : 0), (uint64_t)ms};
                b70_batch_dispatch(b70, k_es_qsa_dpas_g2, tot_q2 / lx_q2, 1, 1, lx_q2, 1, 1, a_at2, 11, 1);
              } else if (k_es_qsa_gqa12) {
                uint64_t a_at12[11] = {q_rot_va, g_rot_va, L.kv_k, L.kv_v, need_sp ? w_idx_sel : 0ULL,
                                       w_out16, w_pos_zero, (uint64_t)p_start, (uint64_t)q_off,
                                       (uint64_t)(use_idx ? 1 : 0), (uint64_t)ms};
                b70_batch_dispatch(b70, k_es_qsa_gqa12, (uint32_t)(2 * ms), 1, 1, 8, 1, 1, a_at12, 11, 1);
              } else {
                uint64_t a_at[10] = {q_rot_va, g_rot_va, L.kv_k, L.kv_v, need_sp ? w_idx_sel : 0ULL,
                                     w_out16, w_pos_zero, (uint64_t)p_start, (uint64_t)q_off, (uint64_t)(use_idx ? 1 : 0)};
                if (k_b_qsa_gqa4_dp4a_v2) {
                  b70_batch_dispatch(b70, k_b_qsa_gqa4_dp4a_v2, 6, (uint32_t)ms, 1, 32, 1, 1, a_at, 10, 1);
                } else if (k_b_qsa_gqa4_dp4a) {
                  b70_batch_dispatch(b70, k_b_qsa_gqa4_dp4a, 6, (uint32_t)ms, 1, 32, 1, 1, a_at, 10, 1);
                } else if (k_b_qsa_attn_q8_gqa2) {
                  b70_batch_dispatch(b70, k_b_qsa_attn_q8_gqa2, 12, (uint32_t)ms, 1, 32, 1, 1, a_at, 10, 1);
                } else {
                  b70_batch_dispatch(b70, k_b_qsa_attn_q8, 24, (uint32_t)ms, 1, 32, 1, 1, a_at, 10, 1);
                }
              }
            }
            sp_mark("qsa_attn");
            emit_exl3_pf(w_out16, L.qsa_o, w_y_sub, C, Cp, 0, 1);
            sp_mark("qsa_o");
          }

          // Residual apply + MLP GR mix (fused when 2D VNNI path active -> saves 26 MB VRAM round-trip + flush!)
          if (k_pf_gr_apply_norm && can_fuse_2d) {
            uint64_t a_gan[5] = {str_c, w_y_sub, w_post4, L.mlp_hc.hc_norm, w_normed};
            b70_batch_dispatch(b70, k_pf_gr_apply_norm, HC_M, (uint32_t)C, 1, 32, 1, 1, a_gan, 5, 1);
            emit_gr_mix_pf(str_c, L.mlp_hc, p4m_c, xmlp_c, C, 1, true);
          } else {
            uint64_t a_gra[3] = {str_c, w_y_sub, w_post4};
            b70_batch_dispatch(b70, k_b_gr_apply, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, a_gra, 3, 1);
            emit_gr_mix_pf(str_c, L.mlp_hc, p4m_c, xmlp_c, C, 1, false);
          }
          sp_mark("gr_mlp");

          int Prt = ((k_es_f16_2d32 || k_es_f16_gemm32) && C >= 32) ? 4 : 1;
          emit_f16_gemm_pf(L.router, xmlp_c, w_router, C, H_DIM, N_EXPERT, 0, 0, 1.0f, 0, Prt);
          {
            int mg4 = (C + 3) / 4;
            uint64_t a_sg[7] = {L.shared_gate, xmlp_c, shg_c, H_DIM, 1ULL, f32_u64(1.0f), (uint64_t)C};
            b70_batch_dispatch(b70, k_b_gemm_f16_b4, 1, (uint32_t)mg4, 1, 32, 1, 1, a_sg, 7, 1);
          }
          size_t x8_bytes = whole_l ? 0ULL : ((size_t)C * xport_stride);
          size_t tk_off   = whole_l ? 0ULL : ((x8_bytes + 63ULL) & ~63ULL);
          uint64_t a_rp[2] = {w_router, io_out_va + tk_off};
          b70_batch_dispatch(b70, k_pf_router_pk, (uint32_t)C, 1, 1, 32, 1, 1, a_rp, 2, 0);
          if (!whole_l) {
            uint64_t a_xp[2] = {xmlp_c, io_out_va};
            b70_batch_dispatch(b70, k_xpack, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, a_xp, 2, 0);
          }
          sp_mark("router_xpack");

          if (k_es_dpas_k6_m64 && C >= 64) {
            int Cp64 = ((C + 63) / 64) * 64;
            int Pgu  = (Cp64 >= 256) ? 2 : 4;
            int Psh  = (Cp64 >= 256) ? 1 : ((Cp64 >= 128) ? 2 : 4);
            emit_exl3_pf_had(xmlp_c, L.sh_gate, w_xh0, C, Cp64, 0);
            emit_exl3_pf_had(xmlp_c, L.sh_up,   w_xh1, C, Cp64, 1);
            emit_exl3_pf_dpas(w_xh0, L.sh_gate, w_part,                 C, Cp64, Pgu, 0, 1, 0);
            emit_exl3_pf_dpas(w_xh1, L.sh_up,   w_part + (6ULL << 20),  C, Cp64, Pgu, 0, 1, 1);
            emit_exl3_pf_red(w_part,                 L.sh_gate, w_sh_g, C, Pgu, 0);
            emit_exl3_pf_red(w_part + (6ULL << 20),  L.sh_up,   w_sh_u, C, Pgu, 1);
            uint64_t a_ssw[6] = {w_sh_g, w_sh_u, L.sh_down.suh, w_xh0, (uint64_t)C, (uint64_t)Cp64};
            b70_batch_dispatch(b70, k_b_sh_sw, FF_DIM / 128, (uint32_t)Cp64, 1, 32, 1, 1, a_ssw, 6, 1);
            emit_exl3_pf_dpas(w_xh0, L.sh_down, w_part, C, Cp64, Psh, 0, 1, 1);
            emit_exl3_pf_red(w_part, L.sh_down, w_sh_y, C, Psh, 1);
            uint64_t ai[3] = {w_sh_y, shg_c, yhot_c};
            b70_batch_dispatch(b70, k_pf_sh_init_y, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, ai, 3, 0);
          } else {
            emit_exl3_pf(xmlp_c, L.sh_gate, w_sh_g, C, Cp, 0, 1);
            emit_exl3_pf(xmlp_c, L.sh_up,   w_sh_u, C, Cp, 0, 1);
            uint64_t a_ssw[6] = {w_sh_g, w_sh_u, L.sh_down.suh, w_xh0, (uint64_t)C, (uint64_t)Cp};
            b70_batch_dispatch(b70, k_b_sh_sw, FF_DIM / 128, (uint32_t)Cp, 1, 32, 1, 1, a_ssw, 6, 1);
            int Psh = (Cp >= 256) ? 1 : ((Cp >= 128) ? 2 : 4);
            emit_exl3_pf_dpas(w_xh0, L.sh_down, w_part, C, Cp, Psh, 0, 0, 1);
            emit_exl3_pf_red(w_part, L.sh_down, w_sh_y, C, Psh, 1);
            uint64_t ai[3] = {w_sh_y, shg_c, yhot_c};
            b70_batch_dispatch(b70, k_pf_sh_init_y, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, ai, 3, 0);
          }
        };

        if (use_fulldup) {
          const int n_chunks = (s_len + pf_c - 1) / pf_c;
          auto stage_chunk = [&](int ci, uint64_t &bb_out, int &sl_out) -> int {
            int c_rel = ci * pf_c;
            int c0 = s_off + c_rel;
            int C  = std::min(pf_c, s_len - c_rel);
            int buf = ci & 1;
            b70_batch_begin(b70);
            uint64_t io_in_va = 0ULL;
            if (need_h2d_cold) {
              io_in_va = b70_batch_reserve_ind(b70, host_y_cold_q8.data() + (size_t)c0 * xport_stride, (size_t)C * xport_stride);
              if (io_in_va == 0ULL) return -1;
            }
            double t_sp_dummy = 0.0;
            emit_phase1_chunk(c0, C, io_in_va, w_io_out[buf], t_sp_dummy);
            bb_out = b70_batch_stage_async(b70, &sl_out);
            return (bb_out != 0ULL) ? 0 : -1;
          };

          double ta_slice0 = now_ms();
          uint64_t cur_bb = 0ULL; int cur_sl = -1;
          {
            double th0 = now_ms();
            if (stage_chunk(0, cur_bb, cur_sl) != 0) {
              fprintf(stderr, "PF Phase1 fulldup stage0 failed at L%d\n", l); return -1;
            }
            if (b70_submit_bb_va_async(b70, cur_bb, cur_sl) != 0) return -1;
            double dh = now_ms() - th0;
            pf_ms_p1_h2d += dh; stats.ms_usb += dh;
          }
          for (int ci = 0; ci < n_chunks; ++ci) {
            int c_rel = ci * pf_c;
            int c0 = s_off + c_rel;
            int C  = std::min(pf_c, s_len - c_rel);
            int buf = ci & 1;
            size_t x8_bytes = whole_l ? 0ULL : ((size_t)C * xport_stride);
            size_t tk_off   = whole_l ? 0ULL : ((x8_bytes + 63ULL) & ~63ULL);
            size_t tk_bytes = (size_t)C * 64ULL;

            uint64_t next_bb = 0ULL; int next_sl = -1;
            if (ci + 1 < n_chunks) {
              double th0 = now_ms();
              if (stage_chunk(ci + 1, next_bb, next_sl) != 0) {
                fprintf(stderr, "PF Phase1 fulldup stage failed at L%d ci=%d\n", l, ci + 1); return -1;
              }
              double dh = now_ms() - th0;
              pf_ms_p1_h2d += dh; stats.ms_usb += dh;
            }
            double td0 = now_ms();
            if (whole_l) {
              if (b70_d2h_fast_and_submit_bb(b70, w_io_out[buf], host_topk.data() + (size_t)c0 * 64ULL, tk_bytes, next_bb, next_sl) != 0) {
                fprintf(stderr, "PF Phase1 fulldup whole D2H failed at L%d c0=%d\n", l, c0); return -1;
              }
            } else {
              if (b70_d2h_fast_and_submit_bb(b70, w_io_out[buf], d2h_pack_buf.data(), tk_off + tk_bytes, next_bb, next_sl) != 0) {
                fprintf(stderr, "PF Phase1 fulldup D2H failed at L%d c0=%d\n", l, c0); return -1;
              }
              memcpy(host_x_q8.data() + (size_t)c0 * xport_stride, d2h_pack_buf.data(), x8_bytes);
              memcpy(host_topk.data() + (size_t)c0 * 64ULL,        d2h_pack_buf.data() + tk_off, tk_bytes);
            }
            pf_ms_p1_d2h += now_ms() - td0;
          }
          double da_slice = now_ms() - ta_slice0;
          pf_ms_p1_attn += da_slice; stats.ms_b70_attn += da_slice;
          return 0;
        }

        int chunk_idx = 0;
        if (use_ovl_h2d && need_h2d_cold && s_len > 0) {
          int C0 = std::min(pf_c, s_len);
          double th0 = now_ms();
          if (b70_h2d_fast_nowait(b70, w_io_in[0], host_y_cold_q8.data() + (size_t)s_off * xport_stride, (size_t)C0 * xport_stride) != 0) return -1;
          double dh = now_ms() - th0;
          pf_ms_p1_h2d += dh; stats.ms_usb += dh;
        }

        for (int c_rel = 0; c_rel < s_len; c_rel += pf_c, ++chunk_idx) {
          const int c0 = s_off + c_rel;
          const int C  = std::min(pf_c, s_len - c_rel);
          const int buf = chunk_idx & 1;
          const uint64_t io_in_va  = use_ovl_h2d ? w_io_in[buf]  : w_io_in[0];
          const uint64_t io_out_va = w_io_out[buf];
          size_t x8_bytes = whole_l ? 0ULL : ((size_t)C * xport_stride);
          size_t tk_off   = whole_l ? 0ULL : ((x8_bytes + 63ULL) & ~63ULL);
          size_t tk_bytes = (size_t)C * 64ULL;

          if (!use_ovl_h2d && need_h2d_cold) {
            double th0 = now_ms();
            if (b70_h2d_fast_nowait(b70, io_in_va, host_y_cold_q8.data() + (size_t)c0 * xport_stride, (size_t)C * xport_stride) != 0) return -1;
            double dh = now_ms() - th0;
            pf_ms_p1_h2d += dh; stats.ms_usb += dh;
          }
          if (l == 1) {
            double th0 = now_ms();
            if (b70_h2d_fast_nowait(b70, w_ple_in, host_ple_f16.data() + (size_t)c0 * H_DIM, (size_t)C * H_DIM * 2ULL) != 0) return -1;
            double dh = now_ms() - th0;
            pf_ms_p1_h2d += dh; stats.ms_usb += dh;
          }

          double ta0 = now_ms();
          double t_sp = ta0;
          b70_batch_begin(b70);
          emit_phase1_chunk(c0, C, io_in_va, io_out_va, t_sp);

          if (use_ovl_h2d) {
            if (b70_batch_submit_async(b70) != 0) {
              fprintf(stderr, "PF Phase1 async submit failed at L%d c0=%d\n", l, c0); return -1;
            }
            if (need_h2d_cold && c_rel + pf_c < s_len) {
              int c_nxt = c0 + pf_c;
              int C_nxt = std::min(pf_c, s_len - (c_rel + pf_c));
              double th0 = now_ms();
              if (b70_h2d_fast_nowait(b70, w_io_in[buf ^ 1], host_y_cold_q8.data() + (size_t)c_nxt * xport_stride, (size_t)C_nxt * xport_stride) != 0) return -1;
              double dh = now_ms() - th0;
              pf_ms_p1_h2d += dh; stats.ms_usb += dh;
            }
            double td0 = now_ms();
            if (whole_l) {
              if (b70_d2h_fast(b70, io_out_va, host_topk.data() + (size_t)c0 * 64ULL, tk_bytes) != 0) {
                fprintf(stderr, "PF Phase1 whole D2H failed at L%d c0=%d\n", l, c0); return -1;
              }
            } else {
              if (b70_d2h_fast(b70, io_out_va, d2h_pack_buf.data(), tk_off + tk_bytes) != 0) {
                fprintf(stderr, "PF Phase1 D2H failed at L%d c0=%d\n", l, c0); return -1;
              }
              memcpy(host_x_q8.data() + (size_t)c0 * xport_stride, d2h_pack_buf.data(), x8_bytes);
              memcpy(host_topk.data() + (size_t)c0 * 64ULL,        d2h_pack_buf.data() + tk_off, tk_bytes);
            }
            double da = now_ms() - ta0;
            double dd = now_ms() - td0;
            pf_ms_p1_attn += da; stats.ms_b70_attn += da;
            pf_ms_p1_d2h  += dd;
          } else {
            if (b70_batch_submit(b70, 30.0) < 0) {
              fprintf(stderr, "PF Phase1 timeout at L%d c0=%d\n", l, c0); return -1;
            }
            if (subprof && (l == 0 || l == 3) && c0 == 0) {
              fprintf(stderr, "  [SUBPROF L%d C=%d] %-16s = %6.2f ms\n", l, C, "shared_expert", now_ms() - t_sp);
            }
            double da = now_ms() - ta0;
            pf_ms_p1_attn += da; stats.ms_b70_attn += da;

            double td0 = now_ms();
            if (whole_l) {
              if (b70_d2h_fast(b70, io_out_va, host_topk.data() + (size_t)c0 * 64ULL, tk_bytes) != 0) {
                fprintf(stderr, "PF Phase1 whole D2H failed at L%d c0=%d\n", l, c0); return -1;
              }
            } else {
              if (b70_d2h_fast(b70, io_out_va, d2h_pack_buf.data(), tk_off + tk_bytes) != 0) {
                fprintf(stderr, "PF Phase1 D2H failed at L%d c0=%d\n", l, c0); return -1;
              }
              memcpy(host_x_q8.data() + (size_t)c0 * xport_stride, d2h_pack_buf.data(), x8_bytes);
              memcpy(host_topk.data() + (size_t)c0 * 64ULL,        d2h_pack_buf.data() + tk_off, tk_bytes);
            }
            double dd = now_ms() - td0;
            pf_ms_p1_d2h += dd; stats.ms_usb += dd;
          }
        }
        return 0;
      };

      // Helper B: Partition routed picks for slice [s_off .. s_off + s_len - 1]
      // Note: hot_by_e stores GLOBAL token index `t` (for B70 b_pf_x_mlp/b_pf_y_hot),
      //       sc.ram_by_e / sc.nvme_by_e store SLICE-RELATIVE token index `t - s_off` (for Metal/AMX slice buffers)!
      auto partition_slice = [&](int l, int s_off, int s_len,
                                 std::vector<std::vector<std::pair<uint32_t, float>>> &hot_by_e, int &n_hot_pairs,
                                 SliceCold &sc) {
        for (int e = 0; e < N_EXPERT; ++e) hot_by_e[e].clear();
        n_hot_pairs = 0;
        sc.clear();
        for (int rel = 0; rel < s_len; ++rel) {
          int t = s_off + rel;
          const uint16_t *ei = (const uint16_t *)(host_topk.data() + (size_t)t * 64ULL);
          const float    *ew = (const float    *)(host_topk.data() + (size_t)t * 64ULL + 24ULL);
          for (int k = 0; k < TOPK; ++k) {
            int e = (int)ei[k];
            int gid = l * N_EXPERT + e;
            if (expert_b70_va[gid] != 0ULL) {
              hot_by_e[e].push_back({(uint32_t)t, ew[k]});
              n_hot_pairs++; stats.b70_hits++;
            } else if (lru.contains(gid) >= 0) {
              sc.ram_by_e[e].push_back({(uint32_t)rel, ew[k]});
              sc.n_ram_pairs++; stats.ram_hits++;
            } else {
              sc.nvme_by_e[e].push_back({(uint32_t)rel, ew[k]});
              sc.n_nvme_pairs++; stats.nvme_misses++;
            }
          }
        }
      };

      // Helper C: Run B70 Hot-Expert MoE (MB=64 or MB=16) with async wave pipelining!
      auto run_hot_moe_slice = [&](int l, const std::vector<std::vector<std::pair<uint32_t, float>>> &hot_by_e, int n_hot_pairs) -> int {
        if (n_hot_pairs <= 0) return 0;
        double tb70_0 = now_ms();
        if (use_moe64) {
          constexpr uint32_t PF_MOE_G64 = 64u;
          const uint64_t m64_xh_gu  = W + (0ULL   << 20);
          const uint64_t m64_out_gu = W + (40ULL  << 20);
          const uint64_t m64_xh_d   = W + (60ULL  << 20);
          const uint64_t m64_out_d  = W + (65ULL  << 20);
          const uint64_t m64_meta[2]= {W + (105ULL << 20), W + (106ULL << 20)};
          struct HGrp64 { uint64_t ptr; uint32_t cnt; uint32_t toks[64]; float ws[64]; };
          std::vector<HGrp64> all_grps;
          all_grps.reserve(n_hot_pairs / 32 + N_EXPERT);
          for (int e = 0; e < N_EXPERT; ++e) {
            const auto &vec = hot_by_e[e];
            if (vec.empty()) continue;
            uint64_t eva = expert_b70_va[l * N_EXPERT + e];
            for (size_t idx = 0; idx < vec.size(); idx += 64) {
              HGrp64 g{}; g.ptr = eva;
              g.cnt = (uint32_t)std::min<size_t>(64, vec.size() - idx);
              for (uint32_t k = 0; k < g.cnt; ++k) {
                g.toks[k] = vec[idx + k].first;
                g.ws[k]   = vec[idx + k].second;
              }
              all_grps.push_back(g);
            }
          }
          std::vector<uint8_t> meta_buf(82944, 0);
          std::vector<int32_t> row_slot((size_t)T, -1);
          int widx = 0;
          for (size_t gi0 = 0; gi0 < all_grps.size(); gi0 += (size_t)PF_MOE_G64, ++widx) {
            uint32_t G = (uint32_t)std::min<size_t>((size_t)PF_MOE_G64, all_grps.size() - gi0);
            uint64_t *ptrs    = (uint64_t *)(meta_buf.data() + 0);
            uint32_t *toks    = (uint32_t *)(meta_buf.data() + 512);
            uint32_t *cnt     = (uint32_t *)(meta_buf.data() + 16896);
            uint32_t *touched = (uint32_t *)(meta_buf.data() + 17152);
            uint32_t *tptr    = (uint32_t *)(meta_buf.data() + 33536);
            uint32_t *cp_gt   = (uint32_t *)(meta_buf.data() + 49984);
            float    *cp_w    = (float    *)(meta_buf.data() + 66368);

            uint32_t nt = 0;
            for (uint32_t g = 0; g < G; ++g) {
              const HGrp64 &hg = all_grps[gi0 + g];
              ptrs[g] = hg.ptr; cnt[g] = hg.cnt;
              for (uint32_t k = 0; k < hg.cnt; ++k) {
                toks[g * 64u + k] = hg.toks[k];
                int32_t &rs = row_slot[hg.toks[k]];
                if (rs < 0) { rs = (int32_t)nt; touched[nt++] = hg.toks[k]; }
              }
            }
            std::vector<uint32_t> rcnt(nt + 1, 0);
            for (uint32_t g = 0; g < G; ++g) {
              const HGrp64 &hg = all_grps[gi0 + g];
              for (uint32_t k = 0; k < hg.cnt; ++k) rcnt[(size_t)row_slot[hg.toks[k]] + 1]++;
            }
            for (uint32_t i = 0; i < nt; ++i) rcnt[i + 1] += rcnt[i];
            memcpy(tptr, rcnt.data(), ((size_t)nt + 1) * 4);
            {
              std::vector<uint32_t> fill(rcnt.begin(), rcnt.end() - 1);
              for (uint32_t g = 0; g < G; ++g) {
                const HGrp64 &hg = all_grps[gi0 + g];
                for (uint32_t k = 0; k < hg.cnt; ++k) {
                  uint32_t pos = fill[(size_t)row_slot[hg.toks[k]]]++;
                  cp_gt[pos] = (g << 6) | k;
                  cp_w[pos]  = hg.ws[k];
                }
              }
            }
            for (uint32_t i = 0; i < nt; ++i) row_slot[touched[i]] = -1;

            uint64_t mm = m64_meta[widx & 1];
            if (b70_h2d_fast_nowait(b70, mm, meta_buf.data(), 82752) != 0) return -1;
            b70_batch_begin(b70);
            uint64_t a_mh[6] = {b_pf_x_mlp.va, mm + 0, mm + 512, mm + 16896, m64_xh_gu, (uint64_t)G};
            b70_batch_dispatch(b70, k_pf_m_had64, H_DIM / 128, 2, G, 32, 1, 1, a_mh, 6, 1);
            uint32_t tot_gu = G * 80u;
            uint64_t a_gu[5] = {m64_xh_gu, mm + 0, mm + 16896, m64_out_gu, (uint64_t)G};
            b70_batch_dispatch(b70, k_es_dpas_m_gu64, tot_gu / 8u, 1, 1, 8, 1, 1, a_gu, 5, 1);
            uint64_t a_sw[5] = {m64_out_gu, mm + 0, mm + 16896, m64_xh_d, (uint64_t)G};
            b70_batch_dispatch(b70, k_pf_m_sw64, FF_DIM / 128, G, 1, 32, 1, 1, a_sw, 5, 1);
            uint32_t tot_dn = G * 160u;
            uint64_t a_dn[5] = {m64_xh_d, mm + 0, mm + 16896, m64_out_d, (uint64_t)G};
            b70_batch_dispatch(b70, k_es_dpas_m_dn64, tot_dn / 8u, 1, 1, 8, 1, 1, a_dn, 5, 1);
            uint64_t a_ac[7] = {m64_out_d, mm + 0, mm + 17152, mm + 33536, mm + 49984, mm + 66368, b_pf_y_hot.va};
            b70_batch_dispatch(b70, k_pf_m_acc64, H_DIM / 128, nt, 1, 32, 1, 1, a_ac, 7, 0);
            if (b70_batch_submit_async(b70) != 0) {
              fprintf(stderr, "PF Hot MoE64 submit failed at L%d gi0=%zu\n", l, gi0); return -1;
            }
          }
          if (b70_batch_wait(b70, 30.0) < 0) { fprintf(stderr, "PF Hot MoE64 wait timeout at L%d\n", l); return -1; }
        } else {
          struct HGrp { uint64_t ptr; uint32_t cnt; uint32_t toks[16]; float ws[16]; };
          std::vector<HGrp> all_grps;
          all_grps.reserve(n_hot_pairs / 8 + N_EXPERT);
          for (int e = 0; e < N_EXPERT; ++e) {
            const auto &vec = hot_by_e[e];
            if (vec.empty()) continue;
            uint64_t eva = expert_b70_va[l * N_EXPERT + e];
            for (size_t idx = 0; idx < vec.size(); idx += 16) {
              HGrp g{}; g.ptr = eva;
              g.cnt = (uint32_t)std::min<size_t>(16, vec.size() - idx);
              for (uint32_t k = 0; k < g.cnt; ++k) {
                g.toks[k] = vec[idx + k].first;
                g.ws[k]   = vec[idx + k].second;
              }
              all_grps.push_back(g);
            }
          }
          std::vector<uint8_t> meta_buf(43008, 0);
          std::vector<int32_t> row_slot((size_t)T, -1);
          for (size_t gi0 = 0; gi0 < all_grps.size(); gi0 += (size_t)PF_MOE_G) {
            uint32_t G = (uint32_t)std::min<size_t>((size_t)PF_MOE_G, all_grps.size() - gi0);
            uint64_t *ptrs    = (uint64_t *)(meta_buf.data() + 0);
            uint32_t *toks    = (uint32_t *)(meta_buf.data() + 1024);
            uint32_t *cnt     = (uint32_t *)(meta_buf.data() + 9216);
            uint32_t *touched = (uint32_t *)(meta_buf.data() + 9728);
            uint32_t *tptr    = (uint32_t *)(meta_buf.data() + 17920);
            uint32_t *cp_gt   = (uint32_t *)(meta_buf.data() + 26176);
            float    *cp_w    = (float    *)(meta_buf.data() + 34368);

            uint32_t nt = 0;
            for (uint32_t g = 0; g < G; ++g) {
              const HGrp &hg = all_grps[gi0 + g];
              ptrs[g] = hg.ptr; cnt[g] = hg.cnt;
              for (uint32_t k = 0; k < hg.cnt; ++k) {
                toks[g * 16u + k] = hg.toks[k];
                int32_t &rs = row_slot[hg.toks[k]];
                if (rs < 0) { rs = (int32_t)nt; touched[nt++] = hg.toks[k]; }
              }
            }
            std::vector<uint32_t> rcnt(nt + 1, 0);
            for (uint32_t g = 0; g < G; ++g) {
              const HGrp &hg = all_grps[gi0 + g];
              for (uint32_t k = 0; k < hg.cnt; ++k) rcnt[(size_t)row_slot[hg.toks[k]] + 1]++;
            }
            for (uint32_t i = 0; i < nt; ++i) rcnt[i + 1] += rcnt[i];
            memcpy(tptr, rcnt.data(), ((size_t)nt + 1) * 4);
            {
              std::vector<uint32_t> fill(rcnt.begin(), rcnt.end() - 1);
              for (uint32_t g = 0; g < G; ++g) {
                const HGrp &hg = all_grps[gi0 + g];
                for (uint32_t k = 0; k < hg.cnt; ++k) {
                  uint32_t pos = fill[(size_t)row_slot[hg.toks[k]]]++;
                  cp_gt[pos] = (g << 4) | k;
                  cp_w[pos]  = hg.ws[k];
                }
              }
            }
            for (uint32_t i = 0; i < nt; ++i) row_slot[touched[i]] = -1;

            if (b70_h2d_fast_nowait(b70, m_meta, meta_buf.data(), 42560) != 0) return -1;
            b70_batch_begin(b70);
            uint64_t a_mh[6] = {b_pf_x_mlp.va, m_meta + 0, m_meta + 1024, m_meta + 9216, m_xh_gu, (uint64_t)G};
            b70_batch_dispatch(b70, k_pf_m_had16, H_DIM / 128, 2, G, 32, 1, 1, a_mh, 6, 1);
            uint32_t tot_gu = G * 40u; uint32_t lx_gu = (tot_gu % 8u == 0u) ? 8u : 1u;
            uint64_t a_gu[5] = {m_xh_gu, m_meta + 0, m_meta + 9216, m_out_gu, (uint64_t)G};
            b70_batch_dispatch(b70, k_es_dpas_m_gu16, tot_gu / lx_gu, 1, 1, lx_gu, 1, 1, a_gu, 5, 1);
            uint64_t a_sw[5] = {m_out_gu, m_meta + 0, m_meta + 9216, m_xh_d, (uint64_t)G};
            b70_batch_dispatch(b70, k_pf_m_sw16, FF_DIM / 128, G, 1, 32, 1, 1, a_sw, 5, 1);
            uint32_t tot_dn = G * 80u; uint32_t lx_dn = (tot_dn % 8u == 0u) ? 8u : 1u;
            uint64_t a_dn[5] = {m_xh_d, m_meta + 0, m_meta + 9216, m_out_d, (uint64_t)G};
            b70_batch_dispatch(b70, k_es_dpas_m_dn16, tot_dn / lx_dn, 1, 1, lx_dn, 1, 1, a_dn, 5, 1);
            uint64_t a_ac[7] = {m_out_d, m_meta + 0, m_meta + 9728, m_meta + 17920, m_meta + 26176, m_meta + 34368, b_pf_y_hot.va};
            b70_batch_dispatch(b70, k_pf_m_acc16, H_DIM / 128, nt, 1, 32, 1, 1, a_ac, 7, 0);
            if (b70_batch_submit_async(b70) != 0) {
              fprintf(stderr, "PF Hot MoE submit failed at L%d gi0=%zu\n", l, gi0); return -1;
            }
          }
          if (b70_batch_wait(b70, 30.0) < 0) { fprintf(stderr, "PF Hot MoE wait timeout at L%d\n", l); return -1; }
        }
        pf_ms_p2_b70 += now_ms() - tb70_0;
        return 0;
      };

      // Helper D: Run M4 Metal || M4 CPU BNNS FP16 SME + Double-Buffered Full-Layer NVMe Ring on slice [s_off .. s_off + s_len - 1]
      // R0 = [0 .. NVME_RING_HALF-1], R1 = [NVME_RING_HALF .. 2*NVME_RING_HALF-1], OV = [2*NVME_RING_HALF .. NVME_RING_SLOTS-1] (2x32)
      auto prefetch_layer_ring = [&](int target_l, int ring_base, int slot_map[N_EXPERT], int &n_loaded, double &out_ms) {
        for (int e = 0; e < N_EXPERT; ++e) slot_map[e] = -1;
        n_loaded = 0; out_ms = 0.0;
        std::vector<int> pre_list;
        pre_list.reserve(NVME_RING_HALF);
        for (int e = 0; e < N_EXPERT; ++e) {
          int gid = target_l * N_EXPERT + e;
          if (expert_b70_va[gid] == 0ULL && lru.contains(gid) < 0) pre_list.push_back(e);
        }
        std::sort(pre_list.begin(), pre_list.end(), [&](int a, int b) {
          auto la = expert_locs[target_l * N_EXPERT + a], lb = expert_locs[target_l * N_EXPERT + b];
          return (la.first != lb.first) ? (la.first < lb.first) : (la.second < lb.second);
        });
        n_loaded = std::min((int)pre_list.size(), NVME_RING_HALF);
        if (n_loaded > 0) {
          double tnv0 = now_ms();
          std::vector<NvmeReq> reqs;
          reqs.reserve((size_t)n_loaded);
          for (int idx = 0; idx < n_loaded; ++idx) {
            int e = pre_list[(size_t)idx];
            auto [sid, off] = expert_locs[target_l * N_EXPERT + e];
            reqs.push_back({shard_fds[sid], off, nvme_ring + (size_t)(ring_base + idx) * RAM_EXPERT_STRIDE, EXPERT_BLOB_BYTES});
            slot_map[e] = ring_base + idx;
          }
          nvme_pool.read_batch(std::move(reqs));
          out_ms = now_ms() - tnv0;
        }
      };

      auto run_cold_slice = [&](int l, int s_off, int s_len, const SliceCold &sc, bool allow_pin,
                                int ring_base, int pinned_slot[N_EXPERT], int &n_pinned,
                                double &out_mtl_gpu, double &out_amx_ms, double &out_nvme_ms) -> int {
        out_mtl_gpu = 0.0; out_amx_ms = 0.0; out_nvme_ms = 0.0;
        if (sc.n_ram_pairs + sc.n_nvme_pairs == 0) return 0;
        const uint8_t *x_slice = host_x_q8.data()      + (size_t)s_off * xport_stride;
        uint8_t       *y_slice = host_y_cold_q8.data() + (size_t)s_off * xport_stride;
        if (exl3m_k4_pf_begin(metal, x_slice, s_len, xport_mode) != 0) return -1;
        if (use_amx) amx_pf.begin_layer(s_len);
        int64_t amx_pairs_tot = 0, mtl_pairs_tot = 0;
        auto pick_amx = [&](int R) -> bool {
          if (!use_amx) return false;
          if (amx_pct_x10 >= 1000) { amx_pairs_tot += R; return true; }
          if (amx_pairs_tot * (1000 - amx_pct_x10) <= mtl_pairs_tot * amx_pct_x10) {
            amx_pairs_tot += R; return true;
          }
          mtl_pairs_tot += R; return false;
        };

        bool mtl_slot_busy[2] = {false, false};
        int next_tbl = 0;
        auto submit_mtl = [&](const std::vector<const void *> &uptrs,
                              const std::vector<int32_t> &pu, const std::vector<int32_t> &pr, const std::vector<float> &pw,
                              int &used_ts) -> int {
          used_ts = -1;
          if (pu.empty()) return 0;
          int ts = next_tbl;
          next_tbl ^= 1;
          if (mtl_slot_busy[ts]) {
            if (exl3m_k4_pf_wait_slot(metal, ts, &out_mtl_gpu) != 0) return -5;
            mtl_slot_busy[ts] = false;
          }
          if (exl3m_k4_pf_submit_batch(metal, ts, (int)uptrs.size(), uptrs.data(), (int)pu.size(), pu.data(), pr.data(), pw.data()) != 0) return -6;
          mtl_slot_busy[ts] = true;
          used_ts = ts;
          return 0;
        };

        // 1. Pre-build resident cold batch WHILE Metal runs pf_begin (overlaps CPU vector build with Metal unpack!)
        const uint16_t *x_shared = nullptr;
        {
          size_t est_pairs = (size_t)(sc.n_ram_pairs + sc.n_nvme_pairs);
          std::vector<const void *> uptrs; uptrs.reserve(N_EXPERT);
          std::vector<int32_t> pu, pr; pu.reserve(est_pairs); pr.reserve(est_pairs);
          std::vector<float> pw; pw.reserve(est_pairs);
          std::vector<Exl3AmxK4Pf::BatchJob> amx_j; amx_j.reserve(N_EXPERT);
          for (int e = 0; e < N_EXPERT; ++e) {
            if (!sc.ram_by_e[e].empty()) {
              int sl = lru.contains(l * N_EXPERT + e);
              const void *blob = lru.arena + (size_t)sl * RAM_EXPERT_STRIDE;
              if (pick_amx((int)sc.ram_by_e[e].size())) {
                amx_j.push_back({blob, sc.ram_by_e[e].data(), (int)sc.ram_by_e[e].size()});
              } else {
                int u = (int)uptrs.size(); uptrs.push_back(blob);
                for (auto &[tok, w] : sc.ram_by_e[e]) { pu.push_back(u); pr.push_back((int32_t)tok); pw.push_back(w); }
              }
            }
            if (!sc.nvme_by_e[e].empty() && pinned_slot[e] >= 0) {
              const void *blob = nvme_ring + (size_t)pinned_slot[e] * RAM_EXPERT_STRIDE;
              if (pick_amx((int)sc.nvme_by_e[e].size())) {
                amx_j.push_back({blob, sc.nvme_by_e[e].data(), (int)sc.nvme_by_e[e].size()});
              } else {
                int u = (int)uptrs.size(); uptrs.push_back(blob);
                for (auto &[tok, w] : sc.nvme_by_e[e]) { pu.push_back(u); pr.push_back((int32_t)tok); pw.push_back(w); }
              }
            }
          }
          if (use_amx) {
            if (exl3m_k4_pf_wait_begin(metal, &out_mtl_gpu) != 0) return -1;
            x_shared = exl3m_k4_pf_x_ptr(metal);
          }
          int used_ts = -1;
          int rc = submit_mtl(uptrs, pu, pr, pw, used_ts);
          if (rc != 0) return rc;
          if (!amx_j.empty()) amx_pf.submit_async(x_shared, std::move(amx_j), -1);
        }

        // 2. Collect any unpinned NVMe experts needed by this slice (sorted by (shard, offset))
        std::vector<int> need_nvme;
        for (int e = 0; e < N_EXPERT; ++e) {
          if (!sc.nvme_by_e[e].empty() && pinned_slot[e] < 0) need_nvme.push_back(e);
        }
        std::sort(need_nvme.begin(), need_nvme.end(), [&](int a, int b) {
          auto la = expert_locs[l * N_EXPERT + a], lb = expert_locs[l * N_EXPERT + b];
          return (la.first != lb.first) ? (la.first < lb.first) : (la.second < lb.second);
        });

        // 2a. Fill remaining slots of ring_base[n_pinned .. NVME_RING_HALF-1] if allow_pin (single-slice path)
        size_t ni_done = 0;
        while (allow_pin && ni_done < need_nvme.size() && n_pinned < NVME_RING_HALF) {
          int wn = (int)std::min<size_t>(64, std::min<size_t>(need_nvme.size() - ni_done, (size_t)(NVME_RING_HALF - n_pinned)));
          int slot0 = ring_base + n_pinned;
          double tnv0 = now_ms();
          std::vector<NvmeReq> reqs;
          reqs.reserve((size_t)wn);
          for (int idx = 0; idx < wn; ++idx) {
            int e = need_nvme[ni_done + (size_t)idx];
            auto [sid, off] = expert_locs[l * N_EXPERT + e];
            reqs.push_back({shard_fds[sid], off, nvme_ring + (size_t)(slot0 + idx) * RAM_EXPERT_STRIDE, EXPERT_BLOB_BYTES});
          }
          nvme_pool.read_batch(std::move(reqs));
          out_nvme_ms += now_ms() - tnv0;

          std::vector<const void *> wptrs;
          std::vector<int32_t> wu, wr; std::vector<float> ww;
          std::vector<Exl3AmxK4Pf::BatchJob> amx_w;
          for (int idx = 0; idx < wn; ++idx) {
            int e = need_nvme[ni_done + (size_t)idx];
            pinned_slot[e] = slot0 + idx;
            const void *blob = nvme_ring + (size_t)(slot0 + idx) * RAM_EXPERT_STRIDE;
            if (pick_amx((int)sc.nvme_by_e[e].size())) {
              amx_w.push_back({blob, sc.nvme_by_e[e].data(), (int)sc.nvme_by_e[e].size()});
            } else {
              int u = (int)wptrs.size(); wptrs.push_back(blob);
              for (auto &[tok, w] : sc.nvme_by_e[e]) { wu.push_back(u); wr.push_back((int32_t)tok); ww.push_back(w); }
            }
          }
          int used_ts = -1;
          int rc = submit_mtl(wptrs, wu, wr, ww, used_ts);
          if (rc != 0) return rc;
          if (!amx_w.empty()) amx_pf.submit_async(x_shared, std::move(amx_w), -1);
          n_pinned += wn;
          ni_done  += (size_t)wn;
        }

        // 2b. Overflow streaming ring nvme_ring[2*NVME_RING_HALF .. NVME_RING_SLOTS-1] (2x32 double-buffered; only if >320 NVMe experts/layer!)
        if (ni_done < need_nvme.size()) {
          const int ov_base = NVME_RING_HALF * 2;
          const int ov_half_sz = NVME_RING_OV / 2; // 32
          int ov_half = 0;
          int ov_mtl_ts[2] = {-1, -1};
          bool ov_amx_busy[2] = {false, false};
          while (ni_done < need_nvme.size()) {
            int wn = (int)std::min<size_t>((size_t)ov_half_sz, need_nvme.size() - ni_done);
            if (ov_mtl_ts[ov_half] >= 0 && mtl_slot_busy[ov_mtl_ts[ov_half]]) {
              if (exl3m_k4_pf_wait_slot(metal, ov_mtl_ts[ov_half], &out_mtl_gpu) != 0) return -5;
              mtl_slot_busy[ov_mtl_ts[ov_half]] = false;
              ov_mtl_ts[ov_half] = -1;
            }
            if (ov_amx_busy[ov_half]) {
              amx_pf.wait_tag(ov_half);
              ov_amx_busy[ov_half] = false;
            }
            int slot0 = ov_base + ov_half * ov_half_sz;
            double tnv0 = now_ms();
            std::vector<NvmeReq> reqs;
            reqs.reserve((size_t)wn);
            for (int idx = 0; idx < wn; ++idx) {
              int e = need_nvme[ni_done + (size_t)idx];
              auto [sid, off] = expert_locs[l * N_EXPERT + e];
              reqs.push_back({shard_fds[sid], off, nvme_ring + (size_t)(slot0 + idx) * RAM_EXPERT_STRIDE, EXPERT_BLOB_BYTES});
            }
            nvme_pool.read_batch(std::move(reqs));
            out_nvme_ms += now_ms() - tnv0;

            std::vector<const void *> wptrs;
            std::vector<int32_t> wu, wr; std::vector<float> ww;
            std::vector<Exl3AmxK4Pf::BatchJob> amx_w;
            for (int idx = 0; idx < wn; ++idx) {
              int e = need_nvme[ni_done + (size_t)idx];
              const void *blob = nvme_ring + (size_t)(slot0 + idx) * RAM_EXPERT_STRIDE;
              if (pick_amx((int)sc.nvme_by_e[e].size())) {
                amx_w.push_back({blob, sc.nvme_by_e[e].data(), (int)sc.nvme_by_e[e].size()});
              } else {
                int u = (int)wptrs.size(); wptrs.push_back(blob);
                for (auto &[tok, w] : sc.nvme_by_e[e]) { wu.push_back(u); wr.push_back((int32_t)tok); ww.push_back(w); }
              }
            }
            int used_ts = -1;
            int rc = submit_mtl(wptrs, wu, wr, ww, used_ts);
            if (rc != 0) return rc;
            ov_mtl_ts[ov_half] = used_ts;
            if (!amx_w.empty()) {
              amx_pf.submit_async(x_shared, std::move(amx_w), ov_half);
              ov_amx_busy[ov_half] = true;
            }
            ov_half ^= 1;
            ni_done += (size_t)wn;
          }
        }

        if (use_amx) {
          if (exl3m_k4_pf_wait_compute(metal, &out_mtl_gpu) != 0) return -7;
          amx_pf.wait();
          out_amx_ms = amx_pf.last_ms;
          if (amx_pairs_tot > 0) amx_pf.add_into(exl3m_k4_pf_y_ptr(metal), s_len);
          if (exl3m_k4_pf_pack_out(metal, y_slice, xport_mode, &out_mtl_gpu) != 0) return -7;
        } else {
          if (exl3m_k4_pf_finish(metal, y_slice, xport_mode, &out_mtl_gpu) != 0) return -7;
        }
        return 0;
      };

      // Helper E: Final Layer 47 Cold-Add + GR Apply for slice [s_off .. s_off + s_len - 1]
      auto run_final_apply_slice = [&](int s_off, int s_len, bool has_cold) -> int {
        int cidx = 0;
        for (int c_rel = 0; c_rel < s_len; c_rel += pf_c, ++cidx) {
          int c0 = s_off + c_rel;
          int C = std::min(pf_c, s_len - c_rel);
          uint64_t io_va = w_io_in[cidx & 1];
          if (has_cold) {
            double th0 = now_ms();
            if (b70_h2d_fast_nowait(b70, io_va, host_y_cold_q8.data() + (size_t)c0 * xport_stride, (size_t)C * xport_stride) != 0) return -1;
            double dh = now_ms() - th0;
            pf_ms_p1_h2d += dh; stats.ms_usb += dh;
          }
          b70_batch_begin(b70);
          uint64_t a_ap[5] = {b_pf_y_hot.va + (uint64_t)c0 * H_DIM * 4ULL, io_va,
                              b_pf_streams.va + (uint64_t)c0 * HC_DIM * 4ULL,
                              b_pf_post4_mlp.va + (uint64_t)c0 * 16ULL, (uint64_t)(has_cold ? 1 : 0)};
          b70_batch_dispatch(b70, k_xunpack, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, a_ap, 5, 0);
          if (b70_batch_submit_async(b70) != 0) return -1;
        }
        if (b70_batch_wait(b70, 20.0) < 0) return -1;
        return 0;
      };

      // Helper F: Async Pipelined MTP Q8 KV-only Catchup on already-expanded b_pf_x_mlp[s_off .. s_off+s_len-1]
      const int MC_MTP = k_es_dpas_k5_m16 ? 256 : 64;
      auto run_mtp_slice = [&](int s_off, int s_len, int ci_base, bool save_last_h) -> int {
        const LayerVA &ML = mtp_L0;
        int n_mc = (s_len + MC_MTP - 1) / MC_MTP;
        for (int ci = 0; ci < n_mc; ++ci) {
          int c0 = s_off + ci * MC_MTP;
          int C = std::min(MC_MTP, s_off + s_len - c0);
          int Cp = ((C + 15) / 16) * 16;
          uint64_t emb_va = b_pf_x_mlp.va + (uint64_t)c0 * H_DIM * 2ULL;
          uint64_t p0_va  = w_pos_zero + 64ULL + (uint64_t)(ci_base + ci) * 4ULL;
          b70_batch_begin(b70);
          uint64_t h_prev_va = (c0 == 0) ? b_mtp_pending_h.va : (b_pf_streams.va + (uint64_t)(c0 - 1) * HC_DIM * 4ULL);
          uint64_t h_cur_va  = b_pf_streams.va + (uint64_t)c0 * HC_DIM * 4ULL;
          uint64_t a_nm[10] = {emb_va, h_prev_va, h_cur_va, mtp_enorm, mtp_hnorm,
                               w_x_sub, w_out16, p0_va, b_mtp_pos.va, 0ULL};
          b70_batch_dispatch(b70, k_mtp_norms_sh, 5, (uint32_t)C, 1, 32, 1, 1, a_nm, 10, 1);

          uint64_t xh_e = w_qkv_raw;
          uint64_t xh_h = w_qkv_raw + (2ULL << 20);
          if (k_es_dpas_k5_m16) {
            int Cph = ((C * 4 + 15) / 16) * 16;
            int Pe = (Cp >= 128) ? 1 : 2;
            int Ph = (Cph >= 128) ? 1 : 2;
            uint64_t a_he[6] = {w_x_sub, mtp_fc_emb.suh, xh_e, (uint64_t)C,     H_DIM, (uint64_t)Cp};
            uint64_t a_hh[6] = {w_out16, mtp_fc_hid.suh, xh_h, (uint64_t)(C*4), H_DIM, (uint64_t)Cph};
            b70_batch_dispatch(b70, k_es_had_b, (uint32_t)(Cp  * (H_DIM / 128)), 1, 1, 1, 1, 1, a_he, 6, 0);
            b70_batch_dispatch(b70, k_es_had_b, (uint32_t)(Cph * (H_DIM / 128)), 1, 1, 1, 1, 1, a_hh, 6, 1);

            uint32_t tote = (uint32_t)((H_DIM / 32) * (Cp  / 16) * Pe);
            uint32_t toth = (uint32_t)((H_DIM / 32) * (Cph / 16) * Ph);
            uint64_t a_ke[8] = {xh_e, mtp_fc_emb.trellis, w_part,                (uint64_t)C,     H_DIM, H_DIM, (uint64_t)Pe, (uint64_t)Cp};
            uint64_t a_kh[8] = {xh_h, mtp_fc_hid.trellis, w_part + (4ULL << 20), (uint64_t)(C*4), H_DIM, H_DIM, (uint64_t)Ph, (uint64_t)Cph};
            b70_batch_dispatch(b70, k_es_dpas_k5_m16, tote / 8u, 1, 1, 8, 1, 1, a_ke, 8, 0);
            b70_batch_dispatch(b70, k_es_dpas_k5_m16, toth / 8u, 1, 1, 8, 1, 1, a_kh, 8, 1);

            uint64_t are[6] = {w_part,                mtp_fc_emb.svh, w_y_sub,    (uint64_t)C,     H_DIM, (uint64_t)Pe};
            uint64_t arh[6] = {w_part + (4ULL << 20), mtp_fc_hid.svh, w_qkv_conv, (uint64_t)(C*4), H_DIM, (uint64_t)Ph};
            b70_batch_dispatch(b70, k_es_red_b, (uint32_t)(C * 20),     1, 1, 1, 1, 1, are, 6, 0);
            b70_batch_dispatch(b70, k_es_red_b, (uint32_t)(C * 4 * 20), 1, 1, 1, 1, 1, arh, 6, 1);
          } else {
            uint64_t a_he[4] = {w_x_sub, mtp_fc_emb.suh, xh_e, H_DIM};
            uint64_t a_hh[4] = {w_out16, mtp_fc_hid.suh, xh_h, H_DIM};
            b70_batch_dispatch(b70, k_b_had_row, H_DIM / 128, (uint32_t)C,     1, 32, 1, 1, a_he, 4, 0);
            b70_batch_dispatch(b70, k_b_had_row, H_DIM / 128, (uint32_t)(C*4), 1, 32, 1, 1, a_hh, 4, 1);

            int Pe = 4, Ph = 2;
            uint64_t a_ke[7] = {xh_e, mtp_fc_emb.trellis, w_part,                 H_DIM, H_DIM, (uint64_t)Pe, (uint64_t)C};
            uint64_t a_kh[7] = {xh_h, mtp_fc_hid.trellis, w_part + (4ULL << 20),  H_DIM, H_DIM, (uint64_t)Ph, (uint64_t)(C*4)};
            b70_batch_dispatch(b70, k_b_k5, H_DIM / 128, (uint32_t)Pe, (uint32_t)C,     32, 1, 1, a_ke, 7, 0);
            b70_batch_dispatch(b70, k_b_k5, H_DIM / 128, (uint32_t)Ph, (uint32_t)(C*4), 32, 1, 1, a_kh, 7, 1);

            uint64_t are[6] = {w_part,                mtp_fc_emb.svh, w_y_sub,    (uint64_t)C,     H_DIM, (uint64_t)Pe};
            uint64_t arh[6] = {w_part + (4ULL << 20), mtp_fc_hid.svh, w_qkv_conv, (uint64_t)(C*4), H_DIM, (uint64_t)Ph};
            b70_batch_dispatch(b70, k_es_red_b, (uint32_t)(C * 20),     1, 1, 1, 1, 1, are, 6, 0);
            b70_batch_dispatch(b70, k_es_red_b, (uint32_t)(C * 4 * 20), 1, 1, 1, 1, 1, arh, 6, 1);
          }

          uint64_t a_add[3] = {w_y_sub, w_qkv_conv, w_z_raw};
          b70_batch_dispatch(b70, k_mtp_add_b, H_DIM / 32, (uint32_t)C, 1, 32, 1, 1, a_add, 3, 1);

          emit_gr_mix_pf(w_z_raw, ML.attn_hc, w_post4, w_x_sub, C, 0);
          emit_exl3_pf(w_x_sub, ML.qsa_k,      w_a48,    C, Cp, 0, 0);
          emit_exl3_pf(w_x_sub, ML.qsa_v,      w_b48,    C, Cp, 0, 0);
          emit_exl3_pf(w_x_sub, ML.qsa_idx_qk, w_idx_qk, C, Cp, 1, 1);
          uint64_t a_kv[7] = {w_a48, w_b48, ML.qsa_knorm, ML.kv_k, ML.kv_v, b_mtp_pos.va, 0ULL};
          b70_batch_dispatch(b70, k_b_qsa_kv_only_q8, 2, (uint32_t)C, 1, 32, 1, 1, a_kv, 7, 0);
          uint64_t a_ik[3] = {w_idx_qk, ML.idx_k_raw, b_mtp_pos.va};
          b70_batch_dispatch(b70, k_b_idx_k_only, 1, (uint32_t)C, 1, 32, 1, 1, a_ik, 3, 1);
          uint64_t a_ip[6] = {ML.idx_k_raw, ML.qsa_idx_kln, ML.idx_k_pool, b_mtp_pos.va, 0ULL, (uint64_t)C};
          b70_batch_dispatch(b70, k_b_idx_pool_ring, (uint32_t)((C + 7) / 4), 1, 1, 32, 1, 1, a_ip, 6, 1);
          if (save_last_h && ci == n_mc - 1) {
            uint32_t nu4_h = (uint32_t)(HC_DIM / 4);
            uint64_t a_ph[3] = {b_pf_streams.va + (uint64_t)(T - 1) * HC_DIM * 4ULL, b_mtp_pending_h.va, (uint64_t)nu4_h};
            b70_batch_dispatch(b70, k_copy, (nu4_h + 255u) / 256u, 1, 1, 256, 1, 1, a_ph, 3, 0);
          }
          if (b70_batch_submit_async(b70) != 0) return -1;
        }
        if (b70_batch_wait(b70, 20.0) < 0) return -1;
        return 0;
      };

      // 1. Layer-Major Loop across ALL 48 layers!
      bool mtp_done = false;
      if (use_pp) {
        // 2-MICROBATCH PING-PONG + DOUBLE-BUFFERED FULL-LAYER NVMe RING (R0=[0..319], R1=[320..639], OV=[640..703]):
        //   - pre_thr prefetches Layer (l+1) into R[(l+1)&1] continuously across ALL of HS2(l) + HS1(l+1)!
        //   - cold_thr reads Layer l from R[l&1] at t=0 with ZERO NVMe wait!
        const int T_A = ((T / 2) + 63) & ~63;
        const int T_B = T - T_A;
        SliceCold sc[2];
        std::vector<std::vector<std::pair<uint32_t, float>>> hot_by_e(N_EXPERT);
        int n_hot_pairs = 0;
        int ring_slot[2][N_EXPERT];
        for (int b = 0; b < 2; ++b) for (int e = 0; e < N_EXPERT; ++e) ring_slot[b][e] = -1;
        int ring_n[2] = {0, 0};
        bool slice_has_cold[2] = {false, false};
        bool prev_B_pending = false;

        std::thread pre_thr;
        double pre_ms = 0.0;
        auto start_prefetch = [&](int target_l) {
          int b = target_l & 1;
          pre_ms = 0.0;
          pre_thr = std::thread([&, target_l, b]() {
            prefetch_layer_ring(target_l, b * NVME_RING_HALF, ring_slot[b], ring_n[b], pre_ms);
          });
        };
        auto join_all_bg = [&]() {
          if (pre_thr.joinable()) pre_thr.join();
          if (ple_thr.joinable()) ple_thr.join();
        };

        // Kick off Layer 0 NVMe prefetch immediately into R0 while B70 runs HS1(0)!
        start_prefetch(0);

        for (int l = 0; l < N_LAYERS; ++l) {
          if (l == 1 && ple_thr.joinable()) { double tw0 = now_ms(); ple_thr.join(); pf_ms_ple_wait += now_ms() - tw0; }
          if (l == 2) { pf_host_ple_f16.clear(); pf_host_ple_f16.shrink_to_fit(); }

          // --- HALF-STEP 1: B70 Slice A(l) || M4 Cold Slice B(l-1) on R[(l-1)&1] || NVMe Prefetch(l) into R[l&1] ---
          double hs1_0 = now_ms();
          std::thread cold_thr;
          int cold_rc = 0;
          double mg1 = 0, amx1 = 0, nv1 = 0;
          if (l > 0 && prev_B_pending) {
            int bp = (l - 1) & 1;
            cold_thr = std::thread([&, l_prev = l - 1, bp]() {
              cold_rc = run_cold_slice(l_prev, T_A, T_B, sc[1], false, bp * NVME_RING_HALF, ring_slot[bp], ring_n[bp], mg1, amx1, nv1);
            });
          }
          int rc_b70 = run_phase1_slice(l, 0, T_A, slice_has_cold[0]);
          if (rc_b70 == 0) {
            partition_slice(l, 0, T_A, hot_by_e, n_hot_pairs, sc[0]);
            rc_b70 = run_hot_moe_slice(l, hot_by_e, n_hot_pairs);
          }
          if (cold_thr.joinable()) cold_thr.join();
          if (pre_thr.joinable()) {
            pre_thr.join();
            pf_ms_p2_nvme += pre_ms; stats.ms_nvme += pre_ms;
            pre_ms = 0.0;
          }
          if (rc_b70 != 0) { join_all_bg(); return -1; }
          if (cold_rc != 0) { fprintf(stderr, "PF PP Cold B failed rc=%d at L%d\n", cold_rc, l - 1); join_all_bg(); return -1; }
          if (l > 0) {
            slice_has_cold[1] = prev_B_pending;
            pf_ms_p2_metal_gpu += mg1; pf_ms_p2_amx += amx1;
            stats.ms_metal_gpu += mg1;
          }
          pf_ms_p2_nvme += nv1; stats.ms_nvme += nv1;
          pf_ms_p2_wall += now_ms() - hs1_0;

          // --- HALF-STEP 2: B70 Slice B(l) || M4 Cold Slice A(l) on R[l&1] || NVMe Prefetch(l+1) into R[(l+1)&1] ---
          double hs2_0 = now_ms();
          if (l + 1 < N_LAYERS) start_prefetch(l + 1);
          bool A_needs_cold = (sc[0].n_ram_pairs + sc[0].n_nvme_pairs) > 0;
          cold_rc = 0;
          double mg2 = 0, amx2 = 0, nv2 = 0;
          if (A_needs_cold) {
            int bc = l & 1;
            cold_thr = std::thread([&, l, bc]() {
              cold_rc = run_cold_slice(l, 0, T_A, sc[0], false, bc * NVME_RING_HALF, ring_slot[bc], ring_n[bc], mg2, amx2, nv2);
            });
          }
          rc_b70 = run_phase1_slice(l, T_A, T_B, slice_has_cold[1]);
          if (rc_b70 == 0) {
            partition_slice(l, T_A, T_B, hot_by_e, n_hot_pairs, sc[1]);
            rc_b70 = run_hot_moe_slice(l, hot_by_e, n_hot_pairs);
          }
          if (cold_thr.joinable()) cold_thr.join();
          if (rc_b70 != 0) { join_all_bg(); return -1; }
          if (cold_rc != 0) { fprintf(stderr, "PF PP Cold A failed rc=%d at L%d\n", cold_rc, l); join_all_bg(); return -1; }
          slice_has_cold[0] = A_needs_cold;
          prev_B_pending = (sc[1].n_ram_pairs + sc[1].n_nvme_pairs) > 0;
          pf_ms_p2_metal_gpu += mg2; pf_ms_p2_amx += amx2; pf_ms_p2_nvme += nv2;
          stats.ms_metal_gpu += mg2; stats.ms_nvme += nv2;
          pf_ms_p2_wall += now_ms() - hs2_0;
        }
        if (pre_thr.joinable()) pre_thr.join();

        // 2. Final Layer 47 Cold-Add + GR Apply overlapped with MTP Slice A!
        //    B70 runs Apply A -> uniq_emb expand -> MTP Slice A IN PARALLEL WITH Cold B(47) on M4,
        //    then Apply B -> MTP Slice B (with ZERO extra USB embedding upload)!
        {
          double tl47_0 = now_ms();
          std::thread cold_thr;
          int cold_rc = 0;
          double mgf = 0, amxf = 0, nvf = 0;
          if (prev_B_pending) {
            int bl = (N_LAYERS - 1) & 1;
            cold_thr = std::thread([&, bl]() {
              cold_rc = run_cold_slice(N_LAYERS - 1, T_A, T_B, sc[1], false, bl * NVME_RING_HALF, ring_slot[bl], ring_n[bl], mgf, amxf, nvf);
            });
          }
          int rc_a = run_final_apply_slice(0, T_A, slice_has_cold[0]);
          int n_mc_a = (T_A + MC_MTP - 1) / MC_MTP;
          int n_mc_b = (T_B + MC_MTP - 1) / MC_MTP;
          if (rc_a == 0 && has_mtp) {
            double tm0 = now_ms();
            std::vector<int32_t> mtp_p0s((size_t)(n_mc_a + n_mc_b));
            for (int ci = 0; ci < n_mc_a; ++ci) mtp_p0s[ci]          = base_pos + ci * MC_MTP;
            for (int ci = 0; ci < n_mc_b; ++ci) mtp_p0s[n_mc_a + ci] = base_pos + T_A + ci * MC_MTP;
            b70_vwrite(b70, b_pf_work.vram + (186ULL << 20) + 64ULL, mtp_p0s.data(), mtp_p0s.size() * 4ULL);
            rc_a = upload_and_gather_emb(b_pf_x_mlp.va, 0ULL);
            if (rc_a == 0) rc_a = run_mtp_slice(0, T_A, 0, false);
            pf_ms_mtp += now_ms() - tm0;
          }
          if (cold_thr.joinable()) cold_thr.join();
          if (rc_a != 0 || cold_rc != 0) { join_all_bg(); return -1; }
          pf_ms_p2_metal_gpu += mgf; pf_ms_p2_amx += amxf; pf_ms_p2_nvme += nvf;
          stats.ms_metal_gpu += mgf; stats.ms_nvme += nvf;
          if (run_final_apply_slice(T_A, T_B, prev_B_pending) != 0) { join_all_bg(); return -1; }
          if (has_mtp) {
            double tm1 = now_ms();
            if (run_mtp_slice(T_A, T_B, n_mc_a, true) != 0) { join_all_bg(); return -1; }
            pf_ms_mtp += now_ms() - tm1;
            mtp_done = true;
          }
          pf_ms_l47 = now_ms() - tl47_0;
        }
      } else {
        // Single-slice Layer-Major path (for small T < 2048 or SUBPROF)
        SliceCold sc0;
        std::vector<std::vector<std::pair<uint32_t, float>>> hot_by_e(N_EXPERT);
        int n_hot_pairs = 0;
        int pinned_slot[N_EXPERT];
        int n_pinned = 0;
        bool prev_has_cold = false;
        for (int l = 0; l < N_LAYERS; ++l) {
          if (l == 1 && ple_thr.joinable()) { double tw0 = now_ms(); ple_thr.join(); pf_ms_ple_wait += now_ms() - tw0; }
          if (l == 2) { pf_host_ple_f16.clear(); pf_host_ple_f16.shrink_to_fit(); }
          if (run_phase1_slice(l, 0, T, prev_has_cold) != 0) { if (ple_thr.joinable()) ple_thr.join(); return -1; }
          double tp2_0 = now_ms();
          partition_slice(l, 0, T, hot_by_e, n_hot_pairs, sc0);
          bool has_cold = (sc0.n_ram_pairs + sc0.n_nvme_pairs) > 0;
          std::thread cold_thr;
          int cold_rc = 0;
          double mg = 0, amx = 0, nv = 0;
          for (int e = 0; e < N_EXPERT; ++e) pinned_slot[e] = -1;
          n_pinned = 0;
          if (has_cold) {
            cold_thr = std::thread([&, l]() {
              cold_rc = run_cold_slice(l, 0, T, sc0, true, 0, pinned_slot, n_pinned, mg, amx, nv);
            });
          }
          int rc_h = run_hot_moe_slice(l, hot_by_e, n_hot_pairs);
          if (cold_thr.joinable()) cold_thr.join();
          if (rc_h != 0 || cold_rc != 0) { if (ple_thr.joinable()) ple_thr.join(); return -1; }
          double dp2 = now_ms() - tp2_0;
          pf_ms_p2_wall += dp2; pf_ms_p2_metal_gpu += mg; pf_ms_p2_amx += amx; pf_ms_p2_nvme += nv;
          stats.ms_b70_moe += dp2; stats.ms_metal_gpu += mg; stats.ms_nvme += nv;
          prev_has_cold = has_cold;
        }
        if (run_final_apply_slice(0, T, prev_has_cold) != 0) { if (ple_thr.joinable()) ple_thr.join(); return -1; }
      }

      if (ple_thr.joinable()) ple_thr.join();

      // 3. Fallback MTP Q8 KV-only Catchup (when non-PP mode was used)
      if (has_mtp && !mtp_done) {
        double tm0 = now_ms();
        int n_mc = (T + MC_MTP - 1) / MC_MTP;
        std::vector<int32_t> mtp_p0s((size_t)n_mc);
        for (int ci = 0; ci < n_mc; ++ci) mtp_p0s[ci] = base_pos + ci * MC_MTP;
        b70_vwrite(b70, b_pf_work.vram + (186ULL << 20) + 64ULL, mtp_p0s.data(), (size_t)n_mc * 4ULL);
        if (upload_and_gather_emb(b_pf_x_mlp.va, 0ULL) != 0) return -1;
        if (run_mtp_slice(0, T, 0, true) != 0) return -1;
        pf_ms_mtp = now_ms() - tm0;
      }

      double grp_ms = now_ms() - t_grp0;
      cur_pos += T;
      stats.tokens_done += (uint64_t)T;
      stats.ms_total += grp_ms;
      if (prof || T >= 1024) {
        fprintf(stderr, "qwen38: [PF-LM] T=%d (U=%d) in %.2f s (%.1f tok/s) | emb=%.0f ple_w=%.0f h2d=%.0f attn=%.0f d2h=%.0f | p2_wall=%.0f (b70=%.0f mtl=%.0f amx=%.0f nvme=%.0f) l47=%.0f mtp=%.0f ms\n",
                T, U, grp_ms / 1000.0, T / (grp_ms / 1000.0),
                pf_ms_emb, pf_ms_ple_wait, pf_ms_p1_h2d, pf_ms_p1_attn, pf_ms_p1_d2h,
                pf_ms_p2_wall, pf_ms_p2_b70, pf_ms_p2_metal_gpu, pf_ms_p2_amx, pf_ms_p2_nvme, pf_ms_l47, pf_ms_mtp);
      }
    }
    return 0;
  }

  // Fast batched prefill for an arbitrary prompt of `n_toks` tokens!
  // Uses Layer-Major Large-Chunk Streaming Prefill (T<=16,384, C=512, MB=16 XMX + simdgroup_matrix Metal + NVMe prefetch)
  // for prompts >= 64 tokens, and M=16/8/4 XMX DPAS for short prompts!
  int prefill_tokens(const int *token_ids, int n_toks, bool compute_last_logits, float *logits_out) {
    if (n_toks <= 0) return -1;
    const char *benv = getenv("B70_BATCH_PREFILL");
    bool use_batch = has_batch_dpas && !(benv && benv[0] == '0');
    int i = 0;
    int limit = compute_last_logits ? (n_toks - 1) : n_toks;
    if (has_pf_lm && limit >= 64) {
      if (prefill_layer_major(token_ids, limit) != 0) return -1;
      i = limit;
    } else if (use_batch) {
      while (i + 16 <= limit) {
        if (step_batch(plan16, token_ids + i, false, nullptr, has_mtp) != 0) return -1;
        i += 16;
      }
      while (i + 8 <= limit) {
        if (step_batch(plan8, token_ids + i, false, nullptr, has_mtp) != 0) return -1;
        i += 8;
      }
      while (i + 4 <= limit) {
        if (step_batch(plan4, token_ids + i, false, nullptr, has_mtp) != 0) return -1;
        i += 4;
      }
    }
    int nxt = 0;
    for (; i < n_toks; ++i) {
      bool cl = compute_last_logits && (i == n_toks - 1);
      nxt = step_token(token_ids[i], cl, cl ? logits_out : nullptr, has_mtp);
      if (nxt < 0) return -1;
    }
    return nxt;
  }

  // Fast batched prefill + on-GPU top-32 stochastic sampling of the first output token (ZERO 993 KiB logits D2H!)
  int prefill_sample(const int *token_ids, int n_toks, float temperature, float top_p, int top_k, uint64_t seed) {
    if (n_toks <= 0) return -1;
    if (temperature <= 0.0f || !(k_b_tk32_1 && k_b_tk32_2)) {
      return prefill_tokens(token_ids, n_toks, true, nullptr);
    }
    const char *benv = getenv("B70_BATCH_PREFILL");
    bool use_batch = has_batch_dpas && !(benv && benv[0] == '0');
    int i = 0;
    int limit = n_toks - 1;
    if (has_pf_lm && limit >= 64) {
      if (prefill_layer_major(token_ids, limit) != 0) return -1;
      i = limit;
    } else if (use_batch) {
      while (i + 16 <= limit) {
        if (step_batch(plan16, token_ids + i, false, nullptr, has_mtp) != 0) return -1;
        i += 16;
      }
      while (i + 8 <= limit) {
        if (step_batch(plan8, token_ids + i, false, nullptr, has_mtp) != 0) return -1;
        i += 8;
      }
      while (i + 4 <= limit) {
        if (step_batch(plan4, token_ids + i, false, nullptr, has_mtp) != 0) return -1;
        i += 4;
      }
    }
    for (; i < limit; ++i) {
      if (step_token(token_ids[i], false, nullptr, has_mtp) < 0) return -1;
    }
    Top32Pkt pkt;
    if (step_token(token_ids[limit], true, nullptr, has_mtp, &pkt) < 0) return -1;
    int ids[32]; float probs[32];
    int n = build_top32_dist(pkt, temperature, top_p, top_k, ids, probs);
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    return sample_dist(ids, probs, n, rng);
  }

  // Exact Lossless Greedy OR Stochastic (Leviathan Top-32 Rejection) MTP Speculative Decoding + Real-Time Streaming Callback!
  int generate_mtp_stream(int first_tok, int max_new, bool stop_on_eos,
                          float temperature, float top_p, int top_k, uint64_t seed,
                          int *out_ids, q38_tok_cb cb, void *cb_user) {
    if (max_new <= 0) return 0;
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    if (out_ids) out_ids[0] = first_tok;
    int n_out = 1;
    int cur_tok = first_tok;
    int cb_rc0 = cb ? cb(first_tok, cb_user) : 0;
    if (cb_rc0 != 0) {
      slots[0].pos = cur_pos;
      slots[0].ple_hist[0] = ple.tok_hist[0];
      slots[0].ple_hist[1] = ple.tok_hist[1];
      return n_out;
    }
    if (stop_on_eos && (cur_tok == EOS_ID || cur_tok == 248046)) return n_out;

    const bool stochastic = (temperature > 0.0f) && (k_b_tk32_1 != nullptr && k_b_tk32_2 != nullptr);

    if (!has_mtp) {
      while (n_out < max_new) {
        if (stochastic) {
          Top32Pkt pkt;
          if (step_token(cur_tok, true, nullptr, false, &pkt) < 0) return -1;
          int ids[32]; float probs[32];
          int n = build_top32_dist(pkt, temperature, top_p, top_k, ids, probs);
          cur_tok = sample_dist(ids, probs, n, rng);
        } else {
          cur_tok = step_token(cur_tok, true, nullptr, false);
          if (cur_tok < 0) return -1;
        }
        if (out_ids) out_ids[n_out] = cur_tok;
        n_out++;
        if (cb && cb(cur_tok, cb_user) != 0) break;
        if (stop_on_eos && (cur_tok == EOS_ID || cur_tok == 248046)) break;
      }
      return n_out;
    }

    static int skip_b_wait = -1;
    if (skip_b_wait < 0) {
      const char *e1 = getenv("B70_RING_FIFO");
      const char *e2 = getenv("B70_SKIP_B_WAIT");
      skip_b_wait = ((e1 && e1[0] == '0') || (e2 && e2[0] == '0')) ? 0 : 1;
    }
    const TensorLoc &emb_loc = named.at("embed_tokens");
    alignas(64) uint8_t dft_pkt[64 + H_DIM * 2];
    memset(dft_pkt, 0, 64);

    const char *kenv = getenv("B70_MTP_K");
    int env_k = kenv ? atoi(kenv) : 0;
    int req_k = (env_k >= 7 || mtp_k >= 7) ? 7 : ((env_k >= 5 || mtp_k >= 5) ? 5 : 3);

    while (n_out < max_new) {
      if (stop_on_eos && (cur_tok == EOS_ID || cur_tok == 248046)) break;
      if (max_new - n_out == 1) {
        if (stochastic) {
          Top32Pkt pkt;
          if (step_token(cur_tok, true, nullptr, true, &pkt) < 0) return -1;
          int ids[32]; float probs[32];
          int n = build_top32_dist(pkt, temperature, top_p, top_k, ids, probs);
          cur_tok = sample_dist(ids, probs, n, rng);
        } else {
          cur_tok = step_token(cur_tok, true, nullptr, true);
          if (cur_tok < 0) return -1;
        }
        if (out_ids) out_ids[n_out] = cur_tok;
        n_out++;
        if (cb) cb(cur_tok, cb_user);
        break;
      }

      int rem = max_new - n_out;
      int K_dft = (req_k == 7 && rem > 6) ? 7 : ((req_k >= 5 && rem > 4) ? 5 : 3);
      int M_ver = K_dft + 1;
      const BatchedPlan &vplan = (M_ver == 8) ? plan8 : ((M_ver == 6) ? plan6 : plan4);

      int pos0 = cur_pos;
      int64_t ple_hist_save[2] = {ple.tok_hist[0], ple.tok_hist[1]};

      if (skip_b_wait) b70_submit_recorded_async(b70, &rec_ckpt_save);
      else if (b70_submit_recorded(b70, &rec_ckpt_save, 10.0) < 0) return -1;

      double td0 = now_ms();
      int draft[7] = {0};
      int q_ids[7][32];
      float q_probs[7][32];
      int q_n[7] = {0};
      int in_tok = cur_tok;
      for (int k = 0; k < K_dft; ++k) {
        int mpos = pos0 + k;
        memcpy(dft_pkt, &mpos, 4);
        read_file_exact(shard_fds[emb_loc.shard], dft_pkt + 64, H_DIM * 2ULL,
                        emb_loc.offset + (uint64_t)in_tok * H_DIM * 2ULL);
        b70_sram_write(b70, 18, dft_pkt, sizeof(dft_pkt));
        if (stochastic) {
          Top32Pkt dpkt;
          const B70Recorded *rd = (k == 0) ? &rec_mtp_draft_first_tk32 : &rec_mtp_draft_next_tk32;
          if (b70_submit_recorded_and_d2h(b70, rd, &dpkt, sizeof(Top32Pkt), 15.0) < 0) {
            fprintf(stderr, "MTP tk32 draft step %d timeout!\n", k); return -1;
          }
          q_n[k] = build_top32_dist(dpkt, temperature, top_p, top_k, q_ids[k], q_probs[k]);
          draft[k] = sample_dist(q_ids[k], q_probs[k], q_n[k], rng);
        } else {
          const B70Recorded *rd = (k == 0) ? &rec_mtp_draft_first : &rec_mtp_draft_next;
          if (b70_submit_recorded_and_d2h(b70, rd, &draft[k], 4, 15.0) < 0) {
            fprintf(stderr, "MTP draft step %d timeout!\n", k); return -1;
          }
        }
        in_tok = draft[k];
      }
      stats.ms_mtp_draft += now_ms() - td0;

      double tv0 = now_ms();
      int tok_v[8] = {cur_tok, draft[0], draft[1], draft[2], draft[3], draft[4], draft[5], draft[6]};
      int v_out[8] = {0};
      int n_acc = 0;
      if (stochastic) {
        Top32Pkt p_pkts[8];
        if (step_batch(vplan, tok_v, true, nullptr, false, p_pkts) != 0) return -1;
        stats.ms_mtp_verify += now_ms() - tv0;
        bool rejected = false;
        for (int k = 0; k < K_dft; ++k) {
          int p_ids[32]; float p_probs[32];
          int pn = build_top32_dist(p_pkts[k], temperature, top_p, top_k, p_ids, p_probs);
          float px = lookup_prob(p_ids, p_probs, pn, draft[k]);
          float qx = lookup_prob(q_ids[k], q_probs[k], q_n[k], draft[k]);
          float acc_p = (qx > 1e-12f) ? std::min(1.0f, px / qx) : 0.0f;
          if (rand_u01(rng) < acc_p) {
            v_out[n_acc++] = draft[k];
          } else {
            int r_ids[32]; float r_probs[32]; float r_sum = 0.0f; int rn = 0;
            for (int i = 0; i < pn; ++i) {
              float qv = lookup_prob(q_ids[k], q_probs[k], q_n[k], p_ids[i]);
              float d  = p_probs[i] - qv;
              if (d > 0.0f) { r_ids[rn] = p_ids[i]; r_probs[rn] = d; r_sum += d; rn++; }
            }
            if (r_sum > 1e-9f) {
              float inv_r = 1.0f / r_sum;
              for (int i = 0; i < rn; ++i) r_probs[i] *= inv_r;
              v_out[n_acc++] = sample_dist(r_ids, r_probs, rn, rng);
            } else {
              v_out[n_acc++] = sample_dist(p_ids, p_probs, pn, rng);
            }
            rejected = true;
            break;
          }
        }
        if (!rejected) {
          int p_ids[32]; float p_probs[32];
          int pn = build_top32_dist(p_pkts[K_dft], temperature, top_p, top_k, p_ids, p_probs);
          v_out[n_acc++] = sample_dist(p_ids, p_probs, pn, rng);
        }
      } else {
        if (step_batch(vplan, tok_v, true, v_out, false) != 0) return -1;
        stats.ms_mtp_verify += now_ms() - tv0;
        n_acc = 1;
        for (int k = 0; k < K_dft; ++k) {
          if (v_out[k] == draft[k]) n_acc++;
          else break;
        }
      }

      bool hit_stop = false;
      bool soft_preempt = false;
      for (int j = 0; j < n_acc && n_out < max_new; ++j) {
        if (out_ids) out_ids[n_out] = v_out[j];
        n_out++;
        if (cb) {
          int crc = cb(v_out[j], cb_user);
          if (crc == 1) { hit_stop = true; break; }
          if (crc == 2) { soft_preempt = true; }
        }
        if (stop_on_eos && (v_out[j] == EOS_ID || v_out[j] == 248046)) { hit_stop = true; break; }
      }
      cur_tok = v_out[n_acc - 1];

      stats.tokens_done -= (uint64_t)(M_ver - n_acc);
      stats.mtp_steps++;
      stats.mtp_accepted += (uint64_t)n_acc;

      double trb0 = now_ms();
      cur_pos = pos0 + n_acc;
      ple.tok_hist[0] = ple_hist_save[0];
      ple.tok_hist[1] = ple_hist_save[1];
      for (int j = 0; j < n_acc; ++j) {
        ple.tok_hist[0] = ple.tok_hist[1];
        ple.tok_hist[1] = (int64_t)tok_v[j];
      }

      if ((!hit_stop && n_out < max_new) || soft_preempt) {
        if (n_acc < M_ver) {
          if (skip_b_wait) b70_submit_recorded_async(b70, &rec_ckpt_replay[n_acc]);
          else if (b70_submit_recorded(b70, &rec_ckpt_replay[n_acc], 10.0) < 0) return -1;
        }
        if (!soft_preempt) {
          if (skip_b_wait) b70_submit_recorded_async(b70, &rec_mtp_post_verify[n_acc]);
          else if (b70_submit_recorded(b70, &rec_mtp_post_verify[n_acc], 10.0) < 0) return -1;
        }
      }
      stats.ms_mtp_rollback += now_ms() - trb0;
      if (hit_stop || soft_preempt) break;
    }
    slots[0].pos = cur_pos;
    slots[0].ple_hist[0] = ple.tok_hist[0];
    slots[0].ple_hist[1] = ple.tok_hist[1];
    return n_out;
  }

  // Batched Multi-Slot Decode Step (M = 1..MAX_SLOTS concurrent requests in ONE B70 + Metal pass!)
  int step_multi(int M, const int *slot_ids, const int *token_ids,
                 const float *temps, const float *top_ps, const int *top_ks,
                 uint64_t *rng_states, int *out_toks) {
    if (!has_multi_slot || M < 1 || M > MAX_SLOTS) return -1;
    int pos_arr[MAX_SLOTS] = {0};
    int kv_base_arr[MAX_SLOTS] = {0};
    for (int m = 0; m < M; ++m) {
      int sl = slot_ids[m];
      if (sl < 0 || sl >= MAX_SLOTS) return -1;
      pos_arr[m]     = slots[sl].pos;
      kv_base_arr[m] = slots[sl].kv_base;
    }
    Top32Pkt pkts[MAX_SLOTS];
    if (step_batch(plan_multi[M], token_ids, true, nullptr, false, pkts, slot_ids, pos_arr, kv_base_arr) != 0) return -1;
    for (int m = 0; m < M; ++m) {
      float temp = temps  ? temps[m]  : 0.0f;
      float tp   = top_ps ? top_ps[m] : 0.95f;
      int   tk   = top_ks ? top_ks[m] : 20;
      uint64_t rng = (rng_states && rng_states[m]) ? rng_states[m] : (0x9e3779b97f4a7c15ULL ^ (uint64_t)(m + 1));
      int ids[32]; float probs[32];
      int n = build_top32_dist(pkts[m], temp, tp, tk, ids, probs);
      out_toks[m] = sample_dist(ids, probs, n, rng);
      if (rng_states) rng_states[m] = rng;
    }
    return 0;
  }

  // Full >1,000 tok/s Prefill into ANY concurrent slot (0..MAX_SLOTS-1) at KV partition `kv_base` (multiple of 4)!
  int slot_prefill(int slot, int kv_base, const int *token_ids, int n_toks,
                   float temperature, float top_p, int top_k, uint64_t seed) {
    if (slot < 0 || slot >= MAX_SLOTS || n_toks <= 0) return -1;
    reset_slot(slot, kv_base);
    if (slot == 0 && kv_base == 0) {
      int first_tok = prefill_sample(token_ids, n_toks, temperature, top_p, top_k, seed);
      if (first_tok < 0) return -1;
      slots[0].pos = cur_pos;
      slots[0].ple_hist[0] = ple.tok_hist[0];
      slots[0].ple_hist[1] = ple.tok_hist[1];
      return first_tok;
    }
    if (!has_multi_slot) return -1;
    int limit = n_toks - 1;
    if (limit >= 4) {
      // Temporarily shift slot VAs + cur_pos + ple + disable MTP so Layer-Major OR plan16/8/4 runs natively on slot `slot`!
      uint64_t saved_ple_va = b_ple_conv_state.va;
      int saved_cur_pos = cur_pos;
      int64_t saved_hist[2] = {ple.tok_hist[0], ple.tok_hist[1]};
      bool saved_mtp = has_mtp;
      struct SavedL { uint64_t cs, s, kk, kv, kp; };
      SavedL saved_l[N_LAYERS];
      b_ple_conv_state.va += (uint64_t)slot * (9ULL * HC_DIM * 4ULL);
      for (int l = 0; l < N_LAYERS; ++l) {
        saved_l[l] = {layers[l].gdn_conv_state, layers[l].gdn_S, layers[l].kv_k, layers[l].kv_v, layers[l].idx_k_pool};
        if (!layers[l].is_qsa) {
          layers[l].gdn_conv_state += (uint64_t)slot * (3ULL * 10240ULL * 4ULL);
          layers[l].gdn_S          += (uint64_t)slot * (48ULL * 128ULL * 128ULL * 4ULL);
        } else {
          layers[l].kv_k += (uint64_t)kv_base * (2ULL * 272ULL);
          layers[l].kv_v += (uint64_t)kv_base * (2ULL * 272ULL);
          if (layers[l].idx_k_pool) layers[l].idx_k_pool += (uint64_t)(kv_base / 4) * (128ULL * 2ULL);
        }
      }
      cur_pos = 0;
      ple.reset();
      has_mtp = false;
      int rc = 0;
      int done_i = 0;
      if (limit >= 64 && has_pf_lm) {
        rc = prefill_layer_major(token_ids, limit);
        done_i = limit;
      } else {
        // Re-record-free fast path: for slot != 0 with 4..63 tokens, use prefill_layer_major directly!
        // prefill_layer_major uses dynamic VAs from layers[l] & b_ple_conv_state (no baked pointers)!
        if (has_pf_lm) {
          rc = prefill_layer_major(token_ids, limit);
          done_i = limit;
        }
      }
      int new_pos = cur_pos;
      int64_t new_h0 = ple.tok_hist[0], new_h1 = ple.tok_hist[1];
      // Restore all base VAs & slot 0 global state!
      b_ple_conv_state.va = saved_ple_va;
      for (int l = 0; l < N_LAYERS; ++l) {
        layers[l].gdn_conv_state = saved_l[l].cs;
        layers[l].gdn_S          = saved_l[l].s;
        layers[l].kv_k           = saved_l[l].kk;
        layers[l].kv_v           = saved_l[l].kv;
        layers[l].idx_k_pool     = saved_l[l].kp;
      }
      cur_pos = saved_cur_pos;
      ple.tok_hist[0] = saved_hist[0];
      ple.tok_hist[1] = saved_hist[1];
      has_mtp = saved_mtp;
      if (rc != 0) return -1;
      slots[slot].pos = new_pos;
      slots[slot].ple_hist[0] = new_h0;
      slots[slot].ple_hist[1] = new_h1;
      for (int i = done_i; i < limit; ++i) {
        int pos1 = slots[slot].pos;
        if (step_batch(plan_multi[1], &token_ids[i], false, nullptr, false, nullptr, &slot, &pos1, &kv_base) != 0) return -1;
      }
    } else {
      for (int i = 0; i < limit; ++i) {
        int pos1 = slots[slot].pos;
        if (step_batch(plan_multi[1], &token_ids[i], false, nullptr, false, nullptr, &slot, &pos1, &kv_base) != 0) return -1;
      }
    }
    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    int first_tok = -1;
    if (step_multi(1, &slot, &token_ids[limit], &temperature, &top_p, &top_k, &rng, &first_tok) != 0) return -1;
    return first_tok;
  }

  // Lossless Greedy MTP Speculative Decoding (K=3/5/7 whole-resident mtp.layers.0 draft + exact rollback!)
  int generate_mtp(int first_tok, int max_new, bool stop_on_eos, int *out_ids) {
    return generate_mtp_stream(first_tok, max_new, stop_on_eos, 0.0f, 1.0f, 0, 0ULL, out_ids, nullptr, nullptr);
  }

  void destroy() {
    nvme_pool.destroy();
    if (amx_inited) { amx_pf.destroy(); amx_inited = false; }
    if (metal) { exl3m_k4_destroy(metal); metal = nullptr; }
    if (nvme_ring) { free(nvme_ring); nvme_ring = nullptr; }
    lru.destroy();
    if (b70) { b70_close(b70); b70 = nullptr; }
    for (size_t i = 0; i < decode_shard_fds.size(); ++i) {
      if (decode_shard_fds[i] >= 0 && (i >= shard_fds.size() || decode_shard_fds[i] != shard_fds[i]))
        close(decode_shard_fds[i]);
    }
    decode_shard_fds.clear();
    for (int fd : shard_fds) if (fd >= 0) close(fd);
    shard_fds.clear();
  }
};

// C API exported for Python OpenAI server (serve_b70.py) & benchmark harnesses!
extern "C" {

Qwen38Engine *q38_create(const char *manifest_path, const char *libusb_path,
                         int b70_experts, int ram_slots, int max_ctx, int whole_layers) {
  auto *e = new Qwen38Engine();
  if (!e->init(manifest_path, libusb_path, b70_experts, ram_slots, max_ctx, whole_layers)) {
    e->destroy(); delete e; return nullptr;
  }
  return e;
}

void q38_reset(Qwen38Engine *e) { e->reset_kv_and_state(); }

int q38_step(Qwen38Engine *e, int token_id, int compute_logits, float *logits_out) {
  return e->step_token(token_id, compute_logits != 0, logits_out);
}

int q38_prefill(Qwen38Engine *e, const int *token_ids, int n_toks, int compute_last_logits, float *logits_out) {
  return e->prefill_tokens(token_ids, n_toks, compute_last_logits != 0, logits_out);
}

int q38_prefill_sample(Qwen38Engine *e, const int *token_ids, int n_toks,
                       float temperature, float top_p, int top_k, uint64_t seed) {
  return e->prefill_sample(token_ids, n_toks, temperature, top_p, top_k, seed);
}

int q38_generate_mtp(Qwen38Engine *e, int first_tok, int max_new, int stop_on_eos, int *out_ids) {
  return e->generate_mtp(first_tok, max_new, stop_on_eos != 0, out_ids);
}

int q38_generate_mtp_stream(Qwen38Engine *e, int first_tok, int max_new, int stop_on_eos,
                            float temperature, float top_p, int top_k, uint64_t seed,
                            int *out_ids, q38_tok_cb cb, void *cb_user) {
  return e->generate_mtp_stream(first_tok, max_new, stop_on_eos != 0,
                                temperature, top_p, top_k, seed, out_ids, cb, cb_user);
}

void q38_slot_reset(Qwen38Engine *e, int slot, int kv_base) { e->reset_slot(slot, kv_base); }

int q38_slot_prefill(Qwen38Engine *e, int slot, int kv_base, const int *token_ids, int n_toks,
                     float temperature, float top_p, int top_k, uint64_t seed) {
  return e->slot_prefill(slot, kv_base, token_ids, n_toks, temperature, top_p, top_k, seed);
}

int q38_step_multi(Qwen38Engine *e, int M, const int *slot_ids, const int *token_ids,
                   const float *temps, const float *top_ps, const int *top_ks,
                   uint64_t *rng_states, int *out_toks) {
  return e->step_multi(M, slot_ids, token_ids, temps, top_ps, top_ks, rng_states, out_toks);
}

int  q38_has_mtp(Qwen38Engine *e)        { return e->has_mtp ? 1 : 0; }
int  q38_has_multi_slot(Qwen38Engine *e) { return e->has_multi_slot ? 1 : 0; }
int  q38_max_slots(Qwen38Engine *e)      { (void)e; return Qwen38Engine::MAX_SLOTS; }
void q38_set_mtp_k(Qwen38Engine *e, int k) { e->mtp_k = (k >= 7) ? 7 : ((k >= 5) ? 5 : 3); }

void q38_get_stats(Qwen38Engine *e, Qwen38Stats *out) { *out = e->stats; }
void q38_reset_stats(Qwen38Engine *e) { e->stats = Qwen38Stats{}; }
int  q38_b70_experts(Qwen38Engine *e) { return e->n_b70_experts; }
int  q38_ram_slots(Qwen38Engine *e)   { return e->n_ram_slots; }
uint64_t q38_b70_promotions(Qwen38Engine *e) { return e->b70_promotions; }
void q38_get_routing_counts(Qwen38Engine *e, uint64_t *out24576) {
  memcpy(out24576, e->router_tot_counts.data(), 24576 * sizeof(uint64_t));
}
void q38_destroy(Qwen38Engine *e) { if (e) { e->destroy(); delete e; } }

} // extern "C"
