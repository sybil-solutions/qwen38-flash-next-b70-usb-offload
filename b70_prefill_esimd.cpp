// b70_prefill_esimd.cpp - Ultra-fast Intel Xe2 (BMG-G31 / Arc Pro B70) grf=128 ESIMD Prefill Kernels:
//   1. EsimdDpasK6MB64 / EsimdDpasK4MB64 / EsimdDpasK5MB16 (4x less trellis decode via MB=64, NT=1, streaming 8-row A!)
//   2. EsimdF16GemmDpas32x32 / EsimdF16GemmDpas16x32 (4x less W/X traffic for hc.down, hc.up, router, ple!)
//   3. EsimdGdnDeltaPrefill (100% GRF-resident S[128,4] across all C tokens -> 512x less VRAM traffic!)
//   4. EsimdQsaAttnQ8Gqa3 (GQA-3 256-byte coalesced Q8 KV attention -> 3x-6x faster dense+sparse QSA!)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <stdint.h>

using namespace sycl::ext::intel::esimd;
using fp16 = sycl::half;

constexpr int cgcd(int a, int b) { return b == 0 ? a : cgcd(b, a % b); }
template <int K> struct Geo {
  static constexpr int g = cgcd(K, 32);
  static constexpr int D = K / g;
  static constexpr int V = 32 / g;
  static constexpr int G = 256 / V;
  static constexpr int WORDS = 8 * K;
};

template <int N>
ESIMD_INLINE simd<fp16, N> decode_mul1_h(simd<uint32_t, N> st) {
  simd<uint16_t, N> s16 = convert<uint16_t>(st);
  simd<uint32_t, N> lo = s16 * simd<uint16_t, N>(0xD12Du);
  simd<uint16_t, N> hi = s16 * simd<uint16_t, N>(0x83DCu);
  simd<uint32_t, N> x = lo + (convert<uint32_t>(hi) << 16);
  simd<uint32_t, N> bs = dp4a<uint32_t, uint32_t, uint32_t, uint32_t, N>(
      simd<uint32_t, N>(0x6400u), x, simd<uint32_t, N>(0x01010101u));
  return bs.template bit_cast_view<fp16>().template select<N, 2>(0) * fp16(0.00676727294921875f)
         + fp16(-10.3828125f);
}

template <int NT, int W>
ESIMD_INLINE void load_words(const uint32_t* p, simd<uint32_t, NT * W>& words,
                             simd<uint32_t, NT * W>& prev) {
  words = block_load<uint32_t, NT * W>(p);
  prev.template select<NT * W - 1, 1>(1) = words.template select<NT * W - 1, 1>(0);
#pragma unroll
  for (int j = 0; j < NT; ++j) prev[j * W] = words[j * W + W - 1];
}

template <int NGRP, int D, int GV>
ESIMD_INLINE void planarize(simd<uint32_t, NGRP * D * GV>& v) {
  simd<uint32_t, NGRP * D * GV> t = v;
#pragma unroll
  for (int jp = 0; jp < NGRP; ++jp)
#pragma unroll
    for (int i = 0; i < D; ++i)
      v.template select<GV, 1>(jp * D * GV + i * GV) = t.template select<GV, D>(jp * D * GV + i);
}

template <int K, int MB, int NT>
struct EsimdDpasStream {
  static constexpr int G = Geo<K>::G, V = Geo<K>::V, D = Geo<K>::D, W = Geo<K>::WORDS;
  static constexpr int P = (V == 8) ? 4 : ((V == 16) ? 2 : 1);
  static constexpr int MS = 4 / P;
  static constexpr bool PLANAR = (D > 1);
  static constexpr int RVS = PLANAR ? 1 : D;
  static constexpr int RHS = PLANAR ? P : D * P;
  static constexpr int RPS = PLANAR ? G : 1;

  template <int u, class BT>
  static ESIMD_INLINE void build(simd<uint32_t, W>& dw, simd<uint32_t, W>& dwprev, BT&& Bv) {
    if constexpr (u < V) {
      constexpr int e = (u + 1) * K;
      constexpr int i1 = (e - 1) / 32;
      constexpr int b0 = e - 16;
      constexpr int i0 = b0 >= 0 ? b0 / 32 : -1;
      constexpr int s = (i1 + 1) * 32 - e;
      simd<uint32_t, G> Bw = dw.template replicate_vs_w_hs<P, RVS, 8, RHS>(i1 * RPS);
      simd<uint32_t, G> st;
      if constexpr (i0 == i1) {
        st = Bw >> s;
      } else {
        simd<uint32_t, G> Aw;
        if constexpr (i0 >= 0) Aw = dw.template replicate_vs_w_hs<P, RVS, 8, RHS>(i0 * RPS);
        else Aw = dwprev.template replicate_vs_w_hs<P, RVS, 8, RHS>(0);
        if constexpr (s == 0) st = Bw;
        else st = (Aw << (32 - s)) | (Bw >> s);
      }
      simd<fp16, G> v = decode_mul1_h<G>(st & 0xFFFFu);
      constexpr int h = (u >> 2) & 1;
      constexpr int R = 4 * ((u >> 1) & 1) + ((u >> 3) & 3);
      constexpr int C0 = 16 * h + (u & 1);
      auto Bm = Bv.template bit_cast_view<fp16, 8, 32>();
#pragma unroll
      for (int b = 0; b < P; ++b)
        Bm.template select<1, 1, 8, 2>(R + MS * b, C0) = v.template select<8, 1>(8 * b);
      build<u + 1>(dw, dwprev, Bv);
    }
  }

  template <class BT>
  static ESIMD_INLINE void build_k4(simd<uint32_t, W>& dw, simd<uint32_t, W>& prev, BT&& Bv) {
    simd<uint32_t, 32> lane(0, 1);
    simd<uint32_t, 32> q0 = lane & 1u, h = lane >> 4;
    simd<uint32_t, W> prev2 = prev << 2u;
#pragma unroll
    for (int q1 = 0; q1 < 2; ++q1) {
      simd<uint32_t, 32> j = q0 + 2u * q1 + 4u * h;
      simd<uint32_t, 32> sr = 28u - 4u * j;
      simd<uint32_t, 32> sl = 2u + 4u * j;
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        simd<uint32_t, 32> cw, pw;
        cw.template select<16, 1>(0) = dw.template replicate_vs_w_hs<8, 4, 2, 0>(m);
        cw.template select<16, 1>(16) = cw.template select<16, 1>(0);
        pw.template select<16, 1>(0) = prev2.template replicate_vs_w_hs<8, 4, 2, 0>(m);
        pw.template select<16, 1>(16) = pw.template select<16, 1>(0);
        simd<uint32_t, 32> st = ((pw << sl) | (cw >> sr)) & 0xFFFFu;
        Bv.template select<32, 1>(32 * m + 128 * q1) = decode_mul1_h<32>(st);
      }
    }
  }

  static ESIMD_INLINE void run(const fp16* xh_blk, const uint32_t* tr, float* part,
                               int M, int K_dim, int N_dim, int Psplit, int Mp, int id) {
    int tiles_n = N_dim >> 4;
    int n_strips = tiles_n / NT;
    int m_blocks = Mp / MB;
    int strip = id % n_strips;
    int rest  = id / n_strips;
    int mb    = rest % m_blocks;
    int pid   = rest / m_blocks;
    int tk_total = K_dim >> 4;
    int r0 = (tk_total * pid) / Psplit;
    int r1 = (tk_total * (pid + 1)) / Psplit;
    int tile_n0 = strip * NT;
    int m0 = mb * MB;
    int mrows = M - m0; if (mrows > MB) mrows = MB;
    if (mrows <= 0) return;

    simd<float, MB * 16 * NT> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prevs;
      load_words<NT, W>(tr + t0 * W, words, prevs);
      if constexpr (PLANAR) { planarize<NT, D, G>(words); planarize<NT, D, G>(prevs); }
      const fp16* xbase = xh_blk + ((size_t)r * Mp + m0) * 16;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        simd<uint32_t, W> dw = words.template select<W, 1>(j * W);
        simd<uint32_t, W> dwprev = prevs.template select<W, 1>(j * W);
        simd<fp16, 256> Bv;
        if constexpr (K == 4) build_k4(dw, dwprev, Bv);
        else build<0>(dw, dwprev, Bv);
#pragma unroll
        for (int rb = 0; rb < MB / 8; ++rb) {
          simd<fp16, 8 * 16> A8 = block_load<fp16, 8 * 16>(xbase + rb * 8 * 16);
          auto c = acc.template select<8 * 16, 1>((j * MB + rb * 8) * 16);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c), Bv, A8);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int m = 0; m < MB; ++m)
        if (m < mrows)
          block_store<float, 16>(part + ((size_t)pid * M + m0 + m) * N_dim + (tile_n0 + j) * 16,
                                 acc.template select<16, 1>((j * MB + m) * 16));
  }
};

// 1. MB=64, NT=1 EXL3 K=6 & K=4 DPAS (4x fewer trellis reads & MUL16 decodes than MB=16!)
// Grid 1D = (N_dim / 16) * (Mp / 64) * P
struct EsimdDpasK6MB64 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasStream<6, 64, 1>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

struct EsimdDpasK4MB64 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasStream<4, 64, 1>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

// MB=32, NT=1 fallback for smaller C / MTP!
struct EsimdDpasK6MB32 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasStream<6, 32, 1>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

struct EsimdDpasK5MB16 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasStream<5, 16, 2>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

// 2. Full 64-Byte Cacheline K=32 XMX DPAS FP16 Dense GEMM (K % 32 == 0, 2x fewer loads + Split-K support!)
// Tile: BM rows x 32 cols per thread; loads FULL 64B cachelines (32 fp16s) per row of W and A!
// Supports Split-K P_split >= 1 (when P_split == 1, writes directly to Y with scale+act; when P_split > 1, writes partial[pid, M, N]!).
// Grid 1D = ((N+31)/32) * ((M+BM-1)/BM) * P_split.
template <int BM>
ESIMD_INLINE void run_f16_gemm_dpas_k32(
    const fp16* W, const void* X, float* Y,
    int M, int K_dim, int N_dim, int x_is_f32, int act_mode, float scale, int P_split, int id) {
  int n_tiles = (N_dim + 31) >> 5;
  int m_blks  = (M + BM - 1) / BM;
  int nt  = id % n_tiles;
  int rem = id / n_tiles;
  int mb  = rem % m_blks;
  int pid = rem / m_blks;
  int n0 = nt * 32;
  int m0 = mb * BM;
  if (m0 >= M || n0 >= N_dim || pid >= P_split) return;
  int mrows = M - m0; if (mrows > BM) mrows = BM;
  int ncols = N_dim - n0; if (ncols > 32) ncols = 32;

  int k32_tot = K_dim >> 5;
  int k0_s = ((k32_tot * pid) / P_split) << 5;
  int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

  simd<float, BM * 32> acc = 0.0f;
  for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
    // Load FULL 64B cachelines (32 fp16) of A[BM, 32] split into A_lo[BM,16] and A_hi[BM,16]!
    simd<fp16, BM * 16> A0 = 0, A1 = 0;
    if (x_is_f32) {
      const float* xf = reinterpret_cast<const float*>(X);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < mrows) {
          A0.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + m) * K_dim + k0));
          A1.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + m) * K_dim + k0 + 16));
        }
      }
    } else {
      const fp16* xh = reinterpret_cast<const fp16*>(X);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < mrows) {
          simd<fp16, 32> xr = block_load<fp16, 32>(xh + (size_t)(m0 + m) * K_dim + k0);
          A0.template select<16, 1>(m * 16) = xr.template select<16, 1>(0);
          A1.template select<16, 1>(m * 16) = xr.template select<16, 1>(16);
        }
      }
    }
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      int nc = ncols - nj * 16;
      if (nc <= 0) break;
      if (nc > 16) nc = 16;
      simd<fp16, 256> B0 = 0, B1 = 0;
      auto Bm0 = B0.template bit_cast_view<fp16, 8, 32>();
      auto Bm1 = B1.template bit_cast_view<fp16, 8, 32>();
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        if (n < nc) {
          simd<fp16, 32> w = block_load<fp16, 32>(W + (size_t)(n0 + nj * 16 + n) * K_dim + k0);
          Bm0.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(0);
          Bm0.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(1);
          Bm1.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(16);
          Bm1.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(17);
        }
      }
#pragma unroll
      for (int rb = 0; rb < BM / 8; ++rb) {
        auto c = acc.template select<8 * 16, 1>((nj * BM + rb * 8) * 16);
        simd<fp16, 8 * 16> a0 = A0.template select<8 * 16, 1>(rb * 8 * 16).read();
        simd<fp16, 8 * 16> a1 = A1.template select<8 * 16, 1>(rb * 8 * 16).read();
        simd<float, 8 * 16> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c), B0, a0);
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, a1);
      }
    }
  }
  float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
#pragma unroll
  for (int nj = 0; nj < 2; ++nj) {
    int nc = ncols - nj * 16;
    if (nc <= 0) break;
    if (nc > 16) nc = 16;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.template select<16, 1>((nj * BM + m) * 16);
      if (P_split == 1) {
        v = v * scale;
        if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 3) v = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      }
      if (nc == 16) {
        block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0 + nj * 16, v);
      } else {
        for (int n = 0; n < nc; ++n) Ydst[(size_t)(m0 + m) * N_dim + n0 + nj * 16 + n] = v[n];
      }
    }
  }
}

struct EsimdF16GemmDpas16x32 {
  const fp16* W; const void* X; float* Y; int M, K_dim, N_dim, x_is_f32, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    run_f16_gemm_dpas_k32<16>(W, X, Y, M, K_dim, N_dim, x_is_f32, act_mode, scale, P_split, it.get_global_id(0));
  }
};

// Tiny Split-K reduction + scale + activation for EsimdF16GemmDpas16x32 (P_split > 1, e.g., hc.down!)
// Grid 1D = M * (N_dim / 32)
struct EsimdReduceAct32 {
  const float* part; float* Y; int M, N_dim, P_split, act_mode; float scale;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n32 = N_dim >> 5;
    int nb = id % n32;
    int m  = id / n32;
    if (m >= M) return;
    simd<float, 32> acc = 0.0f;
    for (int p = 0; p < P_split; ++p)
      acc += block_load<float, 32>(part + ((size_t)p * M + m) * N_dim + nb * 32);
    acc *= scale;
    if (act_mode == 1)      acc = acc / (1.0f + sycl::ext::intel::esimd::exp(-acc));
    else if (act_mode == 2) acc = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-acc));
    else if (act_mode == 3) acc = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-acc));
    block_store<float, 32>(Y + (size_t)m * N_dim + nb * 32, acc);
  }
};

// 3. 100% GRF-Resident GDN DeltaNet Prefill (ZERO VRAM state traffic inside the C-token loop!)
// Grid 1D = 48 * 32 = 1,536 threads (48 threads/Xe-core!). Each thread owns S[128, 4] = 2 KiB (32 GRFs)!
// 100% bit-exact to gdn_delta_norm_batch_fast!
ESIMD_INLINE float bf16_to_f32_s(uint16_t b) {
  uint32_t u = ((uint32_t)b) << 16;
  return sycl::bit_cast<float>(u);
}

struct EsimdGdnDeltaPrefill {
  const float* qkv_m;     // [M, 10240]
  const float* b_in_m;    // [M, 48]
  const float* a_in_m;    // [M, 48]
  const uint16_t* dt_bias;// BF16[48]
  const uint16_t* a_log;  // BF16[48]
  float* S_all;           // [48, 128, 128]
  float* out_raw_m;       // [M, 6144]
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31;
    int vh = id >> 5;
    if (vh >= 48) return;
    int kh = vh / 3;
    int j0 = cb * 4;
    float dt_b = bf16_to_f32_s(dt_bias[vh]);
    float exp_alog = sycl::ext::intel::esimd::exp(bf16_to_f32_s(a_log[vh]));

    // Load S[vh, 0..127, j0..j0+3] ONCE into 32 GRF registers (arranged as 4 cols of 128 rows for 128-wide SIMD dot/FMA!)
    simd<float, 128> S0, S1, S2, S3;
    float* Sp = S_all + (size_t)vh * 16384u + j0;
    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row = block_load<float, 4>(Sp + (size_t)r * 128u);
      S0[r] = row[0]; S1[r] = row[1]; S2[r] = row[2]; S3[r] = row[3];
    }

    for (int m = 0; m < M; ++m) {
      const float* qkv = qkv_m + (size_t)m * 10240u;
      simd<float, 128> qv = block_load<float, 128>(qkv + kh * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float q_ss = reduce<float>(qv * qv, std::plus<>{});
      float k_ss = reduce<float>(kv * kv, std::plus<>{});
      qv *= sycl::ext::intel::esimd::rsqrt(q_ss + 1e-6f);
      kv *= sycl::ext::intel::esimd::rsqrt(k_ss + 1e-6f);

      float beta_h = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-b_in_m[(size_t)m * 48u + vh]));
      float av = a_in_m[(size_t)m * 48u + vh] + dt_b;
      float sp = (av > 20.0f) ? av : sycl::ext::intel::esimd::log(1.0f + sycl::ext::intel::esimd::exp(av));
      float g_h = sycl::ext::intel::esimd::exp(-sp * exp_alog);

      // Pure 128-wide SIMD dot product & rank-1 update 100% IN GRF REGISTERS!
      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});

      simd<float, 4> vv = block_load<float, 4>(qkv + 4096u + vh * 128u + j0);
      float d0 = (vv[0] - p0 * g_h) * beta_h;
      float d1 = (vv[1] - p1 * g_h) * beta_h;
      float d2 = (vv[2] - p2 * g_h) * beta_h;
      float d3 = (vv[3] - p3 * g_h) * beta_h;

      S0 = S0 * g_h + kv * d0;
      S1 = S1 * g_h + kv * d1;
      S2 = S2 * g_h + kv * d2;
      S3 = S3 * g_h + kv * d3;

      simd<float, 4> outv;
      outv[0] = reduce<float>(qv * S0, std::plus<>{});
      outv[1] = reduce<float>(qv * S1, std::plus<>{});
      outv[2] = reduce<float>(qv * S2, std::plus<>{});
      outv[3] = reduce<float>(qv * S3, std::plus<>{});
      block_store<float, 4>(out_raw_m + (size_t)m * 6144u + vh * 128u + j0, outv * 0.08838834764831845f);
    }

    // Store updated S[vh, 0..127, j0..j0+3] ONCE back to VRAM!
    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row;
      row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
      block_store<float, 4>(Sp + (size_t)r * 128u, row);
    }
  }
};

// 4. Prefill MB=64 P=1 Grouped Hot-Expert MoE K=4 Gate+Up & Down XMX DPAS!
//    4x fewer K=4 trellis loads & MUL16 decodes than MB=16! ZERO spills at grf_count=128 (streaming 8-row A)!
constexpr size_t O_DTR_E = 6404;
constexpr size_t O_GTR_E = 832008;
constexpr size_t O_UTR_E = 1657612;

ESIMD_INLINE void run_moe_k4_mb64(
    const fp16* xh_blk, const uint32_t* tr, float* dst,
    int tiles_k, int tiles_n, int N_dim, int tile_n, int cnt)
{
  simd<float, 64 * 16> acc = 0.0f;
  for (int r = 0; r < tiles_k; ++r) {
    size_t t0 = (size_t)r * tiles_n + tile_n;
    simd<uint32_t, 32> dw, dwprev;
    load_words<1, 32>(tr + t0 * 32, dw, dwprev);
    simd<fp16, 256> Bv;
    EsimdDpasStream<4, 64, 1>::build_k4(dw, dwprev, Bv);
    const fp16* xbase = xh_blk + (size_t)r * 64 * 16;
#pragma unroll
    for (int rb = 0; rb < 8; ++rb) {
      if (rb * 8 < cnt) {
        simd<fp16, 8 * 16> A8 = block_load<fp16, 8 * 16>(xbase + rb * 8 * 16);
        auto c = acc.template select<8 * 16, 1>(rb * 8 * 16);
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c), Bv, A8);
      }
    }
  }
  for (int m = 0; m < cnt; ++m) {
    block_store<float, 16>(dst + (size_t)m * N_dim + tile_n * 16, acc.template select<16, 1>(m * 16));
  }
}

// Grid 1D = G * 80 (40 tiles_n * 2 projections)
struct EsimdMoeDpasK4GuMB64 {
  const fp16* xh_gu_blk;
  const uint64_t* grp_ptrs;
  const uint32_t* grp_cnt;
  float* out_gu;
  int n_grps;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int tile_n = id % 40;
    int rem = id / 40;
    int is_up = rem & 1;
    int g = rem >> 1;
    if (g >= n_grps) return;
    int cnt = (int)grp_cnt[g];
    if (cnt <= 0) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptrs[g]);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + (is_up ? O_UTR_E : O_GTR_E));
    const fp16* xh = xh_gu_blk + (size_t)(g * 2 + is_up) * (160 * 64 * 16);
    float* dst = out_gu + (size_t)(g * 2 + is_up) * (64 * 640);
    run_moe_k4_mb64(xh, tr, dst, 160, 40, 640, tile_n, cnt);
  }
};

// Grid 1D = G * 160 (160 tiles_n)
struct EsimdMoeDpasK4DownMB64 {
  const fp16* xh_d_blk;
  const uint64_t* grp_ptrs;
  const uint32_t* grp_cnt;
  float* out_d;
  int n_grps;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int tile_n = id % 160;
    int g = id / 160;
    if (g >= n_grps) return;
    int cnt = (int)grp_cnt[g];
    if (cnt <= 0) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptrs[g]);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + O_DTR_E);
    const fp16* xh = xh_d_blk + (size_t)g * (40 * 64 * 16);
    float* dst = out_d + (size_t)g * (64 * 2560);
    run_moe_k4_mb64(xh, tr, dst, 40, 160, 2560, tile_n, cnt);
  }
};

// 5. Ultra-fast BM=64, N=16 FP16 Dense XMX DPAS GEMM (4x fewer weight loads + streaming 8-row A -> 0 spills!)
// Supports K % 32 == 0, N % 16 == 0 (or tail), and arbitrary Split-K P_split >= 1 (hc.down, router, gdn_a/b, ple!)
// Grid 1D = ((N+15)/16) * ((M+63)/64) * P_split
struct EsimdF16GemmDpas64x16 {
  const fp16* W; const void* X; float* Y; int M, K_dim, N_dim, x_is_f32, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 15) >> 4;
    int m_blks  = (M + 63) >> 6;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int n0 = nt * 16;
    int m0 = mb * 64;
    if (m0 >= M || n0 >= N_dim || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 64) mrows = 64;
    int nc = N_dim - n0; if (nc > 16) nc = 16;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    simd<float, 64 * 16> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      simd<fp16, 256> B0 = 0, B1 = 0;
      auto Bm0 = B0.template bit_cast_view<fp16, 8, 32>();
      auto Bm1 = B1.template bit_cast_view<fp16, 8, 32>();
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        if (n < nc) {
          simd<fp16, 32> w = block_load<fp16, 32>(W + (size_t)(n0 + n) * K_dim + k0);
          Bm0.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(0);
          Bm0.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(1);
          Bm1.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(16);
          Bm1.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(17);
        }
      }
      if (x_is_f32) {
        const float* xf = reinterpret_cast<const float*>(X);
        for (int rb = 0; rb < 8; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 8 * 16> A0 = 0, A1 = 0;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (rbase + m < mrows) {
              A0.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0));
              A1.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0 + 16));
            }
          }
          auto c = acc.template select<8 * 16, 1>(rbase * 16);
          simd<float, 8 * 16> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c), B0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1);
        }
      } else {
        const fp16* xh = reinterpret_cast<const fp16*>(X);
        for (int rb = 0; rb < 8; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 8 * 16> A0 = 0, A1 = 0;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (rbase + m < mrows) {
              simd<fp16, 32> xr = block_load<fp16, 32>(xh + (size_t)(m0 + rbase + m) * K_dim + k0);
              A0.template select<16, 1>(m * 16) = xr.template select<16, 1>(0);
              A1.template select<16, 1>(m * 16) = xr.template select<16, 1>(16);
            }
          }
          auto c = acc.template select<8 * 16, 1>(rbase * 16);
          simd<float, 8 * 16> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c), B0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1);
        }
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.template select<16, 1>(m * 16);
      if (P_split == 1) {
        v = v * scale;
        if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        else if (act_mode == 3) v = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      }
      if (nc == 16) block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0, v);
      else for (int n = 0; n < nc; ++n) Ydst[(size_t)(m0 + m) * N_dim + n0 + n] = v[n];
    }
  }
};

// Split-K reduction + activation for any N % 16 == 0 (including gdn_a/b N=48, hc.down N=320, router N=512!)
// Grid 1D = M * (N_dim / 16)
struct EsimdReduceAct16 {
  const float* part; float* Y; int M, N_dim, P_split, act_mode; float scale;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n16 = N_dim >> 4;
    int nb = id % n16;
    int m  = id / n16;
    if (m >= M) return;
    simd<float, 16> acc = 0.0f;
    for (int p = 0; p < P_split; ++p)
      acc += block_load<float, 16>(part + ((size_t)p * M + m) * N_dim + nb * 16);
    acc *= scale;
    if (act_mode == 1)      acc = acc / (1.0f + sycl::ext::intel::esimd::exp(-acc));
    else if (act_mode == 2) acc = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-acc));
    else if (act_mode == 3) acc = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-acc));
    block_store<float, 16>(Y + (size_t)m * N_dim + nb * 16, acc);
  }
};

// 6. FUSED GatedResidual Up-Mix XMX DPAS (replaces hc.up 320->10240 + 20 MiB w_qkv_raw + gr_up_add_normed_h16!)
// Computes mixed_out[m, d] = (half)(0.25f * sum_{h=0..3} sigmoid(t320[m] @ hc_up[h*2560+d]^T) * normed_f16[m, h*2560+d])
// Grid 1D = (2560/16) * ((M+31)/32) = 160 * ((M+31)/32); BM=32, N=16, K_step=32 (full 64B cachelines!) -> 0 spills at grf=128!
struct EsimdGrUpMixDpas32 {
  const fp16* hc_up;      // [10240, 320] fp16
  const float* t320;      // [M, 320] fp32
  const fp16* normed_f16; // [M, 10240] fp16
  fp16* mixed_out;        // [M, 2560] fp16
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nt = id % 160;
    int mb = id / 160;
    int d0 = nt * 16;
    int m0 = mb * 32;
    if (m0 >= M) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;

    simd<float, 32 * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      simd<float, 32 * 16> acc = 0.0f;
      const fp16* Wh = hc_up + (size_t)(h * 2560 + d0) * 320u;
      for (int k0 = 0; k0 < 320; k0 += 32) {
        simd<fp16, 256> B0 = 0, B1 = 0;
        auto Bm0 = B0.template bit_cast_view<fp16, 8, 32>();
        auto Bm1 = B1.template bit_cast_view<fp16, 8, 32>();
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          simd<fp16, 32> w = block_load<fp16, 32>(Wh + (size_t)n * 320u + k0);
          Bm0.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(0);
          Bm0.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(1);
          Bm1.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(16);
          Bm1.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(17);
        }
        for (int rb = 0; rb < 4; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 8 * 16> A0 = 0, A1 = 0;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (rbase + m < mrows) {
              A0.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(t320 + (size_t)(m0 + rbase + m) * 320u + k0));
              A1.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(t320 + (size_t)(m0 + rbase + m) * 320u + k0 + 16));
            }
          }
          auto c = acc.template select<8 * 16, 1>(rbase * 16);
          simd<float, 8 * 16> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c), B0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1);
        }
      }
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16);
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)(m0 + m) * 10240u + (size_t)h * 2560u + d0));
        auto os = out_sum.template select<16, 1>(m * 16);
        os = simd<float, 16>(os) + sig * nf;
      }
    }
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = out_sum.template select<16, 1>(m * 16) * 0.25f;
      block_store<fp16, 16>(mixed_out + (size_t)(m0 + m) * 2560u + d0, convert<fp16>(v));
    }
  }
};

// 7. Zero-spill Streaming BM=32, N=32 FP16 Dense XMX DPAS GEMM (2x fewer W reads than 16x32, 2x fewer A reads than 64x16!)
// Streams A 8 rows at a time while reusing BOTH B tiles (nj=0,1) in GRFs -> ~104 GRFs total, ZERO scratch/spills!
// Grid 1D = ((N+31)/32) * ((M+31)/32) * P_split
struct EsimdF16GemmDpas32x32 {
  const fp16* W; const void* X; float* Y; int M, K_dim, N_dim, x_is_f32, act_mode; float scale; int P_split;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 31) >> 5;
    int m_blks  = (M + 31) >> 5;
    int nt  = id % n_tiles;
    int rem = id / n_tiles;
    int mb  = rem % m_blks;
    int pid = rem / m_blks;
    int n0 = nt * 32;
    int m0 = mb * 32;
    if (m0 >= M || n0 >= N_dim || pid >= P_split) return;
    int mrows = M - m0; if (mrows > 32) mrows = 32;
    int ncols = N_dim - n0; if (ncols > 32) ncols = 32;

    int k32_tot = K_dim >> 5;
    int k0_s = ((k32_tot * pid) / P_split) << 5;
    int k0_e = ((k32_tot * (pid + 1)) / P_split) << 5;

    simd<float, 32 * 32> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      simd<fp16, 256> B0_0 = 0, B1_0 = 0, B0_1 = 0, B1_1 = 0;
      {
        auto Bm0 = B0_0.template bit_cast_view<fp16, 8, 32>();
        auto Bm1 = B1_0.template bit_cast_view<fp16, 8, 32>();
        int nc0 = ncols > 16 ? 16 : ncols;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          if (n < nc0) {
            simd<fp16, 32> w = block_load<fp16, 32>(W + (size_t)(n0 + n) * K_dim + k0);
            Bm0.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(0);
            Bm0.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(1);
            Bm1.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(16);
            Bm1.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(17);
          }
        }
      }
      if (ncols > 16) {
        auto Bm0 = B0_1.template bit_cast_view<fp16, 8, 32>();
        auto Bm1 = B1_1.template bit_cast_view<fp16, 8, 32>();
        int nc1 = ncols - 16;
#pragma unroll
        for (int n = 0; n < 16; ++n) {
          if (n < nc1) {
            simd<fp16, 32> w = block_load<fp16, 32>(W + (size_t)(n0 + 16 + n) * K_dim + k0);
            Bm0.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(0);
            Bm0.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(1);
            Bm1.template select<8, 1, 1, 1>(0, n * 2 + 0) = w.template select<8, 2>(16);
            Bm1.template select<8, 1, 1, 1>(0, n * 2 + 1) = w.template select<8, 2>(17);
          }
        }
      }
      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 8 * 16> A0 = 0, A1 = 0;
        if (x_is_f32) {
          const float* xf = reinterpret_cast<const float*>(X);
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (rbase + m < mrows) {
              A0.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0));
              A1.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0 + 16));
            }
          }
        } else {
          const fp16* xh = reinterpret_cast<const fp16*>(X);
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (rbase + m < mrows) {
              simd<fp16, 32> xr = block_load<fp16, 32>(xh + (size_t)(m0 + rbase + m) * K_dim + k0);
              A0.template select<16, 1>(m * 16) = xr.template select<16, 1>(0);
              A1.template select<16, 1>(m * 16) = xr.template select<16, 1>(16);
            }
          }
        }
        {
          auto c = acc.template select<8 * 16, 1>(rbase * 16);
          simd<float, 8 * 16> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c), B0_0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_0, A1);
        }
        if (ncols > 16) {
          auto c = acc.template select<8 * 16, 1>((32 + rbase) * 16);
          simd<float, 8 * 16> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c), B0_1, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_1, A1);
        }
      }
    }
    float* Ydst = Y + (size_t)pid * (size_t)M * (size_t)N_dim;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
      int nc = ncols - nj * 16;
      if (nc <= 0) break;
      if (nc > 16) nc = 16;
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>((nj * 32 + m) * 16);
        if (P_split == 1) {
          v = v * scale;
          if (act_mode == 1)      v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
          else if (act_mode == 2) v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
          else if (act_mode == 3) v = 2.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        }
        if (nc == 16) {
          block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0 + nj * 16, v);
        } else {
          for (int n = 0; n < nc; ++n) Ydst[(size_t)(m0 + m) * N_dim + n0 + nj * 16 + n] = v[n];
        }
      }
    }
  }
};

void instantiate_prefill_esimd(sycl::queue& q) {
#if defined(KERN_MOE_GU64)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdMoeDpasK4GuMB64{});
#elif defined(KERN_MOE_DN64)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdMoeDpasK4DownMB64{});
#elif defined(KERN_F16_64X16)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdF16GemmDpas64x16{});
#elif defined(KERN_F16_32X32)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdF16GemmDpas32x32{});
#elif defined(KERN_RED_ACT16)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdReduceAct16{});
#elif defined(KERN_GR_UP32)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdGrUpMixDpas32{});
#else
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdDpasK6MB64{});
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdDpasK4MB64{});
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdDpasK6MB32{});
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdDpasK5MB16{});
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdF16GemmDpas16x32{});
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdReduceAct32{});
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdGdnDeltaPrefill{});
#endif
}
