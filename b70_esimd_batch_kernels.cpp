// b70_esimd_batch_kernels.cpp - Intel Xe2 (BMG-G31 / Arc Pro B70) ESIMD + XMX DPAS kernels for:
//   1. Grouped Multi-Token Hot-Expert K=4 MoE (EsimdMoeDpasK4Gu, EsimdMoeDpasK4Down) — up to 4 tokens per expert in ONE XMX dpas<8,4>!
//   2. K=5 bpw EXL3 for MTP fc_embedding & fc_hidden (EsimdExl3K5SplitK, EsimdDpasK5MB4)!
// Compiled with grf_size<128> (zero spill!) via icpx + ocloc on sero-omarchy.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <stdint.h>

using namespace sycl::ext::intel::esimd;
using fp16 = sycl::half;

static constexpr uint64_t O_DTR = 6404ULL;
static constexpr uint64_t O_GTR = 832008ULL;
static constexpr uint64_t O_UTR = 1657612ULL;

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

template <int K, int u, int TP, bool PL>
ESIMD_INLINE simd<uint32_t, Geo<K>::G * TP> tile_states(
    simd<uint32_t, Geo<K>::WORDS * TP> dw,
    simd<uint32_t, Geo<K>::WORDS * TP> prev) {
  using Gm = Geo<K>;
  constexpr int D = Gm::D, G = Gm::G * TP;
  constexpr int SS = PL ? 1 : D;
  constexpr int PS = PL ? G : 1;
  constexpr int e = (u + 1) * K;
  constexpr int i1 = (e - 1) / 32;
  constexpr int b0 = e - 16;
  constexpr int i0 = b0 >= 0 ? b0 / 32 : -1;
  constexpr int s = (i1 + 1) * 32 - e;
  simd<uint32_t, G> B = dw.template select<G, SS>(i1 * PS);
  simd<uint32_t, G> st;
  if constexpr (i0 == i1) {
    st = B >> s;
  } else {
    simd<uint32_t, G> A;
    if constexpr (i0 >= 0) A = dw.template select<G, SS>(i0 * PS);
    else A = prev.template select<G, SS>(0);
    if constexpr (s == 0) st = B;
    else st = (A << (32 - s)) | (B >> s);
  }
  return st & 0xFFFFu;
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

// Generic M=1 EXL3 K-bit GEMV core (used for K=5 mtp.fc_embedding!)
template <int K, int NT = 4>
struct Exl3GemvCore {
  static constexpr int G = Geo<K>::G;
  static constexpr int V = Geo<K>::V;
  static constexpr int W = Geo<K>::WORDS;
  static constexpr int D = Geo<K>::D;
  static constexpr bool PLANAR = (D > 1);
  static constexpr int TP = (G >= 32) ? 1 : (32 / G);
  static constexpr int GV = G * TP;
  static constexpr int NP = NT / TP;
  static constexpr int ACC = NP * 2 * GV;

  template <int u>
  static ESIMD_INLINE void step(simd<uint32_t, NT * W>& words, simd<uint32_t, NT * W>& prev,
                                simd<fp16, 16>& xr, simd<fp16, ACC>& hacc) {
    if constexpr (u < V) {
      constexpr int h = (u >> 2) & 1;
      constexpr int P = (V == 8) ? 4 : ((V == 16) ? 2 : 1);
      constexpr int STR = (V == 8) ? 2 : ((V == 16) ? 4 : 1);
      constexpr int R0 = 8 * ((u >> 1) & 1) + 2 * ((u >> 3) & 3) + (u & 1);
#pragma unroll
      for (int jp = 0; jp < NP; ++jp) {
        simd<uint32_t, W * TP> dw = words.template select<W * TP, 1>(jp * W * TP);
        simd<uint32_t, W * TP> pw = prev.template select<W * TP, 1>(jp * W * TP);
        simd<fp16, GV> v = decode_mul1_h<GV>(tile_states<K, u, TP, PLANAR>(dw, pw));
        auto a = hacc.template select<GV, 1>((jp * 2 + h) * GV);
        a += v * xr.template replicate_vs_w_hs<GV / P, 0, P, STR>(R0);
      }
      step<u + 1>(words, prev, xr, hacc);
    }
  }

  static ESIMD_INLINE void run_strip(const fp16* xh, const uint32_t* tr, float* dst64,
                                     int tiles_n, int tile_n0, int r0, int r1) {
    simd<float, ACC> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prev;
      load_words<NT, W>(tr + t0 * W, words, prev);
      if constexpr (PLANAR) { planarize<NP, D, GV>(words); planarize<NP, D, GV>(prev); }
      simd<fp16, 16> xr = block_load<fp16, 16>(xh + (size_t)r * 16);
      simd<fp16, ACC> hacc = 0;
      step<0>(words, prev, xr, hacc);
      acc += convert<float>(hacc);
    }
    constexpr int L = 32 / V;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      simd<float, 16> o;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        int base = ((j / TP) * 2 + h) * GV + (j % TP) * G;
        simd<float, 8> s = acc.template select<8, L>(base);
#pragma unroll
        for (int l = 1; l < L; ++l) s += acc.template select<8, L>(base + l);
        o.template select<8, 1>(h * 8) = s;
      }
      block_store<float, 16>(dst64 + j * 16, o);
    }
  }
};

// Generic XMX DPAS EXL3 K-bit core (MB=4, NT=2 = 32 cols x 4 rows per thread!)
template <int K, int MB = 4, int NT = 2>
struct EsimdDpasCore {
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

  // Run one 4-row x 32-col strip over K-tiles [r0..r1) from blocked xh_blk[K/16, 4, 16] -> out[4, N_dim]
  static ESIMD_INLINE void run_group_strip(
      const fp16* xh_blk, const uint32_t* tr, float* dst_4xN,
      int tiles_n, int N_dim, int tile_n0, int r0, int r1, int cnt)
  {
    simd<float, MB * 16 * NT> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prevs;
      load_words<NT, W>(tr + t0 * W, words, prevs);
      if constexpr (PLANAR) { planarize<NT, D, G>(words); planarize<NT, D, G>(prevs); }
      simd<fp16, MB * 16> Am = block_load<fp16, MB * 16>(xh_blk + (size_t)r * MB * 16);
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        simd<uint32_t, W> dw = words.template select<W, 1>(j * W);
        simd<uint32_t, W> dwprev = prevs.template select<W, 1>(j * W);
        simd<fp16, 256> Bv;
        if constexpr (K == 4) build_k4(dw, dwprev, Bv);
        else build<0>(dw, dwprev, Bv);
        constexpr int RC = (MB < 8) ? MB : 8;
#pragma unroll
        for (int rb = 0; rb < MB / RC; ++rb) {
          auto c = acc.template select<RC * 16, 1>((j * MB + rb * RC) * 16);
          c = xmx::dpas<8, RC, float, float, fp16, fp16>(
              simd<float, RC * 16>(c), simd<fp16, 256>(Bv),
              simd<fp16, RC * 16>(Am.template select<RC * 16, 1>(rb * RC * 16)));
        }
      }
    }
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
      for (int m = 0; m < MB; ++m)
        if (m < cnt)
          block_store<float, 16>(dst_4xN + (size_t)m * N_dim + (tile_n0 + j) * 16,
                                 acc.template select<16, 1>((j * MB + m) * 16));
  }
};

// 1. Grouped Multi-Token MoE K=4 Gate+Up XMX DPAS (P=8 splits of 20 K-tiles, N=640 -> 20 strips of 32 cols!)
//    Grid 1D = max_G * 2 * 8 * 20 (reads n_grps from n_grps_arg if > 0 else *n_grps_ptr!)
//    xh_gu_blk: [G, 2, 160, 4, 16] fp16
//    part_gu:   [G, 2, 8, 4, 640]  fp32
struct EsimdMoeDpasK4Gu {
  const fp16* xh_gu_blk;
  const uint64_t* grp_ptrs;
  const uint32_t* grp_cnt;
  float* part_gu;
  const uint32_t* n_grps_ptr;
  int n_grps_arg;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id    = it.get_global_id(0);
    int strip = id % 20;
    int rem   = id / 20;
    int pid   = rem & 7;
    rem     >>= 3;
    int is_up = rem & 1;
    int g     = rem >> 1;
    int ng    = (n_grps_arg > 0) ? n_grps_arg : (int)(*n_grps_ptr);
    if (g >= ng) return;
    int cnt = (int)grp_cnt[g];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptrs[g]);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + (is_up ? O_UTR : O_GTR));
    const fp16* xh = xh_gu_blk + (size_t)(g * 2 + is_up) * (160 * 4 * 16);
    float* dst = part_gu + ((size_t)(g * 2 + is_up) * 8 + pid) * (4 * 640);
    EsimdDpasCore<4, 4, 2>::run_group_strip(xh, tr, dst, 40, 640, strip * 2, pid * 20, pid * 20 + 20, cnt);
  }
};

// 2. Grouped Multi-Token MoE K=4 Down XMX DPAS (P=4 splits of 10 K-tiles, N=2560 -> 80 strips of 32 cols!)
//    Grid 1D = max_G * 4 * 80
//    xh_d_blk: [G, 40, 4, 16] fp16
//    part_d:   [G, 4, 4, 2560] fp32
struct EsimdMoeDpasK4Down {
  const fp16* xh_d_blk;
  const uint64_t* grp_ptrs;
  const uint32_t* grp_cnt;
  float* part_d;
  const uint32_t* n_grps_ptr;
  int n_grps_arg;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id    = it.get_global_id(0);
    int strip = id % 80;
    int rem   = id / 80;
    int pid   = rem & 3;
    int g     = rem >> 2;
    int ng    = (n_grps_arg > 0) ? n_grps_arg : (int)(*n_grps_ptr);
    if (g >= ng) return;
    int cnt = (int)grp_cnt[g];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptrs[g]);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + O_DTR);
    const fp16* xh = xh_d_blk + (size_t)g * (40 * 4 * 16);
    float* dst = part_d + ((size_t)g * 4 + pid) * (4 * 2560);
    EsimdDpasCore<4, 4, 2>::run_group_strip(xh, tr, dst, 160, 2560, strip * 2, pid * 10, pid * 10 + 10, cnt);
  }
};

// 3. K=5 EXL3 M=1 Split-K GEMV (for MTP fc_embedding [2560 -> 2560]!)
struct EsimdExl3K5SplitK {
  const fp16* xh;
  const uint32_t* tr;
  float* part;
  int K_dim, N_dim, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_strips = N_dim >> 6;
    int strip = id % n_strips;
    int pid   = id / n_strips;
    int tk_total = K_dim >> 4;
    int r0 = (tk_total * pid) / P;
    int r1 = (tk_total * (pid + 1)) / P;
    Exl3GemvCore<5, 4>::run_strip(
        xh, tr, part + (size_t)pid * N_dim + strip * 64, N_dim >> 4, strip * 4, r0, r1);
  }
};

// 4. K=5 EXL3 XMX DPAS MB=4 GEMM (for MTP fc_hidden [4, 2560 -> 4, 2560] AND batched MTP!)
struct EsimdDpasK5MB4 {
  const fp16* xh_blk;
  const uint32_t* tr;
  float* part;
  int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int tiles_n = N_dim >> 4;
    int n_strips = tiles_n / 2;
    int m_blocks = Mp / 4;
    int strip = id % n_strips;
    int rest  = id / n_strips;
    int mb    = rest % m_blocks;
    int pid   = rest / m_blocks;
    int tk_total = K_dim >> 4;
    int r0 = (tk_total * pid) / P;
    int r1 = (tk_total * (pid + 1)) / P;
    int m0 = mb * 4;
    int mrows = M - m0; if (mrows > 4) mrows = 4;
    const fp16* xh = xh_blk; // Note: handles Mp==4 directly or Mp>4 via strided load below!
    if (Mp == 4) {
      EsimdDpasCore<5, 4, 2>::run_group_strip(
          xh, tr, part + ((size_t)pid * M + m0) * N_dim, tiles_n, N_dim, strip * 2, r0, r1, mrows);
      return;
    }
    simd<float, 4 * 16 * 2> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + strip * 2;
      simd<uint32_t, 2 * Geo<5>::WORDS> words, prevs;
      load_words<2, Geo<5>::WORDS>(tr + t0 * Geo<5>::WORDS, words, prevs);
      planarize<2, Geo<5>::D, Geo<5>::G>(words);
      planarize<2, Geo<5>::D, Geo<5>::G>(prevs);
      simd<fp16, 4 * 16> Am = block_load<fp16, 4 * 16>(xh_blk + ((size_t)r * Mp + m0) * 16);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        simd<uint32_t, Geo<5>::WORDS> dw = words.template select<Geo<5>::WORDS, 1>(j * Geo<5>::WORDS);
        simd<uint32_t, Geo<5>::WORDS> dwprev = prevs.template select<Geo<5>::WORDS, 1>(j * Geo<5>::WORDS);
        simd<fp16, 256> Bv;
        EsimdDpasCore<5, 4, 2>::template build<0>(dw, dwprev, Bv);
        auto c = acc.template select<4 * 16, 1>(j * 4 * 16);
        c = xmx::dpas<8, 4, float, float, fp16, fp16>(
            simd<float, 4 * 16>(c), simd<fp16, 256>(Bv), simd<fp16, 4 * 16>(Am));
      }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
      for (int m = 0; m < 4; ++m)
        if (m < mrows)
          block_store<float, 16>(part + ((size_t)pid * M + m0 + m) * N_dim + (strip * 2 + j) * 16,
                                 acc.template select<16, 1>((j * 4 + m) * 16));
  }
};

// 5. Prefill MB=16 P=1 Grouped MoE K=4 Gate+Up XMX DPAS (4x fewer trellis loads, ZERO split-K!)
//    Grid 1D = G * 2 * 20; xh_gu_blk: [G, 2, 160, 16, 16] fp16; out_gu: [G, 2, 16, 640] fp32
struct EsimdMoeDpasK4GuMB16 {
  const fp16* xh_gu_blk;
  const uint64_t* grp_ptrs;
  const uint32_t* grp_cnt;
  float* out_gu;
  int n_grps;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id    = it.get_global_id(0);
    int strip = id % 20;
    int rem   = id / 20;
    int is_up = rem & 1;
    int g     = rem >> 1;
    if (g >= n_grps) return;
    int cnt = (int)grp_cnt[g];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptrs[g]);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + (is_up ? O_UTR : O_GTR));
    const fp16* xh = xh_gu_blk + (size_t)(g * 2 + is_up) * (160 * 16 * 16);
    float* dst = out_gu + (size_t)(g * 2 + is_up) * (16 * 640);
    EsimdDpasCore<4, 16, 2>::run_group_strip(xh, tr, dst, 40, 640, strip * 2, 0, 160, cnt);
  }
};

// 6. Prefill MB=16 P=1 Grouped MoE K=4 Down XMX DPAS (4x fewer trellis loads, ZERO split-K!)
//    Grid 1D = G * 80; xh_d_blk: [G, 40, 16, 16] fp16; out_d: [G, 16, 2560] fp32
struct EsimdMoeDpasK4DownMB16 {
  const fp16* xh_d_blk;
  const uint64_t* grp_ptrs;
  const uint32_t* grp_cnt;
  float* out_d;
  int n_grps;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id    = it.get_global_id(0);
    int strip = id % 80;
    int g     = id / 80;
    if (g >= n_grps) return;
    int cnt = (int)grp_cnt[g];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptrs[g]);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + O_DTR);
    const fp16* xh = xh_d_blk + (size_t)g * (40 * 16 * 16);
    float* dst = out_d + (size_t)g * (16 * 2560);
    EsimdDpasCore<4, 16, 2>::run_group_strip(xh, tr, dst, 160, 2560, strip * 2, 0, 40, cnt);
  }
};

void instantiate_batch_all(sycl::queue& q) {
  sycl::ext::oneapi::experimental::properties p256{sycl::ext::intel::experimental::grf_size<256>};
#if defined(KERN_MOE_GU)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdMoeDpasK4Gu{});
#elif defined(KERN_MOE_DN)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdMoeDpasK4Down{});
#elif defined(KERN_K5_GEMV)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdExl3K5SplitK{});
#elif defined(KERN_K5_DPAS)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdDpasK5MB4{});
#elif defined(KERN_MOE_GU16)
  q.parallel_for(sycl::nd_range<1>(1, 1), p256, EsimdMoeDpasK4GuMB16{});
#elif defined(KERN_MOE_DN16)
  q.parallel_for(sycl::nd_range<1>(1, 1), p256, EsimdMoeDpasK4DownMB16{});
#endif
}
