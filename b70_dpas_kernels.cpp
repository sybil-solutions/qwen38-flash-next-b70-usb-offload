// b70_dpas_kernels.cpp - Intel Xe2 (BMG-G31 / Arc Pro B70) ESIMD XMX DPAS batched EXL3 K=6 & K=4 GEMM kernels
// For Batched Prefill (M=8..64) AND MTP Speculative Verification (M=2..4)!
// Derived directly from trellis-serve/xpu/csrc/exl3_esimd.h (zero PyTorch, zero SLM, zero barriers).
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <stdint.h>

using namespace sycl::ext::intel::esimd;
using fp16 = sycl::half;

static constexpr float kRsqrt128 = 0.08838834764831845f;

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

ESIMD_INLINE void fwht128(simd<float, 128>& v) {
#define BFLY(H) { \
    auto m = v.template bit_cast_view<float, 128 / (2 * H), 2 * H>(); \
    simd<float, 64> a = m.template select<128 / (2 * H), 1, H, 1>(0, 0).read(); \
    simd<float, 64> b = m.template select<128 / (2 * H), 1, H, 1>(0, H).read(); \
    m.template select<128 / (2 * H), 1, H, 1>(0, 0) = a + b; \
    m.template select<128 / (2 * H), 1, H, 1>(0, H) = a - b; \
  }
  BFLY(1) BFLY(2) BFLY(4) BFLY(8) BFLY(16) BFLY(32) BFLY(64)
#undef BFLY
}

// 1. Batched Hadamard Input -> blocked [K/16, Mp, 16] layout for DPAS!
// Grid 1D = Mp * (K_dim / 128) (pads rows m >= M with zeros!)
struct EsimdHadInBatch {
  const fp16* x;     // [M, K_dim]
  const fp16* suh;   // [K_dim]
  fp16* xh_blk;      // [K_dim/16, Mp, 16]
  int M, K_dim, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int kb_n = K_dim >> 7;
    int kb = id % kb_n;
    int m  = id / kb_n;
    if (m >= Mp) return;
    int kt = K_dim >> 4;
    simd<fp16, 128> vh = 0;
    if (m < M) {
      simd<fp16, 128> xi = block_load<fp16, 128>(x + (size_t)m * K_dim + kb * 128);
      simd<fp16, 128> su = block_load<fp16, 128>(suh + kb * 128);
      simd<float, 128> v = convert<float>(xi * su);
      fwht128(v);
      vh = convert<fp16>(v * kRsqrt128);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      block_store<fp16, 16>(xh_blk + ((size_t)(kb * 8 + i) * Mp + m) * 16, vh.template select<16, 1>(i * 16));
    }
  }
};

// 2. Batched Split-K Reduce + Output Hadamard: Grid 1D = M * (N_dim / 128)
struct EsimdReduceFwhtBatch {
  const float* part; // [P, M, N_dim]
  const fp16* svh;   // [N_dim]
  float* y_out;      // [M, N_dim]
  int M, N_dim, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int nb_n = N_dim >> 7;
    int nb = id % nb_n;
    int m  = id / nb_n;
    if (m >= M) return;
    simd<float, 128> acc = 0.0f;
    for (int p = 0; p < P; ++p) {
      acc += block_load<float, 128>(part + ((size_t)p * M + m) * N_dim + nb * 128);
    }
    fwht128(acc);
    simd<float, 128> sv = convert<float>(block_load<fp16, 128>(svh + nb * 128));
    block_store<float, 128>(y_out + (size_t)m * N_dim + nb * 128, acc * kRsqrt128 * sv);
  }
};

// 3. Generic XMX DPAS EXL3 K-bit Split-K GEMM (K=4 or K=6, MB=4 or MB=8, NT=2 = 32 cols/thread!)
template <int K, int MB, int NT = 2>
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

    simd<float, MB * 16 * NT> acc = 0.0f;
    for (int r = r0; r < r1; ++r) {
      size_t t0 = (size_t)r * tiles_n + tile_n0;
      simd<uint32_t, NT * W> words, prevs;
      load_words<NT, W>(tr + t0 * W, words, prevs);
      if constexpr (PLANAR) { planarize<NT, D, G>(words); planarize<NT, D, G>(prevs); }
      simd<fp16, MB * 16> Am = block_load<fp16, MB * 16>(xh_blk + ((size_t)r * Mp + m0) * 16);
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
        if (m < mrows)
          block_store<float, 16>(part + ((size_t)pid * M + m0 + m) * N_dim + (tile_n0 + j) * 16,
                                 acc.template select<16, 1>((j * MB + m) * 16));
  }
};

struct EsimdDpasK6MB4 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasCore<6, 4, 2>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

struct EsimdDpasK6MB8 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasCore<6, 8, 2>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

struct EsimdDpasK4MB4 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasCore<4, 4, 2>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

struct EsimdDpasK4MB8 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasCore<4, 8, 2>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

struct EsimdDpasK6MB16 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasCore<6, 16, 2>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

struct EsimdDpasK4MB16 {
  const fp16* xh_blk; const uint32_t* tr; float* part; int M, K_dim, N_dim, P, Mp;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    EsimdDpasCore<4, 16, 2>::run(xh_blk, tr, part, M, K_dim, N_dim, P, Mp, it.get_global_id(0));
  }
};

// High-throughput XMX DPAS FP16 dense GEMM for Prefill: Y[M, N] = act(scale * X[M, K] @ W[N, K]^T)
// Supports X as fp16 (x_is_f32=0) or fp32 (x_is_f32=1); act_mode: 0=none, 1=silu, 2=sigmoid.
// Tile: 16 rows x 16 cols per thread (2 x dpas<8,8>!), K % 16 == 0! Grid 1D = ((N+15)/16) * ((M+15)/16).
struct EsimdF16GemmDpas {
  const fp16* W;     // [N, K] row-major fp16
  const void* X;     // [M, K] fp16 or fp32
  float* Y;          // [M, N] fp32
  int M, K_dim, N_dim, x_is_f32, act_mode;
  float scale;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int n_tiles = (N_dim + 15) >> 4;
    int nt = id % n_tiles;
    int mb = id / n_tiles;
    int n0 = nt * 16;
    int m0 = mb * 16;
    if (m0 >= M || n0 >= N_dim) return;
    int mrows = M - m0; if (mrows > 16) mrows = 16;
    int ncols = N_dim - n0; if (ncols > 16) ncols = 16;

    simd<float, 16 * 16> acc = 0.0f;
    for (int k0 = 0; k0 < K_dim; k0 += 16) {
      // Load 16x16 block of W[n0..n0+15, k0..k0+15] into XMX VNNI Bv[8, 32]
      simd<fp16, 256> Bv = 0;
      auto Bm = Bv.bit_cast_view<fp16, 8, 32>();
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        if (n < ncols) {
          simd<fp16, 16> w = block_load<fp16, 16>(W + (size_t)(n0 + n) * K_dim + k0);
          Bm.select<8, 1, 1, 1>(0, n * 2 + 0) = w.select<8, 2>(0);
          Bm.select<8, 1, 1, 1>(0, n * 2 + 1) = w.select<8, 2>(1);
        }
      }
      // Load two 8x16 blocks of X -> 2 x dpas<8, 8> reusing Bv!
      simd<fp16, 8 * 16> A0 = 0;
      if (x_is_f32) {
        const float* xf = reinterpret_cast<const float*>(X);
#pragma unroll
        for (int m = 0; m < 8; ++m)
          if (m < mrows) A0.select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + m) * K_dim + k0));
      } else {
        const fp16* xh = reinterpret_cast<const fp16*>(X);
#pragma unroll
        for (int m = 0; m < 8; ++m)
          if (m < mrows) A0.select<16, 1>(m * 16) = block_load<fp16, 16>(xh + (size_t)(m0 + m) * K_dim + k0);
      }
      auto c0 = acc.select<8 * 16, 1>(0);
      c0 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c0), Bv, A0);

      if (mrows > 8) {
        simd<fp16, 8 * 16> A1 = 0;
        if (x_is_f32) {
          const float* xf = reinterpret_cast<const float*>(X);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            if (8 + m < mrows) A1.select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + 8 + m) * K_dim + k0));
        } else {
          const fp16* xh = reinterpret_cast<const fp16*>(X);
#pragma unroll
          for (int m = 0; m < 8; ++m)
            if (8 + m < mrows) A1.select<16, 1>(m * 16) = block_load<fp16, 16>(xh + (size_t)(m0 + 8 + m) * K_dim + k0);
        }
        auto c1 = acc.select<8 * 16, 1>(8 * 16);
        c1 = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 8 * 16>(c1), Bv, A1);
      }
    }

    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = acc.select<16, 1>(m * 16) * scale;
      if (act_mode == 1) {
        v = v / (1.0f + sycl::ext::intel::esimd::exp(-v));
      } else if (act_mode == 2) {
        v = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
      }
      if (ncols == 16) {
        block_store<float, 16>(Y + (size_t)(m0 + m) * N_dim + n0, v);
      } else {
        for (int n = 0; n < ncols; ++n) Y[(size_t)(m0 + m) * N_dim + n0 + n] = v[n];
      }
    }
  }
};

void instantiate_dpas(sycl::queue& q) {
  sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdHadInBatch{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdReduceFwhtBatch{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdDpasK6MB4{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdDpasK6MB8{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdDpasK4MB4{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdDpasK4MB8{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdDpasK6MB16{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdDpasK4MB16{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdF16GemmDpas{});
}
