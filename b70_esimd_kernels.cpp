// b70_esimd_kernels.cpp - Standalone Intel Xe2 (BMG-G31 / Arc Pro B70) ESIMD EXL3 K=4 & K=6 kernels.
// Derived from trellis-serve/xpu/csrc/exl3_esimd.h (zero PyTorch dependency, zero SLM, zero barriers).
// Compiled via: icpx -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg-g31" -shared -fPIC b70_esimd_kernels.cpp -o b70_esimd_kernels.so
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <stdint.h>

using namespace sycl::ext::intel::esimd;
using fp16 = sycl::half;

static constexpr float kRsqrt128 = 0.08838834764831845f;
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

// Bit-exact MUL1 codebook decode using full-rate 16x16 multiplies + hardware dp4a into IEEE-754 fp16!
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

// Generic M=1 EXL3 K-bit split-K GEMV helper (NT=4 adjacent 16-col tiles = 64 output cols per ESIMD thread!)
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

// 1. ESIMD EXL3 K=6 Split-K GEMV: Grid 1D = (N/64) * P
struct EsimdExl3K6SplitK {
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
    Exl3GemvCore<6, 4>::run_strip(
        xh, tr, part + (size_t)pid * N_dim + strip * 64, N_dim >> 4, strip * 4, r0, r1);
  }
};

// 2. ESIMD EXL3 K=4 Split-K GEMV: Grid 1D = (N/64) * P
struct EsimdExl3K4SplitK {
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
    Exl3GemvCore<4, 4>::run_strip(
        xh, tr, part + (size_t)pid * N_dim + strip * 64, N_dim >> 4, strip * 4, r0, r1);
  }
};

// 3. ESIMD Batched Hot-Expert K=4 Gate+Up Split-K (P=16 splits of 10 tiles, N=640 -> 10 strips):
//    Grid 1D = n_hot * 2 * 16 * 10
struct EsimdMoeK4GuSplitK {
  const fp16* xh_gu;      // [n_hot, 2, 2560]
  const uint64_t* hot_ptrs;
  float* part_gu;         // [n_hot, 2, 16, 640]
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id % 10;
    int rem   = id / 10;
    int pid   = rem & 15;
    rem     >>= 4;
    int is_up = rem & 1;
    int j     = rem >> 1;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(hot_ptrs[j]);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + (is_up ? O_UTR : O_GTR));
    const fp16* xh = xh_gu + (size_t)(j * 2 + is_up) * 2560;
    float* dst = part_gu + ((size_t)(j * 2 + is_up) * 16 + pid) * 640 + strip * 64;
    Exl3GemvCore<4, 4>::run_strip(xh, tr, dst, 40, strip * 4, pid * 10, pid * 10 + 10);
  }
};

// 4. ESIMD Batched Hot-Expert K=4 Down Split-K (P=8 splits of 5 tiles, N=2560 -> 40 strips):
//    Grid 1D = n_hot * 8 * 40
struct EsimdMoeK4DownSplitK {
  const fp16* xh_d;       // [n_hot, 640]
  const uint64_t* hot_ptrs;
  float* part_d;          // [n_hot, 8, 2560]
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int strip = id % 40;
    int rem   = id / 40;
    int pid   = rem & 7;
    int j     = rem >> 3;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(hot_ptrs[j]);
    const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + O_DTR);
    const fp16* xh = xh_d + (size_t)j * 640;
    float* dst = part_d + ((size_t)j * 8 + pid) * 2560 + strip * 64;
    Exl3GemvCore<4, 4>::run_strip(xh, tr, dst, 160, strip * 4, pid * 5, pid * 5 + 5);
  }
};

// 5. ESIMD Hadamard Input: Grid 1D = K_dim / 128
struct EsimdHadIn {
  const fp16* x;
  const fp16* suh;
  fp16* xh;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int blk = it.get_global_id(0);
    simd<fp16, 128> xv = block_load<fp16, 128>(x + blk * 128);
    simd<fp16, 128> sv = block_load<fp16, 128>(suh + blk * 128);
    simd<float, 128> v = convert<float>(xv * sv);
    fwht128(v);
    block_store<fp16, 128>(xh + blk * 128, convert<fp16>(v * kRsqrt128));
  }
};

// 6. ESIMD Split-K Reduce + Output Hadamard: Grid 1D = N_dim / 128
struct EsimdReduceFwht {
  const float* part;
  const fp16* svh;
  float* y_out;
  int N_dim, P;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int blk = it.get_global_id(0);
    simd<float, 128> acc = 0.0f;
    for (int p = 0; p < P; ++p) {
      acc += block_load<float, 128>(part + (size_t)p * N_dim + blk * 128);
    }
    fwht128(acc);
    simd<float, 128> sv = convert<float>(block_load<fp16, 128>(svh + blk * 128));
    block_store<float, 128>(y_out + blk * 128, acc * kRsqrt128 * sv);
  }
};

// Explicit instantiations with grf_size<256> so icpx emits zero-spill BMG-G31 ZEBin kernels cleanly!
void instantiate_all(sycl::queue& q) {
  sycl::ext::oneapi::experimental::properties props{sycl::ext::intel::experimental::grf_size<256>};
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdExl3K6SplitK{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdExl3K4SplitK{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdMoeK4GuSplitK{});
  q.parallel_for(sycl::nd_range<1>(1, 1), props, EsimdMoeK4DownSplitK{});
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdHadIn{});
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdReduceFwht{});
}
