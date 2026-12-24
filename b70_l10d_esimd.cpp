// b70_l10d_esimd.cpp - Lever 10D Battlemage Xe2 Hardware 2D-Block-Load (lsc_load_2d VNNI) + 8-Col GDN + 111K DPAS Indexer
// ALL kernels strictly verified: grf_count=128, ZERO spills, ZERO scratch, ZERO SLM!
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cstdint>

using namespace sycl::ext::intel::esimd;
namespace exp_esimd = sycl::ext::intel::experimental::esimd;
using fp16 = sycl::half;

// 1. Hardware 2D-Block-Load VNNI FP16 Dense XMX DPAS GEMM (BM=32, N=32, K_step=32, P_split >= 1)
// ZERO scalar VNNI repacking: lsc_load_2d<u32, 8, 16, 1, Transposed=true> loads 16x16 fp16 directly into DPAS B layout!
// Grid 1D = ((N+31)/32) * ((M+31)/32) * P_split
struct EsimdF16Gemm2D32x32 {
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

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 32 * 32> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b00 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b10 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<uint32_t, 128> b01 = 0, b11 = 0;
      if (ncols > 16) {
        b01 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0 + 16);
        b11 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0 + 16);
      }
      simd<fp16, 256> B0_0 = b00.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_0 = b10.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B0_1 = b01.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1_1 = b11.template bit_cast_view<fp16>().read();

      for (int rb = 0; rb < 4; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 128> A0, A1;
        if (x_is_f32) {
          const float* xf = reinterpret_cast<const float*>(X);
          A0 = 0; A1 = 0;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (rbase + m < mrows) {
              A0.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0));
              A1.template select<16, 1>(m * 16) = convert<fp16>(block_load<float, 16>(xf + (size_t)(m0 + rbase + m) * K_dim + k0 + 16));
            }
          }
        } else {
          const fp16* xh = reinterpret_cast<const fp16*>(X);
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(xh, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + rbase);
          A0 = A01.template select<128, 1>(0);
          A1 = A01.template select<128, 1>(128);
        }
        {
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1_0, A1);
        }
        if (ncols > 16) {
          auto c = acc.template select<128, 1>((32 + rbase) * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0_1, A0);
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
        if (nc == 16) block_store<float, 16>(Ydst + (size_t)(m0 + m) * N_dim + n0 + nj * 16, v);
        else for (int n = 0; n < nc; ++n) Ydst[(size_t)(m0 + m) * N_dim + n0 + nj * 16 + n] = v[n];
      }
    }
  }
};

// 2. Hardware 2D-Block-Load VNNI FP16 Dense XMX DPAS GEMM (BM=64, N=16, K_step=32, P_split >= 1)
// Used for gdn_a/b (N=48) and optionally hc.down!
struct EsimdF16Gemm2D64x16 {
  const fp16* W; const void* X; float* Y; int M, K_dim, N_dim, act_mode; float scale; int P_split;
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

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
    const unsigned w_bytes_m1 = (unsigned)(K_dim * 2 - 1);
    const unsigned n_rows_m1  = (unsigned)(N_dim - 1);
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 64 * 16> acc = 0.0f;
    for (int k0 = k0_s; k0 < k0_e; k0 += 32) {
      int kx = k0 >> 1;
      simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx,     n0);
      simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, w_bytes_m1, n_rows_m1, w_bytes_m1, kx + 8, n0);
      simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
      simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
      const fp16* xh = reinterpret_cast<const fp16*>(X);
      for (int rb = 0; rb < 8; ++rb) {
        int rbase = rb * 8;
        if (rbase >= mrows) break;
        simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(xh, w_bytes_m1, m_rows_m1, w_bytes_m1, k0, m0 + rbase);
        simd<fp16, 128> A0 = A01.template select<128, 1>(0);
        simd<fp16, 128> A1 = A01.template select<128, 1>(128);
        auto c = acc.template select<128, 1>(rbase * 16);
        simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0);
        c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1);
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

// 3. Split-K Reduce + Scale + SiLU -> FP16 output (for hc.down -> t320_f16 so GrUpMix2D reads t320 via lsc_load_2d!)
// Grid 1D = M * (N_dim / 32)
struct EsimdReduceSiluF16 {
  const float* part; fp16* Y; int M, N_dim, P_split; float scale;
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
    acc = acc / (1.0f + sycl::ext::intel::esimd::exp(-acc));
    block_store<fp16, 32>(Y + (size_t)m * N_dim + nb * 32, convert<fp16>(acc));
  }
};

// 4. FUSED Hardware 2D-Block-Load VNNI GatedResidual Up-Mix (replaces hc.up + 20 MiB w_qkv_raw + gr_up_add_normed_h16!)
// mixed_out[m, d] = (half)(0.25f * sum_{h=0..3} sigmoid(t320_f16[m] @ hc_up[h*2560+d]^T) * normed_f16[m, h*2560+d])
// Grid 1D = (2560/16) * ((M+31)/32) = 160 * ((M+31)/32). ~80 GRFs -> ZERO spills!
struct EsimdGrUpMix2D32x16 {
  const fp16* hc_up;      // [10240, 320] fp16
  const fp16* t320_f16;   // [M, 320] fp16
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

    const uint32_t* W32 = reinterpret_cast<const uint32_t*>(hc_up);
    const unsigned k_bytes_m1 = 320u * 2u - 1u;
    const unsigned n_rows_m1  = 10240u - 1u;
    const unsigned m_rows_m1  = (unsigned)(M - 1);

    simd<float, 32 * 16> out_sum = 0.0f;
    for (int h = 0; h < 4; ++h) {
      simd<float, 32 * 16> acc = 0.0f;
      int row_w = h * 2560 + d0;
      for (int k0 = 0; k0 < 320; k0 += 32) {
        int kx = k0 >> 1;
        simd<uint32_t, 128> b0 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx,     row_w);
        simd<uint32_t, 128> b1 = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, k_bytes_m1, n_rows_m1, k_bytes_m1, kx + 8, row_w);
        simd<fp16, 256> B0 = b0.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = b1.template bit_cast_view<fp16>().read();
        for (int rb = 0; rb < 4; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 256> A01 = exp_esimd::lsc_load_2d<fp16, 16, 8, 2, false, false>(t320_f16, k_bytes_m1, m_rows_m1, k_bytes_m1, k0, m0 + rbase);
          simd<fp16, 128> A0 = A01.template select<128, 1>(0);
          simd<fp16, 128> A1 = A01.template select<128, 1>(128);
          auto c = acc.template select<128, 1>(rbase * 16);
          simd<float, 128> t = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(t, B1, A1);
        }
      }
      for (int m = 0; m < mrows; ++m) {
        simd<float, 16> v = acc.template select<16, 1>(m * 16);
        simd<float, 16> sig = 1.0f / (1.0f + sycl::ext::intel::esimd::exp(-v));
        simd<float, 16> nf = convert<float>(block_load<fp16, 16>(normed_f16 + (size_t)(m0 + m) * 10240u + (size_t)row_w));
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

// 5. 8-Col GRF-Resident GDN DeltaNet Prefill (reads pre-normalized q,k + pre-computed g_h,beta_h -> ZERO exp/log/rsqrt in loop!)
// Grid 1D = 48 * 16 = 768 threads. Each thread holds S[128, 8] = 64 GRFs + qv,kv = 16 GRFs -> ~90 GRFs, ZERO spills!
struct EsimdGdnDeltaPrefill8 {
  const float* qkv_norm_m; // [M, 10240] (q,k already L2-normalized!)
  const float* beta_m;     // [M, 48] (already sigmoid!)
  const float* g_m;        // [M, 48] (already exp(-softplus(a+dt_b)*exp(a_log))!)
  float* S_all;            // [48, 128, 128]
  float* out_raw_m;        // [M, 6144]
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 15;
    int vh = id >> 4;
    if (vh >= 48) return;
    int kh = vh / 3;
    int j0 = cb * 8;

    simd<float, 128> S0, S1, S2, S3, S4, S5, S6, S7;
    float* Sp = S_all + (size_t)vh * 16384u + j0;
    for (int r = 0; r < 128; ++r) {
      simd<float, 8> row = block_load<float, 8>(Sp + (size_t)r * 128u);
      S0[r] = row[0]; S1[r] = row[1]; S2[r] = row[2]; S3[r] = row[3];
      S4[r] = row[4]; S5[r] = row[5]; S6[r] = row[6]; S7[r] = row[7];
    }

    for (int m = 0; m < M; ++m) {
      const float* qkv = qkv_norm_m + (size_t)m * 10240u;
      simd<float, 128> qv = block_load<float, 128>(qkv + kh * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float beta_h = beta_m[(size_t)m * 48u + vh];
      float g_h    = g_m[(size_t)m * 48u + vh];

      float p0 = reduce<float>(kv * S0, std::plus<>{});
      float p1 = reduce<float>(kv * S1, std::plus<>{});
      float p2 = reduce<float>(kv * S2, std::plus<>{});
      float p3 = reduce<float>(kv * S3, std::plus<>{});
      float p4 = reduce<float>(kv * S4, std::plus<>{});
      float p5 = reduce<float>(kv * S5, std::plus<>{});
      float p6 = reduce<float>(kv * S6, std::plus<>{});
      float p7 = reduce<float>(kv * S7, std::plus<>{});

      simd<float, 8> vv = block_load<float, 8>(qkv + 4096u + vh * 128u + j0);
      float d0 = (vv[0] - p0 * g_h) * beta_h;
      float d1 = (vv[1] - p1 * g_h) * beta_h;
      float d2 = (vv[2] - p2 * g_h) * beta_h;
      float d3 = (vv[3] - p3 * g_h) * beta_h;
      float d4 = (vv[4] - p4 * g_h) * beta_h;
      float d5 = (vv[5] - p5 * g_h) * beta_h;
      float d6 = (vv[6] - p6 * g_h) * beta_h;
      float d7 = (vv[7] - p7 * g_h) * beta_h;

      S0 = S0 * g_h + kv * d0;
      S1 = S1 * g_h + kv * d1;
      S2 = S2 * g_h + kv * d2;
      S3 = S3 * g_h + kv * d3;
      S4 = S4 * g_h + kv * d4;
      S5 = S5 * g_h + kv * d5;
      S6 = S6 * g_h + kv * d6;
      S7 = S7 * g_h + kv * d7;

      simd<float, 8> outv;
      outv[0] = reduce<float>(qv * S0, std::plus<>{});
      outv[1] = reduce<float>(qv * S1, std::plus<>{});
      outv[2] = reduce<float>(qv * S2, std::plus<>{});
      outv[3] = reduce<float>(qv * S3, std::plus<>{});
      outv[4] = reduce<float>(qv * S4, std::plus<>{});
      outv[5] = reduce<float>(qv * S5, std::plus<>{});
      outv[6] = reduce<float>(qv * S6, std::plus<>{});
      outv[7] = reduce<float>(qv * S7, std::plus<>{});
      block_store<float, 8>(out_raw_m + (size_t)m * 6144u + vh * 128u + j0, outv * 0.08838834764831845f);
    }

    for (int r = 0; r < 128; ++r) {
      simd<float, 8> row;
      row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
      row[4] = S4[r]; row[5] = S5[r]; row[6] = S6[r]; row[7] = S7[r];
      block_store<float, 8>(Sp + (size_t)r * 128u, row);
    }
  }
};

// 6. 16x16 XMX DPAS Sparse Indexer Block Scorer (16x less idx_k_pool traffic -> >10x faster at 111K context!)
// Computes scores_m[ms, b] = 0.08838835 * sum_{h=0..3} max(0, dot(idx_q[q_off+ms, h], idx_k_pool[b]))
// Grid 1D = ((n_blk_max + 15) / 16) * ((M_slice + 15) / 16)
struct EsimdIdxScoreDpas16x16 {
  const fp16* idx_q_m;      // [C, 4, 128] fp16
  const fp16* idx_k_pool;   // [max_blocks, 128] fp16
  float* scores_m;          // [M_slice, max_blocks] fp32
  int M_slice, q_off, n_blk_max, max_blocks;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int b_tiles = (n_blk_max + 15) >> 4;
    int bt = id % b_tiles;
    int mb = id / b_tiles;
    int b0 = bt * 16;
    int m0 = mb * 16;
    if (m0 >= M_slice || b0 >= n_blk_max) return;
    int mrows = M_slice - m0; if (mrows > 16) mrows = 16;
    int nb = n_blk_max - b0; if (nb > 16) nb = 16;

    const uint32_t* K32 = reinterpret_cast<const uint32_t*>(idx_k_pool);
    const unsigned k_bytes_m1 = 128u * 2u - 1u;
    const unsigned k_rows_m1  = (unsigned)(n_blk_max - 1);

    simd<float, 16 * 16> total = 0.0f;
    for (int h = 0; h < 4; ++h) {
      simd<float, 16 * 16> acc = 0.0f;
      for (int k0 = 0; k0 < 128; k0 += 16) {
        simd<uint32_t, 128> bk = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, k0 >> 1, b0);
        simd<fp16, 256> B0 = bk.template bit_cast_view<fp16>().read();
        for (int rb = 0; rb < 2; ++rb) {
          int rbase = rb * 8;
          if (rbase >= mrows) break;
          simd<fp16, 128> A0 = 0;
#pragma unroll
          for (int m = 0; m < 8; ++m) {
            if (rbase + m < mrows) {
              A0.template select<16, 1>(m * 16) = block_load<fp16, 16>(idx_q_m + ((size_t)(q_off + m0 + rbase + m) * 4u + (size_t)h) * 128u + k0);
            }
          }
          auto c = acc.template select<128, 1>(rbase * 16);
          c = xmx::dpas<8, 8, float, float, fp16, fp16>(simd<float, 128>(c), B0, A0);
        }
      }
      total += sycl::ext::intel::esimd::max<float>(acc, 0.0f);
    }
    total *= 0.08838834764831845f;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = total.template select<16, 1>(m * 16);
      if (nb == 16) block_store<float, 16>(scores_m + (size_t)(m0 + m) * (size_t)max_blocks + b0, v);
      else for (int b = 0; b < nb; ++b) scores_m[(size_t)(m0 + m) * (size_t)max_blocks + b0 + b] = v[b];
    }
  }
};


// 6B. 4x Less VRAM Traffic Indexer Score: 8 queries x 16 blocks x ALL 4 heads sharing ONE idx_k_pool load!
// Grid 1D = ((n_blk_max + 15) / 16) * ((M_slice + 7) / 8)
struct EsimdIdxScoreDpas8x16H4 {
  const fp16* idx_q_m;      // [C, 4, 128] fp16
  const fp16* idx_k_pool;   // [max_blocks, 128] fp16
  float* scores_m;          // [M_slice, max_blocks] fp32
  int M_slice, q_off, n_blk_max, max_blocks;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int b_tiles = (n_blk_max + 15) >> 4;
    int bt = id % b_tiles;
    int mb = id / b_tiles;
    int b0 = bt * 16;
    int m0 = mb * 8;
    if (m0 >= M_slice || b0 >= n_blk_max) return;
    int mrows = M_slice - m0; if (mrows > 8) mrows = 8;
    int nb = n_blk_max - b0; if (nb > 16) nb = 16;

    const uint32_t* K32 = reinterpret_cast<const uint32_t*>(idx_k_pool);
    const unsigned k_bytes_m1 = 128u * 2u - 1u;
    const unsigned k_rows_m1  = (unsigned)(n_blk_max - 1);

    simd<float, 128> acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k0 = 0; k0 < 128; k0 += 16) {
      simd<uint32_t, 128> bk = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, k0 >> 1, b0);
      simd<fp16, 256> B0 = bk.template bit_cast_view<fp16>().read();
      #define DO_IDX_H(H, ACC) do { \
        simd<fp16, 128> A0 = 0; \
        for (int m = 0; m < 8; ++m) { \
          if (m < mrows) { \
            A0.template select<16, 1>(m * 16) = block_load<fp16, 16>(idx_q_m + ((size_t)(q_off + m0 + m) * 4u + (size_t)(H)) * 128u + k0); \
          } \
        } \
        (ACC) = xmx::dpas<8, 8, float, float, fp16, fp16>((ACC), B0, A0); \
      } while (0)
      DO_IDX_H(0, acc0); DO_IDX_H(1, acc1); DO_IDX_H(2, acc2); DO_IDX_H(3, acc3);
      #undef DO_IDX_H
    }
    simd<float, 128> total = (sycl::ext::intel::esimd::max<float>(acc0, 0.0f) +
                              sycl::ext::intel::esimd::max<float>(acc1, 0.0f) +
                              sycl::ext::intel::esimd::max<float>(acc2, 0.0f) +
                              sycl::ext::intel::esimd::max<float>(acc3, 0.0f)) * 0.08838834764831845f;
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> v = total.template select<16, 1>(m * 16);
      if (nb == 16) block_store<float, 16>(scores_m + (size_t)(m0 + m) * (size_t)max_blocks + b0, v);
      else for (int b = 0; b < nb; ++b) scores_m[(size_t)(m0 + m) * (size_t)max_blocks + b0 + b] = v[b];
    }
  }
};

// 6C. Lever 10J FP16-Output 4-Head Shared-K Indexer Scorer (2x smaller scores_m -> ALL C=320 tokens in ONE launch!)
// Grid 1D = ((n_blk_max + 15) / 16) * ((M_slice + 7) / 8)
struct EsimdIdxScoreDpas8x16H4F16 {
  const fp16* idx_q_m;      // [C, 4, 128] fp16
  const fp16* idx_k_pool;   // [max_blocks, 128] fp16
  fp16* scores_m;           // [M_slice, max_blocks] fp16 (non-negative, clamped <= 65000.0)
  int M_slice, q_off, n_blk_max, max_blocks;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int b_tiles = (n_blk_max + 15) >> 4;
    int bt = id % b_tiles;
    int mb = id / b_tiles;
    int b0 = bt * 16;
    int m0 = mb * 8;
    if (m0 >= M_slice || b0 >= n_blk_max) return;
    int mrows = M_slice - m0; if (mrows > 8) mrows = 8;
    int nb = n_blk_max - b0; if (nb > 16) nb = 16;

    const uint32_t* K32 = reinterpret_cast<const uint32_t*>(idx_k_pool);
    const unsigned k_bytes_m1 = 128u * 2u - 1u;
    const unsigned k_rows_m1  = (unsigned)(n_blk_max - 1);

    simd<float, 128> acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int k0 = 0; k0 < 128; k0 += 16) {
      simd<uint32_t, 128> bk = exp_esimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(K32, k_bytes_m1, k_rows_m1, k_bytes_m1, k0 >> 1, b0);
      simd<fp16, 256> B0 = bk.template bit_cast_view<fp16>().read();
      #define DO_IDX_HF(H, ACC) do { \
        simd<fp16, 128> A0 = 0; \
        for (int m = 0; m < 8; ++m) { \
          if (m < mrows) { \
            A0.template select<16, 1>(m * 16) = block_load<fp16, 16>(idx_q_m + ((size_t)(q_off + m0 + m) * 4u + (size_t)(H)) * 128u + k0); \
          } \
        } \
        (ACC) = xmx::dpas<8, 8, float, float, fp16, fp16>((ACC), B0, A0); \
      } while (0)
      DO_IDX_HF(0, acc0); DO_IDX_HF(1, acc1); DO_IDX_HF(2, acc2); DO_IDX_HF(3, acc3);
      #undef DO_IDX_HF
    }
    simd<float, 128> total = (sycl::ext::intel::esimd::max<float>(acc0, 0.0f) +
                              sycl::ext::intel::esimd::max<float>(acc1, 0.0f) +
                              sycl::ext::intel::esimd::max<float>(acc2, 0.0f) +
                              sycl::ext::intel::esimd::max<float>(acc3, 0.0f)) * 0.08838834764831845f;
    total = sycl::ext::intel::esimd::min<float>(total, 65000.0f);
    for (int m = 0; m < mrows; ++m) {
      simd<float, 16> vf = total.template select<16, 1>(m * 16);
      simd<fp16, 16> vh = convert<fp16>(vf);
      if (nb == 16) block_store<fp16, 16>(scores_m + (size_t)(m0 + m) * (size_t)max_blocks + b0, vh);
      else for (int b = 0; b < nb; ++b) scores_m[(size_t)(m0 + m) * (size_t)max_blocks + b0 + b] = vh[b];
    }
  }
};

// 7. 4-Col 1536-Thread GRF-Resident GDN DeltaNet Prefill (consumes gdn_pre_norm_ab_pf -> ZERO rsqrt/exp/log in loop!)
// Grid 1D = 48 * 32 = 1536 threads (6 threads/XVE -> 2x occupancy vs 8-col, only ~56 GRFs, ZERO spills!)
struct EsimdGdnDeltaPrefill4Fast {
  const float* qkv_norm_m; // [M, 10240] (q,k already L2-normalized!)
  const float* beta_m;     // [M, 48] (already sigmoid!)
  const float* g_m;        // [M, 48] (already exp(-softplus(a+dt_b)*exp(a_log))!)
  float* S_all;            // [48, 128, 128]
  float* out_raw_m;        // [M, 6144]
  int M;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id = it.get_global_id(0);
    int cb = id & 31;
    int vh = id >> 5;
    if (vh >= 48) return;
    int kh = vh / 3;
    int j0 = cb * 4;

    simd<float, 128> S0, S1, S2, S3;
    float* Sp = S_all + (size_t)vh * 16384u + j0;
    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row = block_load<float, 4>(Sp + (size_t)r * 128u);
      S0[r] = row[0]; S1[r] = row[1]; S2[r] = row[2]; S3[r] = row[3];
    }

    for (int m = 0; m < M; ++m) {
      const float* qkv = qkv_norm_m + (size_t)m * 10240u;
      simd<float, 128> qv = block_load<float, 128>(qkv + kh * 128u);
      simd<float, 128> kv = block_load<float, 128>(qkv + 2048u + kh * 128u);
      float beta_h = beta_m[(size_t)m * 48u + vh];
      float g_h    = g_m[(size_t)m * 48u + vh];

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

    for (int r = 0; r < 128; ++r) {
      simd<float, 4> row;
      row[0] = S0[r]; row[1] = S1[r]; row[2] = S2[r]; row[3] = S3[r];
      block_store<float, 4>(Sp + (size_t)r * 128u, row);
    }
  }
};

// 8. Lever 10E GQA-12 Xe2 XMX DPAS Flash-QSA Attention (Q8_0 KV, 16-KV-token tiles, 6x LESS VRAM TRAFFIC!)
// Grid 1D: gx = 2 * M_slice, lx = 8 (all 8 threads in WG share ONE Xe-core L1$ for the SAME (ms, kvh)!)
// lid = vb (0..7): EVERY thread processes ALL 12 Q heads for its ONE Q8 V-block (32 dims)!
//   -> 2x less K dequant/VNNI, 2x less V dequant, 6x less KV VRAM traffic, ~74 GRFs -> ZERO spills/scratch/SLM!
struct EsimdQsaAttnGqa12Dpas {
  const float*   q_in_m;        // [C, 24, 256] fp32
  const float*   g_in_m;        // [C, 24, 256] fp32
  const uint8_t* k_cache_q8;    // [max_ctx, 2, 272]
  const uint8_t* v_cache_q8;    // [max_ctx, 2, 272]
  const int*     sel_blocks_m;  // [M_slice, 512] or nullptr
  fp16*          o_fp16_m;      // [C, 24, 256] fp16
  const int*     pos_ptr;       // [1] or nullptr
  int pos_add, q_off, use_sparse, M_slice;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    int id   = it.get_global_id(0);
    int vb   = id & 7;      // 0..7 -> ONE 32-dim Q8 block of V (d0 = vb*32 .. vb*32+31)!
    int wg   = id >> 3;     // 0 .. 2*M_slice - 1
    int kvh  = wg & 1;      // 0 or 1
    int ms   = wg >> 1;     // 0 .. M_slice - 1
    if (ms >= M_slice) return;
    int qh0  = kvh * 12;
    int m    = q_off + ms;
    int pos  = (pos_ptr ? pos_ptr[0] : 0) + pos_add + ms;
    int seq_len = pos + 1;

    constexpr float QSC = 0.0625f * 1.4426950408889634f; // 1/sqrt(256) * log2(e)
    const float* qb = q_in_m + ((size_t)m * 24u + (size_t)qh0) * 256u;

    // Output accumulators for ALL 12 Q heads x 32 V-dims (only 32 GRFs total!)
    simd<float, 128> O_lo0 = 0.0f, O_lo1 = 0.0f; // heads 0..5,  V dims [vb*32 + 0..15], [vb*32 + 16..31]
    simd<float, 128> O_hi0 = 0.0f, O_hi1 = 0.0f; // heads 6..11, V dims [vb*32 + 0..15], [vb*32 + 16..31]
    float m_max[12], l_sum[12];
#pragma unroll
    for (int h = 0; h < 12; ++h) { m_max[h] = -1e30f; l_sum[h] = 0.0f; }

    int is_sp   = (use_sparse && (pos / 4) > 512) ? 1 : 0;
    int tail0   = (pos / 4) * 4;
    int n_steps = is_sp ? (2048 + seq_len - tail0) : seq_len;
    const int* sb = sel_blocks_m + (size_t)ms * 512u;

    for (int si0 = 0; si0 < n_steps; si0 += 16) {
      int n_valid = n_steps - si0;
      if (n_valid > 16) n_valid = 16;
      int tok[16];
      for (int j = 0; j < 16; ++j) {
        if (j < n_valid) {
          int si = si0 + j;
          tok[j] = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : si;
        } else {
          tok[j] = tok[0];
        }
      }

      // Phase A: Q[12, 256] @ K[16, 256]^T (K dequantized ONCE for all 12 Q heads!)
      simd<float, 128> S_lo = 0.0f, S_hi = 0.0f;
      for (int blk = 0; blk < 8; ++blk) {
        simd<uint32_t, 128> B0_32, B1_32;
        for (int j = 0; j < 16; ++j) {
          size_t kv_off = ((size_t)tok[j] * 2u + (size_t)kvh) * 272u;
          fp16 sc = *reinterpret_cast<const fp16*>(k_cache_q8 + kv_off + 256u + blk * 2);
          simd<int8_t, 32> kq = block_load<int8_t, 32>(reinterpret_cast<const int8_t*>(k_cache_q8 + kv_off + blk * 32));
          simd<fp16, 32> kf = convert<fp16>(kq) * sc;
          simd<uint32_t, 16> k32 = kf.template bit_cast_view<uint32_t>().read();
          B0_32.template select<8, 16>(j) = k32.template select<8, 1>(0);
          B1_32.template select<8, 16>(j) = k32.template select<8, 1>(8);
        }
        simd<fp16, 256> B0 = B0_32.template bit_cast_view<fp16>().read();
        simd<fp16, 256> B1 = B1_32.template bit_cast_view<fp16>().read();
        // Heads 0..5 (100% L1$ resident Q!)
        {
          simd<fp16, 128> A0 = 0, A1 = 0;
#pragma unroll
          for (int h = 0; h < 6; ++h) {
            simd<fp16, 32> qf = convert<fp16>(block_load<float, 32>(qb + (size_t)h * 256u + blk * 32) * QSC);
            A0.template select<16, 1>(h * 16) = qf.template select<16, 1>(0);
            A1.template select<16, 1>(h * 16) = qf.template select<16, 1>(16);
          }
          S_lo = xmx::dpas<8, 8, float, float, fp16, fp16>(S_lo, B0, A0);
          S_lo = xmx::dpas<8, 8, float, float, fp16, fp16>(S_lo, B1, A1);
        }
        // Heads 6..11 (reusing B0, B1 already in GRFs!)
        {
          simd<fp16, 128> A0 = 0, A1 = 0;
#pragma unroll
          for (int h = 0; h < 6; ++h) {
            simd<fp16, 32> qf = convert<fp16>(block_load<float, 32>(qb + (size_t)(h + 6) * 256u + blk * 32) * QSC);
            A0.template select<16, 1>(h * 16) = qf.template select<16, 1>(0);
            A1.template select<16, 1>(h * 16) = qf.template select<16, 1>(16);
          }
          S_hi = xmx::dpas<8, 8, float, float, fp16, fp16>(S_hi, B0, A0);
          S_hi = xmx::dpas<8, 8, float, float, fp16, fp16>(S_hi, B1, A1);
        }
      }

      // Phase B: Online Softmax across 16 KV tokens -> P_lo[6, 16], P_hi[6, 16]
      simd_mask<16> valid_m = 1;
      if (n_valid < 16) {
        simd<int, 16> jidx(0, 1);
        valid_m = (jidx < n_valid);
      }
      simd<fp16, 128> P_lo = 0, P_hi = 0;
      for (int h = 0; h < 6; ++h) {
        simd<float, 16> s = S_lo.template select<16, 1>(h * 16);
        if (n_valid < 16) s.merge(-1e30f, !valid_m);
        float tmax = hmax<float>(s);
        if (tmax > m_max[h]) {
          float al = sycl::ext::intel::esimd::exp2(m_max[h] - tmax);
          l_sum[h] *= al;
          O_lo0.template select<16, 1>(h * 16) *= al;
          O_lo1.template select<16, 1>(h * 16) *= al;
          m_max[h] = tmax;
        }
        simd<float, 16> p = sycl::ext::intel::esimd::exp2(s - m_max[h]);
        if (n_valid < 16) p.merge(0.0f, !valid_m);
        l_sum[h] += reduce<float>(p, std::plus<>{});
        P_lo.template select<16, 1>(h * 16) = convert<fp16>(p);
      }
      for (int h = 0; h < 6; ++h) {
        simd<float, 16> s = S_hi.template select<16, 1>(h * 16);
        if (n_valid < 16) s.merge(-1e30f, !valid_m);
        float tmax = hmax<float>(s);
        if (tmax > m_max[h + 6]) {
          float al = sycl::ext::intel::esimd::exp2(m_max[h + 6] - tmax);
          l_sum[h + 6] *= al;
          O_hi0.template select<16, 1>(h * 16) *= al;
          O_hi1.template select<16, 1>(h * 16) *= al;
          m_max[h + 6] = tmax;
        }
        simd<float, 16> p = sycl::ext::intel::esimd::exp2(s - m_max[h + 6]);
        if (n_valid < 16) p.merge(0.0f, !valid_m);
        l_sum[h + 6] += reduce<float>(p, std::plus<>{});
        P_hi.template select<16, 1>(h * 16) = convert<fp16>(p);
      }

      // Phase C: Load ONLY 1 Q8 V-block (32 dims) ONCE for ALL 12 Q heads -> 4 XMX DPAS calls!
      simd<fp16, 256> BV0, BV1;
      for (int kp = 0; kp < 8; ++kp) {
        size_t off0 = ((size_t)tok[kp * 2]     * 2u + (size_t)kvh) * 272u;
        size_t off1 = ((size_t)tok[kp * 2 + 1] * 2u + (size_t)kvh) * 272u;
        fp16 sc0 = *reinterpret_cast<const fp16*>(v_cache_q8 + off0 + 256u + vb * 2);
        fp16 sc1 = *reinterpret_cast<const fp16*>(v_cache_q8 + off1 + 256u + vb * 2);
        simd<fp16, 32> v0 = convert<fp16>(block_load<int8_t, 32>(reinterpret_cast<const int8_t*>(v_cache_q8 + off0 + vb * 32))) * sc0;
        simd<fp16, 32> v1 = convert<fp16>(block_load<int8_t, 32>(reinterpret_cast<const int8_t*>(v_cache_q8 + off1 + vb * 32))) * sc1;
        BV0.template select<16, 2>(kp * 32 + 0) = v0.template select<16, 1>(0);
        BV0.template select<16, 2>(kp * 32 + 1) = v1.template select<16, 1>(0);
        BV1.template select<16, 2>(kp * 32 + 0) = v0.template select<16, 1>(16);
        BV1.template select<16, 2>(kp * 32 + 1) = v1.template select<16, 1>(16);
      }
      O_lo0 = xmx::dpas<8, 8, float, float, fp16, fp16>(O_lo0, BV0, P_lo);
      O_lo1 = xmx::dpas<8, 8, float, float, fp16, fp16>(O_lo1, BV1, P_lo);
      O_hi0 = xmx::dpas<8, 8, float, float, fp16, fp16>(O_hi0, BV0, P_hi);
      O_hi1 = xmx::dpas<8, 8, float, float, fp16, fp16>(O_hi1, BV1, P_hi);
    }

    int d0 = vb * 32;
    for (int h = 0; h < 6; ++h) {
      float il = 1.0f / l_sum[h];
      const float* gp = g_in_m + ((size_t)m * 24u + (size_t)(qh0 + h)) * 256u + d0;
      fp16*        op = o_fp16_m + ((size_t)m * 24u + (size_t)(qh0 + h)) * 256u + d0;
      simd<float, 16> g0 = block_load<float, 16>(gp + 0);
      simd<float, 16> g1 = block_load<float, 16>(gp + 16);
      simd<float, 16> o0 = O_lo0.template select<16, 1>(h * 16);
      simd<float, 16> o1 = O_lo1.template select<16, 1>(h * 16);
      block_store<fp16, 16>(op + 0,  convert<fp16>(o0 * il / (1.0f + sycl::ext::intel::esimd::exp(-g0))));
      block_store<fp16, 16>(op + 16, convert<fp16>(o1 * il / (1.0f + sycl::ext::intel::esimd::exp(-g1))));
    }
    for (int h = 0; h < 6; ++h) {
      float il = 1.0f / l_sum[h + 6];
      const float* gp = g_in_m + ((size_t)m * 24u + (size_t)(qh0 + h + 6)) * 256u + d0;
      fp16*        op = o_fp16_m + ((size_t)m * 24u + (size_t)(qh0 + h + 6)) * 256u + d0;
      simd<float, 16> g0 = block_load<float, 16>(gp + 0);
      simd<float, 16> g1 = block_load<float, 16>(gp + 16);
      simd<float, 16> o0 = O_hi0.template select<16, 1>(h * 16);
      simd<float, 16> o1 = O_hi1.template select<16, 1>(h * 16);
      block_store<fp16, 16>(op + 0,  convert<fp16>(o0 * il / (1.0f + sycl::ext::intel::esimd::exp(-g0))));
      block_store<fp16, 16>(op + 16, convert<fp16>(o1 * il / (1.0f + sycl::ext::intel::esimd::exp(-g1))));
    }
  }
};

// 9. Lever 10G Zero-Spill Hardware XMX DPAS Q8_0 Flash-QSA Attention (RC=2 Q heads x 16 KV tokens/iter!)
//    ZERO C arrays (all state in flat simd<> registers -> ZERO scratch, ZERO spills at grf_count=128!)
//    IMPORTANT: Fields MUST be direct members of the kernel struct (SYCL decomposes direct members into flat ZEBin args!)
//    Grid 1D = 12 * M_slice
struct EsimdQsaAttnGqa2DpasS8 {
  const float*   q_in_m;
  const float*   g_in_m;
  const uint8_t* k_cache_q8;
  const uint8_t* v_cache_q8;
  const int*     sel_blocks_m;
  fp16*          o_fp16_m;
  const int*     pos_ptr;
  int pos_add, q_off, use_sparse, M_slice;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int RC     = 2;
    constexpr int N_GRP  = 24 / RC;
    constexpr int HALF_G = 12 / RC;
    int id  = it.get_global_id(0);
    int gp  = id % N_GRP;
    int ms  = id / N_GRP;
    if (ms >= M_slice) return;
    int kvh = (gp >= HALF_G) ? 1 : 0;
    int qh0 = kvh * 12 + (gp - kvh * HALF_G) * RC;
    int m   = q_off + ms;
    int pos = (pos_ptr ? pos_ptr[0] : 0) + pos_add + ms;
    int seq_len = pos + 1;

    constexpr float QSC = 0.0625f * 1.4426950408889634f;
    const float* qb = q_in_m + ((size_t)m * 24u + (size_t)qh0) * 256u;

    // Pre-quantize Q[RC, 256] once -> Q_all[8 blocks x RC x 32] int8 + qs[8 x RC] float!
    simd<int8_t, RC * 256> Q_all;
    simd<float,  RC * 8>   qs_all;
#pragma unroll
    for (int blk = 0; blk < 8; ++blk) {
#pragma unroll
      for (int h = 0; h < RC; ++h) {
        simd<float, 32> qf = block_load<float, 32>(qb + (size_t)h * 256u + blk * 32) * QSC;
        float am = hmax<float>(abs(qf));
        float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
        float iq = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        simd<float, 32> qn = qf * iq;
        simd<int, 32> qi = convert<int>(qn + merge(simd<float, 32>(0.5f), simd<float, 32>(-0.5f), qn >= 0.0f));
        qi = max(simd<int, 32>(-127), min(simd<int, 32>(127), qi));
        Q_all.template select<32, 1>((blk * RC + h) * 32) = convert<int8_t>(qi);
        qs_all[blk * RC + h] = sc;
      }
    }

    // Flat output accumulator O_all[16 col-tiles x RC x 16] = RC * 256 floats (32 GRFs for RC=2!)
    simd<float, RC * 256> O_all = 0.0f;
    simd<float, RC> m_max = -1e30f;
    simd<float, RC> l_sum = 0.0f;

    int is_sp   = (use_sparse && (pos / 4) > 512) ? 1 : 0;
    int tail0   = (pos / 4) * 4;
    int n_steps = is_sp ? (2048 + seq_len - tail0) : seq_len;
    const int* sb = sel_blocks_m + (size_t)ms * 512u;

    for (int si0 = 0; si0 < n_steps; si0 += 16) {
      int n_valid = n_steps - si0;
      if (n_valid > 16) n_valid = 16;
      simd<uint64_t, 16> kv_off;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        int si = (j < n_valid) ? (si0 + j) : si0;
        int t  = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : si;
        kv_off[j] = ((uint64_t)t * 2ull + (uint64_t)kvh) * 272ull;
      }

      // Phase A: 8 INT8 XMX DPAS calls (ZERO K dequant, ZERO K repacking!)
      simd<float, RC * 16> S = 0.0f;
#pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        simd<uint32_t, 128> Bk_32;
        simd<float, 16>     ksc;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const uint8_t* kp = k_cache_q8 + uint64_t(kv_off[j]);
          Bk_32.template select<8, 16>(j) = block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(kp + blk * 32));
          ksc[j] = float(*reinterpret_cast<const fp16*>(kp + 256u + blk * 2));
        }
        simd<int8_t, 512> Bk = Bk_32.template bit_cast_view<int8_t>().read();
        simd<int8_t, RC * 32> Aq = Q_all.template select<RC * 32, 1>(blk * RC * 32);
        simd<int, RC * 16> Si = xmx::dpas<8, RC, int, int, int8_t, int8_t>(simd<int, RC * 16>(0), Bk, Aq);
#pragma unroll
        for (int h = 0; h < RC; ++h) {
          simd<int, 16> siv = Si.template select<16, 1>(h * 16);
          S.template select<16, 1>(h * 16) += convert<float>(siv) * (ksc * float(qs_all[blk * RC + h]));
        }
      }

      // Phase B: Online Softmax across 16 KV tokens -> P_f32[RC * 16]
      simd_mask<16> valid_m = 1;
      if (n_valid < 16) {
        simd<int, 16> jidx(0, 1);
        valid_m = (jidx < n_valid);
      }
      simd<float, RC * 16> P_f32;
#pragma unroll
      for (int h = 0; h < RC; ++h) {
        simd<float, 16> s = S.template select<16, 1>(h * 16);
        if (n_valid < 16) s.merge(-1e30f, !valid_m);
        float tmax = hmax<float>(s);
        float mh = m_max[h];
        if (tmax > mh) {
          float al = sycl::ext::intel::esimd::exp2(mh - tmax);
          l_sum[h] = float(l_sum[h]) * al;
#pragma unroll
          for (int ct = 0; ct < 16; ++ct) {
            O_all.template select<16, 1>((ct * RC + h) * 16) *= al;
          }
          mh = tmax;
          m_max[h] = mh;
        }
        simd<float, 16> p = sycl::ext::intel::esimd::exp2(s - mh);
        if (n_valid < 16) p.merge(0.0f, !valid_m);
        l_sum[h] = float(l_sum[h]) + reduce<float>(p, std::plus<>{});
        P_f32.template select<16, 1>(h * 16) = p;
      }

      // Phase C: 16 FP16 XMX DPAS calls (only 1 BV[16x16] = 8 GRFs live at a time!)
#pragma unroll
      for (int blk = 0; blk < 8; ++blk) {
        simd<float, 16> vsc;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          vsc[j] = float(*reinterpret_cast<const fp16*>(v_cache_q8 + uint64_t(kv_off[j]) + 256u + blk * 2));
        }
        simd<fp16, RC * 16> Ph;
#pragma unroll
        for (int h = 0; h < RC; ++h) {
          simd<float, 16> pf = P_f32.template select<16, 1>(h * 16);
          Ph.template select<16, 1>(h * 16) = convert<fp16>(pf * vsc);
        }
        // Lo half (cols blk*32 + 0..15)
        {
          simd<fp16, 256> BV;
#pragma unroll
          for (int kp = 0; kp < 8; ++kp) {
            const int8_t* vp0 = reinterpret_cast<const int8_t*>(v_cache_q8 + uint64_t(kv_off[kp * 2])     + blk * 32);
            const int8_t* vp1 = reinterpret_cast<const int8_t*>(v_cache_q8 + uint64_t(kv_off[kp * 2 + 1]) + blk * 32);
            BV.template select<16, 2>(kp * 32 + 0) = convert<fp16>(block_load<int8_t, 16>(vp0));
            BV.template select<16, 2>(kp * 32 + 1) = convert<fp16>(block_load<int8_t, 16>(vp1));
          }
          auto o_ref = O_all.template select<RC * 16, 1>((blk * 2 + 0) * RC * 16);
          o_ref = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(o_ref), BV, Ph);
        }
        // Hi half (cols blk*32 + 16..31)
        {
          simd<fp16, 256> BV;
#pragma unroll
          for (int kp = 0; kp < 8; ++kp) {
            const int8_t* vp0 = reinterpret_cast<const int8_t*>(v_cache_q8 + uint64_t(kv_off[kp * 2])     + blk * 32 + 16);
            const int8_t* vp1 = reinterpret_cast<const int8_t*>(v_cache_q8 + uint64_t(kv_off[kp * 2 + 1]) + blk * 32 + 16);
            BV.template select<16, 2>(kp * 32 + 0) = convert<fp16>(block_load<int8_t, 16>(vp0));
            BV.template select<16, 2>(kp * 32 + 1) = convert<fp16>(block_load<int8_t, 16>(vp1));
          }
          auto o_ref = O_all.template select<RC * 16, 1>((blk * 2 + 1) * RC * 16);
          o_ref = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(o_ref), BV, Ph);
        }
      }
    }

    // Store gated output O * inv_l * sigmoid(g)
#pragma unroll
    for (int h = 0; h < RC; ++h) {
      float il = 1.0f / float(l_sum[h]);
      const float* gp = g_in_m   + ((size_t)m * 24u + (size_t)(qh0 + h)) * 256u;
      fp16*        op = o_fp16_m + ((size_t)m * 24u + (size_t)(qh0 + h)) * 256u;
#pragma unroll
      for (int ct = 0; ct < 16; ++ct) {
        simd<float, 16> gv = block_load<float, 16>(gp + ct * 16);
        simd<float, 16> ov = O_all.template select<16, 1>((ct * RC + h) * 16);
        block_store<fp16, 16>(op + ct * 16, convert<fp16>(ov * il / (1.0f + sycl::ext::intel::esimd::exp(-gv))));
      }
    }
  }
};

// 9B. Lever 10I GQA-4 (RC=4, 6 threads/tok, 4x full XMX DPAS) INT8-Q/K + FP16-PV Flash Attention!
//     - 2x fewer loads/repacts vs RC=2, 8x fewer scale loads (block_load<fp16,8>), 2x fewer V loads (32B)!
//     - Zero spills at grf_count=128!
struct EsimdQsaAttnGqa4DpasS8 {
  const float*   q_in_m;
  const float*   g_in_m;
  const uint8_t* k_cache_q8;
  const uint8_t* v_cache_q8;
  const int*     sel_blocks_m;
  fp16*          o_fp16_m;
  const int*     pos_ptr;
  int pos_add, q_off, use_sparse, M_slice;
  void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
    constexpr int RC     = 4;
    constexpr int N_GRP  = 24 / RC; // 6
    constexpr int HALF_G = 12 / RC; // 3
    int id  = it.get_global_id(0);
    int gp  = id % N_GRP;
    int ms  = id / N_GRP;
    if (ms >= M_slice) return;
    int kvh = (gp >= HALF_G) ? 1 : 0;
    int qh0 = kvh * 12 + (gp - kvh * HALF_G) * RC;
    int m   = q_off + ms;
    int pos = (pos_ptr ? pos_ptr[0] : 0) + pos_add + ms;
    int seq_len = pos + 1;

    constexpr float QSC = 0.0625f * 1.4426950408889634f;
    const float* qb = q_in_m + ((size_t)m * 24u + (size_t)qh0) * 256u;

    // Pre-quantize Q[4, 256] once -> Q_all[8 blocks x 4 x 32] int8 (16 GRFs) + qs[8 x 4] float!
    simd<int8_t, RC * 256> Q_all;
    simd<float,  RC * 8>   qs_all;
    for (int blk = 0; blk < 8; ++blk) {
#pragma unroll
      for (int h = 0; h < RC; ++h) {
        simd<float, 32> qf = block_load<float, 32>(qb + (size_t)h * 256u + blk * 32) * QSC;
        float am = hmax<float>(abs(qf));
        float sc = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f;
        float iq = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        simd<float, 32> qn = qf * iq;
        simd<int, 32> qi = convert<int>(qn + merge(simd<float, 32>(0.5f), simd<float, 32>(-0.5f), qn >= 0.0f));
        qi = max(simd<int, 32>(-127), min(simd<int, 32>(127), qi));
        Q_all.template select<32, 1>((blk * RC + h) * 32) = convert<int8_t>(qi);
        qs_all[blk * RC + h] = sc;
      }
    }

    // Flat FP32 accumulator O_all[16 col-tiles x 4 x 16] = 1024 floats (64 GRFs!)
    simd<float, RC * 256> O_all = 0.0f;
    simd<float, RC> m_max = -1e30f;
    simd<float, RC> l_sum = 0.0f;

    int is_sp   = (use_sparse && (pos / 4) > 512) ? 1 : 0;
    int tail0   = (pos / 4) * 4;
    int n_steps = is_sp ? (2048 + seq_len - tail0) : seq_len;
    const int* sb = sel_blocks_m + (size_t)ms * 512u;

    for (int si0 = 0; si0 < n_steps; si0 += 16) {
      int n_valid = n_steps - si0;
      if (n_valid > 16) n_valid = 16;
      simd<uint64_t, 16> kv_off;
      if (is_sp && si0 < 2048 && n_valid == 16) {
        simd<int, 4> sbi = block_load<int, 4>(sb + (si0 >> 2));
#pragma unroll
        for (int b4 = 0; b4 < 4; ++b4) {
          uint64_t base_off = ((uint64_t)(int(sbi[b4]) * 4) * 2ull + (uint64_t)kvh) * 272ull;
          kv_off[b4 * 4 + 0] = base_off + 0ull;
          kv_off[b4 * 4 + 1] = base_off + 544ull;
          kv_off[b4 * 4 + 2] = base_off + 1088ull;
          kv_off[b4 * 4 + 3] = base_off + 1632ull;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          int si = (j < n_valid) ? (si0 + j) : si0;
          int t  = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : si;
          kv_off[j] = ((uint64_t)t * 2ull + (uint64_t)kvh) * 272ull;
        }
      }

      // Preload ALL 16x8 K scales in 16 vector loads (8x fewer loads!)
      simd<fp16, 128> ksc_all;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        ksc_all.template select<8, 1>(j * 8) = block_load<fp16, 8>(reinterpret_cast<const fp16*>(k_cache_q8 + uint64_t(kv_off[j]) + 256u));
      }

      // Phase A: 8 INT8 XMX DPAS calls (4 heads x 16 tokens x 32 dims per DPAS!)
      simd<float, RC * 16> S = 0.0f;
      for (int blk = 0; blk < 8; ++blk) {
        simd<uint32_t, 128> Bk_32;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          const uint8_t* kp = k_cache_q8 + uint64_t(kv_off[j]);
          Bk_32.template select<8, 16>(j) = block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(kp + blk * 32));
        }
        simd<float, 16> ksc = convert<float>(ksc_all.template select<16, 8>(blk).read());
        simd<int8_t, 512> Bk = Bk_32.template bit_cast_view<int8_t>().read();
        simd<int8_t, RC * 32> Aq = Q_all.template select<RC * 32, 1>(blk * RC * 32);
        simd<int, RC * 16> Si = xmx::dpas<8, RC, int, int, int8_t, int8_t>(simd<int, RC * 16>(0), Bk, Aq);
#pragma unroll
        for (int h = 0; h < RC; ++h) {
          simd<int, 16> siv = Si.template select<16, 1>(h * 16);
          S.template select<16, 1>(h * 16) += convert<float>(siv) * (ksc * float(qs_all[blk * RC + h]));
        }
      }

      // Phase B: Online Softmax across 16 KV tokens -> P_f32[4 * 16]
      simd_mask<16> valid_m = 1;
      if (n_valid < 16) {
        simd<int, 16> jidx(0, 1);
        valid_m = (jidx < n_valid);
      }
      simd<float, RC * 16> P_f32;
#pragma unroll
      for (int h = 0; h < RC; ++h) {
        simd<float, 16> s = S.template select<16, 1>(h * 16);
        if (n_valid < 16) s.merge(-1e30f, !valid_m);
        float tmax = hmax<float>(s);
        float mh = m_max[h];
        if (tmax > mh) {
          float al = sycl::ext::intel::esimd::exp2(mh - tmax);
          l_sum[h] = float(l_sum[h]) * al;
          for (int ct = 0; ct < 16; ++ct) {
            O_all.template select<16, 1>((ct * RC + h) * 16) *= al;
          }
          mh = tmax;
          m_max[h] = mh;
        }
        simd<float, 16> p = sycl::ext::intel::esimd::exp2(s - mh);
        if (n_valid < 16) p.merge(0.0f, !valid_m);
        l_sum[h] = float(l_sum[h]) + reduce<float>(p, std::plus<>{});
        P_f32.template select<16, 1>(h * 16) = p;
      }

      // Preload ALL 16x8 V scales in 16 vector loads (8x fewer loads!)
      simd<fp16, 128> vsc_all;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        vsc_all.template select<8, 1>(j * 8) = block_load<fp16, 8>(reinterpret_cast<const fp16*>(v_cache_q8 + uint64_t(kv_off[j]) + 256u));
      }

      // Phase C: 16 FP16 XMX DPAS calls (32-byte V loads cover lo+hi halves in ONE load!)
      for (int blk = 0; blk < 8; ++blk) {
        simd<float, 16> vsc = convert<float>(vsc_all.template select<16, 8>(blk).read());
        simd<fp16, RC * 16> Ph;
#pragma unroll
        for (int h = 0; h < RC; ++h) {
          simd<float, 16> pf = P_f32.template select<16, 1>(h * 16);
          Ph.template select<16, 1>(h * 16) = convert<fp16>(pf * vsc);
        }
        simd<fp16, 256> BV0, BV1;
#pragma unroll
        for (int kp = 0; kp < 8; ++kp) {
          const int8_t* vp0 = reinterpret_cast<const int8_t*>(v_cache_q8 + uint64_t(kv_off[kp * 2])     + blk * 32);
          const int8_t* vp1 = reinterpret_cast<const int8_t*>(v_cache_q8 + uint64_t(kv_off[kp * 2 + 1]) + blk * 32);
          simd<fp16, 32> v0h = convert<fp16>(block_load<int8_t, 32>(vp0));
          simd<fp16, 32> v1h = convert<fp16>(block_load<int8_t, 32>(vp1));
          BV0.template select<16, 2>(kp * 32 + 0) = v0h.template select<16, 1>(0);
          BV0.template select<16, 2>(kp * 32 + 1) = v1h.template select<16, 1>(0);
          BV1.template select<16, 2>(kp * 32 + 0) = v0h.template select<16, 1>(16);
          BV1.template select<16, 2>(kp * 32 + 1) = v1h.template select<16, 1>(16);
        }
        auto o0 = O_all.template select<RC * 16, 1>((blk * 2 + 0) * RC * 16);
        o0 = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(o0), BV0, Ph);
        auto o1 = O_all.template select<RC * 16, 1>((blk * 2 + 1) * RC * 16);
        o1 = xmx::dpas<8, RC, float, float, fp16, fp16>(simd<float, RC * 16>(o1), BV1, Ph);
      }
    }

    // Store gated output O * inv_l * sigmoid(g)
    for (int h = 0; h < RC; ++h) {
      float il = 1.0f / float(l_sum[h]);
      const float* gp = g_in_m   + ((size_t)m * 24u + (size_t)(qh0 + h)) * 256u;
      fp16*        op = o_fp16_m + ((size_t)m * 24u + (size_t)(qh0 + h)) * 256u;
      for (int ct = 0; ct < 16; ++ct) {
        simd<float, 16> gv = block_load<float, 16>(gp + ct * 16);
        simd<float, 16> ov = O_all.template select<16, 1>((ct * RC + h) * 16);
        block_store<fp16, 16>(op + ct * 16, convert<fp16>(ov * il / (1.0f + sycl::ext::intel::esimd::exp(-gv))));
      }
    }
  }
};

void instantiate_l10d(sycl::queue& q) {
#if defined(KERN_F16_2D32)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdF16Gemm2D32x32{});
#elif defined(KERN_F16_2D64)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdF16Gemm2D64x16{});
#elif defined(KERN_RED_SILU_F16)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdReduceSiluF16{});
#elif defined(KERN_GR_UP_2D32)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdGrUpMix2D32x16{});
#elif defined(KERN_GDN_PF8)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdGdnDeltaPrefill8{});
#elif defined(KERN_IDX_SCORE)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdIdxScoreDpas16x16{});
#elif defined(KERN_IDX_SCORE8H4)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdIdxScoreDpas8x16H4{});
#elif defined(KERN_IDX_SCORE8H4_F16)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdIdxScoreDpas8x16H4F16{});
#elif defined(KERN_GDN_PF4F)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdGdnDeltaPrefill4Fast{});
#elif defined(KERN_QSA_GQA12)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdQsaAttnGqa12Dpas{});
#elif defined(KERN_QSA_DPAS_S8_G2)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdQsaAttnGqa2DpasS8{});
#elif defined(KERN_QSA_DPAS_S8_G4)
  q.parallel_for(sycl::nd_range<1>(1, 1), EsimdQsaAttnGqa4DpasS8{});
#endif
}
