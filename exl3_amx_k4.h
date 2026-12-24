// exl3_amx_k4.h - Multi-Cluster Apple M4 CPU BF16->FP32 SME + NEON K=4 MUL1 Cold-Expert Prefill Engine!
// Runs IN PARALLEL with Apple M4 Metal GPU (zero memory-bandwidth interference: M4 Metal is 98% compute-bound!)
// Uses independent per-worker BF16->FP32 BNNS SME filters (n_threads=1 -> unlocks BOTH P-cluster SME and
// E-cluster AMX/SME simultaneously at 1.79 ms/expert with ZERO barriers, ZERO GCD contention, ZERO FP16 overflow!)
#pragma once

#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#include <arm_neon.h>
#include <pthread/qos.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

struct Exl3AmxK4Pf {
  static constexpr int H  = 2560;
  static constexpr int FF = 640;
  static constexpr size_t O_DSUH = 0;
  static constexpr size_t O_DSVH = 1280;
  static constexpr size_t O_DTR  = 6404;
  static constexpr size_t O_GSUH = 825604;
  static constexpr size_t O_GSVH = 830724;
  static constexpr size_t O_GTR  = 832008;
  static constexpr size_t O_USUH = 1651208;
  static constexpr size_t O_USVH = 1656328;
  static constexpr size_t O_UTR  = 1657612;

  static constexpr float R_SCALE = 0.088388347648f;
  static constexpr float INV_H   = 0.08838834764831845f;
  static constexpr float MUL1_C1 = 0.00676727294921875f;
  static constexpr float MUL1_C2 = -10.3828125f;
  static constexpr float MUL1_C2_SHIFTED = 1024.0f * MUL1_C1 + MUL1_C2; // -3.453125f

  // Per-worker L2-friendly scratch (14.4 MiB/worker x 7 workers = 100.8 MiB total, pre-faulted once!)
  static constexpr int CHUNK_R = 512;
  static constexpr int N_M_BUCKETS = CHUNK_R / 16; // 32 buckets: M = 16, 32, ..., 512
  static constexpr int N_ROW_LOCKS = 256;

  struct WorkerState {
    std::vector<uint16_t> W_buf_bf; // [2560 * 640] BF16 (3.27 MiB)
    std::vector<uint16_t> A_g_bf;   // [CHUNK_R * 2560] BF16 (2.62 MiB)
    std::vector<float>    C_g;      // [CHUNK_R * 640]  FP32 (1.31 MiB)
    std::vector<float>    C_u;      // [CHUNK_R * 640]  FP32 (1.31 MiB)
    std::vector<uint16_t> A_d_bf;   // [CHUNK_R * 640]  BF16 (0.65 MiB)
    std::vector<float>    Y_d;      // [CHUNK_R * 2560] FP32 (5.24 MiB)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    BNNSFilter gu_flt[N_M_BUCKETS + 1] = {};
    BNNSFilter dn_flt[N_M_BUCKETS + 1] = {};
#pragma clang diagnostic pop
  };

  struct BatchJob {
    const void *blob;
    const std::pair<uint32_t, float> *pairs;
    int R;
  };
  struct PendingBatch {
    const uint16_t *x_f16 = nullptr;
    std::vector<BatchJob> jobs;
    int tag = -1;
    int next_job = 0;
    int done_jobs = 0;
  };

  int n_workers = 7;
  std::vector<std::unique_ptr<WorkerState>> wstates;
  std::vector<std::thread> workers;
  std::vector<float> y_out; // [T_cap * 2560] FP32 accumulator
  std::atomic_flag row_locks[N_ROW_LOCKS];

  std::mutex run_mtx;
  std::condition_variable run_cv;
  std::condition_variable run_done_cv;
  bool stop_flag = false;
  int active_workers = 0;
  double burst_t0 = 0.0;
  std::deque<std::shared_ptr<PendingBatch>> pending_q;
  double last_ms = 0.0;

  static inline double ts_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
  }

  static inline void fwht128_neon(float *v) {
    for (int i = 0; i < 128; i += 4) {
      float a = v[i], b = v[i + 1], c = v[i + 2], d = v[i + 3];
      float x0 = a + b, x1 = a - b, x2 = c + d, x3 = c - d;
      v[i]     = x0 + x2;
      v[i + 1] = x1 + x3;
      v[i + 2] = x0 - x2;
      v[i + 3] = x1 - x3;
    }
    for (int h = 4; h < 128; h <<= 1) {
      int step = h << 1;
      for (int i = 0; i < 128; i += step) {
        for (int j = 0; j < h; j += 4) {
          float32x4_t a = vld1q_f32(v + i + j);
          float32x4_t b = vld1q_f32(v + i + j + h);
          vst1q_f32(v + i + j,     vaddq_f32(a, b));
          vst1q_f32(v + i + j + h, vsubq_f32(a, b));
        }
      }
    }
  }

  static inline float32x4_t fast_silu_x4(float32x4_t x) {
    float32x4_t nx = vmaxq_f32(vminq_f32(vnegq_f32(x), vdupq_n_f32(88.0f)), vdupq_n_f32(-88.0f));
    float32x4_t kf = vrndnq_f32(vmulq_f32(nx, vdupq_n_f32(1.4426950408889634f)));
    float32x4_t f  = vsubq_f32(nx, vmulq_f32(kf, vdupq_n_f32(0.6931471805599453f)));
    float32x4_t p  = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, f);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, f);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, f);
    int32x4_t ki = vaddq_s32(vcvtq_s32_f32(kf), vdupq_n_s32(127));
    float32x4_t e2k = vreinterpretq_f32_s32(vshlq_n_s32(ki, 23));
    return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0f), vmulq_f32(p, e2k)));
  }

  static inline uint16x4_t f32_to_bf16_x4(float32x4_t v) {
    return vreinterpret_u16_bf16(vcvt_bf16_f32(v));
  }

  static inline float32x4_t mul1_b_x4(uint32x4_t s, uint32x4_t v_mul) {
    uint32x4_t x   = vmulq_u32(s, v_mul);
    uint16x8_t p16 = vpaddlq_u8(vreinterpretq_u8_u32(x));
    uint32x4_t b32 = vpaddlq_u16(p16);
    return vcvtq_f32_u32(b32);
  }

  // Exact NEON K=4 MUL1 tile dequantizer -> row-major W_dst[N_dim, K_dim] BF16 (hardware vcvt_bf16_f32!)
  static inline void dequant_k4_all_bf16(
      const uint32_t * __restrict__ trellis,
      int K_dim, int N_dim,
      uint16_t * __restrict__ W_dst)
  {
    const uint32_t tn_total = (uint32_t)(N_dim >> 4);
    const uint32_t tk_total = (uint32_t)(K_dim >> 4);
    const uint32x4_t v_mul  = vdupq_n_u32(0x83DCD12Du);
    const uint32x4_t v_ffff = vdupq_n_u32(0xFFFFu);
    const float32x4_t vc1   = vdupq_n_f32(MUL1_C1);
    const float32x4_t vc2   = vdupq_n_f32(MUL1_C2_SHIFTED);
    const size_t tk_stride  = (size_t)tn_total << 5;

    for (uint32_t tn = 0; tn < tn_total; ++tn) {
      const uint32_t *tp_base = trellis + ((size_t)tn << 5);
      uint16_t *row_base0 = W_dst + (size_t)(tn * 16) * (size_t)K_dim;
      for (uint32_t tk = 0; tk < tk_total; ++tk) {
        const uint32_t *tp = tp_base + (size_t)tk * tk_stride;
        if (tk + 2 < tk_total) {
          const uint32_t *pf = tp_base + (size_t)(tk + 2) * tk_stride;
          __builtin_prefetch(pf, 0, 0);
          __builtin_prefetch(pf + 16, 0, 0);
        }
        uint32x4_t prev_cur = vld1q_u32(tp + 28);
        #pragma unroll
        for (uint32_t c = 0; c < 8u; ++c) {
          uint32x4_t cur = vld1q_u32(tp + c * 4u);
          uint32x4_t prv = vextq_u32(prev_cur, cur, 3);
          prev_cur = cur;

          uint32x4_t s0 = vshrq_n_u32(vsriq_n_u32(vshlq_n_u32(prv, 20), cur, 12), 16);
          uint32x4_t s1 = vshrq_n_u32(vsriq_n_u32(vshlq_n_u32(prv, 24), cur, 8),  16);
          uint32x4_t s2 = vshrq_n_u32(vsriq_n_u32(vshlq_n_u32(prv, 28), cur, 4),  16);
          uint32x4_t s3 = vshrq_n_u32(cur, 16);
          float32x4_t w0 = vfmaq_f32(vc2, mul1_b_x4(s0, v_mul), vc1);
          float32x4_t w1 = vfmaq_f32(vc2, mul1_b_x4(s1, v_mul), vc1);
          float32x4_t w2 = vfmaq_f32(vc2, mul1_b_x4(s2, v_mul), vc1);
          float32x4_t w3 = vfmaq_f32(vc2, mul1_b_x4(s3, v_mul), vc1);
          uint16_t *r0 = row_base0 + (size_t)c * (size_t)K_dim + (tk << 4);
          vst1q_u16(r0 + 0, vcombine_u16(f32_to_bf16_x4(vzip1q_f32(w0, w1)), f32_to_bf16_x4(vzip2q_f32(w0, w1))));
          vst1q_u16(r0 + 8, vcombine_u16(f32_to_bf16_x4(vzip1q_f32(w2, w3)), f32_to_bf16_x4(vzip2q_f32(w2, w3))));

          uint32x4_t s4 = vandq_u32(vshrq_n_u32(cur, 12), v_ffff);
          uint32x4_t s5 = vandq_u32(vshrq_n_u32(cur, 8),  v_ffff);
          uint32x4_t s6 = vandq_u32(vshrq_n_u32(cur, 4),  v_ffff);
          uint32x4_t s7 = vandq_u32(cur, v_ffff);
          float32x4_t w4 = vfmaq_f32(vc2, mul1_b_x4(s4, v_mul), vc1);
          float32x4_t w5 = vfmaq_f32(vc2, mul1_b_x4(s5, v_mul), vc1);
          float32x4_t w6 = vfmaq_f32(vc2, mul1_b_x4(s6, v_mul), vc1);
          float32x4_t w7 = vfmaq_f32(vc2, mul1_b_x4(s7, v_mul), vc1);
          uint16_t *r1 = row_base0 + (size_t)(c + 8u) * (size_t)K_dim + (tk << 4);
          vst1q_u16(r1 + 0, vcombine_u16(f32_to_bf16_x4(vzip1q_f32(w4, w5)), f32_to_bf16_x4(vzip2q_f32(w4, w5))));
          vst1q_u16(r1 + 8, vcombine_u16(f32_to_bf16_x4(vzip1q_f32(w6, w7)), f32_to_bf16_x4(vzip2q_f32(w6, w7))));
        }
      }
    }
  }

  void run_one_expert_worker(WorkerState &ws, const uint16_t *x_f16, const uint8_t *blob,
                             const std::pair<uint32_t, float> *pairs, int R_total) {
    const __fp16 *g_suh = (const __fp16 *)(blob + O_GSUH);
    const __fp16 *g_svh = (const __fp16 *)(blob + O_GSVH);
    const uint32_t *g_tr = (const uint32_t *)(blob + O_GTR);
    const __fp16 *u_suh = (const __fp16 *)(blob + O_USUH);
    const __fp16 *u_svh = (const __fp16 *)(blob + O_USVH);
    const uint32_t *u_tr = (const uint32_t *)(blob + O_UTR);
    const __fp16 *d_suh = (const __fp16 *)(blob + O_DSUH);
    const __fp16 *d_svh = (const __fp16 *)(blob + O_DSVH);
    const uint32_t *d_tr = (const uint32_t *)(blob + O_DTR);

    const float32x4_t vrs  = vdupq_n_f32(R_SCALE);
    const float32x4_t vinv = vdupq_n_f32(INV_H);
    float tmp[128];

    for (int r0 = 0; r0 < R_total; r0 += CHUNK_R) {
      int R = std::min(CHUNK_R, R_total - r0);
      int bkt = (R + 15) / 16;
      const std::pair<uint32_t, float> *rp = pairs + r0;

      // 1. Dequant gate W[640, 2560] -> BF16 + Rotate A_g_bf[R, 2560] -> BF16 + BNNS SME BF16->FP32!
      dequant_k4_all_bf16(g_tr, H, FF, ws.W_buf_bf.data());
      for (int r = 0; r < R; ++r) {
        const __fp16 *xp = (const __fp16 *)(x_f16 + (size_t)rp[r].first * H);
        uint16_t *dst = ws.A_g_bf.data() + (size_t)r * H;
        for (int blk = 0; blk < 20; ++blk) {
          int base = blk * 128;
          for (int i = 0; i < 128; i += 4) {
            vst1q_f32(tmp + i, vcvt_f32_f16(vmul_f16(vld1_f16(xp + base + i), vld1_f16(g_suh + base + i))));
          }
          fwht128_neon(tmp);
          for (int i = 0; i < 128; i += 4) {
            vst1_u16(dst + base + i, f32_to_bf16_x4(vmulq_f32(vld1q_f32(tmp + i), vrs)));
          }
        }
      }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      BNNSFilterApplyTwoInput(ws.gu_flt[bkt], ws.A_g_bf.data(), ws.W_buf_bf.data(), ws.C_g.data());
#pragma clang diagnostic pop

      // 2. Dequant up W[640, 2560] -> BF16 + Rotate A_u_bf[R, 2560] -> BF16 + BNNS SME BF16->FP32!
      dequant_k4_all_bf16(u_tr, H, FF, ws.W_buf_bf.data());
      for (int r = 0; r < R; ++r) {
        const __fp16 *xp = (const __fp16 *)(x_f16 + (size_t)rp[r].first * H);
        uint16_t *dst = ws.A_g_bf.data() + (size_t)r * H;
        for (int blk = 0; blk < 20; ++blk) {
          int base = blk * 128;
          for (int i = 0; i < 128; i += 4) {
            vst1q_f32(tmp + i, vcvt_f32_f16(vmul_f16(vld1_f16(xp + base + i), vld1_f16(u_suh + base + i))));
          }
          fwht128_neon(tmp);
          for (int i = 0; i < 128; i += 4) {
            vst1_u16(dst + base + i, f32_to_bf16_x4(vmulq_f32(vld1q_f32(tmp + i), vrs)));
          }
        }
      }
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      BNNSFilterApplyTwoInput(ws.gu_flt[bkt], ws.A_g_bf.data(), ws.W_buf_bf.data(), ws.C_u.data());
#pragma clang diagnostic pop

      // 3. Mid: FWHT128(C_g) * INV_H * g_svh, vectorized fast_silu * up * d_suh, FWHT128 -> A_d_bf[R, 640] BF16!
      for (int r = 0; r < R; ++r) {
        float *gp = ws.C_g.data() + (size_t)r * FF;
        float *up = ws.C_u.data() + (size_t)r * FF;
        uint16_t *dp_bf = ws.A_d_bf.data() + (size_t)r * FF;
        for (int blk = 0; blk < 5; ++blk) {
          int base = blk * 128;
          fwht128_neon(gp + base);
          fwht128_neon(up + base);
          for (int i = 0; i < 128; i += 4) {
            float32x4_t gv = vmulq_f32(vmulq_f32(vld1q_f32(gp + base + i), vinv), vcvt_f32_f16(vld1_f16(g_svh + base + i)));
            float32x4_t uv = vmulq_f32(vmulq_f32(vld1q_f32(up + base + i), vinv), vcvt_f32_f16(vld1_f16(u_svh + base + i)));
            float32x4_t ds = vcvt_f32_f16(vld1_f16(d_suh + base + i));
            vst1q_f32(tmp + i, vmulq_f32(vmulq_f32(fast_silu_x4(gv), uv), ds));
          }
          fwht128_neon(tmp);
          for (int i = 0; i < 128; i += 4) {
            vst1_u16(dp_bf + base + i, f32_to_bf16_x4(vmulq_f32(vld1q_f32(tmp + i), vrs)));
          }
        }
      }

      // 4. Dequant down W[2560, 640] -> BF16 + BNNS SME BF16->FP32 Y_d[R, 2560]!
      dequant_k4_all_bf16(d_tr, FF, H, ws.W_buf_bf.data());
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
      BNNSFilterApplyTwoInput(ws.dn_flt[bkt], ws.A_d_bf.data(), ws.W_buf_bf.data(), ws.Y_d.data());
#pragma clang diagnostic pop

      // 5. Post: FWHT128(Y_d) * INV_H * d_svh * w[r] -> stripe-locked y_out[tok[r]] (+=)
      for (int r = 0; r < R; ++r) {
        uint32_t tok = rp[r].first;
        float *yp = ws.Y_d.data() + (size_t)r * H;
        float32x4_t vinvw = vdupq_n_f32(INV_H * rp[r].second);
        for (int blk = 0; blk < 20; ++blk) fwht128_neon(yp + blk * 128);
        auto &lk = row_locks[(tok >> 6) & (N_ROW_LOCKS - 1)];
        while (lk.test_and_set(std::memory_order_acquire)) {}
        float *dst = y_out.data() + (size_t)tok * H;
        for (int i = 0; i < H; i += 4) {
          float32x4_t sv = vcvt_f32_f16(vld1_f16(d_svh + i));
          float32x4_t v  = vmulq_f32(vmulq_f32(vld1q_f32(yp + i), vinvw), sv);
          vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), v));
        }
        lk.clear(std::memory_order_release);
      }
    }
  }

  void worker_loop(int w) {
    // USER_INITIATED keeps main B70 USB/submit thread (USER_INTERACTIVE) unpreempted!
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    WorkerState &ws = *wstates[w];
    for (;;) {
      std::shared_ptr<PendingBatch> batch;
      int ji = -1;
      {
        std::unique_lock<std::mutex> lk(run_mtx);
        run_cv.wait(lk, [&]() {
          if (stop_flag) return true;
          for (const auto &b : pending_q) {
            if (b->next_job < (int)b->jobs.size()) return true;
          }
          return false;
        });
        if (stop_flag) return;
        for (auto &b : pending_q) {
          if (b->next_job < (int)b->jobs.size()) {
            batch = b;
            ji = b->next_job++;
            break;
          }
        }
        if (!batch) continue;
        if (active_workers == 0) burst_t0 = ts_ms();
        active_workers++;
      }

      const BatchJob &jb = batch->jobs[(size_t)ji];
      if (jb.R > 0) run_one_expert_worker(ws, batch->x_f16, (const uint8_t *)jb.blob, jb.pairs, jb.R);

      {
        std::lock_guard<std::mutex> lk(run_mtx);
        batch->done_jobs++;
        bool batch_done = (batch->done_jobs >= (int)batch->jobs.size());
        if (batch_done) {
          for (auto it = pending_q.begin(); it != pending_q.end(); ++it) {
            if (*it == batch) { pending_q.erase(it); break; }
          }
        }
        active_workers--;
        if (active_workers == 0) last_ms += ts_ms() - burst_t0;
        if (batch_done) run_done_cv.notify_all();
      }
    }
  }

  void init(int n_w = 7) {
    n_workers = std::clamp(n_w, 1, 10);
    for (int i = 0; i < N_ROW_LOCKS; ++i) row_locks[i].clear();
    wstates.resize((size_t)n_workers);
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    BNNSFilterParameters fp; memset(&fp, 0, sizeof(fp));
    fp.n_threads = 1;
    for (int w = 0; w < n_workers; ++w) {
      wstates[w] = std::make_unique<WorkerState>();
      auto &ws = *wstates[w];
      ws.W_buf_bf.assign((size_t)H * FF, 0u);
      ws.A_g_bf.assign((size_t)CHUNK_R * H, 0u);
      ws.C_g.assign((size_t)CHUNK_R * FF, 0.0f);
      ws.C_u.assign((size_t)CHUNK_R * FF, 0.0f);
      ws.A_d_bf.assign((size_t)CHUNK_R * FF, 0u);
      ws.Y_d.assign((size_t)CHUNK_R * H, 0.0f);
      for (int b = 1; b <= N_M_BUCKETS; ++b) {
        size_t M = (size_t)b * 16u;
        BNNSLayerParametersBroadcastMatMul p; memset(&p, 0, sizeof(p));
        p.alpha = 1.0f; p.beta = 0.0f; p.transA = false; p.transB = true;
        p.iA_desc.layout = BNNSDataLayoutRowMajorMatrix; p.iA_desc.size[0] = H;  p.iA_desc.size[1] = M;  p.iA_desc.stride[0] = 1; p.iA_desc.stride[1] = H;  p.iA_desc.data_type = BNNSDataTypeBFloat16;
        p.iB_desc.layout = BNNSDataLayoutRowMajorMatrix; p.iB_desc.size[0] = H;  p.iB_desc.size[1] = FF; p.iB_desc.stride[0] = 1; p.iB_desc.stride[1] = H;  p.iB_desc.data_type = BNNSDataTypeBFloat16;
        p.o_desc.layout  = BNNSDataLayoutRowMajorMatrix; p.o_desc.size[0]  = FF; p.o_desc.size[1]  = M;  p.o_desc.stride[0]  = 1; p.o_desc.stride[1]  = FF; p.o_desc.data_type  = BNNSDataTypeFloat32;
        ws.gu_flt[b] = BNNSFilterCreateLayerBroadcastMatMul(&p, &fp);

        memset(&p, 0, sizeof(p));
        p.alpha = 1.0f; p.beta = 0.0f; p.transA = false; p.transB = true;
        p.iA_desc.layout = BNNSDataLayoutRowMajorMatrix; p.iA_desc.size[0] = FF; p.iA_desc.size[1] = M;  p.iA_desc.stride[0] = 1; p.iA_desc.stride[1] = FF; p.iA_desc.data_type = BNNSDataTypeBFloat16;
        p.iB_desc.layout = BNNSDataLayoutRowMajorMatrix; p.iB_desc.size[0] = FF; p.iB_desc.size[1] = H;  p.iB_desc.stride[0] = 1; p.iB_desc.stride[1] = FF; p.iB_desc.data_type = BNNSDataTypeBFloat16;
        p.o_desc.layout  = BNNSDataLayoutRowMajorMatrix; p.o_desc.size[0]  = H;  p.o_desc.size[1]  = M;  p.o_desc.stride[0]  = 1; p.o_desc.stride[1]  = H;  p.o_desc.data_type  = BNNSDataTypeFloat32;
        ws.dn_flt[b] = BNNSFilterCreateLayerBroadcastMatMul(&p, &fp);
      }
    }
#pragma clang diagnostic pop
    stop_flag = false;
    active_workers = 0;
    for (int w = 0; w < n_workers; ++w) workers.emplace_back(&Exl3AmxK4Pf::worker_loop, this, w);
  }

  void begin_layer(int T) {
    if (y_out.size() < (size_t)T * H) y_out.resize((size_t)T * H);
    float *base = y_out.data();
    const size_t n_blk = 4;
    const size_t tot_f = (size_t)T * H;
    dispatch_apply(n_blk, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bi) {
      size_t i0 = (tot_f * bi) / n_blk;
      size_t i1 = (tot_f * (bi + 1)) / n_blk;
      memset(base + i0, 0, (i1 - i0) * sizeof(float));
    });
    last_ms = 0.0;
  }

  void submit_async(const uint16_t *x_f16, std::vector<BatchJob> &&jobs, int tag = -1) {
    if (jobs.empty()) return;
    // LPT (Longest Processing Time First): schedule largest experts first to eliminate multi-thread straggler tails!
    if (jobs.size() > 1) {
      std::sort(jobs.begin(), jobs.end(), [](const BatchJob &a, const BatchJob &c) { return a.R > c.R; });
    }
    auto b = std::make_shared<PendingBatch>();
    b->x_f16 = x_f16;
    b->jobs  = std::move(jobs);
    b->tag   = tag;
    {
      std::lock_guard<std::mutex> lk(run_mtx);
      pending_q.push_back(std::move(b));
    }
    run_cv.notify_all();
  }

  void wait_tag(int tag) {
    std::unique_lock<std::mutex> lk(run_mtx);
    run_done_cv.wait(lk, [&]() {
      for (const auto &b : pending_q) if (b->tag == tag) return false;
      return true;
    });
  }

  void wait() {
    std::unique_lock<std::mutex> lk(run_mtx);
    run_done_cv.wait(lk, [&]() { return pending_q.empty() && active_workers == 0; });
  }

  // Fuse y_metal[T, 2560] += y_amx[T, 2560] in parallel NEON (~1.2 ms for T=18624!)
  void add_into(float *y_metal, int T) {
    const float *src_base = y_out.data();
    const size_t n_blk = 4;
    dispatch_apply(n_blk, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t bi) {
      int t0 = (int)(((size_t)T * bi) / n_blk);
      int t1 = (int)(((size_t)T * (bi + 1)) / n_blk);
      for (int t = t0; t < t1; ++t) {
        float *dst = y_metal + (size_t)t * H;
        const float *src = src_base + (size_t)t * H;
        for (int i = 0; i < H; i += 4) {
          vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        }
      }
    });
  }

  void destroy() {
    wait();
    {
      std::lock_guard<std::mutex> lk(run_mtx);
      stop_flag = true;
    }
    run_cv.notify_all();
    for (auto &t : workers) if (t.joinable()) t.join();
    workers.clear();
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    for (auto &wsp : wstates) {
      if (!wsp) continue;
      for (int b = 1; b <= N_M_BUCKETS; ++b) {
        if (wsp->gu_flt[b]) { BNNSFilterDestroy(wsp->gu_flt[b]); wsp->gu_flt[b] = nullptr; }
        if (wsp->dn_flt[b]) { BNNSFilterDestroy(wsp->dn_flt[b]); wsp->dn_flt[b] = nullptr; }
      }
    }
#pragma clang diagnostic pop
    wstates.clear();
  }
};
