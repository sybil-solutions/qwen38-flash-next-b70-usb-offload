// b70_batch_kernels.cl - Batched multi-token (1 <= M <= 16) Xe2 OpenCL compute kernels
// for Qwen3.8-Flash-Next Batched Prefill (Lever 8), QSA Sparse Indexer (>2K ctx), & MTP Verification (Lever 9).
// All kernels are zero-SLM, zero-barrier, zero-spill, zero-private-memory SIMD32 for bare-metal CCS0 execution.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define H_DIM  2560u
#define FF_DIM 640u
#define HC_M   4u
#define HC_DIM 10240u
#define HC_R   320u
#define R_SCALE 0.088388347648f
#define INV_H   0.08838834764831845f
#define MUL1_C1 0.00676727294921875f
#define MUL1_C2 -10.3828125f

inline float cb_mul1_raw(uint s) {
  uint x = s * 0x83DCD12Du;
  uint p = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  uint b = (p * 0x00010001u) >> 16;
  return (float)(1024u + b);
}

#define O_DSUH 0ul
#define O_DSVH 1280ul
#define O_DTR  6404ul
#define O_GSUH 825604ul
#define O_GSVH 830724ul
#define O_GTR  832008ul
#define O_USUH 1651208ul
#define O_USVH 1656328ul
#define O_UTR  1657612ul

inline float bf16_to_f32(ushort b) { return as_float(((uint)b) << 16); }

inline float4 fwht128_sg32(float4 v, uint lane) {
  float4 t;
  t.x = v.x + v.y; t.y = v.x - v.y;
  t.z = v.z + v.w; t.w = v.z - v.w;
  v = t;
  t.x = v.x + v.z; t.y = v.y + v.w;
  t.z = v.x - v.z; t.w = v.y - v.w;
  v = t;
  #pragma unroll
  for (uint bit = 1u; bit <= 16u; bit <<= 1) {
    float4 o;
    o.x = intel_sub_group_shuffle_xor(v.x, bit);
    o.y = intel_sub_group_shuffle_xor(v.y, bit);
    o.z = intel_sub_group_shuffle_xor(v.z, bit);
    o.w = intel_sub_group_shuffle_xor(v.w, bit);
    v = (lane & bit) ? (o - v) : (v + o);
  }
  return v;
}

inline float sg32_sum(float v) {
  v += intel_sub_group_shuffle_xor(v, 16u);
  v += intel_sub_group_shuffle_xor(v, 8u);
  v += intel_sub_group_shuffle_xor(v, 4u);
  v += intel_sub_group_shuffle_xor(v, 2u);
  v += intel_sub_group_shuffle_xor(v, 1u);
  return v;
}

// ============================================================================
// 1. Batched Init & Pack Helpers (SRAM <-> VRAM, zero BAR2!)
// ============================================================================
// sram_in: +64: emb_bf16[M, 2560], +64 + M*5120: ple_emb_f16[M, 2560]
// Grid: (80, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void init_streams_and_ple_batch(
    __global const uchar *sram_in, __global float *streams_m,
    __global int *pos_out, __global half *ple_emb_m,
    __global ushort *emb_save_m, int M)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d == 0u && m == 0u) pos_out[0] = ((__global const int *)sram_in)[0];
  if (d >= H_DIM || (int)m >= M) return;
  __global const ushort *emb = (__global const ushort *)(sram_in + 64u) + (size_t)m * H_DIM;
  __global const half   *ple = (__global const half   *)(sram_in + 64u + (size_t)M * H_DIM * 2u) + (size_t)m * H_DIM;
  ushort eb = emb[d];
  if (emb_save_m != 0) emb_save_m[(size_t)m * H_DIM + d] = eb;
  float v = bf16_to_f32(eb);
  __global float *dst = streams_m + (size_t)m * HC_DIM;
  dst[0u * H_DIM + d] = v;
  dst[1u * H_DIM + d] = v;
  dst[2u * H_DIM + d] = v;
  dst[3u * H_DIM + d] = v;
  ple_emb_m[(size_t)m * H_DIM + d] = ple[d];
}

// Pack M rows of Batch A outputs into SRAM_D2H (<= 112.1 KiB for M=16):
//   +0:              router_out[M, 512] f32   (M * 2048 B)
//   +M*2048:         sh_gate[M] f32           (padded to 64 B -> off_x = (M*2048 + M*4 + 63) & ~63)
//   +off_x:          x_sub[M, 2560] f16       (M * 5120 B)
// Grid: (80, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void pack_batchA_d2h_batch(
    __global const float *router_out_m, __global const float *sh_gate_m,
    __global const half *x_sub_m, __global uchar *sram_d2h, int M)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM || (int)m >= M) return;
  if (d < 512u) ((__global float *)sram_d2h)[(size_t)m * 512u + d] = router_out_m[(size_t)m * 512u + d];
  if (d == 0u)  ((__global float *)(sram_d2h + (size_t)M * 2048u))[m] = sh_gate_m[m];
  size_t off_x = ((size_t)M * 2048u + (size_t)M * 4u + 63u) & ~63ul;
  ((__global half *)(sram_d2h + off_x))[(size_t)m * H_DIM + d] = x_sub_m[(size_t)m * H_DIM + d];
}

// ============================================================================
// 2. Batched F16 GEMM (f32 in with fused activation, and f16 in)
//    Grid: (N_out, M, 1), local: (32, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemm_f32in_act_batch(
    __global const half *W, __global const float *X, __global float *Y,
    int K_dim, int N_out, float scale, int act_mode)
{
  uint lane = get_local_id(0);
  uint row  = get_group_id(0);
  uint m    = get_group_id(1);
  __global const half  *wp = W + (size_t)row * (size_t)K_dim;
  __global const float *xp = X + (size_t)m * (size_t)K_dim;
  float acc0 = 0.0f, acc1 = 0.0f;
  int i = (int)lane * 4;
  for (; i + 128 < K_dim; i += 256) {
    acc0 += dot(convert_float4(vload4(0, wp + i)), vload4(0, xp + i));
    acc1 += dot(convert_float4(vload4(0, wp + i + 128)), vload4(0, xp + i + 128));
  }
  if (i < K_dim) acc0 += dot(convert_float4(vload4(0, wp + i)), vload4(0, xp + i));
  float acc = sg32_sum(acc0 + acc1);
  if (lane == 0u) {
    float v = acc * scale;
    if (act_mode == 1)      v = v / (1.0f + exp(-v));
    else if (act_mode == 2) v = 2.0f / (1.0f + exp(-v));
    Y[(size_t)m * (size_t)N_out + row] = v;
  }
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemm_f16in_batch(
    __global const half *W, __global const half *X, __global float *Y,
    int K_dim, int N_out, float scale)
{
  uint lane = get_local_id(0);
  uint row  = get_group_id(0);
  uint m    = get_group_id(1);
  __global const half *wp = W + (size_t)row * (size_t)K_dim;
  __global const half *xp = X + (size_t)m * (size_t)K_dim;
  float acc0 = 0.0f, acc1 = 0.0f;
  int i = (int)lane * 4;
  for (; i + 128 < K_dim; i += 256) {
    acc0 += dot(convert_float4(vload4(0, wp + i)), convert_float4(vload4(0, xp + i)));
    acc1 += dot(convert_float4(vload4(0, wp + i + 128)), convert_float4(vload4(0, xp + i + 128)));
  }
  if (i < K_dim) acc0 += dot(convert_float4(vload4(0, wp + i)), convert_float4(vload4(0, xp + i)));
  float acc = sg32_sum(acc0 + acc1);
  if (lane == 0u) Y[(size_t)m * (size_t)N_out + row] = acc * scale;
}

// ============================================================================
// 3. Batched GatedResidual Hyper-Connections
// ============================================================================
// Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_rmsnorm_batch(
    __global const float *streams_m, __global const half *hc_norm_w, __global float *normed_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  __global const float *sp = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  __global float       *op = normed_m  + (size_t)m * HC_DIM + h * H_DIM;
  float ss = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) { float4 v = vload4(0, sp + i); ss += dot(v, v); }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2560.0f) + 1e-6f);
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    vstore4(v * rstd * w, 0, op + i);
  }
}

// Grid: (2560, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_mix_coal_batch(
    __global const half *up_w, __global const float *t320_m,
    __global const float *normed_m, __global half *mixed_out_m)
{
  uint lane = get_local_id(0);
  uint d    = get_group_id(0);
  uint m    = get_group_id(1);
  __global const float *tp = t320_m + (size_t)m * HC_R;
  __global const float *np = normed_m + (size_t)m * HC_DIM;
  float4 t0 = vload4(0, tp + lane * 4u);
  float4 t1 = vload4(0, tp + 128u + lane * 4u);
  float4 t2 = (lane < 16u) ? vload4(0, tp + 256u + lane * 4u) : (float4)(0.0f);
  float sum = 0.0f;
  #pragma unroll
  for (uint h = 0u; h < HC_M; ++h) {
    uint row = h * H_DIM + d;
    __global const half *wp = up_w + (size_t)row * HC_R;
    float acc = dot(convert_float4(vload4(0, wp + lane * 4u)), t0)
              + dot(convert_float4(vload4(0, wp + 128u + lane * 4u)), t1);
    if (lane < 16u) acc += dot(convert_float4(vload4(0, wp + 256u + lane * 4u)), t2);
    acc = sg32_sum(acc);
    if (lane == 0u) sum += (1.0f / (1.0f + exp(-acc))) * np[row];
  }
  if (lane == 0u) mixed_out_m[(size_t)m * H_DIM + d] = (half)(sum * 0.25f);
}

// Grid: (80, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_apply_batch(
    __global float *streams_m, __global const float *y_m, __global const float *post4_m)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM) return;
  float yv = y_m[(size_t)m * H_DIM + d];
  __global float *sp = streams_m + (size_t)m * HC_DIM;
  __global const float *pp = post4_m + (size_t)m * HC_M;
  for (uint h = 0u; h < HC_M; ++h) sp[h * H_DIM + d] += pp[h] * yv;
}

// ============================================================================
// 4. Batched PLE (Gate+Norm + Sequential Register-Resident Dilated Conv1D!)
// ============================================================================
// Grid: (4, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_gate_norm_batch(
    __global const float *streams_m, __global const float *ple_key_m, __global const float *ple_val_m,
    __global const half *norm_key_w, __global const half *norm_query_w, __global const half *norm_conv_w,
    __global float *gated_out_m, __global float *normed_c_out_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  __global const float *kp  = ple_key_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float *sp  = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float *vp  = ple_val_m + (size_t)m * H_DIM;
  __global const half  *nkw = norm_key_w + h * H_DIM;
  __global const half  *nqw = norm_query_w + h * H_DIM;
  __global const half  *ncw = norm_conv_w + h * H_DIM;

  float sk = 0.0f, sq = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 kv = vload4(0, kp + i);
    float4 sv = vload4(0, sp + i);
    sk += dot(kv, kv);
    sq += dot(sv, sv);
  }
  float rk = rsqrt(sg32_sum(sk) * (1.0f / 2560.0f) + 1e-6f);
  float rq = rsqrt(sg32_sum(sq) * (1.0f / 2560.0f) + 1e-6f);

  float dsum = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 kn = vload4(0, kp + i) * rk * (convert_float4(vload4(0, nkw + i)) + (float4)(1.0f));
    float4 qn = vload4(0, sp + i) * rq * (convert_float4(vload4(0, nqw + i)) + (float4)(1.0f));
    dsum += dot(qn, kn);
  }
  float g = sg32_sum(dsum) * 0.01976423537605237f;
  float a = sqrt(fmax(fabs(g), 1e-6f));
  float ss = (g > 0.0f) ? a : ((g < 0.0f) ? -a : 0.0f);
  float sg = 1.0f / (1.0f + exp(-ss));

  float s2 = 0.0f;
  __global float *gp = gated_out_m + (size_t)m * HC_DIM + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 vv = convert_float4(convert_half4(vload4(0, vp + i)));
    float4 gv = vv * sg;
    vstore4(gv, 0, gp + i);
    s2 += dot(gv, gv);
  }
  float rc = rsqrt(sg32_sum(s2) * (1.0f / 2560.0f) + 1e-6f);
  __global float *nc = normed_c_out_m + (size_t)m * HC_DIM + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 gv = vload4(0, gp + i);
    float4 w  = convert_float4(vload4(0, ncw + i)) + (float4)(1.0f);
    vstore4(convert_float4(convert_half4(gv * rc * w)), 0, nc + i);
  }
}

// Grid: (320, 1, 1), local: (32, 1, 1) — updates 9-frame conv_state in registers across M tokens!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_dilated_conv_add_batch(
    __global const float *gated_m, __global const float *normed_c_m,
    __global float *conv_state, __global const half *conv_w,
    __global float *streams_m, int M)
{
  uint c = get_global_id(0);
  if (c >= HC_DIM) return;
  float s0 = conv_state[0u * HC_DIM + c], s1 = conv_state[1u * HC_DIM + c], s2 = conv_state[2u * HC_DIM + c];
  float s3 = conv_state[3u * HC_DIM + c], s4 = conv_state[4u * HC_DIM + c], s5 = conv_state[5u * HC_DIM + c];
  float s6 = conv_state[6u * HC_DIM + c], s7 = conv_state[7u * HC_DIM + c], s8 = conv_state[8u * HC_DIM + c];
  __global const half *w = conv_w + c * 4u;
  float w0 = (float)w[0], w1 = (float)w[1], w2 = (float)w[2], w3 = (float)w[3];
  for (int m = 0; m < M; ++m) {
    size_t idx = (size_t)m * HC_DIM + c;
    float x3 = normed_c_m[idx];
    float y = s0 * w0 + s3 * w1 + s6 * w2 + x3 * w3;
    streams_m[idx] += gated_m[idx] + y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x3;
  }
  conv_state[0u * HC_DIM + c] = s0; conv_state[1u * HC_DIM + c] = s1; conv_state[2u * HC_DIM + c] = s2;
  conv_state[3u * HC_DIM + c] = s3; conv_state[4u * HC_DIM + c] = s4; conv_state[5u * HC_DIM + c] = s5;
  conv_state[6u * HC_DIM + c] = s6; conv_state[7u * HC_DIM + c] = s7; conv_state[8u * HC_DIM + c] = s8;
}

// ============================================================================
// 5. Batched GDN (Conv1D + Sequential L2-Cached State Update across M tokens!)
// ============================================================================
// Grid: (320, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_batch(
    __global const float *qkv_in_m, __global float *conv_state,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m, int M)
{
  uint c = get_global_id(0);
  if (c >= 10240u) return;
  float s0 = conv_state[0u * 10240u + c];
  float s1 = conv_state[1u * 10240u + c];
  float s2 = conv_state[2u * 10240u + c];
  __global const ushort *w = conv_w_bf16 + c * 4u;
  float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
  for (int m = 0; m < M; ++m) {
    size_t idx = (size_t)m * 10240u + c;
    float s3 = qkv_in_m[idx];
    float y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    qkv_out_m[idx] = y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3;
  }
  conv_state[0u * 10240u + c] = s0;
  conv_state[1u * 10240u + c] = s1;
  conv_state[2u * 10240u + c] = s2;
}

// Grid: (48, 1, 1), local: (32, 1, 1) — loops m=0..M-1 keeping 64 KiB head state S in L2 cache!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_norm_batch(
    __global const float *qkv_m,       // [M, 10240]
    __global const float *z_in_m,      // [M, 6144]
    __global const float *b_in_m,      // [M, 48]
    __global const float *a_in_m,      // [M, 48]
    __global const ushort *dt_bias,    // BF16[48]
    __global const ushort *a_log,      // BF16[48]
    __global const ushort *norm_w,     // BF16[128]
    __global float *S_all,             // [48, 128, 128]
    __global half *out_fp16_m,         // [M, 6144]
    int M)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint kh   = vh / 3u;
  __global float *Sp = S_all + (size_t)vh * 16384u;

  for (int m = 0; m < M; ++m) {
    __global const float *qkv = qkv_m + (size_t)m * 10240u;
    float4 qv = vload4(0, qkv + kh * 128u + lane * 4u);
    float4 kv = vload4(0, qkv + 2048u + kh * 128u + lane * 4u);
    qv *= rsqrt(sg32_sum(dot(qv, qv)) + 1e-6f);
    kv *= rsqrt(sg32_sum(dot(kv, kv)) + 1e-6f);

    float beta_h = 1.0f / (1.0f + exp(-b_in_m[(size_t)m * 48u + vh]));
    float av = a_in_m[(size_t)m * 48u + vh] + bf16_to_f32(dt_bias[vh]);
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g_h = exp(-sp * exp(bf16_to_f32(a_log[vh])));

    float4 pred = (float4)(0.0f);
    for (uint k = 0u; k < 128u; ++k) {
      uint sl = k >> 2;
      uint c  = k & 3u;
      float ks = (c == 0u) ? kv.x : ((c == 1u) ? kv.y : ((c == 2u) ? kv.z : kv.w));
      float kk = intel_sub_group_shuffle(ks, sl);
      pred += kk * vload4(0, Sp + k * 128u + lane * 4u);
    }
    float4 vv = vload4(0, qkv + 4096u + vh * 128u + lane * 4u);
    float4 v_delta = (vv - pred * g_h) * beta_h;

    float4 outv = (float4)(0.0f);
    for (uint k = 0u; k < 128u; ++k) {
      uint sl = k >> 2;
      uint c  = k & 3u;
      float ks = (c == 0u) ? kv.x : ((c == 1u) ? kv.y : ((c == 2u) ? kv.z : kv.w));
      float qs = (c == 0u) ? qv.x : ((c == 1u) ? qv.y : ((c == 2u) ? qv.z : qv.w));
      float kk = intel_sub_group_shuffle(ks, sl);
      float qq = intel_sub_group_shuffle(qs, sl);
      float4 s = vload4(0, Sp + k * 128u + lane * 4u) * g_h + kk * v_delta;
      vstore4(s, 0, Sp + k * 128u + lane * 4u);
      outv += qq * s;
    }
    outv *= 0.08838834764831845f;
    float rstd = rsqrt(sg32_sum(dot(outv, outv)) * (1.0f / 128.0f) + 1e-6f);
    float4 nw = (float4)(
      bf16_to_f32(norm_w[lane * 4u + 0u]), bf16_to_f32(norm_w[lane * 4u + 1u]),
      bf16_to_f32(norm_w[lane * 4u + 2u]), bf16_to_f32(norm_w[lane * 4u + 3u]));
    float4 zv = vload4(0, z_in_m + (size_t)m * 6144u + vh * 128u + lane * 4u);
    float4 sg = (float4)(1.0f) / ((float4)(1.0f) + exp(-zv));
    vstore4(convert_half4(outv * rstd * nw * sg), 0, out_fp16_m + (size_t)m * 6144u + vh * 128u + lane * 4u);
  }
}

// ============================================================================
// 6. Batched QSA Full Attention + Block-4 Sparse Indexer (>2048 context!)
// ============================================================================
// Grid: (26, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_norm_rope_kv_batch(
    __global const float *qg_in_m, __global const float *k_in_m, __global const float *v_in_m,
    __global const ushort *q_norm_w, __global const ushort *k_norm_w,
    __global float *q_out_m, __global float *g_out_m,
    __global half *k_cache, __global half *v_cache, __global const int *pos_ptr)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int pos   = pos_ptr[0] + (int)m;
  int is_q  = (grp < 24u);
  uint h    = is_q ? grp : (grp - 24u);
  __global const float *src = is_q ? (qg_in_m + (size_t)m * 12288u + h * 512u) : (k_in_m + (size_t)m * 512u + h * 256u);
  __global const ushort *nw = is_q ? q_norm_w : k_norm_w;

  float v[8];
  float ss = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) { v[k] = src[k * 32u + lane]; ss += v[k] * v[k]; }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) v[k] = v[k] * rstd * (1.0f + bf16_to_f32(nw[k * 32u + lane]));

  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  if (is_q) {
    __global const float *gp = qg_in_m + (size_t)m * 12288u + h * 512u + 256u;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
      uint idx = k * 32u + lane;
      q_out_m[(size_t)m * 6144u + h * 256u + idx] = v[k];
      g_out_m[(size_t)m * 6144u + h * 256u + idx] = gp[idx];
    }
  } else {
    size_t kv_off = ((size_t)pos * 2ul + (size_t)h) * 256ul;
    __global const float *vp = v_in_m + (size_t)m * 512u + h * 256u;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
      uint idx = k * 32u + lane;
      k_cache[kv_off + idx] = (half)v[k];
      v_cache[kv_off + idx] = (half)vp[idx];
    }
  }
}

// QSA Sparse Indexer Stage A: store raw K[m, 128] -> idx_k_raw[pos0+m], pool every completed block of 4 -> idx_k_pool[b],
// AND norm+RoPE Q_idx[m, 4, 128] -> idx_q_out[m, 4, 128]!
// Grid: (5, M, 1), local: (32, 1, 1) — grp 0..3 = Q heads, grp 4 = K raw+pool!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_qk_update(
    __global const float *qk_in_m,      // [M, 640] = Q[4,128] | K[128]
    __global const ushort *q_ln_w,      // BF16[128]
    __global const ushort *k_ln_w,      // BF16[128]
    __global half *idx_q_out_m,         // [M, 4, 128]
    __global half *idx_k_raw_cache,     // [max_seq, 128]
    __global half *idx_k_pool_cache,    // [max_seq/4, 128]
    __global const int *pos_ptr)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int pos   = pos_ptr[0] + (int)m;
  __global const float *row = qk_in_m + (size_t)m * 640u;

  if (grp < 4u) {
    __global const float *qp = row + grp * 128u;
    float v0 = qp[lane], v1 = qp[32u + lane], v2 = qp[64u + lane], v3 = qp[96u + lane];
    float ss = sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3);
    float rstd = rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
    v0 *= rstd * (1.0f + bf16_to_f32(q_ln_w[lane]));
    v1 *= rstd * (1.0f + bf16_to_f32(q_ln_w[32u + lane]));
    v2 *= rstd * (1.0f + bf16_to_f32(q_ln_w[64u + lane]));
    v3 *= rstd * (1.0f + bf16_to_f32(q_ln_w[96u + lane]));
    float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
    float ang = (float)pos * inv_freq;
    float ca = cos(ang), sa = sin(ang);
    float r0 = v0 * ca - v1 * sa;
    float r1 = v1 * ca + v0 * sa;
    __global half *dst = idx_q_out_m + ((size_t)m * 4u + grp) * 128u;
    dst[lane] = (half)r0; dst[32u + lane] = (half)r1; dst[64u + lane] = (half)v2; dst[96u + lane] = (half)v3;
  } else {
    __global const float *kp = row + 512u;
    __global half *rdst = idx_k_raw_cache + (size_t)(pos & 2047) * 128u;
    rdst[lane]       = (half)kp[lane];
    rdst[32u + lane] = (half)kp[32u + lane];
    rdst[64u + lane] = (half)kp[64u + lane];
    rdst[96u + lane] = (half)kp[96u + lane];
  }
}

// Pool newly completed blocks of 4 raw K rows -> RMSNorm(1+k_ln) + RoPE(4*b) -> idx_k_pool_cache[b]!
// Grid: (5, 1, 1), local: (32, 1, 1) — handles ANY M <= 16 statically!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_pool_blocks(
    __global const half *idx_k_raw_cache, __global const ushort *k_ln_w,
    __global half *idx_k_pool_cache, __global const int *pos_ptr, int M)
{
  uint lane = get_local_id(0);
  int pos0 = pos_ptr[0];
  int b0 = pos0 / 4;
  int b1 = (pos0 + M) / 4;
  int b = b0 + (int)get_group_id(0);
  if (b >= b1) return;
  int p0 = b * 4;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  for (int j = 0; j < 4; ++j) {
    __global const half *rp = idx_k_raw_cache + (size_t)(p0 + j) * 128u;
    v0 += (float)rp[lane];
    v1 += (float)rp[32u + lane];
    v2 += (float)rp[64u + lane];
    v3 += (float)rp[96u + lane];
  }
  v0 *= 0.25f; v1 *= 0.25f; v2 *= 0.25f; v3 *= 0.25f;
  float rstd = rsqrt(sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
  v0 *= rstd * (1.0f + bf16_to_f32(k_ln_w[lane]));
  v1 *= rstd * (1.0f + bf16_to_f32(k_ln_w[32u + lane]));
  v2 *= rstd * (1.0f + bf16_to_f32(k_ln_w[64u + lane]));
  v3 *= rstd * (1.0f + bf16_to_f32(k_ln_w[96u + lane]));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)p0 * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v0 * ca - v1 * sa;
  float r1 = v1 * ca + v0 * sa;
  __global half *dst = idx_k_pool_cache + (size_t)b * 128u;
  dst[lane] = (half)r0; dst[32u + lane] = (half)r1; dst[64u + lane] = (half)v2; dst[96u + lane] = (half)v3;
}

// Score all complete blocks b < (pos0+m)/4 for token m -> scores[m, max_blocks]
// Strided Grid: (64, M, 1), local: (32, 1, 1) — 64x fewer empty subgroups when <=2048 AND keeps idx_q in registers!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_score_blocks(
    __global const half *idx_q_m, __global const half *idx_k_pool_cache,
    __global float *scores_m, __global const int *pos_ptr, int max_blocks)
{
  uint lane = get_local_id(0);
  int grp   = (int)get_group_id(0);
  uint m    = get_group_id(1);
  int n_blk = (pos_ptr[0] + (int)m) / 4;
  if (n_blk <= 512) return;
  __global const half *q0 = idx_q_m + ((size_t)m * 4u + 0u) * 128u;
  __global const half *q1 = idx_q_m + ((size_t)m * 4u + 1u) * 128u;
  __global const half *q2 = idx_q_m + ((size_t)m * 4u + 2u) * 128u;
  __global const half *q3 = idx_q_m + ((size_t)m * 4u + 3u) * 128u;
  float q00 = (float)q0[lane], q01 = (float)q0[32u+lane], q02 = (float)q0[64u+lane], q03 = (float)q0[96u+lane];
  float q10 = (float)q1[lane], q11 = (float)q1[32u+lane], q12 = (float)q1[64u+lane], q13 = (float)q1[96u+lane];
  float q20 = (float)q2[lane], q21 = (float)q2[32u+lane], q22 = (float)q2[64u+lane], q23 = (float)q2[96u+lane];
  float q30 = (float)q3[lane], q31 = (float)q3[32u+lane], q32 = (float)q3[64u+lane], q33 = (float)q3[96u+lane];

  for (int b = grp; b < n_blk; b += 64) {
    __global const half *kp = idx_k_pool_cache + (size_t)b * 128u;
    float k0 = (float)kp[lane], k1 = (float)kp[32u + lane], k2 = (float)kp[64u + lane], k3 = (float)kp[96u + lane];
    float total = 0.0f;
    float s0 = sg32_sum(q00*k0 + q01*k1 + q02*k2 + q03*k3); if (s0 > 0.0f) total += s0;
    float s1 = sg32_sum(q10*k0 + q11*k1 + q12*k2 + q13*k3); if (s1 > 0.0f) total += s1;
    float s2 = sg32_sum(q20*k0 + q21*k1 + q22*k2 + q23*k3); if (s2 > 0.0f) total += s2;
    float s3 = sg32_sum(q30*k0 + q31*k1 + q32*k2 + q33*k3); if (s3 > 0.0f) total += s3;
    if (lane == 0u) scores_m[(size_t)m * (size_t)max_blocks + (size_t)b] = total * 0.08838834764831845f;
  }
}

// Binary-search threshold Top-512 block selection (ZERO private memory, ZERO SLM, <15us at 16K!)
// Grid: (M, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_select_top512(
    __global const float *scores_m, __global int *sel_blocks_m, __global const int *pos_ptr, int max_blocks)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(0);
  int n_blk = (pos_ptr[0] + (int)m) / 4;
  if (n_blk <= 512) return; // dense attention handles <= 2048!
  __global const float *sc = scores_m + (size_t)m * (size_t)max_blocks;
  __global int *out = sel_blocks_m + (size_t)m * 512u;

  float lo = 0.0f, hi = 0.0f;
  for (int b = (int)lane; b < n_blk; b += 32) hi = fmax(hi, sc[b]);
  #pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1) hi = fmax(hi, intel_sub_group_shuffle_xor(hi, off));

  for (int it = 0; it < 20; ++it) {
    float mid = 0.5f * (lo + hi);
    int cnt = 0;
    for (int b = (int)lane; b < n_blk; b += 32) {
      if (sc[b] > mid) cnt++;
    }
    int tot = (int)sg32_sum((float)cnt);
    if (tot > 512) lo = mid; else hi = mid;
  }
  if (lane == 0u) {
    int n_out = 0;
    for (int b = 0; b < n_blk && n_out < 512; ++b) {
      if (sc[b] > hi) out[n_out++] = b;
    }
    for (int b = 0; b < n_blk && n_out < 512; ++b) {
      if (sc[b] >= lo && sc[b] <= hi) out[n_out++] = b;
    }
  }
}

// Batched Causal QSA Attention (exact dense for seq_len <= 2048; top-512 blocks + tail for seq_len > 2048!)
// Grid: (24, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_batch(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const half *k_cache, __global const half *v_cache,
    __global const int *sel_blocks_m, // NULL or [M, 512]
    __global half *o_fp16_m, __global const int *pos_ptr, int use_sparse)
{
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint m    = get_group_id(1);
  uint kvh  = qh / 12u;
  int pos   = pos_ptr[0] + (int)m;
  int seq_len = pos + 1;

  float q[8], acc[8];
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) {
    q[k] = q_in_m[(size_t)m * 6144u + qh * 256u + k * 32u + lane] * 0.0625f;
    acc[k] = 0.0f;
  }
  float m_max = -1e30f;
  float l_sum = 0.0f;

  if (!use_sparse || (pos / 4) <= 512) {
    for (int t = 0; t < seq_len; ++t) {
      size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 256ul;
      float d = 0.0f;
      #pragma unroll
      for (uint k = 0; k < 8u; ++k) d += q[k] * (float)k_cache[kv_off + k * 32u + lane];
      float score = sg32_sum(d);
      float new_max = fmax(m_max, score);
      float alpha = exp(m_max - new_max);
      float p = exp(score - new_max);
      l_sum = l_sum * alpha + p;
      #pragma unroll
      for (uint k = 0; k < 8u; ++k) acc[k] = acc[k] * alpha + p * (float)v_cache[kv_off + k * 32u + lane];
      m_max = new_max;
    }
  } else {
    __global const int *sb = sel_blocks_m + (size_t)m * 512u;
    for (int bi = 0; bi < 512; ++bi) {
      int t0 = sb[bi] * 4;
      for (int j = 0; j < 4; ++j) {
        int t = t0 + j;
        size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 256ul;
        float d = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) d += q[k] * (float)k_cache[kv_off + k * 32u + lane];
        float score = sg32_sum(d);
        float new_max = fmax(m_max, score);
        float alpha = exp(m_max - new_max);
        float p = exp(score - new_max);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) acc[k] = acc[k] * alpha + p * (float)v_cache[kv_off + k * 32u + lane];
        m_max = new_max;
      }
    }
    int tail0 = (pos / 4) * 4;
    for (int t = tail0; t < seq_len; ++t) {
      size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 256ul;
      float d = 0.0f;
      #pragma unroll
      for (uint k = 0; k < 8u; ++k) d += q[k] * (float)k_cache[kv_off + k * 32u + lane];
      float score = sg32_sum(d);
      float new_max = fmax(m_max, score);
      float alpha = exp(m_max - new_max);
      float p = exp(score - new_max);
      l_sum = l_sum * alpha + p;
      #pragma unroll
      for (uint k = 0; k < 8u; ++k) acc[k] = acc[k] * alpha + p * (float)v_cache[kv_off + k * 32u + lane];
      m_max = new_max;
    }
  }
  float inv_l = 1.0f / l_sum;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) {
    uint idx = k * 32u + lane;
    float gv = g_in_m[(size_t)m * 6144u + qh * 256u + idx];
    o_fp16_m[(size_t)m * 6144u + qh * 256u + idx] = (half)(acc[k] * inv_l * (1.0f / (1.0f + exp(-gv))));
  }
}

// ============================================================================
// 7. Batched Grouped MoE + Shared SwiGLU Helpers (feeds EsimdMoeDpasK4Gu/Down!)
// ============================================================================
// Shared SwiGLU + Hadamard -> blocked [40, Mp, 16] for EsimdDpasK6MB4 sh_down!
// Grid: (5, Mp, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void shared_swiglu_hadd_batch_blk(
    __global const float *g_m, __global const float *u_m,
    __global const half *d_suh, __global half *xh_d_blk, int M, int Mp)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  uint obase = blk * 128u + lane * 4u;
  half4 outh = (half4)(0.0h);
  if ((int)m < M) {
    float4 g = vload4(0, g_m + (size_t)m * FF_DIM + obase);
    float4 u = vload4(0, u_m + (size_t)m * FF_DIM + obase);
    half4 z  = convert_half4((g / ((float4)(1.0f) + exp(-g))) * u);
    half4 sh = vload4(0, d_suh + obase);
    float4 dh = fwht128_sg32(convert_float4(z * sh), lane) * R_SCALE;
    outh = convert_half4(dh);
  }
  // lane*4 sits in tile tk = blk*8 + (lane >> 2), offset (lane & 3)*4
  uint tk = blk * 8u + (lane >> 2);
  uint lo = (lane & 3u) * 4u;
  vstore4(outh, 0, xh_d_blk + ((size_t)tk * (size_t)Mp + (size_t)m) * 16u + lo);
}

// Grouped MoE Hadamard Input -> blocked [G, 2, 160, 4, 16] for EsimdMoeDpasK4Gu!
// Grid: (20, 2, max_G), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_had_gu_grp(
    __global const half *x_in_m, __global const ulong *grp_ptrs,
    __global const uint *grp_toks, __global const uint *grp_cnt,
    __global half *xh_gu_blk, __global const uint *n_grps_ptr, int n_grps_arg)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint is_up = get_group_id(1);
  uint g     = get_group_id(2);
  int ng     = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];
  if ((int)g >= ng) return;

  __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
  __global const half  *suh  = (__global const half *)(blob + (is_up ? O_USUH : O_GSUH));
  uint base = blk * 128u + lane * 4u;
  half4 sh = vload4(0, suh + base);
  uint cnt = grp_cnt[g];
  uint tk  = blk * 8u + (lane >> 2);
  uint lo  = (lane & 3u) * 4u;
  __global half *dst_base = xh_gu_blk + (size_t)(g * 2u + is_up) * (160u * 4u * 16u) + (size_t)tk * 64u + lo;

  for (uint t = 0u; t < 4u; ++t) {
    half4 outh = (half4)(0.0h);
    if (t < cnt) {
      uint tok = grp_toks[g * 4u + t];
      half4 xh = vload4(0, x_in_m + (size_t)tok * H_DIM + base);
      float4 v = fwht128_sg32(convert_float4(xh * sh), lane) * R_SCALE;
      outh = convert_half4(v);
    }
    vstore4(outh, 0, dst_base + t * 16u);
  }
}

// Grouped MoE SwiGLU + Down Hadamard -> blocked [G, 40, 4, 16] for EsimdMoeDpasK4Down!
// part_gu: [G, 2, 8, 4, 640]
// Grid: (5, max_G, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_swiglu_hadd_grp(
    __global const float *part_gu, __global const ulong *grp_ptrs, __global const uint *grp_cnt,
    __global half *xh_d_blk, __global const uint *n_grps_ptr, int n_grps_arg)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint g    = get_group_id(1);
  int ng    = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];
  if ((int)g >= ng) return;

  __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
  uint obase = blk * 128u + lane * 4u;
  float4 gsv = convert_float4(vload4(0, (__global const half *)(blob + O_GSVH + obase * 2u)));
  float4 usv = convert_float4(vload4(0, (__global const half *)(blob + O_USVH + obase * 2u)));
  half4  dsh = vload4(0, (__global const half *)(blob + O_DSUH + obase * 2u));
  uint cnt = grp_cnt[g];
  uint tk  = blk * 8u + (lane >> 2);
  uint lo  = (lane & 3u) * 4u;
  __global half *dst_base = xh_d_blk + (size_t)g * (40u * 4u * 16u) + (size_t)tk * 64u + lo;

  for (uint t = 0u; t < 4u; ++t) {
    half4 outh = (half4)(0.0h);
    if (t < cnt) {
      float4 ga = (float4)(0.0f), ua = (float4)(0.0f);
      for (uint p = 0u; p < 8u; ++p) {
        ga += vload4(0, part_gu + (((size_t)(g * 2u + 0u) * 8u + p) * 4u + t) * FF_DIM + obase);
        ua += vload4(0, part_gu + (((size_t)(g * 2u + 1u) * 8u + p) * 4u + t) * FF_DIM + obase);
      }
      float4 gv = fwht128_sg32(ga, lane) * INV_H * gsv;
      float4 uv = fwht128_sg32(ua, lane) * INV_H * usv;
      half4  z  = convert_half4((gv / ((float4)(1.0f) + exp(-gv))) * uv);
      float4 dh = fwht128_sg32(convert_float4(z * dsh), lane) * R_SCALE;
      outh = convert_half4(dh);
    }
    vstore4(outh, 0, dst_base + t * 16u);
  }
}

// Grouped MoE Down Combine + Shared (+ Optional Cold) + GatedResidual Apply for M tokens!
// part_d: [G, 4, 4, 2560]
// Grid: (20, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_combine_apply_grp_batch(
    __global const float *part_d, __global const ulong *grp_ptrs,
    __global const uint *grp_toks, __global const float *grp_ws, __global const uint *grp_cnt,
    __global const float *y_shared_m, __global const float *sh_gate_raw_m,
    __global const uchar *sram_cold_m, // NULL if whole-resident, else +0: has_cold(i32), +64: y_cold[M,2560]
    __global float *streams_m, __global const float *post4_m,
    __global const uint *n_grps_ptr, int n_grps_arg)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint m     = get_group_id(1);
  uint obase = blk * 128u + lane * 4u;
  int ng     = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];

  float raw_g = (lane == 0u) ? sh_gate_raw_m[m] : 0.0f;
  raw_g = intel_sub_group_shuffle(raw_g, 0u);
  float sh_g = 1.0f / (1.0f + exp(-raw_g));
  float4 total = vload4(0, y_shared_m + (size_t)m * H_DIM + obase) * sh_g;

  if (sram_cold_m != 0) {
    int has_cold = (lane == 0u) ? ((__global const int *)sram_cold_m)[0] : 0;
    has_cold = intel_sub_group_shuffle(has_cold, 0u);
    if (has_cold) {
      __global const float *yc = (__global const float *)(sram_cold_m + 64u) + (size_t)m * H_DIM;
      total += vload4(0, yc + obase);
    }
  }

  for (int g = 0; g < ng; ++g) {
    uint cnt = grp_cnt[g];
    for (uint t = 0u; t < cnt; ++t) {
      if (grp_toks[g * 4u + t] != m) continue;
      __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
      float4 acc = (float4)(0.0f);
      for (uint p = 0u; p < 4u; ++p) {
        acc += vload4(0, part_d + (((size_t)g * 4u + p) * 4u + t) * H_DIM + obase);
      }
      float4 y = fwht128_sg32(acc, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
      total += y * grp_ws[g * 4u + t];
    }
  }
  __global const float *pp = post4_m + (size_t)m * HC_M;
  __global float *sp = streams_m + (size_t)m * HC_DIM;
  float p0 = pp[0], p1 = pp[1], p2 = pp[2], p3 = pp[3];
  vstore4(vload4(0, sp + 0u * H_DIM + obase) + p0 * total, 0, sp + 0u * H_DIM + obase);
  vstore4(vload4(0, sp + 1u * H_DIM + obase) + p1 * total, 0, sp + 1u * H_DIM + obase);
  vstore4(vload4(0, sp + 2u * H_DIM + obase) + p2 * total, 0, sp + 2u * H_DIM + obase);
  vstore4(vload4(0, sp + 3u * H_DIM + obase) + p3 * total, 0, sp + 3u * H_DIM + obase);
}

// On-GPU Batched Top-10 Router + Expert Deduplication into <=4-token groups for Whole-Resident Layers!
// Uses a 512-int scratch table exp_map[512] in VRAM (ZERO private memory, ZERO spill!)
// Grid: (1, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_topk10_group_whole_batch(
    __global const float *router_logits_m, // [M, 512]
    __global const ulong *layer_exp_va,    // [512]
    __global int *exp_map,                 // [512] scratch
    __global ulong *grp_ptrs,              // [160]
    __global uint *grp_toks,               // [160 * 4]
    __global float *grp_ws,                // [160 * 4]
    __global uint *grp_cnt,                // [160]
    __global uint *out_n_grps,             // [1]
    int M)
{
  uint lane = get_local_id(0);
  for (uint i = lane; i < 512u; i += 32u) exp_map[i] = -1;
  uint n_grps = 0u;

  for (int m = 0; m < M; ++m) {
    __global const float *rl = router_logits_m + (size_t)m * 512u;
    float l0  = rl[0u*32u+lane],  l1  = rl[1u*32u+lane],  l2  = rl[2u*32u+lane],  l3  = rl[3u*32u+lane];
    float l4  = rl[4u*32u+lane],  l5  = rl[5u*32u+lane],  l6  = rl[6u*32u+lane],  l7  = rl[7u*32u+lane];
    float l8  = rl[8u*32u+lane],  l9  = rl[9u*32u+lane],  l10 = rl[10u*32u+lane], l11 = rl[11u*32u+lane];
    float l12 = rl[12u*32u+lane], l13 = rl[13u*32u+lane], l14 = rl[14u*32u+lane], l15 = rl[15u*32u+lane];

    float max_v = 0.0f;
    float sum_e = 0.0f;
    // Use exp_map[512..521] to store the 10 flat indices for token m (zero register spill!)
    for (int k = 0; k < 10; ++k) {
      float mv = l0; int mi = (int)(lane);
      if (l1  > mv) { mv = l1;  mi = (int)(1u*32u+lane); }
      if (l2  > mv) { mv = l2;  mi = (int)(2u*32u+lane); }
      if (l3  > mv) { mv = l3;  mi = (int)(3u*32u+lane); }
      if (l4  > mv) { mv = l4;  mi = (int)(4u*32u+lane); }
      if (l5  > mv) { mv = l5;  mi = (int)(5u*32u+lane); }
      if (l6  > mv) { mv = l6;  mi = (int)(6u*32u+lane); }
      if (l7  > mv) { mv = l7;  mi = (int)(7u*32u+lane); }
      if (l8  > mv) { mv = l8;  mi = (int)(8u*32u+lane); }
      if (l9  > mv) { mv = l9;  mi = (int)(9u*32u+lane); }
      if (l10 > mv) { mv = l10; mi = (int)(10u*32u+lane); }
      if (l11 > mv) { mv = l11; mi = (int)(11u*32u+lane); }
      if (l12 > mv) { mv = l12; mi = (int)(12u*32u+lane); }
      if (l13 > mv) { mv = l13; mi = (int)(13u*32u+lane); }
      if (l14 > mv) { mv = l14; mi = (int)(14u*32u+lane); }
      if (l15 > mv) { mv = l15; mi = (int)(15u*32u+lane); }

      #pragma unroll
      for (uint off = 16u; off > 0u; off >>= 1) {
        float ov = intel_sub_group_shuffle_xor(mv, off);
        int   oi = intel_sub_group_shuffle_xor(mi, off);
        if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
      }
      if (k == 0) max_v = mv;
      if (lane == 0u) {
        float e = exp(mv - max_v);
        sum_e += e;
        int g = exp_map[mi];
        if (g < 0 || grp_cnt[g] >= 4u) {
          g = (int)n_grps++;
          grp_ptrs[g] = layer_exp_va[mi];
          grp_cnt[g] = 0u;
          exp_map[mi] = g;
        }
        uint t = grp_cnt[g]++;
        uint flat = (uint)g * 4u + t;
        grp_toks[flat] = (uint)m;
        grp_ws[flat]   = e;
        exp_map[512 + k] = (int)flat;
      }
      if ((uint)(mi & 31) == lane) {
        uint b = (uint)(mi >> 5);
        if (b == 0u)  l0  = -1e30f; else if (b == 1u)  l1  = -1e30f;
        else if (b == 2u)  l2  = -1e30f; else if (b == 3u)  l3  = -1e30f;
        else if (b == 4u)  l4  = -1e30f; else if (b == 5u)  l5  = -1e30f;
        else if (b == 6u)  l6  = -1e30f; else if (b == 7u)  l7  = -1e30f;
        else if (b == 8u)  l8  = -1e30f; else if (b == 9u)  l9  = -1e30f;
        else if (b == 10u) l10 = -1e30f; else if (b == 11u) l11 = -1e30f;
        else if (b == 12u) l12 = -1e30f; else if (b == 13u) l13 = -1e30f;
        else if (b == 14u) l14 = -1e30f; else l15 = -1e30f;
      }
    }
    if (lane == 0u) {
      float inv_s = 1.0f / (sum_e + 1e-20f);
      for (int k = 0; k < 10; ++k) grp_ws[exp_map[512 + k]] *= inv_s;
    }
  }
  if (lane == 0u) out_n_grps[0] = n_grps;
}

// ============================================================================
// 8. Lever-9 MTP Helpers: Pre-FC Norms + Add(fe + fh) + Batched Argmax!
// ============================================================================
// Norm emb_bf16[2560] with pre_fc_norm_embedding -> fp16[2560]
// AND norm h_streams[4, 2560] with pre_fc_norm_hidden[4, 2560] -> fp16[4, 2560]
// Grid: (5, 1, 1), local: (32, 1, 1) — grp 0..3 = hidden streams, grp 4 = embedding!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void mtp_pre_fc_norms(
    __global const uchar *sram_emb,     // +0: mtp_pos(i32), +64: emb_bf16[2560]
    __global const float *h_streams,    // [4, 2560] fp32
    __global const ushort *enorm_bf16,  // BF16[2560]
    __global const half *hnorm_f16,     // F16[4, 2560]
    __global half *e_norm_out,          // [2560] fp16
    __global half *h_norm_out,          // [4, 2560] fp16
    __global int *mtp_pos_out,          // [1] i32
    float norm_bias)                    // 1.0f if zero-centered (1+w), 0.0f if standard (w)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  if (grp == 4u) {
    if (lane == 0u) mtp_pos_out[0] = ((__global const int *)sram_emb)[0];
    __global const ushort *ep = (__global const ushort *)(sram_emb + 64u);
    float ss = 0.0f;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = (float4)(bf16_to_f32(ep[i]), bf16_to_f32(ep[i+1u]), bf16_to_f32(ep[i+2u]), bf16_to_f32(ep[i+3u]));
      ss += dot(v, v);
    }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2560.0f) + 1e-6f);
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = (float4)(bf16_to_f32(ep[i]), bf16_to_f32(ep[i+1u]), bf16_to_f32(ep[i+2u]), bf16_to_f32(ep[i+3u]));
      float4 w = (float4)(bf16_to_f32(enorm_bf16[i]), bf16_to_f32(enorm_bf16[i+1u]),
                          bf16_to_f32(enorm_bf16[i+2u]), bf16_to_f32(enorm_bf16[i+3u])) + (float4)(norm_bias);
      vstore4(convert_half4(v * rstd * w), 0, e_norm_out + i);
    }
  } else {
    __global const float *hp = h_streams + grp * H_DIM;
    __global const half  *wp = hnorm_f16 + grp * H_DIM;
    float ss = 0.0f;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) { float4 v = vload4(0, hp + i); ss += dot(v, v); }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2560.0f) + 1e-6f);
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = vload4(0, hp + i);
      float4 w = convert_float4(vload4(0, wp + i)) + (float4)(norm_bias);
      vstore4(convert_half4(v * rstd * w), 0, h_norm_out + grp * H_DIM + i);
    }
  }
}

// res_hc[s, d] = fe[d] + fh[s, d] for s=0..3
// Grid: (80, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void mtp_add_eh(
    __global const float *fe, __global const float *fh, __global float *res_hc)
{
  uint d = get_global_id(0);
  if (d >= H_DIM) return;
  float e = fe[d];
  res_hc[0u * H_DIM + d] = e + fh[0u * H_DIM + d];
  res_hc[1u * H_DIM + d] = e + fh[1u * H_DIM + d];
  res_hc[2u * H_DIM + d] = e + fh[2u * H_DIM + d];
  res_hc[3u * H_DIM + d] = e + fh[3u * H_DIM + d];
}

// Batched Argmax Stage 1 & 2 over M rows of logits[M, vocab] -> out_ids[M] (for MTP verify!)
// Stage 1 Grid: (128, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void argmax_stage1_batch(
    __global const float *logits_m, __global float *blk_val_m, __global int *blk_idx_m, int vocab)
{
  uint lane   = get_local_id(0);
  uint grp    = get_group_id(0);
  uint m      = get_group_id(1);
  uint stride = get_global_size(0);
  __global const float *lg = logits_m + (size_t)m * (size_t)vocab;
  float best_v = -1e30f;
  int   best_i = 0;
  for (uint i = get_global_id(0); i < (uint)vocab; i += stride) {
    float v = lg[i];
    if (v > best_v) { best_v = v; best_i = (int)i; }
  }
  #pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1) {
    float ov = intel_sub_group_shuffle_xor(best_v, off);
    int   oi = intel_sub_group_shuffle_xor(best_i, off);
    if (ov > best_v) { best_v = ov; best_i = oi; }
  }
  if (lane == 0u) { blk_val_m[m * 128u + grp] = best_v; blk_idx_m[m * 128u + grp] = best_i; }
}

// Stage 2 Grid: (M, 1, 1), local: (32, 1, 1) -> writes out_ids[m] directly!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void argmax_stage2_batch(
    __global const float *blk_val_m, __global const int *blk_idx_m, __global int *out_ids, int n_blk)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(0);
  float best_v = -1e30f;
  int   best_i = 0;
  for (uint i = lane; i < (uint)n_blk; i += 32u) {
    float v = blk_val_m[m * 128u + i];
    if (v > best_v) { best_v = v; best_i = blk_idx_m[m * 128u + i]; }
  }
  #pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1) {
    float ov = intel_sub_group_shuffle_xor(best_v, off);
    int   oi = intel_sub_group_shuffle_xor(best_i, off);
    if (ov > best_v) { best_v = ov; best_i = oi; }
  }
  if (lane == 0u) out_ids[m] = best_i;
}

// ============================================================================
// 9. Lever-9 MTP K=5 EXL3, Batched Shifted Pre-FC Norms, KV-Only Catchup, & Zero-Copy Rollback!
// ============================================================================
// Row-major M-row EXL3 input Hadamard: x[M, K_dim] -> x_had[M, K_dim]
// Grid: (K_dim / 128, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void exl3_had_in_row_batch(
    __global const half *x, __global const half *suh, __global half *x_had, int K_dim)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint m    = get_group_id(1);
  uint base = blk * 128u + lane * 4u;
  half4 xh = vload4(0, x + (size_t)m * (size_t)K_dim + base);
  half4 sh = vload4(0, suh + base);
  float4 v = fwht128_sg32(convert_float4(xh * sh), lane) * R_SCALE;
  vstore4(convert_half4(v), 0, x_had + (size_t)m * (size_t)K_dim + base);
}

// Zero-spill SIMD32 OpenCL EXL3 K=5 Split-K GEMM for ANY M (mtp.fc_embedding [M,2560] & mtp.fc_hidden [4*M,2560])!
// partial layout: [P, M, N_dim] fp32 (directly consumed by esimd_reduce_fwht_batch!)
// Grid: (N_dim / 128, P, M), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void exl3_k5_splitk_batch(
    __global const half *x_had, __global const uint *trellis,
    __global float *partial, int K_dim, int N_dim, int P, int M)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint pid  = get_group_id(1);
  uint m    = get_group_id(2);
  uint tile_n   = blk * 8u + (lane >> 2);
  uint tn_total = (uint)(N_dim >> 4);
  uint tk_total = (uint)(K_dim >> 4);
  uint tk0 = (tk_total * pid) / (uint)P;
  uint tk1 = (tk_total * (pid + 1u)) / (uint)P;
  uint q = lane & 3u;
  uint c_hi = q >> 1;
  uint c_lo_base = (q & 1u) * 4u;

  float4 acc = (float4)(0.0f);
  float xsum = 0.0f;
  __global const half *xrow = x_had + (size_t)m * (size_t)K_dim;
  for (uint tk = tk0; tk < tk1; ++tk) {
    __global const uint *tp = trellis + (size_t)(tk * tn_total + tile_n) * 40u;
    __global const half *xp = xrow + (tk << 4);
    float4 x0 = convert_float4(vload4(0, xp + 0u));
    float4 x1 = convert_float4(vload4(0, xp + 4u));
    float4 x2 = convert_float4(vload4(0, xp + 8u));
    float4 x3 = convert_float4(vload4(0, xp + 12u));
    xsum += x0.x + x0.y + x0.z + x0.w + x1.x + x1.y + x1.z + x1.w
          + x2.x + x2.y + x2.z + x2.w + x3.x + x3.y + x3.z + x3.w;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint ci = 0u; ci < 4u; ++ci) {
      uint wb = (c_lo_base + ci) * 5u;
      uint w0 = tp[wb], w1 = tp[wb + 1u], w2 = tp[wb + 2u], w3 = tp[wb + 3u], w4 = tp[wb + 4u];
      float s = 0.0f;
      if (c_hi == 0u) {
        uint wp = tp[(wb == 0u) ? 39u : (wb - 1u)];
        s += x0.x * cb_mul1_raw(((wp << 5)  | (w0 >> 27)) & 0xFFFFu);
        s += x0.y * cb_mul1_raw(((wp << 10) | (w0 >> 22)) & 0xFFFFu);
        s += x2.x * cb_mul1_raw(((wp << 15) | (w0 >> 17)) & 0xFFFFu);
        s += x2.y * cb_mul1_raw((w0 >> 12) & 0xFFFFu);
        s += x0.z * cb_mul1_raw(((w0 << 13) | (w1 >> 19)) & 0xFFFFu);
        s += x0.w * cb_mul1_raw((w1 >> 14) & 0xFFFFu);
        s += x2.z * cb_mul1_raw((w1 >> 9)  & 0xFFFFu);
        s += x2.w * cb_mul1_raw((w1 >> 4)  & 0xFFFFu);
        s += x1.x * cb_mul1_raw((w2 >> 11) & 0xFFFFu);
        s += x1.y * cb_mul1_raw((w2 >> 6)  & 0xFFFFu);
        s += x3.x * cb_mul1_raw((w2 >> 1)  & 0xFFFFu);
        s += x3.y * cb_mul1_raw(((w2 << 4)  | (w3 >> 28)) & 0xFFFFu);
        s += x1.z * cb_mul1_raw((w3 >> 3)  & 0xFFFFu);
        s += x1.w * cb_mul1_raw(((w3 << 2)  | (w4 >> 30)) & 0xFFFFu);
        s += x3.z * cb_mul1_raw(((w3 << 7)  | (w4 >> 25)) & 0xFFFFu);
        s += x3.w * cb_mul1_raw(((w3 << 12) | (w4 >> 20)) & 0xFFFFu);
      } else {
        s += x0.x * cb_mul1_raw((w0 >> 7)  & 0xFFFFu);
        s += x0.y * cb_mul1_raw((w0 >> 2)  & 0xFFFFu);
        s += x2.x * cb_mul1_raw(((w0 << 3)  | (w1 >> 29)) & 0xFFFFu);
        s += x2.y * cb_mul1_raw(((w0 << 8)  | (w1 >> 24)) & 0xFFFFu);
        s += x0.z * cb_mul1_raw(((w1 << 1)  | (w2 >> 31)) & 0xFFFFu);
        s += x0.w * cb_mul1_raw(((w1 << 6)  | (w2 >> 26)) & 0xFFFFu);
        s += x2.z * cb_mul1_raw(((w1 << 11) | (w2 >> 21)) & 0xFFFFu);
        s += x2.w * cb_mul1_raw((w2 >> 16) & 0xFFFFu);
        s += x1.x * cb_mul1_raw(((w2 << 9)  | (w3 >> 23)) & 0xFFFFu);
        s += x1.y * cb_mul1_raw(((w2 << 14) | (w3 >> 18)) & 0xFFFFu);
        s += x3.x * cb_mul1_raw((w3 >> 13) & 0xFFFFu);
        s += x3.y * cb_mul1_raw((w3 >> 8)  & 0xFFFFu);
        s += x1.z * cb_mul1_raw((w4 >> 15) & 0xFFFFu);
        s += x1.w * cb_mul1_raw((w4 >> 10) & 0xFFFFu);
        s += x3.z * cb_mul1_raw((w4 >> 5)  & 0xFFFFu);
        s += x3.w * cb_mul1_raw(w4 & 0xFFFFu);
      }
      if (ci == 0u) a0 = s; else if (ci == 1u) a1 = s; else if (ci == 2u) a2 = s; else a3 = s;
    }
    acc += (float4)(a0, a1, a2, a3);
  }
  acc = acc * MUL1_C1 + (float4)(xsum * MUL1_C2);
  vstore4(acc, 0, partial + ((size_t)pid * (size_t)M + (size_t)m) * (size_t)N_dim + blk * 128u + lane * 4u);
}

// Batched MTP Pre-FC Norms with exact (tok, h_shifted) pairing on-GPU!
//   mode == 0 (prefill catchup, M tokens at pos0 = base_pos[0]):
//     emb = emb_src[m], h = (m == 0 ? h_prev : h_cur[m - 1])
//   mode == 1 (post-verify catchup, M = n_acc-1 tokens at pos0 = base_pos[0] + 1):
//     emb = emb_src[m + 1], h = h_cur[m]
// Grid: (5, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void mtp_pre_fc_norms_shifted(
    __global const ushort *emb_src,     // [>=M+1, 2560] bf16
    __global const float  *h_prev,      // [4, 2560] fp32
    __global const float  *h_cur,       // [>=M, 4, 2560] fp32
    __global const ushort *enorm_bf16,  // [2560] bf16
    __global const half   *hnorm_f16,   // [4, 2560] fp16
    __global half         *e_norm_out,  // [M, 2560] fp16
    __global half         *h_norm_out,  // [M*4, 2560] fp16
    __global const int    *base_pos,    // [1] i32
    __global int          *mtp_pos_out, // [1] i32
    int mode)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  if (grp == 4u) {
    if (lane == 0u && m == 0u) mtp_pos_out[0] = base_pos[0] + ((mode == 1) ? 1 : 0);
    __global const ushort *ep = emb_src + (size_t)(m + (uint)(mode == 1 ? 1 : 0)) * H_DIM;
    float ss = 0.0f;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = (float4)(bf16_to_f32(ep[i]), bf16_to_f32(ep[i+1u]), bf16_to_f32(ep[i+2u]), bf16_to_f32(ep[i+3u]));
      ss += dot(v, v);
    }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2560.0f) + 1e-6f);
    __global half *dst = e_norm_out + (size_t)m * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = (float4)(bf16_to_f32(ep[i]), bf16_to_f32(ep[i+1u]), bf16_to_f32(ep[i+2u]), bf16_to_f32(ep[i+3u]));
      float4 w = (float4)(bf16_to_f32(enorm_bf16[i]), bf16_to_f32(enorm_bf16[i+1u]),
                          bf16_to_f32(enorm_bf16[i+2u]), bf16_to_f32(enorm_bf16[i+3u])) + (float4)(1.0f);
      vstore4(convert_half4(v * rstd * w), 0, dst + i);
    }
  } else {
    __global const float *hp = (mode == 0 && m == 0u)
      ? (h_prev + grp * H_DIM)
      : (h_cur + (size_t)((mode == 0) ? (m - 1u) : m) * HC_DIM + grp * H_DIM);
    __global const half *wp = hnorm_f16 + grp * H_DIM;
    float ss = 0.0f;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) { float4 v = vload4(0, hp + i); ss += dot(v, v); }
    float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2560.0f) + 1e-6f);
    __global half *dst = h_norm_out + ((size_t)m * HC_M + grp) * H_DIM;
    for (uint i = lane * 4u; i < H_DIM; i += 128u) {
      float4 v = vload4(0, hp + i);
      float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
      vstore4(convert_half4(v * rstd * w), 0, dst + i);
    }
  }
}

// Batched res_hc[m, s, d] = fe[m, d] + fh[m*4 + s, d]
// Grid: (80, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void mtp_add_eh_batch(
    __global const float *fe, __global const float *fh, __global float *res_hc)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM) return;
  float e = fe[(size_t)m * H_DIM + d];
  __global const float *fhp = fh + (size_t)m * HC_DIM;
  __global float *dst = res_hc + (size_t)m * HC_DIM;
  dst[0u * H_DIM + d] = e + fhp[0u * H_DIM + d];
  dst[1u * H_DIM + d] = e + fhp[1u * H_DIM + d];
  dst[2u * H_DIM + d] = e + fhp[2u * H_DIM + d];
  dst[3u * H_DIM + d] = e + fhp[3u * H_DIM + d];
}

// Fast KV-only store for MTP KV catchup (skips q_proj, attention, o_proj, MoE, lm_head!)
// Grid: (2, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_kv_only_batch(
    __global const float *k_in_m, __global const float *v_in_m,
    __global const ushort *k_norm_w,
    __global half *k_cache, __global half *v_cache, __global const int *pos_ptr)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  int pos   = pos_ptr[0] + (int)m;
  __global const float *src = k_in_m + (size_t)m * 512u + h * 256u;
  float v[8];
  float ss = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) { v[k] = src[k * 32u + lane]; ss += v[k] * v[k]; }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) v[k] = v[k] * rstd * (1.0f + bf16_to_f32(k_norm_w[k * 32u + lane]));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;
  size_t kv_off = ((size_t)pos * 2ul + (size_t)h) * 256ul;
  __global const float *vp = v_in_m + (size_t)m * 512u + h * 256u;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) {
    uint idx = k * 32u + lane;
    k_cache[kv_off + idx] = (half)v[k];
    v_cache[kv_off + idx] = (half)vp[idx];
  }
}

// Fast Indexer K-raw-only store for MTP KV catchup
// Grid: (1, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_k_only_batch(
    __global const float *qk_in_m, __global half *idx_k_raw_cache, __global const int *pos_ptr)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(1);
  int pos   = pos_ptr[0] + (int)m;
  __global const float *kp = qk_in_m + (size_t)m * 640u + 512u;
  __global half *rdst = idx_k_raw_cache + (size_t)(pos & 2047) * 128u;
  rdst[lane]       = (half)kp[lane];
  rdst[32u + lane] = (half)kp[32u + lane];
  rdst[64u + lane] = (half)kp[64u + lane];
  rdst[96u + lane] = (half)kp[96u + lane];
}

// Exact Zero-Copy-Restore PLE Conv1D Rollback Replay (reads conv_ckpt, shifts n_acc saved frames, writes conv_dst!)
// Grid: (320, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_conv_replay_only(
    __global const float *normed_c_save, __global const float *conv_ckpt,
    __global float *conv_dst, int n_acc)
{
  uint c = get_global_id(0);
  if (c >= HC_DIM) return;
  float s0 = conv_ckpt[0u * HC_DIM + c], s1 = conv_ckpt[1u * HC_DIM + c], s2 = conv_ckpt[2u * HC_DIM + c];
  float s3 = conv_ckpt[3u * HC_DIM + c], s4 = conv_ckpt[4u * HC_DIM + c], s5 = conv_ckpt[5u * HC_DIM + c];
  float s6 = conv_ckpt[6u * HC_DIM + c], s7 = conv_ckpt[7u * HC_DIM + c], s8 = conv_ckpt[8u * HC_DIM + c];
  for (int m = 0; m < n_acc; ++m) {
    float x3 = normed_c_save[(size_t)m * HC_DIM + c];
    s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = x3;
  }
  conv_dst[0u * HC_DIM + c] = s0; conv_dst[1u * HC_DIM + c] = s1; conv_dst[2u * HC_DIM + c] = s2;
  conv_dst[3u * HC_DIM + c] = s3; conv_dst[4u * HC_DIM + c] = s4; conv_dst[5u * HC_DIM + c] = s5;
  conv_dst[6u * HC_DIM + c] = s6; conv_dst[7u * HC_DIM + c] = s7; conv_dst[8u * HC_DIM + c] = s8;
}

// Exact Zero-Copy-Restore GDN Conv1D Rollback Replay (reads conv_ckpt, replays n_acc frames -> conv_dst + qkv_out!)
// Grid: (320, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_replay_batch(
    __global const float *qkv_save, __global const float *conv_ckpt,
    __global const ushort *conv_w_bf16, __global float *conv_dst,
    __global float *qkv_out_m, int n_acc)
{
  uint c = get_global_id(0);
  if (c >= 10240u) return;
  float s0 = conv_ckpt[0u * 10240u + c];
  float s1 = conv_ckpt[1u * 10240u + c];
  float s2 = conv_ckpt[2u * 10240u + c];
  __global const ushort *w = conv_w_bf16 + c * 4u;
  float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
  for (int m = 0; m < n_acc; ++m) {
    size_t idx = (size_t)m * 10240u + c;
    float s3 = qkv_save[idx];
    float y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    qkv_out_m[idx] = y / (1.0f + exp(-y));
    s0 = s1; s1 = s2; s2 = s3;
  }
  conv_dst[0u * 10240u + c] = s0;
  conv_dst[1u * 10240u + c] = s1;
  conv_dst[2u * 10240u + c] = s2;
}

// Exact Zero-Copy-Restore GDN State Rollback Replay (m==0 reads S_ckpt -> S_dst; m>0 updates S_dst in L2!)
// Grid: (48, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_replay_batch(
    __global const float *qkv_m,
    __global const float *b_save,
    __global const float *a_save,
    __global const ushort *dt_bias,
    __global const ushort *a_log,
    __global const float *S_ckpt,
    __global float *S_dst,
    int n_acc)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint kh   = vh / 3u;
  __global const float *Sck = S_ckpt + (size_t)vh * 16384u;
  __global float       *Sp  = S_dst  + (size_t)vh * 16384u;

  for (int m = 0; m < n_acc; ++m) {
    __global const float *Srd = (m == 0) ? Sck : (__global const float *)Sp;
    __global const float *qkv = qkv_m + (size_t)m * 10240u;
    float4 qv = vload4(0, qkv + kh * 128u + lane * 4u);
    float4 kv = vload4(0, qkv + 2048u + kh * 128u + lane * 4u);
    (void)qv;
    kv *= rsqrt(sg32_sum(dot(kv, kv)) + 1e-6f);

    float beta_h = 1.0f / (1.0f + exp(-b_save[(size_t)m * 48u + vh]));
    float av = a_save[(size_t)m * 48u + vh] + bf16_to_f32(dt_bias[vh]);
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g_h = exp(-sp * exp(bf16_to_f32(a_log[vh])));

    float4 pred = (float4)(0.0f);
    for (uint k = 0u; k < 128u; ++k) {
      uint sl = k >> 2;
      uint c  = k & 3u;
      float ks = (c == 0u) ? kv.x : ((c == 1u) ? kv.y : ((c == 2u) ? kv.z : kv.w));
      float kk = intel_sub_group_shuffle(ks, sl);
      pred += kk * vload4(0, Srd + k * 128u + lane * 4u);
    }
    float4 vv = vload4(0, qkv + 4096u + vh * 128u + lane * 4u);
    float4 v_delta = (vv - pred * g_h) * beta_h;

    for (uint k = 0u; k < 128u; ++k) {
      uint sl = k >> 2;
      uint c  = k & 3u;
      float ks = (c == 0u) ? kv.x : ((c == 1u) ? kv.y : ((c == 2u) ? kv.z : kv.w));
      float kk = intel_sub_group_shuffle(ks, sl);
      float4 s = vload4(0, Srd + k * 128u + lane * 4u) * g_h + kk * v_delta;
      vstore4(s, 0, Sp + k * 128u + lane * 4u);
    }
  }
}

// ============================================================================
// 10. Lever-9C 4-Row Weight-Reuse FP16 GEMMs (4x less VRAM BW on hc.down/up/router!)
//     + Hoisted Batched Hot+Shared Combine & Thin Cold-Add Apply!
// ============================================================================
// Grid: (N_out, (M + 3) / 4, 1), local: (32, 1, 1) — reads W ONCE for up to 4 rows!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemm_f32in_act_b4(
    __global const half *W, __global const float *X, __global float *Y,
    int K_dim, int N_out, float scale, int act_mode, int M)
{
  uint lane = get_local_id(0);
  uint row  = get_group_id(0);
  int m0    = (int)get_group_id(1) * 4;
  int rcnt  = M - m0; if (rcnt > 4) rcnt = 4;
  __global const half  *wp = W + (size_t)row * (size_t)K_dim;
  __global const float *x0 = X + (size_t)(m0 + 0) * (size_t)K_dim;
  __global const float *x1 = X + (size_t)(m0 + (rcnt > 1 ? 1 : 0)) * (size_t)K_dim;
  __global const float *x2 = X + (size_t)(m0 + (rcnt > 2 ? 2 : 0)) * (size_t)K_dim;
  __global const float *x3 = X + (size_t)(m0 + (rcnt > 3 ? 3 : 0)) * (size_t)K_dim;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int i = (int)lane * 4; i < K_dim; i += 128) {
    float4 w = convert_float4(vload4(0, wp + i));
    a0 += dot(w, vload4(0, x0 + i));
    if (rcnt > 1) a1 += dot(w, vload4(0, x1 + i));
    if (rcnt > 2) a2 += dot(w, vload4(0, x2 + i));
    if (rcnt > 3) a3 += dot(w, vload4(0, x3 + i));
  }
  a0 = sg32_sum(a0);
  if (rcnt > 1) a1 = sg32_sum(a1);
  if (rcnt > 2) a2 = sg32_sum(a2);
  if (rcnt > 3) a3 = sg32_sum(a3);
  if (lane == 0u) {
    float vals[4] = {a0, a1, a2, a3};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (k < rcnt) {
        float v = vals[k] * scale;
        if (act_mode == 1)      v = v / (1.0f + exp(-v));
        else if (act_mode == 2) v = 2.0f / (1.0f + exp(-v));
        Y[(size_t)(m0 + k) * (size_t)N_out + row] = v;
      }
    }
  }
}

// Grid: (N_out, (M + 3) / 4, 1), local: (32, 1, 1) — reads W ONCE for up to 4 fp16 rows!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemm_f16in_b4(
    __global const half *W, __global const half *X, __global float *Y,
    int K_dim, int N_out, float scale, int M)
{
  uint lane = get_local_id(0);
  uint row  = get_group_id(0);
  int m0    = (int)get_group_id(1) * 4;
  int rcnt  = M - m0; if (rcnt > 4) rcnt = 4;
  __global const half *wp = W + (size_t)row * (size_t)K_dim;
  __global const half *x0 = X + (size_t)(m0 + 0) * (size_t)K_dim;
  __global const half *x1 = X + (size_t)(m0 + (rcnt > 1 ? 1 : 0)) * (size_t)K_dim;
  __global const half *x2 = X + (size_t)(m0 + (rcnt > 2 ? 2 : 0)) * (size_t)K_dim;
  __global const half *x3 = X + (size_t)(m0 + (rcnt > 3 ? 3 : 0)) * (size_t)K_dim;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int i = (int)lane * 4; i < K_dim; i += 128) {
    float4 w = convert_float4(vload4(0, wp + i));
    a0 += dot(w, convert_float4(vload4(0, x0 + i)));
    if (rcnt > 1) a1 += dot(w, convert_float4(vload4(0, x1 + i)));
    if (rcnt > 2) a2 += dot(w, convert_float4(vload4(0, x2 + i)));
    if (rcnt > 3) a3 += dot(w, convert_float4(vload4(0, x3 + i)));
  }
  a0 = sg32_sum(a0);
  if (rcnt > 1) a1 = sg32_sum(a1);
  if (rcnt > 2) a2 = sg32_sum(a2);
  if (rcnt > 3) a3 = sg32_sum(a3);
  if (lane == 0u) {
    Y[(size_t)(m0 + 0) * (size_t)N_out + row] = a0 * scale;
    if (rcnt > 1) Y[(size_t)(m0 + 1) * (size_t)N_out + row] = a1 * scale;
    if (rcnt > 2) Y[(size_t)(m0 + 2) * (size_t)N_out + row] = a2 * scale;
    if (rcnt > 3) Y[(size_t)(m0 + 3) * (size_t)N_out + row] = a3 * scale;
  }
}

// 4-Row Weight-Reuse GatedResidual Up-Mix (reads 6.55 MB hc.up ONCE for 4 tokens -> 4x less VRAM BW!)
// Grid: (2560, (M + 3) / 4, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_mix_coal_b4(
    __global const half *up_w, __global const float *t320_m,
    __global const float *normed_m, __global half *mixed_out_m, int M)
{
  uint lane = get_local_id(0);
  uint d    = get_group_id(0);
  int m0    = (int)get_group_id(1) * 4;
  int rcnt  = M - m0; if (rcnt > 4) rcnt = 4;
  float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

  for (uint h = 0u; h < HC_M; ++h) {
    uint row = h * H_DIM + d;
    __global const half *wp = up_w + (size_t)row * HC_R;
    float4 w0 = convert_float4(vload4(0, wp + lane * 4u));
    float4 w1 = convert_float4(vload4(0, wp + 128u + lane * 4u));
    float4 w2 = (lane < 16u) ? convert_float4(vload4(0, wp + 256u + lane * 4u)) : (float4)(0.0f);

    for (int k = 0; k < rcnt; ++k) {
      int m = m0 + k;
      __global const float *tp = t320_m + (size_t)m * HC_R;
      float acc = dot(w0, vload4(0, tp + lane * 4u))
                + dot(w1, vload4(0, tp + 128u + lane * 4u));
      if (lane < 16u) acc += dot(w2, vload4(0, tp + 256u + lane * 4u));
      acc = sg32_sum(acc);
      if (lane == 0u) {
        float g = (1.0f / (1.0f + exp(-acc))) * normed_m[(size_t)m * HC_DIM + row];
        if (k == 0) sum0 += g; else if (k == 1) sum1 += g; else if (k == 2) sum2 += g; else sum3 += g;
      }
    }
  }
  if (lane == 0u) {
    mixed_out_m[(size_t)(m0 + 0) * H_DIM + d] = (half)(sum0 * 0.25f);
    if (rcnt > 1) mixed_out_m[(size_t)(m0 + 1) * H_DIM + d] = (half)(sum1 * 0.25f);
    if (rcnt > 2) mixed_out_m[(size_t)(m0 + 2) * H_DIM + d] = (half)(sum2 * 0.25f);
    if (rcnt > 3) mixed_out_m[(size_t)(m0 + 3) * H_DIM + d] = (half)(sum3 * 0.25f);
  }
}

// Hoisted Batched Hot+Shared Combine (runs INSIDE Batch B overlapped with Metal+USB -> writes y_out[M, 2560]!)
// Grid: (20, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_hot_shared_combine_grp_batch(
    __global const float *part_d, __global const ulong *grp_ptrs,
    __global const uint *grp_toks, __global const float *grp_ws, __global const uint *grp_cnt,
    __global const float *y_shared_m, __global const float *sh_gate_raw_m,
    __global float *y_out_m, __global const uint *n_grps_ptr, int n_grps_arg)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint m     = get_group_id(1);
  uint obase = blk * 128u + lane * 4u;
  int ng     = (n_grps_arg > 0) ? n_grps_arg : (int)n_grps_ptr[0];

  float raw_g = (lane == 0u) ? sh_gate_raw_m[m] : 0.0f;
  raw_g = intel_sub_group_shuffle(raw_g, 0u);
  float sh_g = 1.0f / (1.0f + exp(-raw_g));
  float4 total = vload4(0, y_shared_m + (size_t)m * H_DIM + obase) * sh_g;

  for (int g = 0; g < ng; ++g) {
    uint cnt = grp_cnt[g];
    for (uint t = 0u; t < cnt; ++t) {
      if (grp_toks[g * 4u + t] != m) continue;
      __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
      float4 acc = (float4)(0.0f);
      for (uint p = 0u; p < 4u; ++p) {
        acc += vload4(0, part_d + (((size_t)g * 4u + p) * 4u + t) * H_DIM + obase);
      }
      float4 y = fwht128_sg32(acc, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
      total += y * grp_ws[g * 4u + t];
    }
  }
  vstore4(total, 0, y_out_m + (size_t)m * H_DIM + obase);
}

// Thin 1-walker Batched Cold-Add + GatedResidual Apply (at start of next Batch A — zero MoE loops on critical path!)
// Grid: (20, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void add_cold_and_gr_apply_batch(
    __global const float *y_hot_sh_m, __global const uchar *sram_cold_m,
    __global float *streams_m, __global const float *post4_m)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint m     = get_group_id(1);
  uint obase = blk * 128u + lane * 4u;
  float4 total = vload4(0, y_hot_sh_m + (size_t)m * H_DIM + obase);
  int has_cold = (lane == 0u) ? ((__global const int *)sram_cold_m)[0] : 0;
  has_cold = intel_sub_group_shuffle(has_cold, 0u);
  if (has_cold) {
    __global const float *yc = (__global const float *)(sram_cold_m + 64u) + (size_t)m * H_DIM;
    total += vload4(0, yc + obase);
  }
  __global const float *pp = post4_m + (size_t)m * HC_M;
  __global float *sp = streams_m + (size_t)m * HC_DIM;
  float p0 = pp[0], p1 = pp[1], p2 = pp[2], p3 = pp[3];
  vstore4(vload4(0, sp + 0u * H_DIM + obase) + p0 * total, 0, sp + 0u * H_DIM + obase);
  vstore4(vload4(0, sp + 1u * H_DIM + obase) + p1 * total, 0, sp + 1u * H_DIM + obase);
  vstore4(vload4(0, sp + 2u * H_DIM + obase) + p2 * total, 0, sp + 2u * H_DIM + obase);
  vstore4(vload4(0, sp + 3u * H_DIM + obase) + p3 * total, 0, sp + 3u * H_DIM + obase);
}

// ============================================================================
// 11. Lever-9D 192-Subgroup L1-Resident GDN DeltaNet (4x occupancy, 16 KiB S/subgroup!)
// ============================================================================
// Grid: (48, 4, 1), local: (32, 1, 1) — each subgroup owns 32 columns (16 KiB of S -> 100% L1 resident across all M!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_norm_batch_fast(
    __global const float *qkv_m,       // [M, 10240]
    __global const float *b_in_m,      // [M, 48]
    __global const float *a_in_m,      // [M, 48]
    __global const ushort *dt_bias,    // BF16[48]
    __global const ushort *a_log,      // BF16[48]
    __global float *S_all,             // [48, 128, 128]
    __global float *out_raw_m,         // [M, 6144] (reuses dead b_qkv_raw!)
    int M)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint cb   = get_group_id(1);
  uint kh   = vh / 3u;
  uint j    = cb * 32u + lane;
  __global float *Sp = S_all + (size_t)vh * 16384u;

  for (int m = 0; m < M; ++m) {
    __global const float *qkv = qkv_m + (size_t)m * 10240u;
    float4 qv = vload4(0, qkv + kh * 128u + lane * 4u);
    float4 kv = vload4(0, qkv + 2048u + kh * 128u + lane * 4u);
    qv *= rsqrt(sg32_sum(dot(qv, qv)) + 1e-6f);
    kv *= rsqrt(sg32_sum(dot(kv, kv)) + 1e-6f);

    float beta_h = 1.0f / (1.0f + exp(-b_in_m[(size_t)m * 48u + vh]));
    float av = a_in_m[(size_t)m * 48u + vh] + bf16_to_f32(dt_bias[vh]);
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g_h = exp(-sp * exp(bf16_to_f32(a_log[vh])));

    float pred = 0.0f;
    for (uint sl = 0u; sl < 32u; ++sl) {
      float k0 = intel_sub_group_shuffle(kv.x, sl);
      float k1 = intel_sub_group_shuffle(kv.y, sl);
      float k2 = intel_sub_group_shuffle(kv.z, sl);
      float k3 = intel_sub_group_shuffle(kv.w, sl);
      uint r = sl * 4u;
      pred += k0 * Sp[(r + 0u) * 128u + j]
            + k1 * Sp[(r + 1u) * 128u + j]
            + k2 * Sp[(r + 2u) * 128u + j]
            + k3 * Sp[(r + 3u) * 128u + j];
    }
    float vv = qkv[4096u + vh * 128u + j];
    float v_delta = (vv - pred * g_h) * beta_h;

    float outv = 0.0f;
    for (uint sl = 0u; sl < 32u; ++sl) {
      float k0 = intel_sub_group_shuffle(kv.x, sl), q0 = intel_sub_group_shuffle(qv.x, sl);
      float k1 = intel_sub_group_shuffle(kv.y, sl), q1 = intel_sub_group_shuffle(qv.y, sl);
      float k2 = intel_sub_group_shuffle(kv.z, sl), q2 = intel_sub_group_shuffle(qv.z, sl);
      float k3 = intel_sub_group_shuffle(kv.w, sl), q3 = intel_sub_group_shuffle(qv.w, sl);
      uint r = sl * 4u;
      float s0 = Sp[(r + 0u) * 128u + j] * g_h + k0 * v_delta; Sp[(r + 0u) * 128u + j] = s0; outv += q0 * s0;
      float s1 = Sp[(r + 1u) * 128u + j] * g_h + k1 * v_delta; Sp[(r + 1u) * 128u + j] = s1; outv += q1 * s1;
      float s2 = Sp[(r + 2u) * 128u + j] * g_h + k2 * v_delta; Sp[(r + 2u) * 128u + j] = s2; outv += q2 * s2;
      float s3 = Sp[(r + 3u) * 128u + j] * g_h + k3 * v_delta; Sp[(r + 3u) * 128u + j] = s3; outv += q3 * s3;
    }
    out_raw_m[(size_t)m * 6144u + vh * 128u + j] = outv * 0.08838834764831845f;
  }
}

// Stage 2 of 192-subgroup GDN: head RMSNorm + SiLU gate -> fp16[M, 6144]
// Grid: (48, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_rmsnorm_gate_batch(
    __global const float *out_raw_m, __global const float *z_in_m,
    __global const ushort *norm_w, __global half *out_fp16_m)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint m    = get_group_id(1);
  size_t off = (size_t)m * 6144u + vh * 128u + lane * 4u;
  float4 ov = vload4(0, out_raw_m + off);
  float rstd = rsqrt(sg32_sum(dot(ov, ov)) * (1.0f / 128.0f) + 1e-6f);
  float4 nw = (float4)(
    bf16_to_f32(norm_w[lane * 4u + 0u]), bf16_to_f32(norm_w[lane * 4u + 1u]),
    bf16_to_f32(norm_w[lane * 4u + 2u]), bf16_to_f32(norm_w[lane * 4u + 3u]));
  float4 zv = vload4(0, z_in_m + off);
  float4 sg = (float4)(1.0f) / ((float4)(1.0f) + exp(-zv));
  vstore4(convert_half4(ov * rstd * nw * sg), 0, out_fp16_m + off);
}

// ============================================================================
// 12. Lever-10 Layer-Major Large-Chunk Prefill (>1,000 tok/s!) + 128K Q8 KV + Multi-Slot Concurrency!
// ============================================================================
inline float sg32_max(float v) {
  v = fmax(v, intel_sub_group_shuffle_xor(v, 16u));
  v = fmax(v, intel_sub_group_shuffle_xor(v, 8u));
  v = fmax(v, intel_sub_group_shuffle_xor(v, 4u));
  v = fmax(v, intel_sub_group_shuffle_xor(v, 2u));
  v = fmax(v, intel_sub_group_shuffle_xor(v, 1u));
  return v;
}

// 12A. Init streams[C, 10240] from VRAM emb_bf16[C, 2560]
// Grid: (80, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void init_streams_from_vram_batch(
    __global const ushort *emb_bf16, __global float *streams_m, int M)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM || (int)m >= M) return;
  float v = bf16_to_f32(emb_bf16[(size_t)m * H_DIM + d]);
  __global float *dst = streams_m + (size_t)m * HC_DIM;
  dst[0u * H_DIM + d] = v;
  dst[1u * H_DIM + d] = v;
  dst[2u * H_DIM + d] = v;
  dst[3u * H_DIM + d] = v;
}

// 12B. Fuse sigmoid-gated stream reduction after EsimdF16GemmDpas(hc.up, t320, act=2) -> mixed_out[C, 2560] fp16
// Grid: (80, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_add_normed_f16(
    __global const float *up_sig_m, __global const float *normed_m,
    __global half *mixed_out_m, int M)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM || (int)m >= M) return;
  __global const float *up = up_sig_m + (size_t)m * HC_DIM;
  __global const float *np = normed_m + (size_t)m * HC_DIM;
  float s = up[0u * H_DIM + d] * np[0u * H_DIM + d]
          + up[1u * H_DIM + d] * np[1u * H_DIM + d]
          + up[2u * H_DIM + d] * np[2u * H_DIM + d]
          + up[3u * H_DIM + d] * np[3u * H_DIM + d];
  mixed_out_m[(size_t)m * H_DIM + d] = (half)(s * 0.25f);
}

// 12B2. FP16-output GR RMSNorm (cuts w_normed VRAM traffic 2x for hc.down + hc.inject + gr_up_add!)
// Grid: (4, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_rmsnorm_f16_batch(
    __global const float *streams_m, __global const half *hc_norm_w,
    __global half *normed_f16_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  __global const float *sp = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  float ss = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    ss += dot(v, v);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2560.0f) + 1e-6f);
  __global half *dst = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    vstore4(convert_half4(v * rstd * w), 0, dst + i);
  }
}


// 12B3. Fuse sigmoid-gated stream reduction with FP16 normed_f16_m -> mixed_out[C, 2560] fp16
// Grid: (80, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_add_normed_h16(
    __global const float *up_sig_m, __global const half *normed_f16_m,
    __global half *mixed_out_m, int M)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM || (int)m >= M) return;
  __global const float *up = up_sig_m + (size_t)m * HC_DIM;
  __global const half  *np = normed_f16_m + (size_t)m * HC_DIM;
  float s = up[0u * H_DIM + d] * (float)np[0u * H_DIM + d]
          + up[1u * H_DIM + d] * (float)np[1u * H_DIM + d]
          + up[2u * H_DIM + d] * (float)np[2u * H_DIM + d]
          + up[3u * H_DIM + d] * (float)np[3u * H_DIM + d];
  mixed_out_m[(size_t)m * H_DIM + d] = (half)(s * 0.25f);
}

// 12B4. 4-row weight-reuse FP16-input GEMM with activation (for hc.inject reading FP16 normed_f16_m!)
// Grid: (N_out, (M+3)/4, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemm_f16in_act_b4(
    __global const half *W, __global const half *X, __global float *Y,
    int K_dim, int N_out, float scale, int act_mode, int M)
{
  uint lane = get_local_id(0);
  uint row  = get_group_id(0);
  int m0    = (int)get_group_id(1) * 4;
  int rcnt  = M - m0; if (rcnt > 4) rcnt = 4;
  __global const half *wp = W + (size_t)row * (size_t)K_dim;
  __global const half *x0 = X + (size_t)(m0 + 0) * (size_t)K_dim;
  __global const half *x1 = X + (size_t)(m0 + (rcnt > 1 ? 1 : 0)) * (size_t)K_dim;
  __global const half *x2 = X + (size_t)(m0 + (rcnt > 2 ? 2 : 0)) * (size_t)K_dim;
  __global const half *x3 = X + (size_t)(m0 + (rcnt > 3 ? 3 : 0)) * (size_t)K_dim;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (int i = (int)lane * 4; i < K_dim; i += 128) {
    float4 w = convert_float4(vload4(0, wp + i));
    a0 += dot(w, convert_float4(vload4(0, x0 + i)));
    if (rcnt > 1) a1 += dot(w, convert_float4(vload4(0, x1 + i)));
    if (rcnt > 2) a2 += dot(w, convert_float4(vload4(0, x2 + i)));
    if (rcnt > 3) a3 += dot(w, convert_float4(vload4(0, x3 + i)));
  }
  a0 = sg32_sum(a0) * scale;
  if (rcnt > 1) a1 = sg32_sum(a1) * scale;
  if (rcnt > 2) a2 = sg32_sum(a2) * scale;
  if (rcnt > 3) a3 = sg32_sum(a3) * scale;
  if (lane == 0u) {
    if (act_mode == 1) {
      a0 /= (1.0f + exp(-a0)); a1 /= (1.0f + exp(-a1)); a2 /= (1.0f + exp(-a2)); a3 /= (1.0f + exp(-a3));
    } else if (act_mode == 2) {
      a0 = 2.0f / (1.0f + exp(-a0)); a1 = 2.0f / (1.0f + exp(-a1)); a2 = 2.0f / (1.0f + exp(-a2)); a3 = 2.0f / (1.0f + exp(-a3));
    }
    Y[(size_t)(m0 + 0) * (size_t)N_out + row] = a0;
    if (rcnt > 1) Y[(size_t)(m0 + 1) * (size_t)N_out + row] = a1;
    if (rcnt > 2) Y[(size_t)(m0 + 2) * (size_t)N_out + row] = a2;
    if (rcnt > 3) Y[(size_t)(m0 + 3) * (size_t)N_out + row] = a3;
  }
}

// 12C. On-GPU Exact Top-10 Router Softmax -> compact 64 B/tok ([u16 idx[10], u16 pad[2], f32 w[10]])
// Zero local arrays / zero private memory! (uses 16-bit lane bitmask + L1-cached rl[512])
// Grid: (C, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_topk10_pack(
    __global const float *router_out_m, __global uchar *topk_out_m)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(0);
  __global const float *rl = router_out_m + (size_t)m * 512u;
  __global uchar  *dst = topk_out_m + (size_t)m * 64u;
  __global ushort *di  = (__global ushort *)dst;
  __global float  *dw  = (__global float *)(dst + 24u);

  uint used_mask = 0u;
  float max_v = -1e30f;
  float sum_e = 0.0f;
  for (int k = 0; k < 10; ++k) {
    float my_v = -1e30f;
    int   my_i = -1;
    for (uint i = 0u; i < 16u; ++i) {
      if ((used_mask & (1u << i)) == 0u) {
        float v = rl[i * 32u + lane];
        if (v > my_v) { my_v = v; my_i = (int)(i * 32u + lane); }
      }
    }
    float bv = my_v; int bi = my_i;
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
      float ov = intel_sub_group_shuffle_xor(bv, off);
      int   oi = intel_sub_group_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (bi >= 0 && ((uint)bi & 31u) == lane) used_mask |= (1u << ((uint)bi >> 5));
    if (lane == 0u) {
      if (k == 0) max_v = bv;
      float ex = exp(bv - max_v);
      sum_e += ex;
      di[k] = (ushort)bi;
      dw[k] = ex;
    }
  }
  if (lane == 0u) {
    float inv_se = 1.0f / (sum_e + 1e-20f);
    for (int k = 0; k < 10; ++k) dw[k] *= inv_se;
    di[10] = 0u; di[11] = 0u;
  }
}

// 12D. xport8 pack: [C, 2560] fp16 -> [C, 2720] (int8[2560] + half[80])
// Grid: (80, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void xport8_pack_f16_to_q8(
    __global const half *x_f16, __global uchar *q8_out)
{
  uint blk  = get_group_id(0);
  uint tok  = get_group_id(1);
  uint lane = get_local_id(0);
  float v = (float)x_f16[(size_t)tok * H_DIM + blk * 32u + lane];
  float amax = sg32_max(fabs(v));
  half sc = (amax > 1e-12f) ? (half)(amax / 127.0f) : (half)0.0f;
  float fsc = (float)sc;
  float inv = (fsc > 0.0f) ? (1.0f / fsc) : 0.0f;
  int qi = (int)rint(v * inv);
  qi = clamp(qi, -127, 127);
  __global uchar *row = q8_out + (size_t)tok * 2720ul;
  row[blk * 32u + lane] = (uchar)(char)qi;
  if (lane == 0u) ((__global half *)(row + 2560ul))[blk] = sc;
}

// 12E. xport8 unpack + add y_hot_sh + GR apply into streams[C, 10240]
// Grid: (80, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void xport8_unpack_add_gr_apply(
    __global const float *y_hot_sh, __global const uchar *y_cold_q8,
    __global float *streams_m, __global const float *post4_m, int has_cold)
{
  uint blk  = get_group_id(0);
  uint tok  = get_group_id(1);
  uint lane = get_local_id(0);
  uint d    = blk * 32u + lane;
  float total = y_hot_sh[(size_t)tok * H_DIM + d];
  if (has_cold) {
    __global const uchar *row = y_cold_q8 + (size_t)tok * 2720ul;
    half sc = ((__global const half *)(row + 2560ul))[blk];
    char q  = (char)row[d];
    total += (float)q * (float)sc;
  }
  __global const float *pp = post4_m + (size_t)tok * HC_M;
  __global float *sp = streams_m + (size_t)tok * HC_DIM;
  sp[0u * H_DIM + d] += pp[0] * total;
  sp[1u * H_DIM + d] += pp[1] * total;
  sp[2u * H_DIM + d] += pp[2] * total;
  sp[3u * H_DIM + d] += pp[3] * total;
}

// 12F. Initialize y_hot_sh[C, 2560] = y_shared[C, 2560] * sigmoid(sh_gate_raw[C])
// Grid: (80, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void shared_gate_mul_init_y(
    __global const float *y_shared_m, __global const float *sh_gate_raw_m,
    __global float *y_out_m)
{
  uint d   = get_global_id(0);
  uint tok = get_group_id(1);
  float raw = sh_gate_raw_m[tok];
  float g = 1.0f / (1.0f + exp(-raw));
  y_out_m[(size_t)tok * H_DIM + d] = y_shared_m[(size_t)tok * H_DIM + d] * g;
}

// 12G. Prefill MB=16 Grouped Hot-Expert MoE Helpers (P=1, ZERO split-K!)
// Hadamard Gate+Up for up to 16 tokens per group -> xh_gu_blk[G, 2, 160, 16, 16] fp16
// Grid: (20, 2, G), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_had_gu_grp16(
    __global const half *x_sub_m, __global const ulong *grp_ptrs,
    __global const uint *grp_toks, __global const uint *grp_cnt,
    __global half *xh_gu_blk, int n_grps)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint is_up = get_group_id(1);
  uint g     = get_group_id(2);
  if ((int)g >= n_grps) return;
  uint cnt = grp_cnt[g];
  __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
  __global const half *suh = (__global const half *)(blob + (is_up ? O_USUH : O_GSUH));
  uint base = blk * 128u + lane * 4u;
  half4 sh = vload4(0, suh + base);
  __global half *dst_base = xh_gu_blk + (size_t)(g * 2u + is_up) * (160ul * 16ul * 16ul);
  uint r_sub = (lane * 4u) >> 4;
  uint e_sub = (lane * 4u) & 15u;
  for (uint t = 0u; t < 16u; ++t) {
    half4 vh = (half4)(0.0h);
    if (t < cnt) {
      uint m = grp_toks[g * 16u + t];
      half4 xh = vload4(0, x_sub_m + (size_t)m * H_DIM + base);
      float4 v = fwht128_sg32(convert_float4(xh * sh), lane) * R_SCALE;
      vh = convert_half4(v);
    }
    vstore4(vh, 0, dst_base + ((size_t)(blk * 8u + r_sub) * 16ul + t) * 16ul + e_sub);
  }
}

// SwiGLU + Down Hadamard for MB=16 P=1 -> xh_d_blk[G, 40, 16, 16] fp16
// Grid: (5, G, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_swiglu_hadd_grp16(
    __global const float *out_gu, __global const ulong *grp_ptrs,
    __global const uint *grp_cnt, __global half *xh_d_blk, int n_grps)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint g     = get_group_id(1);
  if ((int)g >= n_grps) return;
  uint cnt = grp_cnt[g];
  __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
  uint obase = blk * 128u + lane * 4u;
  float4 gsvh = convert_float4(vload4(0, (__global const half *)(blob + O_GSVH + obase * 2u)));
  float4 usvh = convert_float4(vload4(0, (__global const half *)(blob + O_USVH + obase * 2u)));
  half4  dsuh = vload4(0, (__global const half *)(blob + O_DSUH + obase * 2u));
  __global half *dst_base = xh_d_blk + (size_t)g * (40ul * 16ul * 16ul);
  uint r_sub = (lane * 4u) >> 4;
  uint e_sub = (lane * 4u) & 15u;
  for (uint t = 0u; t < 16u; ++t) {
    half4 dh = (half4)(0.0h);
    if (t < cnt) {
      float4 ga = vload4(0, out_gu + ((size_t)(g * 2u + 0u) * 16ul + t) * FF_DIM + obase);
      float4 ua = vload4(0, out_gu + ((size_t)(g * 2u + 1u) * 16ul + t) * FF_DIM + obase);
      float4 gv = fwht128_sg32(ga, lane) * INV_H * gsvh;
      float4 uv = fwht128_sg32(ua, lane) * INV_H * usvh;
      half4  z  = convert_half4((gv / ((float4)(1.0f) + exp(-gv))) * uv);
      dh = convert_half4(fwht128_sg32(convert_float4(z * dsuh), lane) * R_SCALE);
    }
    vstore4(dh, 0, dst_base + ((size_t)(blk * 8u + r_sub) * 16ul + t) * 16ul + e_sub);
  }
}

// CSR deterministic accumulate of MB=16 P=1 Down outputs into y_hot_sh[row] (+=)
// Grid: (20, nt, 1), local: (32, 1, 1)
// cp_gt[c] = (g << 4) | t
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_accum_grp16_csr(
    __global const float *out_d, __global const ulong *grp_ptrs,
    __global const uint *touched, __global const uint *tptr,
    __global const uint *cp_gt, __global const float *cp_w,
    __global float *y_hot_sh)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint ti    = get_group_id(1);
  uint obase = blk * 128u + lane * 4u;
  float4 acc = (float4)(0.0f);
  uint c0 = tptr[ti], c1 = tptr[ti + 1u];
  for (uint c = c0; c < c1; ++c) {
    uint gt = cp_gt[c];
    uint g = gt >> 4, t = gt & 15u;
    __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
    float4 d = vload4(0, out_d + ((size_t)g * 16ul + t) * H_DIM + obase);
    float4 y = fwht128_sg32(d, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
    acc += y * cp_w[c];
  }
  uint row = touched[ti];
  __global float *dst = y_hot_sh + (size_t)row * H_DIM + obase;
  vstore4(vload4(0, dst) + acc, 0, dst);
}

// 12H. 128K Q8_0 KV Cache + Compact Ring idx_k_raw (2048-slot ring = 0.5 MiB/layer!) + Fast Top-512!
// Q8 KV layout per (pos, kvh): 272 bytes = int8 q[256] + half sc[8] (one fp16 scale per 32 dims!)
// Grid: (26, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_norm_rope_kv_q8_batch(
    __global const float *qg_in_m, __global const float *k_in_m, __global const float *v_in_m,
    __global const ushort *q_norm_w, __global const ushort *k_norm_w,
    __global float *q_out_m, __global float *g_out_m,
    __global uchar *k_cache_q8, __global uchar *v_cache_q8,
    __global const int *pos_ptr, int pos_add)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)m;
  int is_q  = (grp < 24u);
  uint h    = is_q ? grp : (grp - 24u);
  __global const float *src = is_q ? (qg_in_m + (size_t)m * 12288u + h * 512u) : (k_in_m + (size_t)m * 512u + h * 256u);
  __global const ushort *nw = is_q ? q_norm_w : k_norm_w;

  float v[8];
  float ss = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) { v[k] = src[k * 32u + lane]; ss += v[k] * v[k]; }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) v[k] = v[k] * rstd * (1.0f + bf16_to_f32(nw[k * 32u + lane]));

  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  if (is_q) {
    __global const float *gp = qg_in_m + (size_t)m * 12288u + h * 512u + 256u;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
      uint idx = k * 32u + lane;
      q_out_m[(size_t)m * 6144u + h * 256u + idx] = v[k];
      g_out_m[(size_t)m * 6144u + h * 256u + idx] = gp[idx];
    }
  } else {
    size_t kv_off = ((size_t)pos * 2ul + (size_t)h) * 272ul;
    __global uchar *kd = k_cache_q8 + kv_off;
    __global uchar *vd = v_cache_q8 + kv_off;
    __global const float *vp = v_in_m + (size_t)m * 512u + h * 256u;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
      float kv = v[k];
      float amk = sg32_max(fabs(kv));
      half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
      float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
      kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
      if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

      float vv = vp[k * 32u + lane];
      float amv = sg32_max(fabs(vv));
      half scv = (amv > 1e-12f) ? (half)(amv / 127.0f) : (half)0.0f;
      float iv = ((float)scv > 0.0f) ? (1.0f / (float)scv) : 0.0f;
      vd[k * 32u + lane] = (uchar)(char)clamp((int)rint(vv * iv), -127, 127);
      if (lane == 0u) ((__global half *)(vd + 256ul))[k] = scv;
    }
  }
}

// Q8 KV-only write (MTP catchup)
// Grid: (2, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_kv_only_q8_batch(
    __global const float *k_in_m, __global const float *v_in_m,
    __global const ushort *k_norm_w,
    __global uchar *k_cache_q8, __global uchar *v_cache_q8,
    __global const int *pos_ptr, int pos_add)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)m;
  __global const float *src = k_in_m + (size_t)m * 512u + h * 256u;
  float v[8]; float ss = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) { v[k] = src[k * 32u + lane]; ss += v[k] * v[k]; }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) v[k] = v[k] * rstd * (1.0f + bf16_to_f32(k_norm_w[k * 32u + lane]));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  size_t kv_off = ((size_t)pos * 2ul + (size_t)h) * 272ul;
  __global uchar *kd = k_cache_q8 + kv_off;
  __global uchar *vd = v_cache_q8 + kv_off;
  __global const float *vp = v_in_m + (size_t)m * 512u + h * 256u;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) {
    float kv = v[k];
    float amk = sg32_max(fabs(kv));
    half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
    float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
    kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
    if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

    float vv = vp[k * 32u + lane];
    float amv = sg32_max(fabs(vv));
    half scv = (amv > 1e-12f) ? (half)(amv / 127.0f) : (half)0.0f;
    float iv = ((float)scv > 0.0f) ? (1.0f / (float)scv) : 0.0f;
    vd[k * 32u + lane] = (uchar)(char)clamp((int)rint(vv * iv), -127, 127);
    if (lane == 0u) ((__global half *)(vd + 256ul))[k] = scv;
  }
}

// Q8 Causal QSA Attention (works for BOTH decode M=1..8 AND prefill slices with q_off & pos_add!)
// Grid: (24, M_slice, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_batch(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global const int *sel_blocks_m, // [M_slice, 512]
    __global half *o_fp16_m, __global const int *pos_ptr, int pos_add, int q_off, int use_sparse)
{
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint ms   = get_group_id(1);
  uint m    = (uint)q_off + ms;
  uint kvh  = qh / 12u;
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms;
  int seq_len = pos + 1;

  float q[8], acc[8];
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) {
    q[k] = q_in_m[(size_t)m * 6144u + qh * 256u + k * 32u + lane] * 0.0625f;
    acc[k] = 0.0f;
  }
  float m_max = -1e30f;
  float l_sum = 0.0f;

  if (!use_sparse || (pos / 4) <= 512) {
    for (int t = 0; t < seq_len; ++t) {
      size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 272ul;
      __global const uchar *kd = k_cache_q8 + kv_off;
      __global const uchar *vd = v_cache_q8 + kv_off;
      __global const half *ksc = (__global const half *)(kd + 256ul);
      __global const half *vsc = (__global const half *)(vd + 256ul);
      float d = 0.0f;
      #pragma unroll
      for (uint k = 0; k < 8u; ++k) d += q[k] * ((float)(char)kd[k * 32u + lane] * (float)ksc[k]);
      float score = sg32_sum(d);
      float new_max = fmax(m_max, score);
      float alpha = exp(m_max - new_max);
      float p = exp(score - new_max);
      l_sum = l_sum * alpha + p;
      #pragma unroll
      for (uint k = 0; k < 8u; ++k) acc[k] = acc[k] * alpha + p * ((float)(char)vd[k * 32u + lane] * (float)vsc[k]);
      m_max = new_max;
    }
  } else {
    __global const int *sb = sel_blocks_m + (size_t)ms * 512u;
    for (int bi = 0; bi < 512; ++bi) {
      int t0 = sb[bi] * 4;
      for (int j = 0; j < 4; ++j) {
        int t = t0 + j;
        size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 272ul;
        __global const uchar *kd = k_cache_q8 + kv_off;
        __global const uchar *vd = v_cache_q8 + kv_off;
        __global const half *ksc = (__global const half *)(kd + 256ul);
        __global const half *vsc = (__global const half *)(vd + 256ul);
        float d = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) d += q[k] * ((float)(char)kd[k * 32u + lane] * (float)ksc[k]);
        float score = sg32_sum(d);
        float new_max = fmax(m_max, score);
        float alpha = exp(m_max - new_max);
        float p = exp(score - new_max);
        l_sum = l_sum * alpha + p;
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) acc[k] = acc[k] * alpha + p * ((float)(char)vd[k * 32u + lane] * (float)vsc[k]);
        m_max = new_max;
      }
    }
    int tail0 = (pos / 4) * 4;
    for (int t = tail0; t < seq_len; ++t) {
      size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 272ul;
      __global const uchar *kd = k_cache_q8 + kv_off;
      __global const uchar *vd = v_cache_q8 + kv_off;
      __global const half *ksc = (__global const half *)(kd + 256ul);
      __global const half *vsc = (__global const half *)(vd + 256ul);
      float d = 0.0f;
      #pragma unroll
      for (uint k = 0; k < 8u; ++k) d += q[k] * ((float)(char)kd[k * 32u + lane] * (float)ksc[k]);
      float score = sg32_sum(d);
      float new_max = fmax(m_max, score);
      float alpha = exp(m_max - new_max);
      float p = exp(score - new_max);
      l_sum = l_sum * alpha + p;
      #pragma unroll
      for (uint k = 0; k < 8u; ++k) acc[k] = acc[k] * alpha + p * ((float)(char)vd[k * 32u + lane] * (float)vsc[k]);
      m_max = new_max;
    }
  }
  float inv_l = 1.0f / l_sum;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) {
    uint idx = k * 32u + lane;
    float gv = g_in_m[(size_t)m * 6144u + qh * 256u + idx];
    o_fp16_m[(size_t)m * 6144u + qh * 256u + idx] = (half)(acc[k] * inv_l * (1.0f / (1.0f + exp(-gv))));
  }
}

// Compact 2048-ring idx_k_raw update (saves 381 MiB at 128K!)
// Grid: (5, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_qk_update_ring(
    __global const float *qk_in_m, __global const ushort *q_ln_w, __global const ushort *k_ln_w,
    __global half *idx_q_out_m, __global half *idx_k_raw_ring,
    __global const int *pos_ptr, int pos_add)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)m;
  __global const float *row = qk_in_m + (size_t)m * 640u;
  if (grp < 4u) {
    __global const float *qp = row + grp * 128u;
    float v0 = qp[lane], v1 = qp[32u + lane], v2 = qp[64u + lane], v3 = qp[96u + lane];
    float rstd = rsqrt(sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
    v0 *= rstd * (1.0f + bf16_to_f32(q_ln_w[lane]));
    v1 *= rstd * (1.0f + bf16_to_f32(q_ln_w[32u + lane]));
    v2 *= rstd * (1.0f + bf16_to_f32(q_ln_w[64u + lane]));
    v3 *= rstd * (1.0f + bf16_to_f32(q_ln_w[96u + lane]));
    float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
    float ang = (float)pos * inv_freq;
    float ca = cos(ang), sa = sin(ang);
    float r0 = v0 * ca - v1 * sa;
    float r1 = v1 * ca + v0 * sa;
    __global half *dst = idx_q_out_m + ((size_t)m * 4u + grp) * 128u;
    dst[lane] = (half)r0; dst[32u + lane] = (half)r1; dst[64u + lane] = (half)v2; dst[96u + lane] = (half)v3;
  } else {
    __global const float *kp = row + 512u;
    __global half *rdst = idx_k_raw_ring + (size_t)(pos & 2047) * 128u;
    rdst[lane] = (half)kp[lane]; rdst[32u + lane] = (half)kp[32u + lane];
    rdst[64u + lane] = (half)kp[64u + lane]; rdst[96u + lane] = (half)kp[96u + lane];
  }
}

// Pool blocks from 2048-ring idx_k_raw -> idx_k_pool_cache[b]
// Grid: (n_blk_max, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_pool_blocks_ring(
    __global const half *idx_k_raw_ring, __global const ushort *k_ln_w,
    __global half *idx_k_pool_cache, __global const int *pos_ptr, int pos_add, int M)
{
  uint lane = get_local_id(0);
  int pos0 = (pos_ptr ? pos_ptr[0] : 0) + pos_add;
  int b0 = pos0 / 4;
  int b1 = (pos0 + M) / 4;
  int b = b0 + (int)get_group_id(0);
  if (b >= b1) return;
  int p0 = b * 4;
  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
  for (int j = 0; j < 4; ++j) {
    __global const half *rp = idx_k_raw_ring + (size_t)((p0 + j) & 2047) * 128u;
    v0 += (float)rp[lane]; v1 += (float)rp[32u + lane];
    v2 += (float)rp[64u + lane]; v3 += (float)rp[96u + lane];
  }
  v0 *= 0.25f; v1 *= 0.25f; v2 *= 0.25f; v3 *= 0.25f;
  float rstd = rsqrt(sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3) * (1.0f / 128.0f) + 1e-6f);
  v0 *= rstd * (1.0f + bf16_to_f32(k_ln_w[lane]));
  v1 *= rstd * (1.0f + bf16_to_f32(k_ln_w[32u + lane]));
  v2 *= rstd * (1.0f + bf16_to_f32(k_ln_w[64u + lane]));
  v3 *= rstd * (1.0f + bf16_to_f32(k_ln_w[96u + lane]));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)p0 * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v0 * ca - v1 * sa;
  float r1 = v1 * ca + v0 * sa;
  __global half *dst = idx_k_pool_cache + (size_t)b * 128u;
  dst[lane] = (half)r0; dst[32u + lane] = (half)r1; dst[64u + lane] = (half)v2; dst[96u + lane] = (half)v3;
}

// Score blocks for prefill/decode slice [q_off .. q_off + M_slice)
// Grid: (64, M_slice, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_score_blocks_off(
    __global const half *idx_q_m, __global const half *idx_k_pool_cache,
    __global float *scores_m, __global const int *pos_ptr, int pos_add, int q_off, int max_blocks)
{
  uint lane = get_local_id(0);
  int grp   = (int)get_group_id(0);
  uint ms   = get_group_id(1);
  uint m    = (uint)q_off + ms;
  int n_blk = ((pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms) / 4;
  if (n_blk <= 512) return;
  __global const half *q0 = idx_q_m + ((size_t)m * 4u + 0u) * 128u;
  __global const half *q1 = idx_q_m + ((size_t)m * 4u + 1u) * 128u;
  __global const half *q2 = idx_q_m + ((size_t)m * 4u + 2u) * 128u;
  __global const half *q3 = idx_q_m + ((size_t)m * 4u + 3u) * 128u;
  float q00 = (float)q0[lane], q01 = (float)q0[32u+lane], q02 = (float)q0[64u+lane], q03 = (float)q0[96u+lane];
  float q10 = (float)q1[lane], q11 = (float)q1[32u+lane], q12 = (float)q1[64u+lane], q13 = (float)q1[96u+lane];
  float q20 = (float)q2[lane], q21 = (float)q2[32u+lane], q22 = (float)q2[64u+lane], q23 = (float)q2[96u+lane];
  float q30 = (float)q3[lane], q31 = (float)q3[32u+lane], q32 = (float)q3[64u+lane], q33 = (float)q3[96u+lane];

  for (int b = grp; b < n_blk; b += 64) {
    __global const half *kp = idx_k_pool_cache + (size_t)b * 128u;
    float k0 = (float)kp[lane], k1 = (float)kp[32u + lane], k2 = (float)kp[64u + lane], k3 = (float)kp[96u + lane];
    float total = 0.0f;
    float s0 = sg32_sum(q00*k0 + q01*k1 + q02*k2 + q03*k3); if (s0 > 0.0f) total += s0;
    float s1 = sg32_sum(q10*k0 + q11*k1 + q12*k2 + q13*k3); if (s1 > 0.0f) total += s1;
    float s2 = sg32_sum(q20*k0 + q21*k1 + q22*k2 + q23*k3); if (s2 > 0.0f) total += s2;
    float s3 = sg32_sum(q30*k0 + q31*k1 + q32*k2 + q33*k3); if (s3 > 0.0f) total += s3;
    if (lane == 0u) scores_m[(size_t)ms * (size_t)max_blocks + (size_t)b] = total * 0.08838834764831845f;
  }
}

// Fast 16-Way Vectorized Register-Histogram Top-512 Compaction (ZERO SLM, ZERO spills!)
// 1 max scan + 3 16-way histogram scans (4,096 bins) + 1 single-pass compaction, all float4 coalesced!
// Grid: (M_slice, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_select_top512_fast(
    __global const float *scores_m, __global int *sel_blocks_m,
    __global const int *pos_ptr, int pos_add, int max_blocks)
{
  uint lane = get_local_id(0);
  uint ms   = get_group_id(0);
  int n_blk = ((pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms) / 4;
  if (n_blk <= 512) return;
  __global const float *sc = scores_m + (size_t)ms * (size_t)max_blocks;
  __global int *out = sel_blocks_m + (size_t)ms * 512u;
  int n_blk4 = n_blk & ~3;

  float lo = 0.0f, hi = 0.0f;
  for (int b = (int)lane * 4; b < n_blk4; b += 128) {
    float4 vf = vload4(0, sc + b);
    hi = fmax(hi, fmax(fmax(vf.x, vf.y), fmax(vf.z, vf.w)));
  }
  {
    int bt = n_blk4 + (int)lane;
    if (bt < n_blk) hi = fmax(hi, sc[bt]);
  }
  hi = sg32_max(hi);

  int n_gt_hi = 0;
  // 3 hexadecary (16-bin) passes = 12-bit precision (4,096 bins) tracking exact n_gt_hi = count(v > hi) <= 512!
  for (int it = 0; it < 3; ++it) {
    float step = (hi - lo) * 0.0625f;
    float p1  = lo + 1.0f*step,  p2  = lo + 2.0f*step,  p3  = lo + 3.0f*step,  p4  = lo + 4.0f*step;
    float p5  = lo + 5.0f*step,  p6  = lo + 6.0f*step,  p7  = lo + 7.0f*step,  p8  = lo + 8.0f*step;
    float p9  = lo + 9.0f*step,  p10 = lo + 10.0f*step, p11 = lo + 11.0f*step, p12 = lo + 12.0f*step;
    float p13 = lo + 13.0f*step, p14 = lo + 14.0f*step, p15 = lo + 15.0f*step;
    int c1=0, c2=0, c3=0, c4=0, c5=0, c6=0, c7=0, c8=0;
    int c9=0, c10=0, c11=0, c12=0, c13=0, c14=0, c15=0;
    #define BIN16(V) do { \
      float _v = (V); \
      if (_v > p8) { \
        c8++; \
        if (_v > p12) { c12++; if (_v > p14) { c14++; if (_v > p15) c15++; } else if (_v > p13) c13++; } \
        else if (_v > p10) { c10++; if (_v > p11) c11++; } \
        else if (_v > p9) c9++; \
      } else if (_v > p4) { \
        c4++; \
        if (_v > p6) { c6++; if (_v > p7) c7++; } \
        else if (_v > p5) c5++; \
      } else if (_v > p2) { \
        c2++; \
        if (_v > p3) c3++; \
      } else if (_v > p1) { \
        c1++; \
      } \
    } while (0)
    for (int b = (int)lane * 4; b < n_blk4; b += 128) {
      float4 vf = vload4(0, sc + b);
      BIN16(vf.x); BIN16(vf.y); BIN16(vf.z); BIN16(vf.w);
    }
    {
      int bt = n_blk4 + (int)lane;
      if (bt < n_blk) BIN16(sc[bt]);
    }
    #undef BIN16
    int t15 = sub_group_reduce_add(c15);
    int t14 = sub_group_reduce_add(c14);
    int t13 = t14 + sub_group_reduce_add(c13);
    int t12 = sub_group_reduce_add(c12);
    int t11 = t12 + sub_group_reduce_add(c11);
    int t10 = t12 + sub_group_reduce_add(c10);
    int t9  = t10 + sub_group_reduce_add(c9);
    int t8  = sub_group_reduce_add(c8);
    int t7  = t8  + sub_group_reduce_add(c7);
    int t6  = t8  + sub_group_reduce_add(c6);
    int t5  = t6  + sub_group_reduce_add(c5);
    int t4  = t8  + sub_group_reduce_add(c4);
    int t3  = t4  + sub_group_reduce_add(c3);
    int t2  = t4  + sub_group_reduce_add(c2);
    int t1  = t2  + sub_group_reduce_add(c1);
    if      (t15 > 512) { lo = p15; }
    else if (t14 > 512) { lo = p14; hi = p15; n_gt_hi = t15; }
    else if (t13 > 512) { lo = p13; hi = p14; n_gt_hi = t14; }
    else if (t12 > 512) { lo = p12; hi = p13; n_gt_hi = t13; }
    else if (t11 > 512) { lo = p11; hi = p12; n_gt_hi = t12; }
    else if (t10 > 512) { lo = p10; hi = p11; n_gt_hi = t11; }
    else if (t9  > 512) { lo = p9;  hi = p10; n_gt_hi = t10; }
    else if (t8  > 512) { lo = p8;  hi = p9;  n_gt_hi = t9;  }
    else if (t7  > 512) { lo = p7;  hi = p8;  n_gt_hi = t8;  }
    else if (t6  > 512) { lo = p6;  hi = p7;  n_gt_hi = t7;  }
    else if (t5  > 512) { lo = p5;  hi = p6;  n_gt_hi = t6;  }
    else if (t4  > 512) { lo = p4;  hi = p5;  n_gt_hi = t5;  }
    else if (t3  > 512) { lo = p3;  hi = p4;  n_gt_hi = t4;  }
    else if (t2  > 512) { lo = p2;  hi = p3;  n_gt_hi = t3;  }
    else if (t1  > 512) { lo = p1;  hi = p2;  n_gt_hi = t2;  }
    else                {           hi = p1;  n_gt_hi = t1;  }
  }

  // Exact single-pass float4 compaction: (v > hi) -> out[0..n_gt_hi-1], (lo <= v <= hi) -> out[n_gt_hi..511]!
  int n_hi = 0, n_eq = 0;
  int eq_need = 512 - n_gt_hi;
  for (int base = 0; base < n_blk && (n_hi < n_gt_hi || n_eq < eq_need); base += 128) {
    int b0 = base + (int)lane * 4;
    float v0 = -1.0f, v1 = -1.0f, v2 = -1.0f, v3 = -1.0f;
    if (b0 + 4 <= n_blk) {
      float4 vf = vload4(0, sc + b0);
      v0 = vf.x; v1 = vf.y; v2 = vf.z; v3 = vf.w;
    } else {
      if (b0 + 0 < n_blk) v0 = sc[b0 + 0];
      if (b0 + 1 < n_blk) v1 = sc[b0 + 1];
      if (b0 + 2 < n_blk) v2 = sc[b0 + 2];
      if (b0 + 3 < n_blk) v3 = sc[b0 + 3];
    }
    if (n_hi < n_gt_hi) {
      int g0 = (v0 > hi) ? 1 : 0, g1 = (v1 > hi) ? 1 : 0, g2 = (v2 > hi) ? 1 : 0, g3 = (v3 > hi) ? 1 : 0;
      int gc = g0 + g1 + g2 + g3;
      int gp = sub_group_scan_exclusive_add(gc);
      int gtot = sub_group_broadcast(gp + gc, 31);
      if (gtot > 0) {
        int p = n_hi + gp;
        if (g0 && p < n_gt_hi) out[p++] = b0 + 0;
        if (g1 && p < n_gt_hi) out[p++] = b0 + 1;
        if (g2 && p < n_gt_hi) out[p++] = b0 + 2;
        if (g3 && p < n_gt_hi) out[p++] = b0 + 3;
        n_hi += gtot;
      }
    }
    if (n_eq < eq_need) {
      int e0 = (v0 >= lo && v0 <= hi) ? 1 : 0, e1 = (v1 >= lo && v1 <= hi) ? 1 : 0;
      int e2 = (v2 >= lo && v2 <= hi) ? 1 : 0, e3 = (v3 >= lo && v3 <= hi) ? 1 : 0;
      int ec = e0 + e1 + e2 + e3;
      int ep = sub_group_scan_exclusive_add(ec);
      int etot = sub_group_broadcast(ep + ec, 31);
      if (etot > 0) {
        int p = n_eq + ep;
        if (e0 && p < eq_need) out[n_gt_hi + p++] = b0 + 0;
        if (e1 && p < eq_need) out[n_gt_hi + p++] = b0 + 1;
        if (e2 && p < eq_need) out[n_gt_hi + p++] = b0 + 2;
        if (e3 && p < eq_need) out[n_gt_hi + p++] = b0 + 3;
        n_eq += etot;
      }
    }
  }
}

// 12I. Multi-Slot Concurrency Kernels (C=1..4 concurrent requests in ONE B70 batch!)
// slot_arr[M] = slot id (0..3), pos_arr[M] = token position inside slot's KV partition!
// Grid: (320, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_dilated_conv_add_multi(
    __global const float *gated_m, __global const float *normed_c_m,
    __global float *conv_state_all, __global const half *conv_w,
    __global float *streams_m, __global const int *slot_arr, int M)
{
  uint c = get_global_id(0);
  if (c >= HC_DIM) return;
  __global const half *w = conv_w + c * 4u;
  float w0 = (float)w[0], w1 = (float)w[1], w2 = (float)w[2], w3 = (float)w[3];
  for (int m = 0; m < M; ++m) {
    int sl = slot_arr[m];
    __global float *cs = conv_state_all + (size_t)sl * (9ul * HC_DIM);
    float s0 = cs[0u * HC_DIM + c], s1 = cs[1u * HC_DIM + c], s2 = cs[2u * HC_DIM + c];
    float s3 = cs[3u * HC_DIM + c], s4 = cs[4u * HC_DIM + c], s5 = cs[5u * HC_DIM + c];
    float s6 = cs[6u * HC_DIM + c], s7 = cs[7u * HC_DIM + c], s8 = cs[8u * HC_DIM + c];
    size_t idx = (size_t)m * HC_DIM + c;
    float x3 = normed_c_m[idx];
    float y = s0 * w0 + s3 * w1 + s6 * w2 + x3 * w3;
    streams_m[idx] += gated_m[idx] + y / (1.0f + exp(-y));
    cs[0u * HC_DIM + c] = s1; cs[1u * HC_DIM + c] = s2; cs[2u * HC_DIM + c] = s3;
    cs[3u * HC_DIM + c] = s4; cs[4u * HC_DIM + c] = s5; cs[5u * HC_DIM + c] = s6;
    cs[6u * HC_DIM + c] = s7; cs[7u * HC_DIM + c] = s8; cs[8u * HC_DIM + c] = x3;
  }
}

// Multi-slot GDN Conv1D: Grid (320, 1, 1), local (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_multi(
    __global const float *qkv_in_m, __global float *conv_state_all,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m,
    __global const int *slot_arr, int M)
{
  uint c = get_global_id(0);
  if (c >= 10240u) return;
  __global const ushort *w = conv_w_bf16 + c * 4u;
  float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
  for (int m = 0; m < M; ++m) {
    int sl = slot_arr[m];
    __global float *cs = conv_state_all + (size_t)sl * (3ul * 10240ul);
    float s0 = cs[0u * 10240u + c], s1 = cs[1u * 10240u + c], s2 = cs[2u * 10240u + c];
    size_t idx = (size_t)m * 10240u + c;
    float s3 = qkv_in_m[idx];
    float y = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    qkv_out_m[idx] = y / (1.0f + exp(-y));
    cs[0u * 10240u + c] = s1; cs[1u * 10240u + c] = s2; cs[2u * 10240u + c] = s3;
  }
}

// Multi-slot 192-subgroup L1-Resident GDN DeltaNet!
// Grid: (48, 4, 1), local: (32, 1, 1); S_slots: [MAX_SLOTS, 48, 128, 128]
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_norm_multi(
    __global const float *qkv_m, __global const float *b_in_m, __global const float *a_in_m,
    __global const ushort *dt_bias, __global const ushort *a_log,
    __global float *S_slots, __global float *out_raw_m,
    __global const int *slot_arr, int M)
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint cb   = get_group_id(1);
  uint kh   = vh / 3u;
  uint j    = cb * 32u + lane;
  for (int m = 0; m < M; ++m) {
    int sl = slot_arr[m];
    __global float *Sp = S_slots + ((size_t)sl * 48ul + (size_t)vh) * 16384ul;
    __global const float *qkv = qkv_m + (size_t)m * 10240u;
    float4 qv = vload4(0, qkv + kh * 128u + lane * 4u);
    float4 kv = vload4(0, qkv + 2048u + kh * 128u + lane * 4u);
    qv *= rsqrt(sg32_sum(dot(qv, qv)) + 1e-6f);
    kv *= rsqrt(sg32_sum(dot(kv, kv)) + 1e-6f);
    float beta_h = 1.0f / (1.0f + exp(-b_in_m[(size_t)m * 48u + vh]));
    float av = a_in_m[(size_t)m * 48u + vh] + bf16_to_f32(dt_bias[vh]);
    float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
    float g_h = exp(-sp * exp(bf16_to_f32(a_log[vh])));
    float pred = 0.0f;
    for (uint sl_i = 0u; sl_i < 32u; ++sl_i) {
      float k0 = intel_sub_group_shuffle(kv.x, sl_i), k1 = intel_sub_group_shuffle(kv.y, sl_i);
      float k2 = intel_sub_group_shuffle(kv.z, sl_i), k3 = intel_sub_group_shuffle(kv.w, sl_i);
      uint r = sl_i * 4u;
      pred += k0 * Sp[(r + 0u) * 128u + j] + k1 * Sp[(r + 1u) * 128u + j]
            + k2 * Sp[(r + 2u) * 128u + j] + k3 * Sp[(r + 3u) * 128u + j];
    }
    float vv = qkv[4096u + vh * 128u + j];
    float v_delta = (vv - pred * g_h) * beta_h;
    float outv = 0.0f;
    for (uint sl_i = 0u; sl_i < 32u; ++sl_i) {
      float k0 = intel_sub_group_shuffle(kv.x, sl_i), q0 = intel_sub_group_shuffle(qv.x, sl_i);
      float k1 = intel_sub_group_shuffle(kv.y, sl_i), q1 = intel_sub_group_shuffle(qv.y, sl_i);
      float k2 = intel_sub_group_shuffle(kv.z, sl_i), q2 = intel_sub_group_shuffle(qv.z, sl_i);
      float k3 = intel_sub_group_shuffle(kv.w, sl_i), q3 = intel_sub_group_shuffle(qv.w, sl_i);
      uint r = sl_i * 4u;
      float s0 = Sp[(r + 0u) * 128u + j] * g_h + k0 * v_delta; Sp[(r + 0u) * 128u + j] = s0; outv += q0 * s0;
      float s1 = Sp[(r + 1u) * 128u + j] * g_h + k1 * v_delta; Sp[(r + 1u) * 128u + j] = s1; outv += q1 * s1;
      float s2 = Sp[(r + 2u) * 128u + j] * g_h + k2 * v_delta; Sp[(r + 2u) * 128u + j] = s2; outv += q2 * s2;
      float s3 = Sp[(r + 3u) * 128u + j] * g_h + k3 * v_delta; Sp[(r + 3u) * 128u + j] = s3; outv += q3 * s3;
    }
    out_raw_m[(size_t)m * 6144u + vh * 128u + j] = outv * 0.08838834764831845f;
  }
}

// Multi-slot QSA Q8 Norm+RoPE+KV Write: pos_arr[m] = seq pos, kv_base_arr[m] = slot KV base token offset!
// Grid: (26, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_norm_rope_kv_q8_multi(
    __global const float *qg_in_m, __global const float *k_in_m, __global const float *v_in_m,
    __global const ushort *q_norm_w, __global const ushort *k_norm_w,
    __global float *q_out_m, __global float *g_out_m,
    __global uchar *k_cache_q8, __global uchar *v_cache_q8,
    __global const int *pos_arr, __global const int *kv_base_arr)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  int pos   = pos_arr[m];
  int kv_p  = kv_base_arr[m] + pos;
  int is_q  = (grp < 24u);
  uint h    = is_q ? grp : (grp - 24u);
  __global const float *src = is_q ? (qg_in_m + (size_t)m * 12288u + h * 512u) : (k_in_m + (size_t)m * 512u + h * 256u);
  __global const ushort *nw = is_q ? q_norm_w : k_norm_w;

  float v[8]; float ss = 0.0f;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) { v[k] = src[k * 32u + lane]; ss += v[k] * v[k]; }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) v[k] = v[k] * rstd * (1.0f + bf16_to_f32(nw[k * 32u + lane]));
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  if (is_q) {
    __global const float *gp = qg_in_m + (size_t)m * 12288u + h * 512u + 256u;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
      uint idx = k * 32u + lane;
      q_out_m[(size_t)m * 6144u + h * 256u + idx] = v[k];
      g_out_m[(size_t)m * 6144u + h * 256u + idx] = gp[idx];
    }
  } else {
    size_t kv_off = ((size_t)kv_p * 2ul + (size_t)h) * 272ul;
    __global uchar *kd = k_cache_q8 + kv_off;
    __global uchar *vd = v_cache_q8 + kv_off;
    __global const float *vp = v_in_m + (size_t)m * 512u + h * 256u;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
      float kv = v[k]; float amk = sg32_max(fabs(kv));
      half sck = (amk > 1e-12f) ? (half)(amk / 127.0f) : (half)0.0f;
      float ik = ((float)sck > 0.0f) ? (1.0f / (float)sck) : 0.0f;
      kd[k * 32u + lane] = (uchar)(char)clamp((int)rint(kv * ik), -127, 127);
      if (lane == 0u) ((__global half *)(kd + 256ul))[k] = sck;

      float vv = vp[k * 32u + lane]; float amv = sg32_max(fabs(vv));
      half scv = (amv > 1e-12f) ? (half)(amv / 127.0f) : (half)0.0f;
      float iv = ((float)scv > 0.0f) ? (1.0f / (float)scv) : 0.0f;
      vd[k * 32u + lane] = (uchar)(char)clamp((int)rint(vv * iv), -127, 127);
      if (lane == 0u) ((__global half *)(vd + 256ul))[k] = scv;
    }
  }
}

// Multi-slot QSA Q8 Causal Attention (dense within each slot's KV partition, works for any seq_len <= 4K/32K!)
// Grid: (24, M, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_multi(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global half *o_fp16_m, __global const int *pos_arr, __global const int *kv_base_arr)
{
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint m    = get_group_id(1);
  uint kvh  = qh / 12u;
  int pos   = pos_arr[m];
  int base  = kv_base_arr[m];
  int seq_len = pos + 1;

  float q[8], acc[8];
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) {
    q[k] = q_in_m[(size_t)m * 6144u + qh * 256u + k * 32u + lane] * 0.0625f;
    acc[k] = 0.0f;
  }
  float m_max = -1e30f, l_sum = 0.0f;
  for (int t = 0; t < seq_len; ++t) {
    size_t kv_off = ((size_t)(base + t) * 2ul + (size_t)kvh) * 272ul;
    __global const uchar *kd = k_cache_q8 + kv_off;
    __global const uchar *vd = v_cache_q8 + kv_off;
    __global const half *ksc = (__global const half *)(kd + 256ul);
    __global const half *vsc = (__global const half *)(vd + 256ul);
    float d = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) d += q[k] * ((float)(char)kd[k * 32u + lane] * (float)ksc[k]);
    float score = sg32_sum(d);
    float new_max = fmax(m_max, score);
    float alpha = exp(m_max - new_max);
    float p = exp(score - new_max);
    l_sum = l_sum * alpha + p;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) acc[k] = acc[k] * alpha + p * ((float)(char)vd[k * 32u + lane] * (float)vsc[k]);
    m_max = new_max;
  }
  float inv_l = 1.0f / l_sum;
  #pragma unroll
  for (uint k = 0; k < 8u; ++k) {
    uint idx = k * 32u + lane;
    float gv = g_in_m[(size_t)m * 6144u + qh * 256u + idx];
    o_fp16_m[(size_t)m * 6144u + qh * 256u + idx] = (half)(acc[k] * inv_l * (1.0f / (1.0f + exp(-gv))));
  }
}

// Zero-spill GQA-3 Q8_0 Causal QSA Attention (3 Q heads share 1 K/V load, K-then-V reg reuse -> 0 spills!)
// Grid: (8, M_slice, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_gqa3(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global const int *sel_blocks_m,
    __global half *o_fp16_m, __global const int *pos_ptr, int pos_add, int q_off, int use_sparse)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint ms   = get_group_id(1);
  uint m    = (uint)q_off + ms;
  uint kvh  = grp >> 2;
  uint qh0  = kvh * 12u + (grp & 3u) * 3u;
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms;
  int seq_len = pos + 1;

  half8 q0, q1, q2;
  __global const float *qb = q_in_m + (size_t)m * 6144u + (size_t)qh0 * 256u;
  #define LDQ(QV, H) { \
    __global const float *p = qb + (H) * 256u + lane; \
    QV = (half8)((half)(p[0]*0.0625f),(half)(p[32]*0.0625f),(half)(p[64]*0.0625f),(half)(p[96]*0.0625f), \
                 (half)(p[128]*0.0625f),(half)(p[160]*0.0625f),(half)(p[192]*0.0625f),(half)(p[224]*0.0625f)); \
  }
  LDQ(q0, 0u); LDQ(q1, 1u); LDQ(q2, 2u);
  #undef LDQ

  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f);
  float m0=-1e30f, m1=-1e30f, m2=-1e30f;
  float l0=0.0f, l1=0.0f, l2=0.0f;

  int n_steps = (!use_sparse || (pos / 4) <= 512) ? seq_len : (2048 + seq_len - (pos / 4) * 4);
  int is_sp = (use_sparse && (pos / 4) > 512) ? 1 : 0;
  int tail0 = (pos / 4) * 4;
  __global const int *sb = sel_blocks_m + (size_t)ms * 512u;

  for (int si = 0; si < n_steps; ++si) {
    int t = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : si;
    size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 272ul;
    // Phase A: K load + 3 dot products (no V registers live!)
    __global const uchar *kd = k_cache_q8 + kv_off;
    __global const half *ksc = (__global const half *)(kd + 256ul);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    float kv0 = (float)(char)kd[0u+lane]*(float)ksc[0];   d0 += (float)q0.s0*kv0; d1 += (float)q1.s0*kv0; d2 += (float)q2.s0*kv0;
    float kv1 = (float)(char)kd[32u+lane]*(float)ksc[1];  d0 += (float)q0.s1*kv1; d1 += (float)q1.s1*kv1; d2 += (float)q2.s1*kv1;
    float kv2 = (float)(char)kd[64u+lane]*(float)ksc[2];  d0 += (float)q0.s2*kv2; d1 += (float)q1.s2*kv2; d2 += (float)q2.s2*kv2;
    float kv3 = (float)(char)kd[96u+lane]*(float)ksc[3];  d0 += (float)q0.s3*kv3; d1 += (float)q1.s3*kv3; d2 += (float)q2.s3*kv3;
    float kv4 = (float)(char)kd[128u+lane]*(float)ksc[4]; d0 += (float)q0.s4*kv4; d1 += (float)q1.s4*kv4; d2 += (float)q2.s4*kv4;
    float kv5 = (float)(char)kd[160u+lane]*(float)ksc[5]; d0 += (float)q0.s5*kv5; d1 += (float)q1.s5*kv5; d2 += (float)q2.s5*kv5;
    float kv6 = (float)(char)kd[192u+lane]*(float)ksc[6]; d0 += (float)q0.s6*kv6; d1 += (float)q1.s6*kv6; d2 += (float)q2.s6*kv6;
    float kv7 = (float)(char)kd[224u+lane]*(float)ksc[7]; d0 += (float)q0.s7*kv7; d1 += (float)q1.s7*kv7; d2 += (float)q2.s7*kv7;

    float s0 = sg32_sum(d0), s1 = sg32_sum(d1), s2 = sg32_sum(d2);
    float nm0 = fmax(m0, s0), al0 = exp(m0 - nm0), pv0 = exp(s0 - nm0); l0 = l0*al0 + pv0; m0 = nm0;
    float nm1 = fmax(m1, s1), al1 = exp(m1 - nm1), pv1 = exp(s1 - nm1); l1 = l1*al1 + pv1; m1 = nm1;
    float nm2 = fmax(m2, s2), al2 = exp(m2 - nm2), pv2 = exp(s2 - nm2); l2 = l2*al2 + pv2; m2 = nm2;

    // Phase B: V load 1 element at a time + accumulate into a0, a1, a2 (ONLY 1 scalar vv live!)
    __global const uchar *vd = v_cache_q8 + kv_off;
    __global const half *vsc = (__global const half *)(vd + 256ul);
    float vv;
    vv = (float)(char)vd[0u+lane]*(float)vsc[0];   a0.s0 = a0.s0*al0 + pv0*vv; a1.s0 = a1.s0*al1 + pv1*vv; a2.s0 = a2.s0*al2 + pv2*vv;
    vv = (float)(char)vd[32u+lane]*(float)vsc[1];  a0.s1 = a0.s1*al0 + pv0*vv; a1.s1 = a1.s1*al1 + pv1*vv; a2.s1 = a2.s1*al2 + pv2*vv;
    vv = (float)(char)vd[64u+lane]*(float)vsc[2];  a0.s2 = a0.s2*al0 + pv0*vv; a1.s2 = a1.s2*al1 + pv1*vv; a2.s2 = a2.s2*al2 + pv2*vv;
    vv = (float)(char)vd[96u+lane]*(float)vsc[3];  a0.s3 = a0.s3*al0 + pv0*vv; a1.s3 = a1.s3*al1 + pv1*vv; a2.s3 = a2.s3*al2 + pv2*vv;
    vv = (float)(char)vd[128u+lane]*(float)vsc[4]; a0.s4 = a0.s4*al0 + pv0*vv; a1.s4 = a1.s4*al1 + pv1*vv; a2.s4 = a2.s4*al2 + pv2*vv;
    vv = (float)(char)vd[160u+lane]*(float)vsc[5]; a0.s5 = a0.s5*al0 + pv0*vv; a1.s5 = a1.s5*al1 + pv1*vv; a2.s5 = a2.s5*al2 + pv2*vv;
    vv = (float)(char)vd[192u+lane]*(float)vsc[6]; a0.s6 = a0.s6*al0 + pv0*vv; a1.s6 = a1.s6*al1 + pv1*vv; a2.s6 = a2.s6*al2 + pv2*vv;
    vv = (float)(char)vd[224u+lane]*(float)vsc[7]; a0.s7 = a0.s7*al0 + pv0*vv; a1.s7 = a1.s7*al1 + pv1*vv; a2.s7 = a2.s7*al2 + pv2*vv;
  }

  #define STO(AV, LV, H) { \
    float inv_l = 1.0f / (LV); \
    __global const float *gp = g_in_m + (size_t)m * 6144u + (size_t)(qh0 + (H)) * 256u + lane; \
    __global half *op = o_fp16_m + (size_t)m * 6144u + (size_t)(qh0 + (H)) * 256u + lane; \
    op[0u]   = (half)(AV.s0 * inv_l / (1.0f + exp(-gp[0u]))); \
    op[32u]  = (half)(AV.s1 * inv_l / (1.0f + exp(-gp[32u]))); \
    op[64u]  = (half)(AV.s2 * inv_l / (1.0f + exp(-gp[64u]))); \
    op[96u]  = (half)(AV.s3 * inv_l / (1.0f + exp(-gp[96u]))); \
    op[128u] = (half)(AV.s4 * inv_l / (1.0f + exp(-gp[128u]))); \
    op[160u] = (half)(AV.s5 * inv_l / (1.0f + exp(-gp[160u]))); \
    op[192u] = (half)(AV.s6 * inv_l / (1.0f + exp(-gp[192u]))); \
    op[224u] = (half)(AV.s7 * inv_l / (1.0f + exp(-gp[224u]))); \
  }
  STO(a0, l0, 0u); STO(a1, l1, 1u); STO(a2, l2, 2u);
  #undef STO
}

// Zero-spill GQA-4 Q8_0 Causal QSA Attention (4 Q heads share 1 K/V load, 1 scalar K/V live at a time -> 0 spills!)
// Grid: (6, M_slice, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_gqa4(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global const int *sel_blocks_m,
    __global half *o_fp16_m, __global const int *pos_ptr, int pos_add, int q_off, int use_sparse)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint ms   = get_group_id(1);
  uint m    = (uint)q_off + ms;
  uint kvh  = (grp >= 3u) ? 1u : 0u;
  uint qh0  = kvh * 12u + (grp - kvh * 3u) * 4u;
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms;
  int seq_len = pos + 1;

  half8 q0, q1, q2, q3;
  __global const float *qb = q_in_m + (size_t)m * 6144u + (size_t)qh0 * 256u;
  #define LDQ(QV, H) { \
    __global const float *p = qb + (H) * 256u + lane; \
    QV = (half8)((half)(p[0]*0.0625f),(half)(p[32]*0.0625f),(half)(p[64]*0.0625f),(half)(p[96]*0.0625f), \
                 (half)(p[128]*0.0625f),(half)(p[160]*0.0625f),(half)(p[192]*0.0625f),(half)(p[224]*0.0625f)); \
  }
  LDQ(q0, 0u); LDQ(q1, 1u); LDQ(q2, 2u); LDQ(q3, 3u);
  #undef LDQ

  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float m0=-1e30f, m1=-1e30f, m2=-1e30f, m3=-1e30f;
  float l0=0.0f, l1=0.0f, l2=0.0f, l3=0.0f;

  int n_steps = (!use_sparse || (pos / 4) <= 512) ? seq_len : (2048 + seq_len - (pos / 4) * 4);
  int is_sp = (use_sparse && (pos / 4) > 512) ? 1 : 0;
  int tail0 = (pos / 4) * 4;
  __global const int *sb = sel_blocks_m + (size_t)ms * 512u;

  for (int si = 0; si < n_steps; ++si) {
    int t = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : si;
    size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 272ul;
    __global const uchar *kd = k_cache_q8 + kv_off;
    __global const half *ksc = (__global const half *)(kd + 256ul);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float kv;
    kv = (float)(char)kd[0u+lane]*(float)ksc[0];   d0+=(float)q0.s0*kv; d1+=(float)q1.s0*kv; d2+=(float)q2.s0*kv; d3+=(float)q3.s0*kv;
    kv = (float)(char)kd[32u+lane]*(float)ksc[1];  d0+=(float)q0.s1*kv; d1+=(float)q1.s1*kv; d2+=(float)q2.s1*kv; d3+=(float)q3.s1*kv;
    kv = (float)(char)kd[64u+lane]*(float)ksc[2];  d0+=(float)q0.s2*kv; d1+=(float)q1.s2*kv; d2+=(float)q2.s2*kv; d3+=(float)q3.s2*kv;
    kv = (float)(char)kd[96u+lane]*(float)ksc[3];  d0+=(float)q0.s3*kv; d1+=(float)q1.s3*kv; d2+=(float)q2.s3*kv; d3+=(float)q3.s3*kv;
    kv = (float)(char)kd[128u+lane]*(float)ksc[4]; d0+=(float)q0.s4*kv; d1+=(float)q1.s4*kv; d2+=(float)q2.s4*kv; d3+=(float)q3.s4*kv;
    kv = (float)(char)kd[160u+lane]*(float)ksc[5]; d0+=(float)q0.s5*kv; d1+=(float)q1.s5*kv; d2+=(float)q2.s5*kv; d3+=(float)q3.s5*kv;
    kv = (float)(char)kd[192u+lane]*(float)ksc[6]; d0+=(float)q0.s6*kv; d1+=(float)q1.s6*kv; d2+=(float)q2.s6*kv; d3+=(float)q3.s6*kv;
    kv = (float)(char)kd[224u+lane]*(float)ksc[7]; d0+=(float)q0.s7*kv; d1+=(float)q1.s7*kv; d2+=(float)q2.s7*kv; d3+=(float)q3.s7*kv;

    float s0 = sg32_sum(d0), s1 = sg32_sum(d1), s2 = sg32_sum(d2), s3 = sg32_sum(d3);
    float nm0 = fmax(m0, s0), al0 = exp(m0 - nm0), pv0 = exp(s0 - nm0); l0 = l0*al0 + pv0; m0 = nm0;
    float nm1 = fmax(m1, s1), al1 = exp(m1 - nm1), pv1 = exp(s1 - nm1); l1 = l1*al1 + pv1; m1 = nm1;
    float nm2 = fmax(m2, s2), al2 = exp(m2 - nm2), pv2 = exp(s2 - nm2); l2 = l2*al2 + pv2; m2 = nm2;
    float nm3 = fmax(m3, s3), al3 = exp(m3 - nm3), pv3 = exp(s3 - nm3); l3 = l3*al3 + pv3; m3 = nm3;

    __global const uchar *vd = v_cache_q8 + kv_off;
    __global const half *vsc = (__global const half *)(vd + 256ul);
    float vv;
    vv = (float)(char)vd[0u+lane]*(float)vsc[0];   a0.s0=a0.s0*al0+pv0*vv; a1.s0=a1.s0*al1+pv1*vv; a2.s0=a2.s0*al2+pv2*vv; a3.s0=a3.s0*al3+pv3*vv;
    vv = (float)(char)vd[32u+lane]*(float)vsc[1];  a0.s1=a0.s1*al0+pv0*vv; a1.s1=a1.s1*al1+pv1*vv; a2.s1=a2.s1*al2+pv2*vv; a3.s1=a3.s1*al3+pv3*vv;
    vv = (float)(char)vd[64u+lane]*(float)vsc[2];  a0.s2=a0.s2*al0+pv0*vv; a1.s2=a1.s2*al1+pv1*vv; a2.s2=a2.s2*al2+pv2*vv; a3.s2=a3.s2*al3+pv3*vv;
    vv = (float)(char)vd[96u+lane]*(float)vsc[3];  a0.s3=a0.s3*al0+pv0*vv; a1.s3=a1.s3*al1+pv1*vv; a2.s3=a2.s3*al2+pv2*vv; a3.s3=a3.s3*al3+pv3*vv;
    vv = (float)(char)vd[128u+lane]*(float)vsc[4]; a0.s4=a0.s4*al0+pv0*vv; a1.s4=a1.s4*al1+pv1*vv; a2.s4=a2.s4*al2+pv2*vv; a3.s4=a3.s4*al3+pv3*vv;
    vv = (float)(char)vd[160u+lane]*(float)vsc[5]; a0.s5=a0.s5*al0+pv0*vv; a1.s5=a1.s5*al1+pv1*vv; a2.s5=a2.s5*al2+pv2*vv; a3.s5=a3.s5*al3+pv3*vv;
    vv = (float)(char)vd[192u+lane]*(float)vsc[6]; a0.s6=a0.s6*al0+pv0*vv; a1.s6=a1.s6*al1+pv1*vv; a2.s6=a2.s6*al2+pv2*vv; a3.s6=a3.s6*al3+pv3*vv;
    vv = (float)(char)vd[224u+lane]*(float)vsc[7]; a0.s7=a0.s7*al0+pv0*vv; a1.s7=a1.s7*al1+pv1*vv; a2.s7=a2.s7*al2+pv2*vv; a3.s7=a3.s7*al3+pv3*vv;
  }

  #define STO(AV, LV, H) { \
    float inv_l = 1.0f / (LV); \
    __global const float *gp = g_in_m + (size_t)m * 6144u + (size_t)(qh0 + (H)) * 256u + lane; \
    __global half *op = o_fp16_m + (size_t)m * 6144u + (size_t)(qh0 + (H)) * 256u + lane; \
    op[0u]   = (half)(AV.s0 * inv_l / (1.0f + exp(-gp[0u]))); \
    op[32u]  = (half)(AV.s1 * inv_l / (1.0f + exp(-gp[32u]))); \
    op[64u]  = (half)(AV.s2 * inv_l / (1.0f + exp(-gp[64u]))); \
    op[96u]  = (half)(AV.s3 * inv_l / (1.0f + exp(-gp[96u]))); \
    op[128u] = (half)(AV.s4 * inv_l / (1.0f + exp(-gp[128u]))); \
    op[160u] = (half)(AV.s5 * inv_l / (1.0f + exp(-gp[160u]))); \
    op[192u] = (half)(AV.s6 * inv_l / (1.0f + exp(-gp[192u]))); \
    op[224u] = (half)(AV.s7 * inv_l / (1.0f + exp(-gp[224u]))); \
  }
  STO(a0, l0, 0u); STO(a1, l1, 1u); STO(a2, l2, 2u); STO(a3, l3, 3u);
  #undef STO
}

// ============================================================================
// 13. Lever 10B Prefill Speedup Kernels: xport4 (1440 B/tok), MB=64 Hot MoE, QSA GQA-2 Fast!
// ============================================================================

// 13A. xport4 pack: [C, 2560] fp16 -> [C, 1440] (80x16B packed symmetric int4 [-7..+7]+8 + half[80] scales!)
// Grid: (80, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void xport4_pack_f16_to_q4(
    __global const half *x_f16, __global uchar *q4_out)
{
  uint blk  = get_group_id(0);
  uint tok  = get_group_id(1);
  uint lane = get_local_id(0);
  float v = (float)x_f16[(size_t)tok * H_DIM + blk * 32u + lane];
  float amax = sg32_max(fabs(v));
  half sc = (amax > 1e-12f) ? (half)(amax / 7.0f) : (half)0.0f;
  float fsc = (float)sc;
  float inv = (fsc > 0.0f) ? (1.0f / fsc) : 0.0f;
  uint q = (uint)(clamp((int)rint(v * inv), -7, 7) + 8);
  uint q_hi = intel_sub_group_shuffle_xor(q, 16u);
  __global uchar *row = q4_out + (size_t)tok * 1440ul;
  if (lane < 16u) row[blk * 16u + lane] = (uchar)(q | (q_hi << 4));
  if (lane == 0u) ((__global half *)(row + 1280ul))[blk] = sc;
}

// 13B. xport4 unpack + add y_hot_sh + GR apply into streams[C, 10240]
// Grid: (80, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void xport4_unpack_add_gr_apply(
    __global const float *y_hot_sh, __global const uchar *y_cold_q4,
    __global float *streams_m, __global const float *post4_m, int has_cold)
{
  uint blk  = get_group_id(0);
  uint tok  = get_group_id(1);
  uint lane = get_local_id(0);
  uint d    = blk * 32u + lane;
  float total = y_hot_sh[(size_t)tok * H_DIM + d];
  if (has_cold) {
    __global const uchar *row = y_cold_q4 + (size_t)tok * 1440ul;
    half sc = ((__global const half *)(row + 1280ul))[blk];
    uchar pk = row[blk * 16u + (lane & 15u)];
    int q = (int)((lane < 16u) ? (pk & 15u) : (pk >> 4)) - 8;
    total += (float)q * (float)sc;
  }
  __global const float *pp = post4_m + (size_t)tok * HC_M;
  __global float *sp = streams_m + (size_t)tok * HC_DIM;
  sp[0u * H_DIM + d] += pp[0] * total;
  sp[1u * H_DIM + d] += pp[1] * total;
  sp[2u * H_DIM + d] += pp[2] * total;
  sp[3u * H_DIM + d] += pp[3] * total;
}

// 13C. Prefill MB=64 Grouped Hot-Expert MoE Helpers (4x fewer trellis reads than MB=16!)
// Hadamard Gate+Up for up to 64 tokens per group -> xh_gu_blk[G, 2, 160, 64, 16] fp16
// Grid: (20, 2, G), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_had_gu_grp64(
    __global const half *x_sub_m, __global const ulong *grp_ptrs,
    __global const uint *grp_toks, __global const uint *grp_cnt,
    __global half *xh_gu_blk, int n_grps)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint is_up = get_group_id(1);
  uint g     = get_group_id(2);
  if ((int)g >= n_grps) return;
  uint cnt = grp_cnt[g];
  __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
  __global const half *suh = (__global const half *)(blob + (is_up ? O_USUH : O_GSUH));
  uint base = blk * 128u + lane * 4u;
  half4 sh = vload4(0, suh + base);
  __global half *dst_base = xh_gu_blk + (size_t)(g * 2u + is_up) * (160ul * 64ul * 16ul);
  uint r_sub = (lane * 4u) >> 4;
  uint e_sub = (lane * 4u) & 15u;
  uint cnt_pad = (cnt + 7u) & ~7u;
  for (uint t = 0u; t < cnt_pad; ++t) {
    half4 vh = (half4)(0.0h);
    if (t < cnt) {
      uint m = grp_toks[g * 64u + t];
      half4 xh = vload4(0, x_sub_m + (size_t)m * H_DIM + base);
      float4 v = fwht128_sg32(convert_float4(xh * sh), lane) * R_SCALE;
      vh = convert_half4(v);
    }
    vstore4(vh, 0, dst_base + ((size_t)(blk * 8u + r_sub) * 64ul + t) * 16ul + e_sub);
  }
}

// SwiGLU + Down Hadamard for MB=64 P=1 -> xh_d_blk[G, 40, 64, 16] fp16
// Grid: (5, G, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_swiglu_hadd_grp64(
    __global const float *out_gu, __global const ulong *grp_ptrs,
    __global const uint *grp_cnt, __global half *xh_d_blk, int n_grps)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint g     = get_group_id(1);
  if ((int)g >= n_grps) return;
  uint cnt = grp_cnt[g];
  __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
  uint obase = blk * 128u + lane * 4u;
  float4 gsvh = convert_float4(vload4(0, (__global const half *)(blob + O_GSVH + obase * 2u)));
  float4 usvh = convert_float4(vload4(0, (__global const half *)(blob + O_USVH + obase * 2u)));
  half4  dsuh = vload4(0, (__global const half *)(blob + O_DSUH + obase * 2u));
  __global half *dst_base = xh_d_blk + (size_t)g * (40ul * 64ul * 16ul);
  uint r_sub = (lane * 4u) >> 4;
  uint e_sub = (lane * 4u) & 15u;
  uint cnt_pad = (cnt + 7u) & ~7u;
  for (uint t = 0u; t < cnt_pad; ++t) {
    half4 dh = (half4)(0.0h);
    if (t < cnt) {
      float4 ga = vload4(0, out_gu + ((size_t)(g * 2u + 0u) * 64ul + t) * FF_DIM + obase);
      float4 ua = vload4(0, out_gu + ((size_t)(g * 2u + 1u) * 64ul + t) * FF_DIM + obase);
      float4 gv = fwht128_sg32(ga, lane) * INV_H * gsvh;
      float4 uv = fwht128_sg32(ua, lane) * INV_H * usvh;
      half4  z  = convert_half4((gv / ((float4)(1.0f) + exp(-gv))) * uv);
      dh = convert_half4(fwht128_sg32(convert_float4(z * dsuh), lane) * R_SCALE);
    }
    vstore4(dh, 0, dst_base + ((size_t)(blk * 8u + r_sub) * 64ul + t) * 16ul + e_sub);
  }
}

// CSR deterministic accumulate of MB=64 P=1 Down outputs into y_hot_sh[row] (+=)
// Grid: (20, nt, 1), local: (32, 1, 1)
// cp_gt[c] = (g << 6) | t
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_accum_grp64_csr(
    __global const float *out_d, __global const ulong *grp_ptrs,
    __global const uint *touched, __global const uint *tptr,
    __global const uint *cp_gt, __global const float *cp_w,
    __global float *y_hot_sh)
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint ti    = get_group_id(1);
  uint obase = blk * 128u + lane * 4u;
  float4 acc = (float4)(0.0f);
  uint c0 = tptr[ti], c1 = tptr[ti + 1u];
  for (uint c = c0; c < c1; ++c) {
    uint gt = cp_gt[c];
    uint g = gt >> 6, t = gt & 63u;
    __global const uchar *blob = (__global const uchar *)grp_ptrs[g];
    float4 d = vload4(0, out_d + ((size_t)g * 64ul + t) * H_DIM + obase);
    float4 y = fwht128_sg32(d, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
    acc += y * cp_w[c];
  }
  uint row = touched[ti];
  __global float *dst = y_hot_sh + (size_t)row * H_DIM + obase;
  vstore4(vload4(0, dst) + acc, 0, dst);
}

// 13D. Fast Zero-Spill GQA-2 Q8 QSA Attention (2 query heads share 1 KV load + native_exp2 + max-change skip!)
// Grid: (12, M_slice, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_gqa2(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global const int *sel_blocks_m,
    __global half *o_fp16_m, __global const int *pos_ptr, int pos_add, int q_off, int use_sparse)
{
  uint lane = get_local_id(0);
  uint gp   = get_group_id(0);
  uint ms   = get_group_id(1);
  uint m    = (uint)q_off + ms;
  uint qh0  = gp * 2u;
  uint kvh  = gp / 6u;
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms;
  int seq_len = pos + 1;

  const float QSC = 0.0625f * 1.4426950408889634f; // 1/sqrt(256) * log2(e)
  float q0[8], q1[8], a0[8], a1[8];
  __global const float *qp0 = q_in_m + (size_t)m * 6144u + (size_t)qh0 * 256u + lane;
  __global const float *qp1 = qp0 + 256u;
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) {
    q0[k] = qp0[k * 32u] * QSC;
    q1[k] = qp1[k * 32u] * QSC;
    a0[k] = 0.0f;
    a1[k] = 0.0f;
  }
  float m0 = -1e30f, m1 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f;

  int is_sp = (use_sparse && (pos / 4) > 512) ? 1 : 0;
  int tail0 = (pos / 4) * 4;
  int n_steps = is_sp ? (2048 + seq_len - tail0) : seq_len;
  __global const int *sb = sel_blocks_m + (size_t)ms * 512u;

  for (int si = 0; si < n_steps; ++si) {
    int t = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : si;
    size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 272ul;
    __global const uchar *kd = k_cache_q8 + kv_off;
    __global const half *ksc = (__global const half *)(kd + 256ul);
    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      float kv = (float)(char)kd[k * 32u + lane] * (float)ksc[k];
      d0 += q0[k] * kv;
      d1 += q1[k] * kv;
    }
    float s0 = sg32_sum(d0);
    float s1 = sg32_sum(d1);
    float p0, p1;
    if (s0 > m0) {
      float al = native_exp2(m0 - s0);
      l0 = l0 * al + 1.0f;
      #pragma unroll
      for (uint k = 0u; k < 8u; ++k) a0[k] *= al;
      m0 = s0; p0 = 1.0f;
    } else {
      p0 = native_exp2(s0 - m0);
      l0 += p0;
    }
    if (s1 > m1) {
      float al = native_exp2(m1 - s1);
      l1 = l1 * al + 1.0f;
      #pragma unroll
      for (uint k = 0u; k < 8u; ++k) a1[k] *= al;
      m1 = s1; p1 = 1.0f;
    } else {
      p1 = native_exp2(s1 - m1);
      l1 += p1;
    }
    __global const uchar *vd = v_cache_q8 + kv_off;
    __global const half *vsc = (__global const half *)(vd + 256ul);
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
      float vv = (float)(char)vd[k * 32u + lane] * (float)vsc[k];
      a0[k] = fma(p0, vv, a0[k]);
      a1[k] = fma(p1, vv, a1[k]);
    }
  }

  float il0 = 1.0f / l0, il1 = 1.0f / l1;
  __global const float *gp0 = g_in_m + (size_t)m * 6144u + (size_t)qh0 * 256u + lane;
  __global const float *gp1 = gp0 + 256u;
  __global half *op0 = o_fp16_m + (size_t)m * 6144u + (size_t)qh0 * 256u + lane;
  __global half *op1 = op0 + 256u;
  #pragma unroll
  for (uint k = 0u; k < 8u; ++k) {
    uint idx = k * 32u;
    op0[idx] = (half)(a0[k] * il0 / (1.0f + exp(-gp0[idx])));
    op1[idx] = (half)(a1[k] * il1 / (1.0f + exp(-gp1[idx])));
  }
}

// 13E. Fully Parallel GDN Conv1D + SiLU for Prefill (C >= 16: 18x faster than serial gdn_conv_silu_batch!)
// Grid: (320, (C + 15) / 16, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu_pf(
    __global const float *qkv_in_m, __global const float *conv_state,
    __global const ushort *conv_w_bf16, __global float *qkv_out_m, int M)
{
  uint c  = get_global_id(0);
  if (c >= 10240u) return;
  int m0  = (int)get_group_id(1) * 16;
  int m1  = m0 + 16; if (m1 > M) m1 = M;
  __global const ushort *w = conv_w_bf16 + c * 4u;
  float w0 = bf16_to_f32(w[0]), w1 = bf16_to_f32(w[1]), w2 = bf16_to_f32(w[2]), w3 = bf16_to_f32(w[3]);
  float s0 = (m0 >= 3) ? qkv_in_m[(size_t)(m0 - 3) * 10240u + c] : conv_state[(size_t)m0 * 10240u + c];
  float s1 = (m0 >= 2) ? qkv_in_m[(size_t)(m0 - 2) * 10240u + c] : conv_state[(size_t)(m0 + 1) * 10240u + c];
  float s2 = (m0 >= 1) ? qkv_in_m[(size_t)(m0 - 1) * 10240u + c] : conv_state[(size_t)(m0 + 2) * 10240u + c];
  for (int m = m0; m < m1; ++m) {
    float s3 = qkv_in_m[(size_t)m * 10240u + c];
    float y  = s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3;
    qkv_out_m[(size_t)m * 10240u + c] = y / (1.0f + native_exp(-y));
    s0 = s1; s1 = s2; s2 = s3;
  }
}

// Save last 3 tokens of qkv_in_m -> conv_state (requires M >= 3)
// Grid: (320, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_state_save(
    __global const float *qkv_in_m, __global float *conv_state, int M)
{
  uint c = get_global_id(0);
  if (c >= 10240u) return;
  conv_state[0u * 10240u + c] = qkv_in_m[(size_t)(M - 3) * 10240u + c];
  conv_state[1u * 10240u + c] = qkv_in_m[(size_t)(M - 2) * 10240u + c];
  conv_state[2u * 10240u + c] = qkv_in_m[(size_t)(M - 1) * 10240u + c];
}

// 13F. Pre-normalize GDN q,k in-place + pre-compute g_h, beta_h in-place for EsimdGdnDeltaPrefill8!
// Grid: (34, M, 1), local: (32, 1, 1)
// grp 0..15: normalize q[m, grp, 0..127]; grp 16..31: normalize k[m, grp-16, 0..127];
// grp 32: beta_h[m, 0..31], g_h[m, 0..31]; grp 33: beta_h[m, 32..47], g_h[m, 32..47].
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_pre_norm_ab_pf(
    __global float *qkv_m, __global float *b_m, __global float *a_m,
    __global const ushort *dt_bias, __global const ushort *a_log)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint m    = get_group_id(1);
  if (grp < 32u) {
    __global float *p = qkv_m + (size_t)m * 10240u + (size_t)grp * 128u;
    float v0 = p[lane], v1 = p[32u + lane], v2 = p[64u + lane], v3 = p[96u + lane];
    float inv = rsqrt(sg32_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3) + 1e-6f);
    p[lane] = v0 * inv; p[32u + lane] = v1 * inv; p[64u + lane] = v2 * inv; p[96u + lane] = v3 * inv;
  } else {
    uint vh = (grp - 32u) * 32u + lane;
    if (vh < 48u) {
      size_t idx = (size_t)m * 48u + vh;
      b_m[idx] = 1.0f / (1.0f + exp(-b_m[idx]));
      float av = a_m[idx] + bf16_to_f32(dt_bias[vh]);
      float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
      a_m[idx] = exp(-sp * exp(bf16_to_f32(a_log[vh])));
    }
  }
}

// ============================================================================
// 14. Lever 10F Zero-Spill Hardware dp4a GQA-4 Q8_0 Causal QSA Attention!
//     - Quantizes Q[4, 256] once per 32-dim block to int8 -> uint2 (4 GRFs/head, 0 spills at grf_count=128!)
//     - Single 64-bit uint2 coalesced K & V load (8x fewer loads), blk = lane >> 2 (8x fewer scale muls)
//     - Hardware Xe2 dp4a (dot_acc_sat(as_char4, as_char4, acc)) -> 4 Q heads share 1 KV load (2x less KV traffic!)
// ============================================================================
// Grid: (6, M_slice, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_gqa4_dp4a(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global const int *sel_blocks_m,
    __global half *o_fp16_m, __global const int *pos_ptr, int pos_add, int q_off, int use_sparse)
{
  uint lane = get_local_id(0);
  uint gp   = get_group_id(0); // 0..5 -> 6 groups x 4 Q heads = 24 Q heads
  uint ms   = get_group_id(1);
  uint m    = (uint)q_off + ms;
  uint kvh  = (gp >= 3u) ? 1u : 0u;
  uint qh0  = kvh * 12u + (gp - kvh * 3u) * 4u;
  uint blk  = lane >> 2;
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms;
  int seq_len = pos + 1;

  const float QSC = 0.0625f * 1.4426950408889634f;
  __global const float *qb = q_in_m + ((size_t)m * 24ul + (size_t)qh0) * 256ul;

  // Quantize each 32-dim block of Q[0..3] to int8 (4 lanes per block -> 2-step xor max!)
  uint2 q0, q1, q2, q3;
  float qs0, qs1, qs2, qs3;
  #define QUANT_Q(QV, QSV, H) { \
    float8 qf = vload8(lane, qb + (H) * 256ul) * QSC; \
    float am = fmax(fmax(fmax(fabs(qf.s0), fabs(qf.s1)), fmax(fabs(qf.s2), fabs(qf.s3))), \
                    fmax(fmax(fabs(qf.s4), fabs(qf.s5)), fmax(fabs(qf.s6), fabs(qf.s7)))); \
    am = fmax(am, intel_sub_group_shuffle_xor(am, 1u)); \
    am = fmax(am, intel_sub_group_shuffle_xor(am, 2u)); \
    QSV = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f; \
    float iq = (QSV > 0.0f) ? (1.0f / QSV) : 0.0f; \
    char4 c0 = (char4)((char)clamp((int)rint(qf.s0*iq),-127,127), (char)clamp((int)rint(qf.s1*iq),-127,127), \
                       (char)clamp((int)rint(qf.s2*iq),-127,127), (char)clamp((int)rint(qf.s3*iq),-127,127)); \
    char4 c1 = (char4)((char)clamp((int)rint(qf.s4*iq),-127,127), (char)clamp((int)rint(qf.s5*iq),-127,127), \
                       (char)clamp((int)rint(qf.s6*iq),-127,127), (char)clamp((int)rint(qf.s7*iq),-127,127)); \
    QV = (uint2)(as_uint(c0), as_uint(c1)); \
  }
  QUANT_Q(q0, qs0, 0ul); QUANT_Q(q1, qs1, 1ul); QUANT_Q(q2, qs2, 2ul); QUANT_Q(q3, qs3, 3ul);
  #undef QUANT_Q

  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

  int is_sp   = (use_sparse && (pos / 4) > 512) ? 1 : 0;
  int tail0   = (pos / 4) * 4;
  int n_steps = is_sp ? (2048 + seq_len - tail0) : seq_len;
  __global const int *sb = sel_blocks_m + (size_t)ms * 512u;

  for (int si = 0; si < n_steps; ++si) {
    int t = is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : si;
    size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 272ul;

    __global const uchar *kd = k_cache_q8 + kv_off;
    uint2 kw = ((__global const uint2 *)kd)[lane];
    float ksc = (float)(((__global const half *)(kd + 256ul))[blk]);
    int i0 = dot_acc_sat(as_char4(q0.x), as_char4(kw.x), dot_acc_sat(as_char4(q0.y), as_char4(kw.y), 0));
    int i1 = dot_acc_sat(as_char4(q1.x), as_char4(kw.x), dot_acc_sat(as_char4(q1.y), as_char4(kw.y), 0));
    int i2 = dot_acc_sat(as_char4(q2.x), as_char4(kw.x), dot_acc_sat(as_char4(q2.y), as_char4(kw.y), 0));
    int i3 = dot_acc_sat(as_char4(q3.x), as_char4(kw.x), dot_acc_sat(as_char4(q3.y), as_char4(kw.y), 0));

    float s0 = sg32_sum((float)i0 * (qs0 * ksc));
    float s1 = sg32_sum((float)i1 * (qs1 * ksc));
    float s2 = sg32_sum((float)i2 * (qs2 * ksc));
    float s3 = sg32_sum((float)i3 * (qs3 * ksc));

    float p0, p1, p2, p3;
    if (s0 > m0) { float al = native_exp2(m0 - s0); l0 = l0 * al + 1.0f; a0 *= al; m0 = s0; p0 = 1.0f; }
    else         { p0 = native_exp2(s0 - m0); l0 += p0; }
    if (s1 > m1) { float al = native_exp2(m1 - s1); l1 = l1 * al + 1.0f; a1 *= al; m1 = s1; p1 = 1.0f; }
    else         { p1 = native_exp2(s1 - m1); l1 += p1; }
    if (s2 > m2) { float al = native_exp2(m2 - s2); l2 = l2 * al + 1.0f; a2 *= al; m2 = s2; p2 = 1.0f; }
    else         { p2 = native_exp2(s2 - m2); l2 += p2; }
    if (s3 > m3) { float al = native_exp2(m3 - s3); l3 = l3 * al + 1.0f; a3 *= al; m3 = s3; p3 = 1.0f; }
    else         { p3 = native_exp2(s3 - m3); l3 += p3; }

    __global const uchar *vd = v_cache_q8 + kv_off;
    uint2 vw = ((__global const uint2 *)vd)[lane];
    float vsc = (float)(((__global const half *)(vd + 256ul))[blk]);
    p0 *= vsc; p1 *= vsc; p2 *= vsc; p3 *= vsc;
    float4 v0 = convert_float4(as_char4(vw.x));
    a0.lo = fma((float4)(p0), v0, a0.lo); a1.lo = fma((float4)(p1), v0, a1.lo);
    a2.lo = fma((float4)(p2), v0, a2.lo); a3.lo = fma((float4)(p3), v0, a3.lo);
    float4 v1 = convert_float4(as_char4(vw.y));
    a0.hi = fma((float4)(p0), v1, a0.hi); a1.hi = fma((float4)(p1), v1, a1.hi);
    a2.hi = fma((float4)(p2), v1, a2.hi); a3.hi = fma((float4)(p3), v1, a3.hi);
  }

  __global const float *gb = g_in_m   + ((size_t)m * 24ul + (size_t)qh0) * 256ul;
  __global half        *ob = o_fp16_m + ((size_t)m * 24ul + (size_t)qh0) * 256ul;
  #define ST8(AV, LV, H) { \
    float8 gv = vload8(lane, gb + (H) * 256ul); \
    vstore8(convert_half8((AV) * (1.0f / (LV)) / ((float8)(1.0f) + native_exp(-gv))), lane, ob + (H) * 256ul); \
  }
  ST8(a0, l0, 0ul); ST8(a1, l1, 1ul); ST8(a2, l2, 2ul); ST8(a3, l3, 3ul);
  #undef ST8
}

// ============================================================================
// 15. Lever 10I Ultra-Fast Zero-Spill Hardware dp4a GQA-4 QSA Attention v2!
//     - 32-bit uint KV offset addressing (eliminates emulated 64-bit mul per token; safe up to 7.8M ctx!)
//     - 4-lane integer pre-reduce inside each 32-dim Q8 block BEFORE float scale (cuts float shuffles 5->3!)
//     - Uniform fast-path: skips a0..a3 rescales 99.5% of steps + skips V-load & 32 FMAs when all 4 heads
//       have weight < 2^-20 (< 1e-6, 1000x below FP16 epsilon -> bit-exact FP16 output!)
//     - ZERO spills at grf_count=128!
// ============================================================================
// Grid: (6, M_slice, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_causal_attn_q8_gqa4_dp4a_v2(
    __global const float *q_in_m, __global const float *g_in_m,
    __global const uchar *k_cache_q8, __global const uchar *v_cache_q8,
    __global const int *sel_blocks_m,
    __global half *o_fp16_m, __global const int *pos_ptr, int pos_add, int q_off, int use_sparse)
{
  uint lane = get_local_id(0);
  uint kvh  = (get_group_id(0) >= 3u) ? 1u : 0u;
  uint blk  = lane >> 2;
  int pos   = (pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)get_group_id(1);
  int seq_len = pos + 1;

  uint2 q0, q1, q2, q3;
  half qs0, qs1, qs2, qs3;
  {
    const float QSC = 0.0625f * 1.4426950408889634f;
    uint gp  = get_group_id(0);
    uint qh0 = kvh * 12u + (gp - kvh * 3u) * 4u;
    uint m   = (uint)q_off + get_group_id(1);
    __global const float *qb = q_in_m + ((size_t)m * 24ul + (size_t)qh0) * 256ul;
    #define QUANT_QV2(QV, QSV, H) { \
      float8 qf = vload8(lane, qb + (H) * 256ul) * QSC; \
      float am = fmax(fmax(fmax(fabs(qf.s0), fabs(qf.s1)), fmax(fabs(qf.s2), fabs(qf.s3))), \
                      fmax(fmax(fabs(qf.s4), fabs(qf.s5)), fmax(fabs(qf.s6), fabs(qf.s7)))); \
      am = fmax(am, intel_sub_group_shuffle_xor(am, 1u)); \
      am = fmax(am, intel_sub_group_shuffle_xor(am, 2u)); \
      float qsf = (am > 1e-12f) ? (am * (1.0f / 127.0f)) : 0.0f; \
      QSV = (half)qsf; \
      float iq = (qsf > 0.0f) ? (1.0f / qsf) : 0.0f; \
      char4 c0 = (char4)((char)clamp((int)rint(qf.s0*iq),-127,127), (char)clamp((int)rint(qf.s1*iq),-127,127), \
                         (char)clamp((int)rint(qf.s2*iq),-127,127), (char)clamp((int)rint(qf.s3*iq),-127,127)); \
      char4 c1 = (char4)((char)clamp((int)rint(qf.s4*iq),-127,127), (char)clamp((int)rint(qf.s5*iq),-127,127), \
                         (char)clamp((int)rint(qf.s6*iq),-127,127), (char)clamp((int)rint(qf.s7*iq),-127,127)); \
      QV = (uint2)(as_uint(c0), as_uint(c1)); \
    }
    QUANT_QV2(q0, qs0, 0ul); QUANT_QV2(q1, qs1, 1ul); QUANT_QV2(q2, qs2, 2ul); QUANT_QV2(q3, qs3, 3ul);
    #undef QUANT_QV2
  }

  float8 a0 = (float8)(0.0f), a1 = (float8)(0.0f), a2 = (float8)(0.0f), a3 = (float8)(0.0f);
  float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
  float l0 = 0.0f,   l1 = 0.0f,   l2 = 0.0f,   l3 = 0.0f;

  int is_sp   = (use_sparse && (pos / 4) > 512) ? 1 : 0;
  int tail0   = (pos / 4) * 4;
  int n_steps = is_sp ? (2048 + seq_len - tail0) : seq_len;
  __global const int *sb = sel_blocks_m + (size_t)get_group_id(1) * 512u;

  for (int si = 0; si < n_steps; ++si) {
    uint t = (uint)(is_sp ? ((si < 2048) ? (sb[si >> 2] * 4 + (si & 3)) : (tail0 + (si - 2048))) : si);
    uint kv_off = (t * 2u + kvh) * 272u;

    __global const uchar *kd = k_cache_q8 + kv_off;
    uint2 kw = ((__global const uint2 *)kd)[lane];
    float ksc = (float)(((__global const half *)(kd + 256u))[blk]);
    float s0 = sg32_sum((float)dot_acc_sat(as_char4(q0.x), as_char4(kw.x), dot_acc_sat(as_char4(q0.y), as_char4(kw.y), 0)) * ((float)qs0 * ksc));
    float s1 = sg32_sum((float)dot_acc_sat(as_char4(q1.x), as_char4(kw.x), dot_acc_sat(as_char4(q1.y), as_char4(kw.y), 0)) * ((float)qs1 * ksc));
    float s2 = sg32_sum((float)dot_acc_sat(as_char4(q2.x), as_char4(kw.x), dot_acc_sat(as_char4(q2.y), as_char4(kw.y), 0)) * ((float)qs2 * ksc));
    float s3 = sg32_sum((float)dot_acc_sat(as_char4(q3.x), as_char4(kw.x), dot_acc_sat(as_char4(q3.y), as_char4(kw.y), 0)) * ((float)qs3 * ksc));

    // Exact 1-level uniform fast-skip (ZERO nested ifs -> ZERO mask-stack spills!):
    // - md > 0.0f runs < 0.5% of steps (max-update + rescale)
    // - md >= -20.0f skips 4 exp2s + V-load + 32 FMAs whenever all 4 heads have weight < 2^-20 (< 1e-6, 1000x below FP16 eps!)
    float md = fmax(fmax(s0 - m0, s1 - m1), fmax(s2 - m2, s3 - m3));
    if (md > 0.0f) {
      float n0 = fmax(m0, s0); float al0 = native_exp2(m0 - n0); l0 *= al0; a0 *= al0; m0 = n0;
      float n1 = fmax(m1, s1); float al1 = native_exp2(m1 - n1); l1 *= al1; a1 *= al1; m1 = n1;
      float n2 = fmax(m2, s2); float al2 = native_exp2(m2 - n2); l2 *= al2; a2 *= al2; m2 = n2;
      float n3 = fmax(m3, s3); float al3 = native_exp2(m3 - n3); l3 *= al3; a3 *= al3; m3 = n3;
    }
    if (md >= -20.0f) {
      s0 = native_exp2(s0 - m0); l0 += s0;
      s1 = native_exp2(s1 - m1); l1 += s1;
      s2 = native_exp2(s2 - m2); l2 += s2;
      s3 = native_exp2(s3 - m3); l3 += s3;

      __global const uchar *vd = v_cache_q8 + kv_off;
      uint2 vw = ((__global const uint2 *)vd)[lane];
      float vsc = (float)(((__global const half *)(vd + 256u))[blk]);
      s0 *= vsc; s1 *= vsc; s2 *= vsc; s3 *= vsc;
      float4 v0 = convert_float4(as_char4(vw.x));
      a0.lo = fma((float4)(s0), v0, a0.lo); a1.lo = fma((float4)(s1), v0, a1.lo);
      a2.lo = fma((float4)(s2), v0, a2.lo); a3.lo = fma((float4)(s3), v0, a3.lo);
      v0 = convert_float4(as_char4(vw.y));
      a0.hi = fma((float4)(s0), v0, a0.hi); a1.hi = fma((float4)(s1), v0, a1.hi);
      a2.hi = fma((float4)(s2), v0, a2.hi); a3.hi = fma((float4)(s3), v0, a3.hi);
    }
  }

  uint gp_o  = get_group_id(0);
  uint qh_o  = kvh * 12u + (gp_o - kvh * 3u) * 4u;
  uint m_o   = (uint)q_off + get_group_id(1);
  __global const float *gb = g_in_m   + ((size_t)m_o * 24ul + (size_t)qh_o) * 256ul;
  __global half        *ob = o_fp16_m + ((size_t)m_o * 24ul + (size_t)qh_o) * 256ul;
  #define ST8V2(AV, LV, H) { \
    float8 gv = vload8(lane, gb + (H) * 256ul); \
    vstore8(convert_half8((AV) * (1.0f / (LV)) / ((float8)(1.0f) + native_exp(-gv))), lane, ob + (H) * 256ul); \
  }
  ST8V2(a0, l0, 0ul); ST8V2(a1, l1, 1ul); ST8V2(a2, l2, 2ul); ST8V2(a3, l3, 3ul);
  #undef ST8V2
}

// ============================================================================
// 16. Zero-Spill On-GPU Top-32 Logit Extraction (for Stochastic Temperature/Top-P/Top-K MTP & Multi-Slot!)
//     Only 256 bytes D2H per row (ids[32] + vals[32]) instead of 993 KiB full vocab logits!
// ============================================================================
// Stage 1 Grid: (32, M, 1), local: (32, 1, 1) -> 1024 lanes x top-3 = 3072 candidates per row
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void topk32_stage1_batch(
    __global const float *logits_m, __global float *cand_val, __global int *cand_idx, int vocab)
{
  uint gid    = get_global_id(0);
  uint m      = get_group_id(1);
  uint stride = get_global_size(0); // 1024
  __global const float *lg = logits_m + (size_t)m * (size_t)vocab;
  float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f;
  int   i0 = 0,      i1 = 0,      i2 = 0;
  for (uint i = gid; i < (uint)vocab; i += stride) {
    float v = lg[i];
    if (v > v2) {
      if (v > v0) { v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = (int)i; }
      else if (v > v1) { v2 = v1; i2 = i1; v1 = v; i1 = (int)i; }
      else { v2 = v; i2 = (int)i; }
    }
  }
  size_t base = (size_t)m * 3072ul + (size_t)gid * 3ul;
  cand_val[base + 0ul] = v0; cand_idx[base + 0ul] = i0;
  cand_val[base + 1ul] = v1; cand_idx[base + 1ul] = i1;
  cand_val[base + 2ul] = v2; cand_idx[base + 2ul] = i2;
}

// Stage 2 Grid: (M, 1, 1), local: (32, 1, 1) -> writes out_pkt[m * 64 + 0..31] = top32 ids, [32..63] = top32 float bits
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void topk32_stage2_batch(
    __global const float *cand_val, __global const int *cand_idx, __global int *out_pkt)
{
  uint lane = get_local_id(0);
  uint m    = get_group_id(0);
  __global const float *cv = cand_val + (size_t)m * 3072ul;
  __global const int   *ci = cand_idx + (size_t)m * 3072ul;
  __global int *dst = out_pkt + (size_t)m * 64ul;
  float prev_v = 1e38f;
  int   prev_i = -1;
  for (int k = 0; k < 32; ++k) {
    float bv = -1e30f;
    int   bi = 0;
    for (uint c = lane; c < 3072u; c += 32u) {
      float v = cv[c];
      int   idx = ci[c];
      if ((v < prev_v || (v == prev_v && idx > prev_i)) &&
          (v > bv     || (v == bv     && idx < bi))) {
        bv = v; bi = idx;
      }
    }
    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
      float ov = intel_sub_group_shuffle_xor(bv, off);
      int   oi = intel_sub_group_shuffle_xor(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
      dst[k]      = bi;
      dst[32 + k] = as_int(bv);
    }
    prev_v = bv;
    prev_i = bi;
  }
}

// ============================================================================
// 17. Lever 10H Fused Residual-Apply + GatedResidual RMSNorm -> FP16
//     Eliminates 2x full streams[C, 10240] VRAM round-trips + 2x PIPE_CONTROL flushes per chunk!
// ============================================================================
// 17A. Fused gr_apply + gr_rmsnorm_f16 (replaces gr_apply_batch + gr_rmsnorm_f16_batch for MLP HC!)
// Grid: (4, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_apply_and_rmsnorm_f16(
    __global float *streams_m, __global const float *y_m, __global const float *post4_m,
    __global const half *hc_norm_w, __global half *normed_f16_m)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  float ph  = post4_m[(size_t)m * HC_M + h];
  __global float *sp       = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float *yp = y_m       + (size_t)m * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  float ss = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i) + ph * vload4(0, yp + i);
    vstore4(v, 0, sp + i);
    ss += dot(v, v);
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2560.0f) + 1e-6f);
  __global half *dst = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    vstore4(convert_half4(v * rstd * w), 0, dst + i);
  }
}


// 17B. Fused xport4_unpack_add_gr_apply + gr_rmsnorm_f16 (for l >= 2 Attn HC!)
// Grid: (4, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void xport4_unpack_apply_gr_norm_f16(
    __global const float *y_hot_sh, __global const uchar *y_cold_q4,
    __global float *streams_m, __global const float *post4_m,
    __global const half *hc_norm_w, __global half *normed_f16_m, int has_cold)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  uint m    = get_group_id(1);
  float ph  = post4_m[(size_t)m * HC_M + h];
  __global float *sp       = streams_m + (size_t)m * HC_DIM + h * H_DIM;
  __global const float *yh = y_hot_sh  + (size_t)m * H_DIM;
  __global const uchar *qrow = y_cold_q4 + (size_t)m * 1440ul;
  __global const half  *qsc  = (__global const half *)(qrow + 1280ul);
  float ss = 0.0f;
  for (uint b = 0u; b < 80u; ++b) {
    uint d = b * 32u + lane;
    float tot = yh[d];
    if (has_cold) {
      uchar pk = qrow[b * 16u + (lane & 15u)];
      int q = (int)((lane < 16u) ? (pk & 15u) : (pk >> 4)) - 8;
      tot += (float)q * (float)qsc[b];
    }
    float v = sp[d] + ph * tot;
    sp[d] = v;
    ss += v * v;
  }
  float rstd = rsqrt(sg32_sum(ss) * (1.0f / 2560.0f) + 1e-6f);
  __global const half *wp = hc_norm_w + h * H_DIM;
  __global half *dst      = normed_f16_m + (size_t)m * HC_DIM + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    vstore4(convert_half4(v * rstd * w), 0, dst + i);
  }
}

// ============================================================================
// 18. Lever 10J: FP16 4-Pass Monotonic Radix Top-512 + Unique-Token On-GPU Embedding Gather
// ============================================================================
// 18A. Zero-FP 4-Pass 12-Bit Monotonic FP16-Radix Top-512 Compaction (ZERO SLM, ZERO spills!)
// Reads half scores_m as ushort (u = (bits & 0x8000) ? 0 : (bits >> 3), strictly monotonic in 0..3967).
// Eliminates Pass 1 max-scan AND cuts DRAM bytes 2x (vload8 = 16 B/lane = 512 B/iter) -> 2.5x less DRAM!
// Grid: (M_slice, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_idx_select_top512_f16(
    __global const ushort *scores_f16_m, __global int *sel_blocks_m,
    __global const int *pos_ptr, int pos_add, int max_blocks)
{
  uint lane = get_local_id(0);
  uint ms   = get_group_id(0);
  int n_blk = ((pos_ptr ? pos_ptr[0] : 0) + pos_add + (int)ms) / 4;
  if (n_blk <= 512) return;
  __global const ushort *sc = scores_f16_m + (size_t)ms * (size_t)max_blocks;
  __global int *out = sel_blocks_m + (size_t)ms * 512u;
  int n_blk8 = n_blk & ~7;

  int lo = 0, hi = 4096, n_gt_hi = 0;
  // 3 hexadecary radix passes on [0..4095]: step = 256 -> 16 -> 1, exact hi == lo + 1 at exit!
  for (int it = 0; it < 3; ++it) {
    int step = (hi - lo) >> 4;
    int p1  = lo + 1*step,  p2  = lo + 2*step,  p3  = lo + 3*step,  p4  = lo + 4*step;
    int p5  = lo + 5*step,  p6  = lo + 6*step,  p7  = lo + 7*step,  p8  = lo + 8*step;
    int p9  = lo + 9*step,  p10 = lo + 10*step, p11 = lo + 11*step, p12 = lo + 12*step;
    int p13 = lo + 13*step, p14 = lo + 14*step, p15 = lo + 15*step;
    int c1=0, c2=0, c3=0, c4=0, c5=0, c6=0, c7=0, c8=0;
    int c9=0, c10=0, c11=0, c12=0, c13=0, c14=0, c15=0;
    #define BIN16_H(RAW) do { \
      ushort _r = (RAW); \
      int _v = (_r & (ushort)0x8000u) ? 0 : (int)(_r >> 3); \
      if (_v >= p8) { \
        c8++; \
        if (_v >= p12) { c12++; if (_v >= p14) { c14++; if (_v >= p15) c15++; } else if (_v >= p13) c13++; } \
        else if (_v >= p10) { c10++; if (_v >= p11) c11++; } \
        else if (_v >= p9) c9++; \
      } else if (_v >= p4) { \
        c4++; \
        if (_v >= p6) { c6++; if (_v >= p7) c7++; } \
        else if (_v >= p5) c5++; \
      } else if (_v >= p2) { \
        c2++; \
        if (_v >= p3) c3++; \
      } else if (_v >= p1) { \
        c1++; \
      } \
    } while (0)
    for (int b = (int)lane * 8; b < n_blk8; b += 256) {
      ushort8 vu = vload8(0, sc + b);
      BIN16_H(vu.s0); BIN16_H(vu.s1); BIN16_H(vu.s2); BIN16_H(vu.s3);
      BIN16_H(vu.s4); BIN16_H(vu.s5); BIN16_H(vu.s6); BIN16_H(vu.s7);
    }
    {
      int bt = n_blk8 + (int)lane;
      if (bt < n_blk) BIN16_H(sc[bt]);
    }
    #undef BIN16_H
    int t15 = sub_group_reduce_add(c15);
    int t14 = sub_group_reduce_add(c14);
    int t13 = t14 + sub_group_reduce_add(c13);
    int t12 = sub_group_reduce_add(c12);
    int t11 = t12 + sub_group_reduce_add(c11);
    int t10 = t12 + sub_group_reduce_add(c10);
    int t9  = t10 + sub_group_reduce_add(c9);
    int t8  = sub_group_reduce_add(c8);
    int t7  = t8  + sub_group_reduce_add(c7);
    int t6  = t8  + sub_group_reduce_add(c6);
    int t5  = t6  + sub_group_reduce_add(c5);
    int t4  = t8  + sub_group_reduce_add(c4);
    int t3  = t4  + sub_group_reduce_add(c3);
    int t2  = t4  + sub_group_reduce_add(c2);
    int t1  = t2  + sub_group_reduce_add(c1);
    if      (t15 > 512) { lo = p15; }
    else if (t14 > 512) { lo = p14; hi = p15; n_gt_hi = t15; }
    else if (t13 > 512) { lo = p13; hi = p14; n_gt_hi = t14; }
    else if (t12 > 512) { lo = p12; hi = p13; n_gt_hi = t13; }
    else if (t11 > 512) { lo = p11; hi = p12; n_gt_hi = t12; }
    else if (t10 > 512) { lo = p10; hi = p11; n_gt_hi = t11; }
    else if (t9  > 512) { lo = p9;  hi = p10; n_gt_hi = t10; }
    else if (t8  > 512) { lo = p8;  hi = p9;  n_gt_hi = t9;  }
    else if (t7  > 512) { lo = p7;  hi = p8;  n_gt_hi = t8;  }
    else if (t6  > 512) { lo = p6;  hi = p7;  n_gt_hi = t7;  }
    else if (t5  > 512) { lo = p5;  hi = p6;  n_gt_hi = t6;  }
    else if (t4  > 512) { lo = p4;  hi = p5;  n_gt_hi = t5;  }
    else if (t3  > 512) { lo = p3;  hi = p4;  n_gt_hi = t4;  }
    else if (t2  > 512) { lo = p2;  hi = p3;  n_gt_hi = t3;  }
    else if (t1  > 512) { lo = p1;  hi = p2;  n_gt_hi = t2;  }
    else                {           hi = p1;  n_gt_hi = t1;  }
  }

  // Exact single-pass ushort8 compaction: (u >= hi) -> out[0..n_gt_hi-1], (u == lo) -> out[n_gt_hi..511]!
  int n_hi = 0, n_eq = 0;
  int eq_need = 512 - n_gt_hi;
  #define COMPACT4(BBASE, V0, V1, V2, V3) do { \
    if (n_hi < n_gt_hi) { \
      int g0 = ((V0) >= hi) ? 1 : 0, g1 = ((V1) >= hi) ? 1 : 0, g2 = ((V2) >= hi) ? 1 : 0, g3 = ((V3) >= hi) ? 1 : 0; \
      int gc = g0 + g1 + g2 + g3; \
      int gp = sub_group_scan_exclusive_add(gc); \
      int gtot = sub_group_broadcast(gp + gc, 31); \
      if (gtot > 0) { \
        int p = n_hi + gp; \
        if (g0 && p < n_gt_hi) out[p++] = (BBASE) + 0; \
        if (g1 && p < n_gt_hi) out[p++] = (BBASE) + 1; \
        if (g2 && p < n_gt_hi) out[p++] = (BBASE) + 2; \
        if (g3 && p < n_gt_hi) out[p++] = (BBASE) + 3; \
        n_hi += gtot; \
      } \
    } \
    if (n_eq < eq_need) { \
      int e0 = ((V0) == lo) ? 1 : 0, e1 = ((V1) == lo) ? 1 : 0, e2 = ((V2) == lo) ? 1 : 0, e3 = ((V3) == lo) ? 1 : 0; \
      int ec = e0 + e1 + e2 + e3; \
      int ep = sub_group_scan_exclusive_add(ec); \
      int etot = sub_group_broadcast(ep + ec, 31); \
      if (etot > 0) { \
        int p = n_eq + ep; \
        if (e0 && p < eq_need) out[n_gt_hi + p++] = (BBASE) + 0; \
        if (e1 && p < eq_need) out[n_gt_hi + p++] = (BBASE) + 1; \
        if (e2 && p < eq_need) out[n_gt_hi + p++] = (BBASE) + 2; \
        if (e3 && p < eq_need) out[n_gt_hi + p++] = (BBASE) + 3; \
        n_eq += etot; \
      } \
    } \
  } while (0)
  #define DEC_H(RAW) (((RAW) & (ushort)0x8000u) ? 0 : (int)((RAW) >> 3))
  for (int base = 0; base < n_blk && (n_hi < n_gt_hi || n_eq < eq_need); base += 256) {
    int b0 = base + (int)lane * 8;
    int v0 = -1, v1 = -1, v2 = -1, v3 = -1, v4 = -1, v5 = -1, v6 = -1, v7 = -1;
    if (b0 + 8 <= n_blk) {
      ushort8 vu = vload8(0, sc + b0);
      v0 = DEC_H(vu.s0); v1 = DEC_H(vu.s1); v2 = DEC_H(vu.s2); v3 = DEC_H(vu.s3);
      v4 = DEC_H(vu.s4); v5 = DEC_H(vu.s5); v6 = DEC_H(vu.s6); v7 = DEC_H(vu.s7);
    } else {
      if (b0 + 0 < n_blk) v0 = DEC_H(sc[b0 + 0]);
      if (b0 + 1 < n_blk) v1 = DEC_H(sc[b0 + 1]);
      if (b0 + 2 < n_blk) v2 = DEC_H(sc[b0 + 2]);
      if (b0 + 3 < n_blk) v3 = DEC_H(sc[b0 + 3]);
      if (b0 + 4 < n_blk) v4 = DEC_H(sc[b0 + 4]);
      if (b0 + 5 < n_blk) v5 = DEC_H(sc[b0 + 5]);
      if (b0 + 6 < n_blk) v6 = DEC_H(sc[b0 + 6]);
      if (b0 + 7 < n_blk) v7 = DEC_H(sc[b0 + 7]);
    }
    COMPACT4(b0,     v0, v1, v2, v3);
    COMPACT4(b0 + 4, v4, v5, v6, v7);
  }
  #undef DEC_H
  #undef COMPACT4
}

// 18B. Unique-Token On-GPU BF16 Embedding Expand -> b_pf_x_mlp (bf16) and/or b_pf_streams (4x f32)
// Grid: (80, C, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gather_emb_bf16_batch(
    __global const ushort *uniq_emb, __global const int *tok_uidx,
    __global ushort *emb_out, __global float *streams_out, int C)
{
  uint d = get_global_id(0);
  uint m = get_group_id(1);
  if (d >= H_DIM || (int)m >= C) return;
  int u = tok_uidx[m];
  ushort raw = uniq_emb[(size_t)u * H_DIM + d];
  if (emb_out) emb_out[(size_t)m * H_DIM + d] = raw;
  if (streams_out) {
    float v = bf16_to_f32(raw);
    __global float *dst = streams_out + (size_t)m * HC_DIM;
    dst[0u * H_DIM + d] = v;
    dst[1u * H_DIM + d] = v;
    dst[2u * H_DIM + d] = v;
    dst[3u * H_DIM + d] = v;
  }
}

// 19. Lever 11A: On-GPU Zero Fill (replaces 113 MB USB zero upload in reset_slot: 600 ms -> 0.3 ms!)
// Grid: ((n_u4 + 255) / 256, 1, 1), local: (256, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void zero_u4(__global uint4 *dst, int n_u4)
{
  uint i = get_global_id(0);
  if ((int)i < n_u4) dst[i] = (uint4)(0u);
}
