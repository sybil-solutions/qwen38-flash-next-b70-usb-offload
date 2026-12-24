// b70_qwen_kernels.cl - Complete Xe2 (Intel Arc Pro B70 / BMG-G31) compute kernel suite for Qwen3.8-Flash-Next (EXL3 4.05 bpw).
// All kernels are zero-SLM, zero-barrier, zero-spill, register-only subgroup SIMD32 (or SIMD16) for bare-metal CCS0 execution.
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

// Contiguous safetensors routed-expert blob offsets (verified across all 24,576 experts)
#define O_DSUH 0ul
#define O_DSVH 1280ul
#define O_DTR  6404ul
#define O_GSUH 825604ul
#define O_GSVH 830724ul
#define O_GTR  832008ul
#define O_USUH 1651208ul
#define O_USVH 1656328ul
#define O_UTR  1657612ul

inline float cb_mul1_raw(uint s) {
  uint x = s * 0x83DCD12Du;
  uint p = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  uint b = (p * 0x00010001u) >> 16;
  return (float)(1024u + b);
}

inline float bf16_to_f32(ushort b) {
  return as_float(((uint)b) << 16);
}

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
// 0. Fast DMA Copy (SRAM <-> VRAM)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void copy_u4(__global const uint4 *src, __global uint4 *dst, int n_u4) {
  int i = get_global_id(0);
  if (i < n_u4) dst[i] = src[i];
}

// ============================================================================
// 1. Generic EXL3 K=4 and K=6 Split-K GEMV + Hadamard
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void exl3_had_in(__global const half *x, __global const half *suh, __global half *x_had) {
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint base = blk * 128u + lane * 4u;
  half4 xh = vload4(0, x + base);
  half4 sh = vload4(0, suh + base);
  float4 v = convert_float4(xh * sh);
  v = fwht128_sg32(v, lane) * R_SCALE;
  vstore4(convert_half4(v), 0, x_had + base);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void exl3_k4_splitk(
    __global const half *x_had, __global const uint *trellis,
    __global float *partial, int K_dim, int N_dim, int P)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint pid  = get_group_id(1);
  uint tile_n = blk * 8u + (lane >> 2);
  uint tn_total = (uint)(N_dim >> 4);
  uint tk_total = (uint)(K_dim >> 4);
  uint tk0 = (tk_total * pid) / (uint)P;
  uint tk1 = (tk_total * (pid + 1u)) / (uint)P;
  uint q = lane & 3u;
  uint c_hi = q >> 1;
  uint c_lo_base = (q & 1u) * 4u;

  float4 acc = (float4)(0.0f);
  float xsum = 0.0f;
  for (uint tk = tk0; tk < tk1; ++tk) {
    __global const uint *tp = trellis + ((size_t)(tk * tn_total + tile_n) << 5);
    __global const half *xp = x_had + (tk << 4);
    float xv[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) { xv[r] = (float)xp[r]; xsum += xv[r]; }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint ci = 0; ci < 4; ++ci) {
      uint wbase = (c_lo_base + ci) * 4u;
      float s = 0.0f;
      #pragma unroll
      for (uint tm = 0; tm < 4; ++tm) {
        uint wi = wbase + tm;
        uint cur = tp[wi];
        uint rb = tm * 2u;
        float x0 = xv[rb], x1 = xv[rb + 1], x8 = xv[rb + 8], x9 = xv[rb + 9];
        if (c_hi == 0) {
          uint prv = tp[(wi - 1u) & 31u];
          s += x0 * cb_mul1_raw(((prv << 4)  | (cur >> 28)) & 0xFFFFu);
          s += x1 * cb_mul1_raw(((prv << 8)  | (cur >> 24)) & 0xFFFFu);
          s += x8 * cb_mul1_raw(((prv << 12) | (cur >> 20)) & 0xFFFFu);
          s += x9 * cb_mul1_raw((cur >> 16) & 0xFFFFu);
        } else {
          s += x0 * cb_mul1_raw((cur >> 12) & 0xFFFFu);
          s += x1 * cb_mul1_raw((cur >> 8)  & 0xFFFFu);
          s += x8 * cb_mul1_raw((cur >> 4)  & 0xFFFFu);
          s += x9 * cb_mul1_raw(cur & 0xFFFFu);
        }
      }
      if (ci == 0) a0 = s; else if (ci == 1) a1 = s; else if (ci == 2) a2 = s; else a3 = s;
    }
    acc += (float4)(a0, a1, a2, a3);
  }
  acc = acc * MUL1_C1 + (float4)(xsum * MUL1_C2);
  vstore4(acc, 0, partial + (size_t)pid * (size_t)N_dim + blk * 128u + lane * 4u);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void exl3_k6_splitk(
    __global const half *x_had, __global const uint *trellis,
    __global float *partial, int K_dim, int N_dim, int P)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint pid  = get_group_id(1);
  uint tile_n = blk * 8u + (lane >> 2);
  uint tn_total = (uint)(N_dim >> 4);
  uint tk_total = (uint)(K_dim >> 4);
  uint tk0 = (tk_total * pid) / (uint)P;
  uint tk1 = (tk_total * (pid + 1u)) / (uint)P;
  uint q = lane & 3u;
  uint c_hi = q >> 1;
  uint c_lo_base = (q & 1u) * 4u;

  float4 acc = (float4)(0.0f);
  float xsum = 0.0f;
  for (uint tk = tk0; tk < tk1; ++tk) {
    __global const uint *tp = trellis + ((size_t)(tk * tn_total + tile_n) * 48u);
    __global const half *xp = x_had + (tk << 4);
    float xv[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) { xv[r] = (float)xp[r]; xsum += xv[r]; }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint ci = 0; ci < 4; ++ci) {
      uint c_lo = c_lo_base + ci;
      float s = 0.0f;
      #pragma unroll
      for (uint pair = 0; pair < 2; ++pair) {
        uint w = (c_lo * 2u + pair) * 3u;
        uint w0 = tp[w], w1 = tp[w + 1u], w2 = tp[w + 2u];
        uint rb0 = pair * 4u, rb1 = pair * 4u + 2u;
        if (c_hi == 0) {
          uint wp = tp[(w == 0u) ? 47u : (w - 1u)];
          s += xv[rb0]     * cb_mul1_raw(((wp << 6)  | (w0 >> 26)) & 0xFFFFu);
          s += xv[rb0 + 1] * cb_mul1_raw(((wp << 12) | (w0 >> 20)) & 0xFFFFu);
          s += xv[rb0 + 8] * cb_mul1_raw((w0 >> 14) & 0xFFFFu);
          s += xv[rb0 + 9] * cb_mul1_raw((w0 >> 8)  & 0xFFFFu);
          s += xv[rb1]     * cb_mul1_raw((w1 >> 10) & 0xFFFFu);
          s += xv[rb1 + 1] * cb_mul1_raw((w1 >> 4)  & 0xFFFFu);
          s += xv[rb1 + 8] * cb_mul1_raw(((w1 << 2)  | (w2 >> 30)) & 0xFFFFu);
          s += xv[rb1 + 9] * cb_mul1_raw(((w1 << 8)  | (w2 >> 24)) & 0xFFFFu);
        } else {
          s += xv[rb0]     * cb_mul1_raw((w0 >> 2)  & 0xFFFFu);
          s += xv[rb0 + 1] * cb_mul1_raw(((w0 << 4)  | (w1 >> 28)) & 0xFFFFu);
          s += xv[rb0 + 8] * cb_mul1_raw(((w0 << 10) | (w1 >> 22)) & 0xFFFFu);
          s += xv[rb0 + 9] * cb_mul1_raw((w1 >> 16) & 0xFFFFu);
          s += xv[rb1]     * cb_mul1_raw(((w1 << 14) | (w2 >> 18)) & 0xFFFFu);
          s += xv[rb1 + 1] * cb_mul1_raw((w2 >> 12) & 0xFFFFu);
          s += xv[rb1 + 8] * cb_mul1_raw((w2 >> 6)  & 0xFFFFu);
          s += xv[rb1 + 9] * cb_mul1_raw(w2 & 0xFFFFu);
        }
      }
      if (ci == 0) a0 = s; else if (ci == 1) a1 = s; else if (ci == 2) a2 = s; else a3 = s;
    }
    acc += (float4)(a0, a1, a2, a3);
  }
  acc = acc * MUL1_C1 + (float4)(xsum * MUL1_C2);
  vstore4(acc, 0, partial + (size_t)pid * (size_t)N_dim + blk * 128u + lane * 4u);
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void exl3_reduce_fwht(
    __global const float *partial, __global const half *svh,
    __global float *y_out, int N_dim, int P)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint obase = blk * 128u + lane * 4u;
  float4 acc = (float4)(0.0f);
  for (int p = 0; p < P; ++p) acc += vload4(0, partial + (size_t)p * (size_t)N_dim + obase);
  float4 out = fwht128_sg32(acc, lane) * INV_H;
  float4 sv = convert_float4(vload4(0, svh + obase));
  vstore4(out * sv, 0, y_out + obase);
}

// ============================================================================
// 2. Batched Hot-Expert K=4 MoE Kernels on B70 (all hot experts in 1 batch!)
//    hot_ptrs[j] = 64-bit VA of expert j's contiguous 2,476,812-byte blob in VRAM
//    hot_ws[j]   = fp32 routing weight for expert j
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_had_gu(
    __global const half *x_in, __global const ulong *hot_ptrs,
    __global half *xh_gu) // [n_hot, 2, 2560]
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint is_up = get_group_id(1);
  uint j     = get_group_id(2);
  __global const uchar *blob = (__global const uchar *)hot_ptrs[j];
  __global const half *suh = (__global const half *)(blob + (is_up ? O_USUH : O_GSUH));
  uint base = blk * 128u + lane * 4u;
  half4 xh = vload4(0, x_in + base);
  half4 sh = vload4(0, suh + base);
  float4 v = fwht128_sg32(convert_float4(xh * sh), lane) * R_SCALE;
  vstore4(convert_half4(v), 0, xh_gu + (j * 2u + is_up) * H_DIM + base);
}

// Grid: (5, 2, n_hot * 16) -> 16 K-splits of 10 tiles each (160 tiles total!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_gu_splitk(
    __global const half *xh_gu, __global const ulong *hot_ptrs,
    __global float *part_gu) // [n_hot, 2, 16, 640]
{
  uint lane  = get_local_id(0);
  uint blk   = get_group_id(0);
  uint is_up = get_group_id(1);
  uint z     = get_group_id(2);
  uint j     = z >> 4;
  uint pid   = z & 15u;
  __global const uchar *blob = (__global const uchar *)hot_ptrs[j];
  __global const uint *trellis = (__global const uint *)(blob + (is_up ? O_UTR : O_GTR));
  __global const half *xh = xh_gu + (j * 2u + is_up) * H_DIM;

  uint tile_n = blk * 8u + (lane >> 2);
  uint q = lane & 3u;
  uint c_hi = q >> 1;
  uint c_lo_base = (q & 1u) * 4u;
  uint tk0 = pid * 10u;
  uint tk1 = tk0 + 10u;

  float4 acc = (float4)(0.0f);
  float xsum = 0.0f;
  for (uint tk = tk0; tk < tk1; ++tk) {
    __global const uint *tp = trellis + ((size_t)(tk * 40u + tile_n) << 5);
    __global const half *xp = xh + (tk << 4);
    float xv[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) { xv[r] = (float)xp[r]; xsum += xv[r]; }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint ci = 0; ci < 4; ++ci) {
      uint wbase = (c_lo_base + ci) * 4u;
      float s = 0.0f;
      #pragma unroll
      for (uint tm = 0; tm < 4; ++tm) {
        uint wi = wbase + tm;
        uint cur = tp[wi];
        uint rb = tm * 2u;
        float x0 = xv[rb], x1 = xv[rb + 1], x8 = xv[rb + 8], x9 = xv[rb + 9];
        if (c_hi == 0) {
          uint prv = tp[(wi - 1u) & 31u];
          s += x0 * cb_mul1_raw(((prv << 4)  | (cur >> 28)) & 0xFFFFu);
          s += x1 * cb_mul1_raw(((prv << 8)  | (cur >> 24)) & 0xFFFFu);
          s += x8 * cb_mul1_raw(((prv << 12) | (cur >> 20)) & 0xFFFFu);
          s += x9 * cb_mul1_raw((cur >> 16) & 0xFFFFu);
        } else {
          s += x0 * cb_mul1_raw((cur >> 12) & 0xFFFFu);
          s += x1 * cb_mul1_raw((cur >> 8)  & 0xFFFFu);
          s += x8 * cb_mul1_raw((cur >> 4)  & 0xFFFFu);
          s += x9 * cb_mul1_raw(cur & 0xFFFFu);
        }
      }
      if (ci == 0) a0 = s; else if (ci == 1) a1 = s; else if (ci == 2) a2 = s; else a3 = s;
    }
    acc += (float4)(a0, a1, a2, a3);
  }
  acc = acc * MUL1_C1 + (float4)(xsum * MUL1_C2);
  size_t obase = ((size_t)(j * 2u + is_up) * 16ul + (size_t)pid) * FF_DIM + blk * 128u + lane * 4u;
  vstore4(acc, 0, part_gu + obase);
}

// Grid: (5, n_hot, 1) -> reduce 16 splits, FWHT128*svh, SiLU(g)*u, fp16, had_in(down_suh)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_swiglu_hadd(
    __global const float *part_gu, __global const ulong *hot_ptrs,
    __global half *xh_d) // [n_hot, 640]
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint j    = get_group_id(1);
  __global const uchar *blob = (__global const uchar *)hot_ptrs[j];
  uint obase = blk * 128u + lane * 4u;
  float4 ga = (float4)(0.0f), ua = (float4)(0.0f);
  for (uint p = 0; p < 16u; ++p) {
    ga += vload4(0, part_gu + ((size_t)(j * 2u + 0u) * 16ul + p) * FF_DIM + obase);
    ua += vload4(0, part_gu + ((size_t)(j * 2u + 1u) * 16ul + p) * FF_DIM + obase);
  }
  float4 g = fwht128_sg32(ga, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_GSVH + obase * 2u)));
  float4 u = fwht128_sg32(ua, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_USVH + obase * 2u)));
  half4 z = convert_half4((g / ((float4)(1.0f) + exp(-g))) * u);
  half4 dsuh = vload4(0, (__global const half *)(blob + O_DSUH + obase * 2u));
  float4 dh = fwht128_sg32(convert_float4(z * dsuh), lane) * R_SCALE;
  vstore4(convert_half4(dh), 0, xh_d + j * FF_DIM + obase);
}

// Grid: (20, n_hot * 8, 1) -> 8 K-splits of 5 tiles each (40 tiles total!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_down_splitk(
    __global const half *xh_d, __global const ulong *hot_ptrs,
    __global float *part_d) // [n_hot, 8, 2560]
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint y    = get_group_id(1);
  uint j    = y >> 3;
  uint pid  = y & 7u;
  __global const uchar *blob = (__global const uchar *)hot_ptrs[j];
  __global const uint *trellis = (__global const uint *)(blob + O_DTR);
  __global const half *xh = xh_d + j * FF_DIM;

  uint tile_n = blk * 8u + (lane >> 2);
  uint q = lane & 3u;
  uint c_hi = q >> 1;
  uint c_lo_base = (q & 1u) * 4u;
  uint tk0 = pid * 5u;
  uint tk1 = tk0 + 5u;

  float4 acc = (float4)(0.0f);
  float xsum = 0.0f;
  for (uint tk = tk0; tk < tk1; ++tk) {
    __global const uint *tp = trellis + ((size_t)(tk * 160u + tile_n) << 5);
    __global const half *xp = xh + (tk << 4);
    float xv[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) { xv[r] = (float)xp[r]; xsum += xv[r]; }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll
    for (uint ci = 0; ci < 4; ++ci) {
      uint wbase = (c_lo_base + ci) * 4u;
      float s = 0.0f;
      #pragma unroll
      for (uint tm = 0; tm < 4; ++tm) {
        uint wi = wbase + tm;
        uint cur = tp[wi];
        uint rb = tm * 2u;
        float x0 = xv[rb], x1 = xv[rb + 1], x8 = xv[rb + 8], x9 = xv[rb + 9];
        if (c_hi == 0) {
          uint prv = tp[(wi - 1u) & 31u];
          s += x0 * cb_mul1_raw(((prv << 4)  | (cur >> 28)) & 0xFFFFu);
          s += x1 * cb_mul1_raw(((prv << 8)  | (cur >> 24)) & 0xFFFFu);
          s += x8 * cb_mul1_raw(((prv << 12) | (cur >> 20)) & 0xFFFFu);
          s += x9 * cb_mul1_raw((cur >> 16) & 0xFFFFu);
        } else {
          s += x0 * cb_mul1_raw((cur >> 12) & 0xFFFFu);
          s += x1 * cb_mul1_raw((cur >> 8)  & 0xFFFFu);
          s += x8 * cb_mul1_raw((cur >> 4)  & 0xFFFFu);
          s += x9 * cb_mul1_raw(cur & 0xFFFFu);
        }
      }
      if (ci == 0) a0 = s; else if (ci == 1) a1 = s; else if (ci == 2) a2 = s; else a3 = s;
    }
    acc += (float4)(a0, a1, a2, a3);
  }
  acc = acc * MUL1_C1 + (float4)(xsum * MUL1_C2);
  size_t obase = ((size_t)j * 8ul + (size_t)pid) * H_DIM + blk * 128u + lane * 4u;
  vstore4(acc, 0, part_d + obase);
}

// Grid: (20, 1, 1) -> reduce down partials + weighted sum + add shared expert (+ optional cold y)!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_down_combine(
    __global const float *part_d, __global const ulong *hot_ptrs, __global const float *hot_ws,
    __global const float *y_shared, __global const float *y_cold,
    __global float *y_out, int n_hot, float shared_gate)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint obase = blk * 128u + lane * 4u;
  float4 total = vload4(0, y_shared + obase) * shared_gate;
  if (y_cold != 0) total += vload4(0, y_cold + obase);
  for (int j = 0; j < n_hot; ++j) {
    __global const uchar *blob = (__global const uchar *)hot_ptrs[j];
    float4 acc = (float4)(0.0f);
    for (uint p = 0; p < 8u; ++p) acc += vload4(0, part_d + ((size_t)j * 8ul + p) * H_DIM + obase);
    float4 y = fwht128_sg32(acc, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
    total += y * hot_ws[j];
  }
  vstore4(total, 0, y_out + obase);
}

// ============================================================================
// 3. Shared Expert SwiGLU + Down HadIn (for K=6 shared expert)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void shared_swiglu_hadd(
    __global const float *g_in, __global const float *u_in,
    __global const half *d_suh, __global half *xh_d)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint obase = blk * 128u + lane * 4u;
  float4 g = vload4(0, g_in + obase);
  float4 u = vload4(0, u_in + obase);
  half4 z = convert_half4((g / ((float4)(1.0f) + exp(-g))) * u);
  half4 sh = vload4(0, d_suh + obase);
  float4 dh = fwht128_sg32(convert_float4(z * sh), lane) * R_SCALE;
  vstore4(convert_half4(dh), 0, xh_d + obase);
}

// ============================================================================
// 4. F16 Matrix-Vector Product: y[M] = W[M, K] @ x[K] (fp32 accumulate, 1 subgroup per row)
//    Grid: (M, 1, 1), local: (32, 1, 1)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemv_f32in(
    __global const half *W, __global const float *x, __global float *y, int K_dim, float scale)
{
  uint lane = get_local_id(0);
  uint row  = get_group_id(0);
  __global const half *wp = W + (size_t)row * (size_t)K_dim;
  float acc0 = 0.0f, acc1 = 0.0f;
  int i = (int)lane * 4;
  for (; i + 128 < K_dim; i += 256) {
    float4 w0 = convert_float4(vload4(0, wp + i));
    float4 x0 = vload4(0, x + i);
    float4 w1 = convert_float4(vload4(0, wp + i + 128));
    float4 x1 = vload4(0, x + i + 128);
    acc0 += dot(w0, x0);
    acc1 += dot(w1, x1);
  }
  if (i < K_dim) {
    acc0 += dot(convert_float4(vload4(0, wp + i)), vload4(0, x + i));
  }
  float acc = sg32_sum(acc0 + acc1);
  if (lane == 0) y[row] = acc * scale;
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemv_f16in(
    __global const half *W, __global const half *x, __global float *y, int K_dim, float scale)
{
  uint lane = get_local_id(0);
  uint row  = get_group_id(0);
  __global const half *wp = W + (size_t)row * (size_t)K_dim;
  float acc0 = 0.0f, acc1 = 0.0f;
  int i = (int)lane * 4;
  for (; i + 128 < K_dim; i += 256) {
    float4 w0 = convert_float4(vload4(0, wp + i));
    float4 x0 = convert_float4(vload4(0, x + i));
    float4 w1 = convert_float4(vload4(0, wp + i + 128));
    float4 x1 = convert_float4(vload4(0, x + i + 128));
    acc0 += dot(w0, x0);
    acc1 += dot(w1, x1);
  }
  if (i < K_dim) {
    acc0 += dot(convert_float4(vload4(0, wp + i)), convert_float4(vload4(0, x + i)));
  }
  float acc = sg32_sum(acc0 + acc1);
  if (lane == 0) y[row] = acc * scale;
}

// ============================================================================
// 5. GatedResidual Hyper-Connections (mix + apply)
// ============================================================================
// 5a: Per-stream RMSNorm (1 + w) on streams[4, 2560] -> normed[10240] fp32
// Grid: (4, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_rmsnorm(
    __global const float *streams, __global const half *hc_norm_w, __global float *normed)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  __global const float *sp = streams + h * H_DIM;
  __global const half  *wp = hc_norm_w + h * H_DIM;
  __global float *op = normed + h * H_DIM;
  float ss = 0.0f;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    ss += dot(v, v);
  }
  ss = sg32_sum(ss);
  float rstd = rsqrt(ss * (1.0f / 2560.0f) + 1e-6f);
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 v = vload4(0, sp + i);
    float4 w = convert_float4(vload4(0, wp + i)) + (float4)(1.0f);
    vstore4(v * rstd * w, 0, op + i);
  }
}

// 5b: SiLU in-place on [320], and 2*sigmoid on post[4]
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_silu_post(__global float *t320, __global float *post4, int has_post) {
  uint i = get_global_id(0);
  if (i < HC_R) {
    float v = t320[i];
    t320[i] = v / (1.0f + exp(-v));
  }
  if (has_post && i < HC_M) {
    post4[i] = 2.0f / (1.0f + exp(-post4[i]));
  }
}

// 5c: Fused up_proj [10240, 320] @ t[320] -> sigmoid * normed -> mean over 4 streams -> mixed[2560] fp16!
// Grid: (2560/32 = 80, 1, 1), local: (32, 1, 1) -> 1 thread per hidden col d!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_mix(
    __global const half *up_w, __global const float *t320,
    __global const float *normed, __global half *mixed_out)
{
  uint d = get_global_id(0);
  if (d >= H_DIM) return;
  float sum = 0.0f;
  for (uint h = 0; h < HC_M; ++h) {
    uint row = h * H_DIM + d;
    __global const half *wp = up_w + (size_t)row * HC_R;
    float acc = 0.0f;
    for (uint r = 0; r < HC_R; r += 4u) {
      float4 wv = convert_float4(vload4(0, wp + r));
      float4 tv = vload4(0, t320 + r);
      acc += dot(wv, tv);
    }
    float g = 1.0f / (1.0f + exp(-acc));
    sum += g * normed[row];
  }
  mixed_out[d] = (half)(sum * 0.25f);
}

// 5d: Apply residual: streams[h, d] += post[h] * y[d]
// Grid: (2560/32 = 80, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_apply(__global float *streams, __global const float *y, __global const float *post4) {
  uint d = get_global_id(0);
  if (d >= H_DIM) return;
  float yv = y[d];
  for (uint h = 0; h < HC_M; ++h) {
    streams[h * H_DIM + d] += post4[h] * yv;
  }
}

// ============================================================================
// 6. GatedDeltaNet (GDN) Decode Step Kernels (36 layers)
// ============================================================================
// 6a: Causal conv1d (k=4, C=10240) + SiLU + update conv_state[3, 10240]
// conv_w is BF16[10240, 4], conv_state is float[3, 10240] (oldest at 0, newest at 2)
// Grid: (10240/32 = 320, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_conv_silu(
    __global const float *qkv_in,
    __global float *conv_state,        // [3, 10240]
    __global const ushort *conv_w_bf16,// [10240, 4]
    __global float *qkv_out)           // [10240]
{
  uint c = get_global_id(0);
  if (c >= 10240u) return;
  float s0 = conv_state[0 * 10240u + c];
  float s1 = conv_state[1 * 10240u + c];
  float s2 = conv_state[2 * 10240u + c];
  float s3 = qkv_in[c];
  __global const ushort *w = conv_w_bf16 + c * 4u;
  float y = s0 * bf16_to_f32(w[0]) + s1 * bf16_to_f32(w[1]) + s2 * bf16_to_f32(w[2]) + s3 * bf16_to_f32(w[3]);
  // SiLU!
  y = y / (1.0f + exp(-y));
  conv_state[0 * 10240u + c] = s1;
  conv_state[1 * 10240u + c] = s2;
  conv_state[2 * 10240u + c] = s3;
  qkv_out[c] = y;
}

// 6b: GDN delta rule step + GatedRMSNorm (sigmoid) for all 48 V-heads!
// State S[48, 128, 128] fp32 (index: vh*16384 + k*128 + v)
// Grid: (48, 1, 1) workgroups of 32 threads! Each lane l owns 4 V-columns: [4*l .. 4*l+3] of head vh!
// Wait: 128 V-cols / 32 lanes = 4 V-cols per lane! So we can do L2-norm of Q & K in subgroup registers,
// update all 128x4 state entries, compute output[4], then GatedRMSNorm across the 32 lanes in ONE SINGLE KERNEL!!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gdn_delta_norm_step(
    __global const float *qkv,         // [10240] = Q[16,128] | K[16,128] | V[48,128]
    __global const float *z_in,        // [48, 128]
    __global const float *b_in,        // [48]
    __global const float *a_in,        // [48]
    __global const ushort *dt_bias,    // BF16[48]
    __global const ushort *a_log,      // BF16[48]
    __global const ushort *norm_w,     // BF16[128]
    __global float *S_all,             // [48, 128, 128]
    __global half *out_fp16)           // [48, 128] fp16 -> feeds out_proj!
{
  uint lane = get_local_id(0);
  uint vh   = get_group_id(0);
  uint kh   = vh / 3u;

  // 1. Load & L2-normalize Q[kh, 128] and K[kh, 128] across 32 lanes (4 elems per lane)
  __global const float *qp = qkv + kh * 128u;
  __global const float *kp = qkv + 2048u + kh * 128u;
  float4 qv = vload4(0, qp + lane * 4u);
  float4 kv = vload4(0, kp + lane * 4u);
  float sumq = sg32_sum(dot(qv, qv));
  float sumk = sg32_sum(dot(kv, kv));
  qv *= rsqrt(sumq + 1e-6f);
  kv *= rsqrt(sumk + 1e-6f);

  // 2. Compute scalar decay g_h and beta_h for head vh
  float bv = b_in[vh];
  float beta_h = 1.0f / (1.0f + exp(-bv));
  float av = a_in[vh] + bf16_to_f32(dt_bias[vh]);
  float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
  float g_h = exp(-sp * exp(bf16_to_f32(a_log[vh])));

  // 3. First pass over k=0..127: compute pred[4] = sum_k k[k] * S[vh, k, 4*lane..4*lane+3]
  __global float *Sp = S_all + (size_t)vh * 16384u;
  float4 pred = (float4)(0.0f);
  for (uint src_lane = 0; src_lane < 32u; ++src_lane) {
    float k0 = intel_sub_group_shuffle(kv.x, src_lane);
    float k1 = intel_sub_group_shuffle(kv.y, src_lane);
    float k2 = intel_sub_group_shuffle(kv.z, src_lane);
    float k3 = intel_sub_group_shuffle(kv.w, src_lane);
    uint kbase = src_lane * 4u;
    pred += k0 * vload4(0, Sp + (kbase + 0u) * 128u + lane * 4u);
    pred += k1 * vload4(0, Sp + (kbase + 1u) * 128u + lane * 4u);
    pred += k2 * vload4(0, Sp + (kbase + 2u) * 128u + lane * 4u);
    pred += k3 * vload4(0, Sp + (kbase + 3u) * 128u + lane * 4u);
  }
  float4 vv = vload4(0, qkv + 4096u + vh * 128u + lane * 4u);
  float4 v_delta = (vv - pred * g_h) * beta_h;

  // 4. Second pass: update S and accumulate out = sum_k q[k] * S_new (register-frugal: 0 spill in 128 GRF!)
  float4 outv = (float4)(0.0f);
  for (uint src_lane = 0; src_lane < 32u; ++src_lane) {
    uint kbase = src_lane * 4u;
    float k0 = intel_sub_group_shuffle(kv.x, src_lane);
    float q0 = intel_sub_group_shuffle(qv.x, src_lane);
    float4 s = vload4(0, Sp + (kbase + 0u) * 128u + lane * 4u) * g_h + k0 * v_delta;
    vstore4(s, 0, Sp + (kbase + 0u) * 128u + lane * 4u);
    outv += q0 * s;

    float k1 = intel_sub_group_shuffle(kv.y, src_lane);
    float q1 = intel_sub_group_shuffle(qv.y, src_lane);
    s = vload4(0, Sp + (kbase + 1u) * 128u + lane * 4u) * g_h + k1 * v_delta;
    vstore4(s, 0, Sp + (kbase + 1u) * 128u + lane * 4u);
    outv += q1 * s;

    float k2 = intel_sub_group_shuffle(kv.z, src_lane);
    float q2 = intel_sub_group_shuffle(qv.z, src_lane);
    s = vload4(0, Sp + (kbase + 2u) * 128u + lane * 4u) * g_h + k2 * v_delta;
    vstore4(s, 0, Sp + (kbase + 2u) * 128u + lane * 4u);
    outv += q2 * s;

    float k3 = intel_sub_group_shuffle(kv.w, src_lane);
    float q3 = intel_sub_group_shuffle(qv.w, src_lane);
    s = vload4(0, Sp + (kbase + 3u) * 128u + lane * 4u) * g_h + k3 * v_delta;
    vstore4(s, 0, Sp + (kbase + 3u) * 128u + lane * 4u);
    outv += q3 * s;
  }
  outv *= 0.08838834764831845f; // 1 / sqrt(128)

  // 5. GatedRMSNorm (constant_bias=0.0, sigmoid gate!)
  float ss = sg32_sum(dot(outv, outv));
  float rstd = rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
  float4 nw = (float4)(
    bf16_to_f32(norm_w[lane * 4u + 0u]), bf16_to_f32(norm_w[lane * 4u + 1u]),
    bf16_to_f32(norm_w[lane * 4u + 2u]), bf16_to_f32(norm_w[lane * 4u + 3u]));
  float4 zv = vload4(0, z_in + vh * 128u + lane * 4u);
  float4 sg = (float4)(1.0f) / ((float4)(1.0f) + exp(-zv));
  float4 res = outv * rstd * nw * sg;
  vstore4(convert_half4(res), 0, out_fp16 + vh * 128u + lane * 4u);
}

// ============================================================================
// 7. Full Attention (QSA) Decode Step Kernels (12 layers: 24Q / 2KV, head_dim=256, rotary=64)
// ============================================================================
// 7a: Deinterleave QG[24, 512] -> Q[24, 256] (RMSNorm 1+w + NEOX partial RoPE 64) + G[24, 256]
//     AND RMSNorm 1+w + RoPE K[2, 256], store K[2,256] & V[2,256] into KV cache at pos!
// Grid: (26, 1, 1), local: (32, 1, 1): grp 0..23 = Q heads, grp 24..25 = KV heads!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_norm_rope_kv(
    __global const float *qg_in,       // [24, 512]
    __global const float *k_in,        // [2, 256]
    __global const float *v_in,        // [2, 256]
    __global const ushort *q_norm_w,   // BF16[256]
    __global const ushort *k_norm_w,   // BF16[256]
    __global float *q_out,             // [24, 256]
    __global float *g_out,             // [24, 256]
    __global half *k_cache,            // [max_seq, 2, 256]
    __global half *v_cache,            // [max_seq, 2, 256]
    int pos)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  int is_q = (grp < 24u);
  uint h = is_q ? grp : (grp - 24u);
  __global const float *src = is_q ? (qg_in + h * 512u) : (k_in + h * 256u);
  __global const ushort *nw = is_q ? q_norm_w : k_norm_w;

  // Each lane handles 8 dims: lane + 32*m for m=0..7 (NEOX pair (i, i+32) is lane and lane+32 -> m=0 and m=1 in SAME lane!!)
  float v[8];
  float ss = 0.0f;
  #pragma unroll
  for (uint m = 0; m < 8u; ++m) {
    uint idx = m * 32u + lane;
    v[m] = src[idx];
    ss += v[m] * v[m];
  }
  ss = sg32_sum(ss);
  float rstd = rsqrt(ss * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint m = 0; m < 8u; ++m) {
    uint idx = m * 32u + lane;
    v[m] = v[m] * rstd * (1.0f + bf16_to_f32(nw[idx]));
  }
  // Partial NEOX RoPE on dims 0..63: pair is (m=0 -> idx=lane, m=1 -> idx=lane+32)!
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;

  if (is_q) {
    __global const float *gp = qg_in + h * 512u + 256u;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
      uint idx = m * 32u + lane;
      q_out[h * 256u + idx] = v[m];
      g_out[h * 256u + idx] = gp[idx];
    }
  } else {
    size_t kv_off = ((size_t)pos * 2ul + (size_t)h) * 256ul;
    __global const float *vp = v_in + h * 256u;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
      uint idx = m * 32u + lane;
      k_cache[kv_off + idx] = (half)v[m];
      v_cache[kv_off + idx] = (half)vp[idx];
    }
  }
}

// 7b: Exact Causal GQA Decode Attention + Sigmoid Output Gate!
// Grid: (24, 1, 1) workgroups of 32 threads (1 subgroup per Q head!).
// Online softmax over t = 0..seq_len-1; each lane holds 8 elements of Q and O!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_decode_attn(
    __global const float *q_in,        // [24, 256]
    __global const float *g_in,        // [24, 256]
    __global const half *k_cache,      // [max_seq, 2, 256]
    __global const half *v_cache,      // [max_seq, 2, 256]
    __global half *o_fp16,             // [24, 256] -> feeds o_proj!
    int seq_len)
{
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint kvh  = qh / 12u; // 24 Q heads / 2 KV heads = 12
  float q[8], acc[8];
  #pragma unroll
  for (uint m = 0; m < 8u; ++m) {
    q[m] = q_in[qh * 256u + m * 32u + lane] * 0.0625f; // sm_scale = 1/sqrt(256) = 1/16
    acc[m] = 0.0f;
  }
  float m_max = -1e30f;
  float l_sum = 0.0f;
  for (int t = 0; t < seq_len; ++t) {
    size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 256ul;
    float d = 0.0f;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) d += q[m] * (float)k_cache[kv_off + m * 32u + lane];
    float score = sg32_sum(d);
    float new_max = fmax(m_max, score);
    float alpha = exp(m_max - new_max);
    float p = exp(score - new_max);
    l_sum = l_sum * alpha + p;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
      acc[m] = acc[m] * alpha + p * (float)v_cache[kv_off + m * 32u + lane];
    }
    m_max = new_max;
  }
  float inv_l = 1.0f / l_sum;
  #pragma unroll
  for (uint m = 0; m < 8u; ++m) {
    uint idx = m * 32u + lane;
    float gv = g_in[qh * 256u + idx];
    float gate = 1.0f / (1.0f + exp(-gv));
    o_fp16[qh * 256u + idx] = (half)(acc[m] * inv_l * gate);
  }
}

// ============================================================================
// 8. Argmax over LM Head Logits (248320 floats -> top-1 id + top-1 val in 2 stages!)
// ============================================================================
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void argmax_stage1(
    __global const float *logits, __global float *blk_val, __global int *blk_idx, int vocab)
{
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  uint stride = get_global_size(0);
  float best_v = -1e30f;
  int   best_i = 0;
  for (uint i = get_global_id(0); i < (uint)vocab; i += stride) {
    float v = logits[i];
    if (v > best_v) { best_v = v; best_i = (int)i; }
  }
  #pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1) {
    float ov = intel_sub_group_shuffle_xor(best_v, off);
    int   oi = intel_sub_group_shuffle_xor(best_i, off);
    if (ov > best_v) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) { blk_val[grp] = best_v; blk_idx[grp] = best_i; }
}

__attribute__((intel_reqd_sub_group_size(32)))
__kernel void argmax_stage2(
    __global const float *blk_val, __global const int *blk_idx, __global int *out_id, int n_blk)
{
  uint lane = get_local_id(0);
  float best_v = -1e30f;
  int   best_i = 0;
  for (uint i = lane; i < (uint)n_blk; i += 32u) {
    float v = blk_val[i];
    if (v > best_v) { best_v = v; best_i = blk_idx[i]; }
  }
  #pragma unroll
  for (uint off = 16u; off > 0u; off >>= 1) {
    float ov = intel_sub_group_shuffle_xor(best_v, off);
    int   oi = intel_sub_group_shuffle_xor(best_i, off);
    if (ov > best_v) { best_v = ov; best_i = oi; }
  }
  if (lane == 0) out_id[0] = best_i;
}

// ============================================================================
// 9. Lever-1 Pre-Recorded Batch & Fast SRAM D2H/H2D Helpers (zero BAR2!)
// ============================================================================
// 9a: Read cur_pos (i32 at +0) and emb_bf16[2560] (at +64) from SRAM_VA_1 -> streams[4,2560] + pos_out[0]!
// Grid: (80, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void init_streams_from_sram(
    __global const uchar *sram_in, __global float *streams, __global int *pos_out)
{
  uint d = get_global_id(0);
  if (d == 0u) pos_out[0] = ((__global const int *)sram_in)[0];
  if (d < H_DIM) {
    float v = bf16_to_f32(((__global const ushort *)(sram_in + 64u))[d]);
    streams[0u * H_DIM + d] = v;
    streams[1u * H_DIM + d] = v;
    streams[2u * H_DIM + d] = v;
    streams[3u * H_DIM + d] = v;
  }
}

// 9b: Pack Batch A outputs into SRAM_VA_0 for 700 MB/s CQ-triggered D2H bulk IN:
//   [0..2047]: router_out[512] f32 | [2048..2051]: sh_gate[0] f32 | [2112..7231]: x_sub[2560] f16
// Grid: (80, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void pack_batchA_d2h(
    __global const float *router_out, __global const float *sh_gate,
    __global const half *x_sub, __global uchar *sram_d2h)
{
  uint d = get_global_id(0);
  if (d < 512u) ((__global float *)sram_d2h)[d] = router_out[d];
  if (d == 0u)  ((__global float *)(sram_d2h + 2048u))[0] = sh_gate[0];
  if (d < H_DIM) ((__global half *)(sram_d2h + 2112u))[d] = x_sub[d];
}

// 9c: Dynamic-pos QSA norm+rope+kv (reads pos from pos_ptr[0] so QSA Batch A is 100% static/pre-recordable!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_norm_rope_kv_dyn(
    __global const float *qg_in, __global const float *k_in, __global const float *v_in,
    __global const ushort *q_norm_w, __global const ushort *k_norm_w,
    __global float *q_out, __global float *g_out,
    __global half *k_cache, __global half *v_cache,
    __global const int *pos_ptr)
{
  int pos = pos_ptr[0];
  uint lane = get_local_id(0);
  uint grp  = get_group_id(0);
  int is_q = (grp < 24u);
  uint h = is_q ? grp : (grp - 24u);
  __global const float *src = is_q ? (qg_in + h * 512u) : (k_in + h * 256u);
  __global const ushort *nw = is_q ? q_norm_w : k_norm_w;
  float v[8];
  float ss = 0.0f;
  #pragma unroll
  for (uint m = 0; m < 8u; ++m) {
    uint idx = m * 32u + lane;
    v[m] = src[idx];
    ss += v[m] * v[m];
  }
  ss = sg32_sum(ss);
  float rstd = rsqrt(ss * (1.0f / 256.0f) + 1e-6f);
  #pragma unroll
  for (uint m = 0; m < 8u; ++m) {
    uint idx = m * 32u + lane;
    v[m] = v[m] * rstd * (1.0f + bf16_to_f32(nw[idx]));
  }
  float inv_freq = pow(10000000.0f, -((float)(2u * lane) / 64.0f));
  float ang = (float)pos * inv_freq;
  float ca = cos(ang), sa = sin(ang);
  float r0 = v[0] * ca - v[1] * sa;
  float r1 = v[1] * ca + v[0] * sa;
  v[0] = r0; v[1] = r1;
  if (is_q) {
    __global const float *gp = qg_in + h * 512u + 256u;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
      uint idx = m * 32u + lane;
      q_out[h * 256u + idx] = v[m];
      g_out[h * 256u + idx] = gp[idx];
    }
  } else {
    size_t kv_off = ((size_t)pos * 2ul + (size_t)h) * 256ul;
    __global const float *vp = v_in + h * 256u;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
      uint idx = m * 32u + lane;
      k_cache[kv_off + idx] = (half)v[m];
      v_cache[kv_off + idx] = (half)vp[idx];
    }
  }
}

// 9d: Dynamic-seq_len QSA decode attn (reads seq_len = pos_ptr[0] + 1!)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void qsa_decode_attn_dyn(
    __global const float *q_in, __global const float *g_in,
    __global const half *k_cache, __global const half *v_cache,
    __global half *o_fp16, __global const int *pos_ptr)
{
  int seq_len = pos_ptr[0] + 1;
  uint lane = get_local_id(0);
  uint qh   = get_group_id(0);
  uint kvh  = qh / 12u;
  float q[8], acc[8];
  #pragma unroll
  for (uint m = 0; m < 8u; ++m) {
    q[m] = q_in[qh * 256u + m * 32u + lane] * 0.0625f;
    acc[m] = 0.0f;
  }
  float m_max = -1e30f;
  float l_sum = 0.0f;
  for (int t = 0; t < seq_len; ++t) {
    size_t kv_off = ((size_t)t * 2ul + (size_t)kvh) * 256ul;
    float d = 0.0f;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) d += q[m] * (float)k_cache[kv_off + m * 32u + lane];
    float score = sg32_sum(d);
    float new_max = fmax(m_max, score);
    float alpha = exp(m_max - new_max);
    float p = exp(score - new_max);
    l_sum = l_sum * alpha + p;
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) acc[m] = acc[m] * alpha + p * (float)v_cache[kv_off + m * 32u + lane];
    m_max = new_max;
  }
  float inv_l = 1.0f / l_sum;
  #pragma unroll
  for (uint m = 0; m < 8u; ++m) {
    uint idx = m * 32u + lane;
    float gv = g_in[qh * 256u + idx];
    float gate = 1.0f / (1.0f + exp(-gv));
    o_fp16[qh * 256u + idx] = (half)(acc[m] * inv_l * gate);
  }
}

// 9e: Dynamic MoE down combine reading [n_hot, has_cold, shared_gate] at sram_cold+0 and y_cold[2560] at sram_cold+64!
// Grid: (20, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_down_combine_dyn(
    __global const float *part_d, __global const ulong *hot_ptrs, __global const float *hot_ws,
    __global const float *y_shared, __global const uchar *sram_cold,
    __global float *y_out)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint obase = blk * 128u + lane * 4u;
  int n_hot         = ((__global const int *)sram_cold)[0];
  int has_cold      = ((__global const int *)sram_cold)[1];
  float shared_gate = ((__global const float *)sram_cold)[2];
  float4 total = vload4(0, y_shared + obase) * shared_gate;
  if (has_cold) {
    __global const float *y_cold = (__global const float *)(sram_cold + 64u);
    total += vload4(0, y_cold + obase);
  }
  for (int j = 0; j < n_hot; ++j) {
    __global const uchar *blob = (__global const uchar *)hot_ptrs[j];
    float4 acc = (float4)(0.0f);
    for (uint p = 0; p < 8u; ++p) acc += vload4(0, part_d + ((size_t)j * 8ul + p) * H_DIM + obase);
    float4 y = fwht128_sg32(acc, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
    total += y * hot_ws[j];
  }
  vstore4(total, 0, y_out + obase);
}

// ============================================================================
// 10. Lever-3/5: PLE on B70 + On-GPU Top-10 Router for Whole-Resident Layers!
// ============================================================================
// 10a: Read [cur_pos(i32) at +0 | emb_bf16[2560] at +64 | ple_emb_fp16[2560] at +5184] from SRAM_IN!
// Grid: (80, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void init_streams_and_ple(
    __global const uchar *sram_in, __global float *streams,
    __global int *pos_out, __global half *ple_emb_out)
{
  uint d = get_global_id(0);
  if (d == 0u) pos_out[0] = ((__global const int *)sram_in)[0];
  if (d < H_DIM) {
    float v = bf16_to_f32(((__global const ushort *)(sram_in + 64u))[d]);
    streams[0u * H_DIM + d] = v;
    streams[1u * H_DIM + d] = v;
    streams[2u * H_DIM + d] = v;
    streams[3u * H_DIM + d] = v;
    ple_emb_out[d] = ((__global const half *)(sram_in + 5184u))[d];
  }
}

// 10b: PLE per-stream RMSNorm (1+w) + signed_sqrt sigmoid gate + norm_conv (1+w) -> fp16!
// Grid: (4, 1, 1), local: (32, 1, 1) — 1 subgroup per stream h=0..3!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_gate_norm(
    __global const float *streams, __global const float *ple_key, __global const float *ple_val,
    __global const half *norm_key_w, __global const half *norm_query_w, __global const half *norm_conv_w,
    __global float *gated_out, __global float *normed_c_out)
{
  uint lane = get_local_id(0);
  uint h    = get_group_id(0);
  __global const float *kp  = ple_key + h * H_DIM;
  __global const float *sp  = streams + h * H_DIM;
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
  float g = sg32_sum(dsum) * 0.01976423537605237f; // 1 / sqrt(2560)
  float a = sqrt(fmax(fabs(g), 1e-6f));
  float ss = (g > 0.0f) ? a : ((g < 0.0f) ? -a : 0.0f);
  float sg = 1.0f / (1.0f + exp(-ss));

  float s2 = 0.0f;
  __global float *gp = gated_out + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 vv = convert_float4(convert_half4(vload4(0, ple_val + i))); // round val to fp16 like NGramEmbedding
    float4 gv = vv * sg;
    vstore4(gv, 0, gp + i);
    s2 += dot(gv, gv);
  }
  float rc = rsqrt(sg32_sum(s2) * (1.0f / 2560.0f) + 1e-6f);
  __global float *nc = normed_c_out + h * H_DIM;
  for (uint i = lane * 4u; i < H_DIM; i += 128u) {
    float4 gv = vload4(0, gp + i);
    float4 w  = convert_float4(vload4(0, ncw + i)) + (float4)(1.0f);
    float4 nv = convert_float4(convert_half4(gv * rc * w));
    vstore4(nv, 0, nc + i);
  }
}

// 10c: PLE dilated causal conv1d (k=4, dilation=3, 9-frame state[9, 10240]) + SiLU + add into streams!
// Grid: (10240/32 = 320, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void ple_dilated_conv_add(
    __global const float *gated, __global const float *normed_c,
    __global float *conv_state, __global const half *conv_w,
    __global float *streams)
{
  uint c = get_global_id(0);
  if (c >= HC_DIM) return;
  float s0 = conv_state[0u * HC_DIM + c];
  float s1 = conv_state[1u * HC_DIM + c];
  float s2 = conv_state[2u * HC_DIM + c];
  float s3 = conv_state[3u * HC_DIM + c];
  float s4 = conv_state[4u * HC_DIM + c];
  float s5 = conv_state[5u * HC_DIM + c];
  float s6 = conv_state[6u * HC_DIM + c];
  float s7 = conv_state[7u * HC_DIM + c];
  float s8 = conv_state[8u * HC_DIM + c];
  float x3 = normed_c[c];
  __global const half *w = conv_w + c * 4u;
  float y = s0 * (float)w[0] + s3 * (float)w[1] + s6 * (float)w[2] + x3 * (float)w[3];
  float ys = y / (1.0f + exp(-y));
  streams[c] += gated[c] + ys;
  conv_state[0u * HC_DIM + c] = s1;
  conv_state[1u * HC_DIM + c] = s2;
  conv_state[2u * HC_DIM + c] = s3;
  conv_state[3u * HC_DIM + c] = s4;
  conv_state[4u * HC_DIM + c] = s5;
  conv_state[5u * HC_DIM + c] = s6;
  conv_state[6u * HC_DIM + c] = s7;
  conv_state[7u * HC_DIM + c] = s8;
  conv_state[8u * HC_DIM + c] = x3;
}

// 10d: On-GPU exact top-10 router + softmax for whole-resident layers (ZERO USB round-trip, ZERO private memory!)
// Grid: (1, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void router_topk10_whole(
    __global const float *router_logits, __global const float *sh_gate_raw,
    __global const ulong *layer_exp_va,
    __global ulong *out_hot_ptrs, __global float *out_hot_ws, __global uint *out_meta)
{
  uint lane = get_local_id(0);
  float l0  = router_logits[0u  * 32u + lane];
  float l1  = router_logits[1u  * 32u + lane];
  float l2  = router_logits[2u  * 32u + lane];
  float l3  = router_logits[3u  * 32u + lane];
  float l4  = router_logits[4u  * 32u + lane];
  float l5  = router_logits[5u  * 32u + lane];
  float l6  = router_logits[6u  * 32u + lane];
  float l7  = router_logits[7u  * 32u + lane];
  float l8  = router_logits[8u  * 32u + lane];
  float l9  = router_logits[9u  * 32u + lane];
  float l10 = router_logits[10u * 32u + lane];
  float l11 = router_logits[11u * 32u + lane];
  float l12 = router_logits[12u * 32u + lane];
  float l13 = router_logits[13u * 32u + lane];
  float l14 = router_logits[14u * 32u + lane];
  float l15 = router_logits[15u * 32u + lane];

  float max_v = 0.0f;
  float sum_e = 0.0f;
  for (int k = 0; k < 10; ++k) {
    float mv = l0;  int mi = (int)(0u  * 32u + lane);
    if (l1  > mv) { mv = l1;  mi = (int)(1u  * 32u + lane); }
    if (l2  > mv) { mv = l2;  mi = (int)(2u  * 32u + lane); }
    if (l3  > mv) { mv = l3;  mi = (int)(3u  * 32u + lane); }
    if (l4  > mv) { mv = l4;  mi = (int)(4u  * 32u + lane); }
    if (l5  > mv) { mv = l5;  mi = (int)(5u  * 32u + lane); }
    if (l6  > mv) { mv = l6;  mi = (int)(6u  * 32u + lane); }
    if (l7  > mv) { mv = l7;  mi = (int)(7u  * 32u + lane); }
    if (l8  > mv) { mv = l8;  mi = (int)(8u  * 32u + lane); }
    if (l9  > mv) { mv = l9;  mi = (int)(9u  * 32u + lane); }
    if (l10 > mv) { mv = l10; mi = (int)(10u * 32u + lane); }
    if (l11 > mv) { mv = l11; mi = (int)(11u * 32u + lane); }
    if (l12 > mv) { mv = l12; mi = (int)(12u * 32u + lane); }
    if (l13 > mv) { mv = l13; mi = (int)(13u * 32u + lane); }
    if (l14 > mv) { mv = l14; mi = (int)(14u * 32u + lane); }
    if (l15 > mv) { mv = l15; mi = (int)(15u * 32u + lane); }

    #pragma unroll
    for (uint off = 16u; off > 0u; off >>= 1) {
      float ov = intel_sub_group_shuffle_xor(mv, off);
      int   oi = intel_sub_group_shuffle_xor(mi, off);
      if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
    }
    if (k == 0) max_v = mv;
    if (lane == 0u) {
      float e = exp(mv - max_v);
      out_hot_ptrs[k] = layer_exp_va[mi];
      out_hot_ws[k]   = e;
      sum_e += e;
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
    for (int k = 0; k < 10; ++k) out_hot_ws[k] *= inv_s;
    out_meta[0] = 10u;
    out_meta[1] = 0u;
    ((__global float *)out_meta)[2] = 1.0f / (1.0f + exp(-sh_gate_raw[0]));
  }
}

// 10e: 100%-coalesced GatedResidual up_proj + mix (fixes 8x cacheline overfetch in gr_up_mix!)
// Grid: (2560, 1, 1), local: (32, 1, 1) — 1 subgroup per output col d; keeps t320 in registers across all 4 streams!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void gr_up_mix_coal(
    __global const half *up_w, __global const float *t320,
    __global const float *normed, __global half *mixed_out)
{
  uint lane = get_local_id(0);
  uint d    = get_group_id(0);
  float4 t0 = vload4(0, t320 + lane * 4u);
  float4 t1 = vload4(0, t320 + 128u + lane * 4u);
  float4 t2 = (lane < 16u) ? vload4(0, t320 + 256u + lane * 4u) : (float4)(0.0f);
  float sum = 0.0f;
  #pragma unroll
  for (uint h = 0u; h < HC_M; ++h) {
    uint row = h * H_DIM + d;
    __global const half *wp = up_w + (size_t)row * HC_R;
    float4 w0 = convert_float4(vload4(0, wp + lane * 4u));
    float4 w1 = convert_float4(vload4(0, wp + 128u + lane * 4u));
    float acc = dot(w0, t0) + dot(w1, t1);
    if (lane < 16u) {
      float4 w2 = convert_float4(vload4(0, wp + 256u + lane * 4u));
      acc += dot(w2, t2);
    }
    acc = sg32_sum(acc);
    if (lane == 0u) {
      float g = 1.0f / (1.0f + exp(-acc));
      sum += g * normed[row];
    }
  }
  if (lane == 0u) mixed_out[d] = (half)(sum * 0.25f);
}

// 10f: Fused MoE down combine + GatedResidual stream apply (eliminates y_sub round-trip + 48 barriers!)
// Grid: (20, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_down_combine_apply_dyn(
    __global const float *part_d, __global const ulong *hot_ptrs, __global const float *hot_ws,
    __global const float *y_shared, __global const uchar *sram_cold,
    __global float *streams, __global const float *post4)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint obase = blk * 128u + lane * 4u;
  int n_hot         = ((__global const int *)sram_cold)[0];
  int has_cold      = ((__global const int *)sram_cold)[1];
  float shared_gate = ((__global const float *)sram_cold)[2];
  float4 total = vload4(0, y_shared + obase) * shared_gate;
  if (has_cold) {
    __global const float *y_cold = (__global const float *)(sram_cold + 64u);
    total += vload4(0, y_cold + obase);
  }
  for (int j = 0; j < n_hot; ++j) {
    __global const uchar *blob = (__global const uchar *)hot_ptrs[j];
    float4 acc = (float4)(0.0f);
    for (uint p = 0; p < 8u; ++p) acc += vload4(0, part_d + ((size_t)j * 8ul + p) * H_DIM + obase);
    float4 y = fwht128_sg32(acc, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
    total += y * hot_ws[j];
  }
  float p0 = post4[0], p1 = post4[1], p2 = post4[2], p3 = post4[3];
  vstore4(vload4(0, streams + 0u * H_DIM + obase) + p0 * total, 0, streams + 0u * H_DIM + obase);
  vstore4(vload4(0, streams + 1u * H_DIM + obase) + p1 * total, 0, streams + 1u * H_DIM + obase);
  vstore4(vload4(0, streams + 2u * H_DIM + obase) + p2 * total, 0, streams + 2u * H_DIM + obase);
  vstore4(vload4(0, streams + 3u * H_DIM + obase) + p3 * total, 0, streams + 3u * H_DIM + obase);
}

// ============================================================================
// 11. Lever-7B: Fused GR Activation + Hoisted Hot/Shared Combine (Batch B) + Thin Cold Apply (Batch A)!
// ============================================================================
// 11a: F16 GEMV (fp32 in) with fused output activation:
//      act_mode=0: identity, act_mode=1: SiLU (hc.down), act_mode=2: 2*sigmoid (hc.inject)
//      Eliminates 97 gr_silu_post launches + 97 PIPE_CONTROL barriers per token!
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void f16_gemv_f32in_act(
    __global const half *W, __global const float *x, __global float *y,
    int K_dim, float scale, int act_mode)
{
  uint lane = get_local_id(0);
  uint row  = get_group_id(0);
  __global const half *wp = W + (size_t)row * (size_t)K_dim;
  float acc0 = 0.0f, acc1 = 0.0f;
  int i = (int)lane * 4;
  for (; i + 128 < K_dim; i += 256) {
    float4 w0 = convert_float4(vload4(0, wp + i));
    float4 x0 = vload4(0, x + i);
    float4 w1 = convert_float4(vload4(0, wp + i + 128));
    float4 x1 = vload4(0, x + i + 128);
    acc0 += dot(w0, x0);
    acc1 += dot(w1, x1);
  }
  if (i < K_dim) {
    acc0 += dot(convert_float4(vload4(0, wp + i)), vload4(0, x + i));
  }
  float acc = sg32_sum(acc0 + acc1);
  if (lane == 0u) {
    float v = acc * scale;
    if (act_mode == 1)      v = v / (1.0f + exp(-v));
    else if (act_mode == 2) v = 2.0f / (1.0f + exp(-v));
    y[row] = v;
  }
}

// 11b: Hoisted Hot + Shared MoE combine (runs at END of Batch B in parallel with M4 Metal + USB!)
// Grid: (20, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void moe_k4_hot_shared_combine(
    __global const float *part_d, __global const ulong *hot_ptrs, __global const float *hot_ws,
    __global const float *y_shared, __global const float *sh_gate_raw,
    __global float *y_out, int n_hot)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint obase = blk * 128u + lane * 4u;
  float raw_g = (lane == 0u) ? sh_gate_raw[0] : 0.0f;
  raw_g = intel_sub_group_shuffle(raw_g, 0u);
  float sh_g = 1.0f / (1.0f + exp(-raw_g));
  float4 total = vload4(0, y_shared + obase) * sh_g;
  for (int j = 0; j < n_hot; ++j) {
    __global const uchar *blob = (__global const uchar *)hot_ptrs[j];
    float4 acc = (float4)(0.0f);
    for (uint p = 0; p < 8u; ++p) acc += vload4(0, part_d + ((size_t)j * 8ul + p) * H_DIM + obase);
    float4 y = fwht128_sg32(acc, lane) * INV_H * convert_float4(vload4(0, (__global const half *)(blob + O_DSVH + obase * 2u)));
    total += y * hot_ws[j];
  }
  vstore4(total, 0, y_out + obase);
}

// 11c: Thin critical-path Cold-Add + GatedResidual stream apply (runs at START of Batch A!)
// Reads SRAM_COLD directly once (no copy_u4, no part_d, no FWHT128 on critical path!)
// Grid: (20, 1, 1), local: (32, 1, 1)
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void add_cold_and_gr_apply(
    __global const float *y_hot_sh, __global const uchar *sram_cold,
    __global float *streams, __global const float *post4)
{
  uint lane = get_local_id(0);
  uint blk  = get_group_id(0);
  uint obase = blk * 128u + lane * 4u;
  int has_cold = (lane == 0u) ? ((__global const int *)sram_cold)[1] : 0;
  has_cold = intel_sub_group_shuffle(has_cold, 0u);
  float4 total = vload4(0, y_hot_sh + obase);
  if (has_cold) {
    __global const float *y_cold = (__global const float *)(sram_cold + 64u);
    total += vload4(0, y_cold + obase);
  }
  float p0 = post4[0], p1 = post4[1], p2 = post4[2], p3 = post4[3];
  vstore4(vload4(0, streams + 0u * H_DIM + obase) + p0 * total, 0, streams + 0u * H_DIM + obase);
  vstore4(vload4(0, streams + 1u * H_DIM + obase) + p1 * total, 0, streams + 1u * H_DIM + obase);
  vstore4(vload4(0, streams + 2u * H_DIM + obase) + p2 * total, 0, streams + 2u * H_DIM + obase);
  vstore4(vload4(0, streams + 3u * H_DIM + obase) + p3 * total, 0, streams + 3u * H_DIM + obase);
}
