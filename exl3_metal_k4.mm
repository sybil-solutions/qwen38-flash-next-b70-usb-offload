// exl3_metal_k4.mm - Native Apple M4 Metal EXL3 K=4 MUL1 MoE cold-expert engine.
// Compiles MSL at runtime via Metal.framework (no xcrun metal required!).
// Directly reads the contiguous 2,476,812-byte safetensors expert layout (zero repacking!).
//
// Exact contiguous expert blob layout (verified across all 24,576 experts of qwen38fn):
//   0         .. 1280    : down_proj.suh     (fp16[640])
//   1280      .. 6400    : down_proj.svh     (fp16[2560])
//   6400      .. 6404    : down_proj.mul1    (i32)
//   6404      .. 825604  : down_proj.trellis (u32[40 * 160 * 32])
//   825604    .. 830724  : gate_proj.suh     (fp16[2560])
//   830724    .. 832004  : gate_proj.svh     (fp16[640])
//   832004    .. 832008  : gate_proj.mul1    (i32)
//   832008    .. 1651208 : gate_proj.trellis (u32[160 * 40 * 32])
//   1651208   .. 1656328 : up_proj.suh       (fp16[2560])
//   1656328   .. 1657608 : up_proj.svh       (fp16[640])
//   1657608   .. 1657612 : up_proj.mul1      (i32)
//   1657612   .. 2476812 : up_proj.trellis   (u32[160 * 40 * 32])

#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>
#include <unistd.h>
#include <time.h>
#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>

static const char *kMetalSource = R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

constant uint H  = 2560u;
constant uint FF = 640u;

// Contiguous safetensors expert byte offsets (all 4-byte aligned!)
constant ulong O_DSUH = 0ul;
constant ulong O_DSVH = 1280ul;
constant ulong O_DTR  = 6404ul;
constant ulong O_GSUH = 825604ul;
constant ulong O_GSVH = 830724ul;
constant ulong O_GTR  = 832008ul;
constant ulong O_USUH = 1651208ul;
constant ulong O_USVH = 1656328ul;
constant ulong O_UTR  = 1657612ul;

constant float R_SCALE = 0.088388347648f;
constant float INV     = 0.08838834764831845f;
constant float C1      = 0.00676727294921875f;
constant float C2      = -10.3828125f;

inline float cb_mul1_raw(uint s) {
  uint x = s * 0x83DCD12Du;
  uint p = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  uint b = (p * 0x00010001u) >> 16;
  return float(as_type<half>(ushort(0x6400u + b)));
}

// Register-only FWHT128 across 1 Apple simdgroup (32 lanes x 4 elements/lane = 128 elems)!
inline float4 fwht128_sg32(float4 v, uint lane) {
  float4 t;
  t.x = v.x + v.y; t.y = v.x - v.y;
  t.z = v.z + v.w; t.w = v.z - v.w;
  v = t;
  t.x = v.x + v.z; t.y = v.y + v.w;
  t.z = v.x - v.z; t.w = v.y - v.w;
  v = t;
  for (uint bit = 1u; bit <= 16u; bit <<= 1) {
    float4 o;
    o.x = simd_shuffle_xor(v.x, (ushort)bit);
    o.y = simd_shuffle_xor(v.y, (ushort)bit);
    o.z = simd_shuffle_xor(v.z, (ushort)bit);
    o.w = simd_shuffle_xor(v.w, (ushort)bit);
    v = (lane & bit) ? (o - v) : (v + o);
  }
  return v;
}

struct ColdGroup {
  uint  slot_idx;
  uint  cnt;          // 1..4 tokens sharing this expert!
  uint  rows[4];
  float ws[4];
  uint  _pad[2];
};

struct DispatchParams {
  uint  n_grps;
  uint  m_rows;
  ulong slot_stride;  // bytes between slots in each chunk
  uint  chunk_slots;  // slots per MTLBuffer chunk (e.g. 1024 -> 2.37 GiB < 8.88 GiB Metal limit!)
  uint  _pad;
};

inline device const uint8_t *slot_blob(
    uint slot_idx, constant DispatchParams &dp,
    device const uint8_t *a0, device const uint8_t *a1, device const uint8_t *a2, device const uint8_t *a3,
    device const uint8_t *a4, device const uint8_t *a5, device const uint8_t *a6, device const uint8_t *a7)
{
  uint ci = slot_idx / dp.chunk_slots;
  uint li = slot_idx - ci * dp.chunk_slots;
  device const uint8_t *base = (ci == 0) ? a0 : (ci == 1) ? a1 : (ci == 2) ? a2 : (ci == 3) ? a3 :
                               (ci == 4) ? a4 : (ci == 5) ? a5 : (ci == 6) ? a6 : a7;
  return base + (ulong)li * dp.slot_stride;
}

// Stage 1: Grouped Hadamard Input (loads suh ONCE per ColdGroup of up to 4 tokens!)
// Grid: (20, 2, n_grps) threadgroups of 32 threads
kernel void k4_had_gu(
    device const half *x_in             [[buffer(0)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device half *xh_gu                  [[buffer(4)]], // [n_grps, 2, 4, 2560]
    device const uint8_t *a0 [[buffer(5)]], device const uint8_t *a1 [[buffer(6)]],
    device const uint8_t *a2 [[buffer(7)]], device const uint8_t *a3 [[buffer(8)]],
    device const uint8_t *a4 [[buffer(9)]], device const uint8_t *a5 [[buffer(10)]],
    device const uint8_t *a6 [[buffer(11)]], device const uint8_t *a7 [[buffer(12)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint is_up = tg.y;
  uint g = tg.z;
  ColdGroup cg = grps[g];
  device const uint8_t *blob = slot_blob(cg.slot_idx, dp, a0, a1, a2, a3, a4, a5, a6, a7);
  device const half *suh = (device const half *)(blob + (is_up ? O_USUH : O_GSUH));
  uint base = blk * 128u + lid * 4u;
  half4 sh = *(device const half4 *)(suh + base);
  ulong gbase = (ulong)(g * 2u + is_up) * 4ul;
  for (uint t = 0u; t < cg.cnt; ++t) {
    half4 xh = *(device const half4 *)(x_in + (ulong)cg.rows[t] * H + base);
    float4 v = fwht128_sg32(float4(xh * sh), lid) * R_SCALE;
    *(device half4 *)(xh_gu + (gbase + t) * H + base) = half4(v);
  }
}

// Stage 2: Grouped 32-lane Coalesced Gate+Up Split-K K=4 GEMM!
// Reads each 128B trellis tile & decodes MUL1 codebook ONCE for up to 4 tokens in registers (1.5-2.6x less DRAM+ALU!)
// Grid: (40, 2, n_grps * 8) threadgroups of 32 threads
kernel void k4_gu_splitk(
    device const half *xh_gu            [[buffer(0)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device float *part_gu               [[buffer(4)]], // [n_grps, 2, 8, 4, 640]
    device const uint8_t *a0 [[buffer(5)]], device const uint8_t *a1 [[buffer(6)]],
    device const uint8_t *a2 [[buffer(7)]], device const uint8_t *a3 [[buffer(8)]],
    device const uint8_t *a4 [[buffer(9)]], device const uint8_t *a5 [[buffer(10)]],
    device const uint8_t *a6 [[buffer(11)]], device const uint8_t *a7 [[buffer(12)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint tile_n = tg.x;
  uint is_up  = tg.y;
  uint g      = tg.z >> 3;
  uint pid    = tg.z & 7u;
  ColdGroup cg = grps[g];
  uint cnt = cg.cnt;
  device const uint8_t *blob = slot_blob(cg.slot_idx, dp, a0, a1, a2, a3, a4, a5, a6, a7);
  device const uint *trellis = (device const uint *)(blob + (is_up ? O_UTR : O_GTR));
  device const half *xh0 = xh_gu + (ulong)(g * 2u + is_up) * 4ul * H;

  uint c_lo = lid >> 2;
  uint tm   = lid & 3u;
  uint rb   = tm * 2u;
  ushort prev_lane = ushort((lid - 1u) & 31u);
  uint tk0 = pid * 20u;
  uint tk1 = tk0 + 20u;

  float a0_0 = 0.0f, a1_0 = 0.0f, xs_0 = 0.0f;
  float a0_1 = 0.0f, a1_1 = 0.0f, xs_1 = 0.0f;
  float a0_2 = 0.0f, a1_2 = 0.0f, xs_2 = 0.0f;
  float a0_3 = 0.0f, a1_3 = 0.0f, xs_3 = 0.0f;

  for (uint tk = tk0; tk < tk1; ++tk) {
    device const uint *tp = trellis + ((ulong)(tk * 40u + tile_n) << 5);
    uint cur = tp[lid];
    uint prv = simd_shuffle(cur, prev_lane);
    float w00 = cb_mul1_raw(((prv << 4)  | (cur >> 28)) & 0xFFFFu);
    float w01 = cb_mul1_raw(((prv << 8)  | (cur >> 24)) & 0xFFFFu);
    float w08 = cb_mul1_raw(((prv << 12) | (cur >> 20)) & 0xFFFFu);
    float w09 = cb_mul1_raw((cur >> 16) & 0xFFFFu);
    float w10 = cb_mul1_raw((cur >> 12) & 0xFFFFu);
    float w11 = cb_mul1_raw((cur >> 8)  & 0xFFFFu);
    float w18 = cb_mul1_raw((cur >> 4)  & 0xFFFFu);
    float w19 = cb_mul1_raw(cur & 0xFFFFu);

    {
      device const half *xp = xh0 + (tk << 4);
      float x0 = float(xp[rb]), x1 = float(xp[rb+1u]), x8 = float(xp[rb+8u]), x9 = float(xp[rb+9u]);
      xs_0 += x0 + x1 + x8 + x9;
      a0_0 += x0*w00 + x1*w01 + x8*w08 + x9*w09;
      a1_0 += x0*w10 + x1*w11 + x8*w18 + x9*w19;
    }
    if (cnt > 1u) {
      device const half *xp = xh0 + H + (tk << 4);
      float x0 = float(xp[rb]), x1 = float(xp[rb+1u]), x8 = float(xp[rb+8u]), x9 = float(xp[rb+9u]);
      xs_1 += x0 + x1 + x8 + x9;
      a0_1 += x0*w00 + x1*w01 + x8*w08 + x9*w09;
      a1_1 += x0*w10 + x1*w11 + x8*w18 + x9*w19;
    }
    if (cnt > 2u) {
      device const half *xp = xh0 + 2u * H + (tk << 4);
      float x0 = float(xp[rb]), x1 = float(xp[rb+1u]), x8 = float(xp[rb+8u]), x9 = float(xp[rb+9u]);
      xs_2 += x0 + x1 + x8 + x9;
      a0_2 += x0*w00 + x1*w01 + x8*w08 + x9*w09;
      a1_2 += x0*w10 + x1*w11 + x8*w18 + x9*w19;
    }
    if (cnt > 3u) {
      device const half *xp = xh0 + 3u * H + (tk << 4);
      float x0 = float(xp[rb]), x1 = float(xp[rb+1u]), x8 = float(xp[rb+8u]), x9 = float(xp[rb+9u]);
      xs_3 += x0 + x1 + x8 + x9;
      a0_3 += x0*w00 + x1*w01 + x8*w08 + x9*w09;
      a1_3 += x0*w10 + x1*w11 + x8*w18 + x9*w19;
    }
  }
  ulong pbase = ((ulong)(g * 2u + is_up) * 8ul + (ulong)pid) * 4ul;
  #define REDUCE_STORE_GU(T, A0, A1, XS) \
    A0 += simd_shuffle_xor(A0, 1); A0 += simd_shuffle_xor(A0, 2); \
    A1 += simd_shuffle_xor(A1, 1); A1 += simd_shuffle_xor(A1, 2); \
    XS += simd_shuffle_xor(XS, 1); XS += simd_shuffle_xor(XS, 2); \
    if (tm == 0u) { \
      ulong ob = (pbase + (ulong)(T)) * FF + tile_n * 16u; \
      part_gu[ob + c_lo]      = A0 * C1 + XS * C2; \
      part_gu[ob + 8u + c_lo] = A1 * C1 + XS * C2; \
    }
  REDUCE_STORE_GU(0u, a0_0, a1_0, xs_0);
  if (cnt > 1u) { REDUCE_STORE_GU(1u, a0_1, a1_1, xs_1); }
  if (cnt > 2u) { REDUCE_STORE_GU(2u, a0_2, a1_2, xs_2); }
  if (cnt > 3u) { REDUCE_STORE_GU(3u, a0_3, a1_3, xs_3); }
  #undef REDUCE_STORE_GU
}

// Stage 3: Grouped SwiGLU + Down Hadamard (loads gsvh/usvh/dsuh ONCE per ColdGroup!)
// Grid: (5, n_grps, 1) threadgroups of 32 threads
kernel void k4_swiglu_hadd(
    device const float *part_gu         [[buffer(0)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device half *xh_d                   [[buffer(4)]], // [n_grps, 4, 640]
    device const uint8_t *a0 [[buffer(5)]], device const uint8_t *a1 [[buffer(6)]],
    device const uint8_t *a2 [[buffer(7)]], device const uint8_t *a3 [[buffer(8)]],
    device const uint8_t *a4 [[buffer(9)]], device const uint8_t *a5 [[buffer(10)]],
    device const uint8_t *a6 [[buffer(11)]], device const uint8_t *a7 [[buffer(12)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint g   = tg.y;
  ColdGroup cg = grps[g];
  device const uint8_t *blob = slot_blob(cg.slot_idx, dp, a0, a1, a2, a3, a4, a5, a6, a7);
  uint obase = blk * 128u + lid * 4u;
  float4 gsvh = float4(*(device const half4 *)(blob + O_GSVH + obase * 2u));
  float4 usvh = float4(*(device const half4 *)(blob + O_USVH + obase * 2u));
  half4  dsuh = *(device const half4 *)(blob + O_DSUH + obase * 2u);

  for (uint t = 0u; t < cg.cnt; ++t) {
    float4 ga = float4(0.0f), ua = float4(0.0f);
    for (uint p = 0; p < 8u; ++p) {
      ga += *(device const float4 *)(part_gu + (((ulong)(g * 2u + 0u) * 8ul + p) * 4ul + t) * FF + obase);
      ua += *(device const float4 *)(part_gu + (((ulong)(g * 2u + 1u) * 8ul + p) * 4ul + t) * FF + obase);
    }
    float4 gv = fwht128_sg32(ga, lid) * INV * gsvh;
    float4 uv = fwht128_sg32(ua, lid) * INV * usvh;
    half4  z  = half4((gv / (float4(1.0f) + exp(-gv))) * uv);
    float4 dh = fwht128_sg32(float4(z * dsuh), lid) * R_SCALE;
    *(device half4 *)(xh_d + ((ulong)g * 4ul + t) * FF + obase) = half4(dh);
  }
}

// Stage 4: Grouped 32-lane Coalesced Down Split-K K=4 GEMM!
// Reads each Down trellis tile & decodes MUL1 ONCE for up to 4 tokens in registers!
// Grid: (160, n_grps * 4, 1) threadgroups of 32 threads
kernel void k4_down_splitk(
    device const half *xh_d             [[buffer(0)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device float *part_d                [[buffer(4)]], // [n_grps, 4, 4, 2560]
    device const uint8_t *a0 [[buffer(5)]], device const uint8_t *a1 [[buffer(6)]],
    device const uint8_t *a2 [[buffer(7)]], device const uint8_t *a3 [[buffer(8)]],
    device const uint8_t *a4 [[buffer(9)]], device const uint8_t *a5 [[buffer(10)]],
    device const uint8_t *a6 [[buffer(11)]], device const uint8_t *a7 [[buffer(12)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint tile_n = tg.x;
  uint g      = tg.y >> 2;
  uint pid    = tg.y & 3u;
  ColdGroup cg = grps[g];
  uint cnt = cg.cnt;
  device const uint8_t *blob = slot_blob(cg.slot_idx, dp, a0, a1, a2, a3, a4, a5, a6, a7);
  device const uint *trellis = (device const uint *)(blob + O_DTR);
  device const half *xh0 = xh_d + (ulong)g * 4ul * FF;

  uint c_lo = lid >> 2;
  uint tm   = lid & 3u;
  uint rb   = tm * 2u;
  ushort prev_lane = ushort((lid - 1u) & 31u);
  uint tk0 = pid * 10u;
  uint tk1 = tk0 + 10u;

  float a0_0 = 0.0f, a1_0 = 0.0f, xs_0 = 0.0f;
  float a0_1 = 0.0f, a1_1 = 0.0f, xs_1 = 0.0f;
  float a0_2 = 0.0f, a1_2 = 0.0f, xs_2 = 0.0f;
  float a0_3 = 0.0f, a1_3 = 0.0f, xs_3 = 0.0f;

  for (uint tk = tk0; tk < tk1; ++tk) {
    device const uint *tp = trellis + ((ulong)(tk * 160u + tile_n) << 5);
    uint cur = tp[lid];
    uint prv = simd_shuffle(cur, prev_lane);
    float w00 = cb_mul1_raw(((prv << 4)  | (cur >> 28)) & 0xFFFFu);
    float w01 = cb_mul1_raw(((prv << 8)  | (cur >> 24)) & 0xFFFFu);
    float w08 = cb_mul1_raw(((prv << 12) | (cur >> 20)) & 0xFFFFu);
    float w09 = cb_mul1_raw((cur >> 16) & 0xFFFFu);
    float w10 = cb_mul1_raw((cur >> 12) & 0xFFFFu);
    float w11 = cb_mul1_raw((cur >> 8)  & 0xFFFFu);
    float w18 = cb_mul1_raw((cur >> 4)  & 0xFFFFu);
    float w19 = cb_mul1_raw(cur & 0xFFFFu);

    {
      device const half *xp = xh0 + (tk << 4);
      float x0 = float(xp[rb]), x1 = float(xp[rb+1u]), x8 = float(xp[rb+8u]), x9 = float(xp[rb+9u]);
      xs_0 += x0 + x1 + x8 + x9;
      a0_0 += x0*w00 + x1*w01 + x8*w08 + x9*w09;
      a1_0 += x0*w10 + x1*w11 + x8*w18 + x9*w19;
    }
    if (cnt > 1u) {
      device const half *xp = xh0 + FF + (tk << 4);
      float x0 = float(xp[rb]), x1 = float(xp[rb+1u]), x8 = float(xp[rb+8u]), x9 = float(xp[rb+9u]);
      xs_1 += x0 + x1 + x8 + x9;
      a0_1 += x0*w00 + x1*w01 + x8*w08 + x9*w09;
      a1_1 += x0*w10 + x1*w11 + x8*w18 + x9*w19;
    }
    if (cnt > 2u) {
      device const half *xp = xh0 + 2u * FF + (tk << 4);
      float x0 = float(xp[rb]), x1 = float(xp[rb+1u]), x8 = float(xp[rb+8u]), x9 = float(xp[rb+9u]);
      xs_2 += x0 + x1 + x8 + x9;
      a0_2 += x0*w00 + x1*w01 + x8*w08 + x9*w09;
      a1_2 += x0*w10 + x1*w11 + x8*w18 + x9*w19;
    }
    if (cnt > 3u) {
      device const half *xp = xh0 + 3u * FF + (tk << 4);
      float x0 = float(xp[rb]), x1 = float(xp[rb+1u]), x8 = float(xp[rb+8u]), x9 = float(xp[rb+9u]);
      xs_3 += x0 + x1 + x8 + x9;
      a0_3 += x0*w00 + x1*w01 + x8*w08 + x9*w09;
      a1_3 += x0*w10 + x1*w11 + x8*w18 + x9*w19;
    }
  }
  ulong pbase = ((ulong)g * 4ul + (ulong)pid) * 4ul;
  #define REDUCE_STORE_DN(T, A0, A1, XS) \
    A0 += simd_shuffle_xor(A0, 1); A0 += simd_shuffle_xor(A0, 2); \
    A1 += simd_shuffle_xor(A1, 1); A1 += simd_shuffle_xor(A1, 2); \
    XS += simd_shuffle_xor(XS, 1); XS += simd_shuffle_xor(XS, 2); \
    if (tm == 0u) { \
      ulong ob = (pbase + (ulong)(T)) * H + tile_n * 16u; \
      part_d[ob + c_lo]      = A0 * C1 + XS * C2; \
      part_d[ob + 8u + c_lo] = A1 * C1 + XS * C2; \
    }
  REDUCE_STORE_DN(0u, a0_0, a1_0, xs_0);
  if (cnt > 1u) { REDUCE_STORE_DN(1u, a0_1, a1_1, xs_1); }
  if (cnt > 2u) { REDUCE_STORE_DN(2u, a0_2, a1_2, xs_2); }
  if (cnt > 3u) { REDUCE_STORE_DN(3u, a0_3, a1_3, xs_3); }
  #undef REDUCE_STORE_DN
}

// Stage 5: Grouped Reduce Down -> FWHT128 * down_svh * weight -> deterministic sum into y_out[row, 2560]!
// Grid: (20, m_rows, 1) threadgroups of 32 threads!
kernel void k4_down_combine(
    device const float *part_d          [[buffer(0)]],
    device const ColdGroup *grps        [[buffer(2)]],
    constant DispatchParams &dp         [[buffer(3)]],
    device float *y_out                 [[buffer(4)]], // [m_rows, 2560]
    device const uint8_t *a0 [[buffer(5)]], device const uint8_t *a1 [[buffer(6)]],
    device const uint8_t *a2 [[buffer(7)]], device const uint8_t *a3 [[buffer(8)]],
    device const uint8_t *a4 [[buffer(9)]], device const uint8_t *a5 [[buffer(10)]],
    device const uint8_t *a6 [[buffer(11)]], device const uint8_t *a7 [[buffer(12)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint row = tg.y;
  uint obase = blk * 128u + lid * 4u;
  float4 total = float4(0.0f);
  for (uint g = 0u; g < dp.n_grps; ++g) {
    ColdGroup cg = grps[g];
    for (uint t = 0u; t < cg.cnt; ++t) {
      if (cg.rows[t] != row) continue;
      device const uint8_t *blob = slot_blob(cg.slot_idx, dp, a0, a1, a2, a3, a4, a5, a6, a7);
      float4 acc = float4(0.0f);
      for (uint p = 0; p < 4u; ++p) {
        acc += *(device const float4 *)(part_d + (((ulong)g * 4ul + p) * 4ul + t) * H + obase);
      }
      float4 y = fwht128_sg32(acc, lid) * INV * float4(*(device const half4 *)(blob + O_DSVH + obase * 2u));
      total += y * cg.ws[t];
    }
  }
  *(device float4 *)(y_out + (ulong)row * H + obase) = total;
}

// Keep-awake kernel: keeps Apple M4 AGX GPU out of sleep & clocked up across 1-2ms B70 inter-layer gaps!
kernel void m4_keepawake_ping(
    device uint *out           [[buffer(0)]],
    constant uint &iters       [[buffer(1)]],
    uint gid                   [[thread_position_in_grid]])
{
  uint x = gid + 1u;
  for (uint i = 0u; i < iters; ++i) x = x * 1664525u + 1013904223u;
  if (gid < 16u) out[gid] = x;
}

// =================================================================================================
// HIGH-THROUGHPUT K=4 FUSED-DECODE SIMDGROUP_MATRIX PREFILL KERNELS (>1,500-2,000 tok/s on Apple M4!)
// Adapted directly from Opt125 fused-decode simdgroup_matrix (gemm_body_fd / fd64) to K=4 MUL1!
// =================================================================================================
constant half CB_A = as_type<half>((ushort)0x1EEE);
constant half CB_B = as_type<half>((ushort)0xC931);

inline half cb_mul1_h(uint s) {
  uint x = s * 0x83DCD12Du;
  uint p = (x & 0x00FF00FFu) + ((x >> 8) & 0x00FF00FFu);
  ushort2 u = as_type<ushort2>(p);
  ushort b = u.x + u.y;
  return fma(as_type<half>((ushort)(b | 0x6400u)), CB_A, CB_B);
}

inline void decode8_k4_h(const device uint *tp, uint lane, thread half *v) {
  uint cur = tp[lane];
  uint prv = simd_shuffle(cur, ushort((lane - 1u) & 31u));
  v[0] = cb_mul1_h(((prv << 4)  | (cur >> 28)) & 0xFFFFu);
  v[1] = cb_mul1_h(((prv << 8)  | (cur >> 24)) & 0xFFFFu);
  v[2] = cb_mul1_h(((prv << 12) | (cur >> 20)) & 0xFFFFu);
  v[3] = cb_mul1_h((cur >> 16) & 0xFFFFu);
  v[4] = cb_mul1_h((cur >> 12) & 0xFFFFu);
  v[5] = cb_mul1_h((cur >> 8)  & 0xFFFFu);
  v[6] = cb_mul1_h((cur >> 4)  & 0xFFFFu);
  v[7] = cb_mul1_h(cur & 0xFFFFu);
}

inline float fwht128_tg(float v, uint i, threadgroup float *buf) {
  for (uint st = 1u; st < 32u; st <<= 1) {
    float o = simd_shuffle_xor(v, (ushort)st);
    v = (i & st) ? (o - v) : (v + o);
  }
  for (uint st = 32u; st <= 64u; st <<= 1) {
    buf[i] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float o = buf[i ^ st];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v = (i & st) ? (o - v) : (v + o);
  }
  return v;
}

struct PfUnit { device const uchar *blob; uint row0; uint nrows; };
struct PfParams { uint nrows; uint cap; uint pad0; uint pad1; };
struct PfTile { uint u; uint r0; uint nv; uint pad; };
struct PfCp { uint pr; float w; };

// xport8 unpack: [n_tok, 2720] (int8[2560] + half[80]) -> [n_tok, 2560] fp16
// Grid: (80, n_tok, 1), TG: (32, 1, 1)
kernel void pf_unpack_q8_to_h(
    device const uchar *q8_in  [[buffer(0)]],
    device half        *x_out  [[buffer(1)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint tok = tg.y;
  device const uchar *row = q8_in + (ulong)tok * 2720ul;
  half sc = ((device const half *)(row + 2560ul))[blk];
  int8_t q = as_type<int8_t>(row[blk * 32u + lid]);
  x_out[(ulong)tok * H + blk * 32u + lid] = half(float(q) * float(sc));
}

// xport8 pack: [n_tok, 2560] fp32 -> [n_tok, 2720] (int8[2560] + half[80])
// Grid: (80, n_tok, 1), TG: (32, 1, 1)
kernel void pf_pack_f32_to_q8(
    device const float *y_in   [[buffer(0)]],
    device uchar       *q8_out [[buffer(1)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint tok = tg.y;
  float v = y_in[(ulong)tok * H + blk * 32u + lid];
  float amax = simd_max(fabs(v));
  half sc = (amax > 1e-12f) ? half(amax / 127.0f) : half(0.0f);
  float inv = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
  int qi = int(rint(v * inv));
  qi = clamp(qi, -127, 127);
  device uchar *row = q8_out + (ulong)tok * 2720ul;
  row[blk * 32u + lid] = as_type<uchar>(int8_t(qi));
  if (lid == 0u) ((device half *)(row + 2560ul))[blk] = sc;
}

// xport4 unpack: [n_tok, 1440] (80x16B packed symmetric int4 [-7..+7]+8 + half[80]) -> [n_tok, 2560] fp16
// Grid: (80, n_tok, 1), TG: (32, 1, 1)
kernel void pf_unpack_q4_to_h(
    device const uchar *q4_in  [[buffer(0)]],
    device half        *x_out  [[buffer(1)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint tok = tg.y;
  device const uchar *row = q4_in + (ulong)tok * 1440ul;
  half sc = ((device const half *)(row + 1280ul))[blk];
  uchar pk = row[blk * 16u + (lid & 15u)];
  int q = int((lid < 16u) ? (pk & 15u) : (pk >> 4)) - 8;
  x_out[(ulong)tok * H + blk * 32u + lid] = half(float(q) * float(sc));
}

// xport4 pack: [n_tok, 2560] fp32 -> [n_tok, 1440] (80x16B packed symmetric int4 [-7..+7]+8 + half[80])
// Grid: (80, n_tok, 1), TG: (32, 1, 1)
kernel void pf_pack_f32_to_q4(
    device const float *y_in   [[buffer(0)]],
    device uchar       *q4_out [[buffer(1)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  uint blk = tg.x;
  uint tok = tg.y;
  float v = y_in[(ulong)tok * H + blk * 32u + lid];
  float amax = simd_max(fabs(v));
  half sc = (amax > 1e-12f) ? half(amax / 7.0f) : half(0.0f);
  float inv = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
  uint q = uint(clamp(int(rint(v * inv)), -7, 7) + 8);
  uint q_hi = simd_shuffle_xor(q, ushort(16u));
  device uchar *row = q4_out + (ulong)tok * 1440ul;
  if (lid < 16u) row[blk * 16u + lid] = uchar(q | (q_hi << 4));
  if (lid == 0u) ((device half *)(row + 1280ul))[blk] = sc;
}

// Rotate inputs per prefill pair row: Grid (20, R, 2), TG 32 (register-only fwht128_sg32, ZERO barriers!). A [2, cap, H] fp16.
kernel void pf_rot_in_h(
    device const half   *x           [[buffer(0)]],
    device const PfUnit *units       [[buffer(1)]],
    device const uint   *unit_of_row [[buffer(2)]],
    device const int    *src_row     [[buffer(3)]],
    device half         *A           [[buffer(4)]],
    constant PfParams   &p           [[buffer(5)]],
    uint3 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  const uint blk = tg.x, pr = tg.y, proj = tg.z, base = blk * 128u + lid * 4u;
  half4 a = *(device const half4 *)(x + (ulong)src_row[pr] * H + base);
  half4 s = half4(*(device const packed_half4 *)(units[unit_of_row[pr]].blob + (proj ? O_USUH : O_GSUH) + base * 2u));
  float4 v = fwht128_sg32(float4(a * s), lid) * R_SCALE;
  *(device half4 *)(A + ((ulong)proj * p.cap + pr) * H + base) = half4(v);
}

template <uint NA, uint NR>
inline void pf_mma_k32_h(thread simdgroup_float8x8 (&acc)[NR][4], threadgroup const half *Ar, threadgroup const half *Bc) {
  for (uint kk = 0; kk < 32u; kk += 8u) {
    simdgroup_half8x8 a, b0, b1, b2, b3;
    simdgroup_load(b0, Bc + kk * 64u, 64);
    simdgroup_load(b1, Bc + kk * 64u + 8u, 64);
    simdgroup_load(b2, Bc + kk * 64u + 16u, 64);
    simdgroup_load(b3, Bc + kk * 64u + 24u, 64);
    for (uint q = 0; q < NA; q++) {
      simdgroup_load(a, Ar + (q * 8u) * 32u + kk, 32);
      simdgroup_multiply_accumulate(acc[q][0], a, b0, acc[q][0]);
      simdgroup_multiply_accumulate(acc[q][1], a, b1, acc[q][1]);
      simdgroup_multiply_accumulate(acc[q][2], a, b2, acc[q][2]);
      simdgroup_multiply_accumulate(acc[q][3], a, b3, acc[q][3]);
    }
  }
}

template <uint K, uint N>
inline void gemm_body_k4_fd(device const half *A, device const uchar *trb, device float *C,
                            uint r0, uint nv, uint n0, uint t, uint sg,
                            threadgroup half *As, threadgroup half *Bs, threadgroup float *Cs) {
  constexpr uint NT = N / 16u;
  const uint sgm = sg >> 1, sgn = sg & 1u;
  simdgroup_float8x8 acc[2][4];
  for (uint a = 0; a < 2; a++) for (uint b = 0; b < 4; b++) acc[a][b] = simdgroup_float8x8(0.f);
  const uint arow = t >> 2, apart = t & 3u;
  const uint lane = t & 31u, dc = lane >> 2, dq = lane & 3u;
  const uint na = nv > sgm * 16u ? min(2u, (nv - sgm * 16u + 7u) / 8u) : 0u;
  const device uint *tr = (const device uint *)trb;
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    *(threadgroup half4 *)(As + arow * 32u + apart * 8u)      = *(device const half4 *)(A + (ulong)(r0 + arow) * K + k0 + apart * 8u);
    *(threadgroup half4 *)(As + arow * 32u + apart * 8u + 4u) = *(device const half4 *)(A + (ulong)(r0 + arow) * K + k0 + apart * 8u + 4u);
    for (uint h = 0; h < 2u; h++) {
      half v[8];
      decode8_k4_h(tr + (((ulong)((k0 >> 4) + h) * NT + ((n0 >> 4) + sg)) << 5), lane, v);
      threadgroup half *dst = Bs + (h * 16u) * 64u + sg * 16u + dc;
      dst[(2u * dq + 0u) * 64u]      = v[0]; dst[(2u * dq + 1u) * 64u]      = v[1];
      dst[(2u * dq + 8u) * 64u]      = v[2]; dst[(2u * dq + 9u) * 64u]      = v[3];
      dst[(2u * dq + 0u) * 64u + 8u] = v[4]; dst[(2u * dq + 1u) * 64u + 8u] = v[5];
      dst[(2u * dq + 8u) * 64u + 8u] = v[6]; dst[(2u * dq + 9u) * 64u + 8u] = v[7];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      threadgroup const half *Ar = As + (sgm * 16u) * 32u;
      threadgroup const half *Bc = Bs + sgn * 32u;
      switch (na) {
        case 1: pf_mma_k32_h<1, 2>(acc, Ar, Bc); break;
        case 2: pf_mma_k32_h<2, 2>(acc, Ar, Bc); break;
        default: break;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint a = 0; a < 2; a++) for (uint b = 0; b < 4; b++)
    simdgroup_store(acc[a][b], Cs + (sgm * 16u + a * 8u) * 64u + sgn * 32u + b * 8u, 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = t; e < 32u * 16u; e += 128u) {
    uint r = e >> 4, c4 = e & 15u;
    if (r < nv) *(device float4 *)(C + (ulong)(r0 + r) * N + n0 + c4 * 4u) = *(threadgroup float4 *)(Cs + r * 64u + c4 * 4u);
  }
}

template <uint K, uint N>
inline void gemm_body_k4_fd64(device const half *A, device const uchar *trb, device float *C,
                              uint r0, uint nv, uint n0, uint t, uint sg,
                              threadgroup half *As, threadgroup half *Bs, threadgroup float *Cs) {
  constexpr uint NT = N / 16u;
  const uint sgm = sg >> 1, sgn = sg & 1u;
  simdgroup_float8x8 acc[4][4];
  for (uint a = 0; a < 4; a++) for (uint b = 0; b < 4; b++) acc[a][b] = simdgroup_float8x8(0.f);
  const uint arow = t >> 2, apart = t & 3u;
  const uint lane = t & 31u, dc = lane >> 2, dq = lane & 3u;
  const uint na = nv > sgm * 32u ? min(4u, (nv - sgm * 32u + 7u) / 8u) : 0u;
  const device uint *tr = (const device uint *)trb;
  for (uint k0 = 0; k0 < K; k0 += 32u) {
    for (uint hh = 0; hh < 2u; hh++) {
      const uint ar = arow + hh * 32u;
      *(threadgroup half4 *)(As + ar * 32u + apart * 8u)      = *(device const half4 *)(A + (ulong)(r0 + ar) * K + k0 + apart * 8u);
      *(threadgroup half4 *)(As + ar * 32u + apart * 8u + 4u) = *(device const half4 *)(A + (ulong)(r0 + ar) * K + k0 + apart * 8u + 4u);
    }
    for (uint h = 0; h < 2u; h++) {
      half v[8];
      decode8_k4_h(tr + (((ulong)((k0 >> 4) + h) * NT + ((n0 >> 4) + sg)) << 5), lane, v);
      threadgroup half *dst = Bs + (h * 16u) * 64u + sg * 16u + dc;
      dst[(2u * dq + 0u) * 64u]      = v[0]; dst[(2u * dq + 1u) * 64u]      = v[1];
      dst[(2u * dq + 8u) * 64u]      = v[2]; dst[(2u * dq + 9u) * 64u]      = v[3];
      dst[(2u * dq + 0u) * 64u + 8u] = v[4]; dst[(2u * dq + 1u) * 64u + 8u] = v[5];
      dst[(2u * dq + 8u) * 64u + 8u] = v[6]; dst[(2u * dq + 9u) * 64u + 8u] = v[7];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      threadgroup const half *Ar = As + (sgm * 32u) * 32u;
      threadgroup const half *Bc = Bs + sgn * 32u;
      switch (na) {
        case 1: pf_mma_k32_h<1, 4>(acc, Ar, Bc); break;
        case 2: pf_mma_k32_h<2, 4>(acc, Ar, Bc); break;
        case 3: pf_mma_k32_h<3, 4>(acc, Ar, Bc); break;
        case 4: pf_mma_k32_h<4, 4>(acc, Ar, Bc); break;
        default: break;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Single-pass FP32 epilogue (16 KiB TGM, ZERO FP16 overflow!)
  for (uint a = 0; a < 4; a++) for (uint b = 0; b < 4; b++)
    simdgroup_store(acc[a][b], Cs + (sgm * 32u + a * 8u) * 64u + sgn * 32u + b * 8u, 64);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint e = t; e < 64u * 16u; e += 128u) {
    uint r = e >> 4, c4 = e & 15u;
    if (r < nv) *(device float4 *)(C + (ulong)(r0 + r) * N + n0 + c4 * 4u) = *(threadgroup float4 *)(Cs + r * 64u + c4 * 4u);
  }
}

kernel void pf_gemm_gu_fd(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    constant PfParams   &p     [[buffer(3)]],
    device const PfUnit *units [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup float TGM[32 * 64]; // 8 KiB (As 32x32 half + Bs 32x64 half = 6 KiB, reused as Cs 32x64 float)
  threadgroup half *As = (threadgroup half *)TGM;
  threadgroup half *Bs = As + 32 * 32;
  const PfTile T = tiles[tg.y];
  const uint proj = tg.z;
  gemm_body_k4_fd<H, FF>(A + (ulong)proj * p.cap * H, units[T.u].blob + (proj ? O_UTR : O_GTR),
                         C + (ulong)proj * p.cap * FF, T.r0, T.nv, tg.x * 64u, t, sg, As, Bs, TGM);
}

kernel void pf_gemm_gu_fd64(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    constant PfParams   &p     [[buffer(3)]],
    device const PfUnit *units [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup float TGM[64 * 64]; // 16 KiB (As 64x32 half + Bs 32x64 half = 8 KiB, reused as Cs 64x64 float!)
  threadgroup half *As = (threadgroup half *)TGM;
  threadgroup half *Bs = As + 64 * 32;
  const PfTile T = tiles[tg.y];
  const uint proj = tg.z;
  gemm_body_k4_fd64<H, FF>(A + (ulong)proj * p.cap * H, units[T.u].blob + (proj ? O_UTR : O_GTR),
                           C + (ulong)proj * p.cap * FF, T.r0, T.nv, tg.x * 64u, t, sg, As, Bs, TGM);
}

kernel void pf_gemm_d_fd(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    device const PfUnit *units [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup float TGM[32 * 64];
  threadgroup half *As = (threadgroup half *)TGM;
  threadgroup half *Bs = As + 32 * 32;
  const PfTile T = tiles[tg.y];
  gemm_body_k4_fd<FF, H>(A, units[T.u].blob + O_DTR, C, T.r0, T.nv, tg.x * 64u, t, sg, As, Bs, TGM);
}

kernel void pf_gemm_d_fd64(
    device const half   *A     [[buffer(0)]],
    device float        *C     [[buffer(1)]],
    device const PfTile *tiles [[buffer(2)]],
    device const PfUnit *units [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint  t  [[thread_index_in_threadgroup]],
    uint  sg [[simdgroup_index_in_threadgroup]])
{
  threadgroup float TGM[64 * 64];
  threadgroup half *As = (threadgroup half *)TGM;
  threadgroup half *Bs = As + 64 * 32;
  const PfTile T = tiles[tg.y];
  gemm_body_k4_fd64<FF, H>(A, units[T.u].blob + O_DTR, C, T.r0, T.nv, tg.x * 64u, t, sg, As, Bs, TGM);
}

// Grid: (5, R, 1), TG 32 (register-only fwht128_sg32, ZERO barriers!)
kernel void pf_mid(
    device const PfUnit *units       [[buffer(0)]],
    device const uint   *unit_of_row [[buffer(1)]],
    device const float  *Cgu         [[buffer(2)]],
    device half         *Z           [[buffer(3)]],
    constant PfParams   &p           [[buffer(4)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  const uint blk = tg.x, pr = tg.y, base = blk * 128u + lid * 4u;
  device const uchar *blob = units[unit_of_row[pr]].blob;
  float4 cg = *(device const float4 *)(Cgu + (ulong)pr * FF + base);
  float4 cu = *(device const float4 *)(Cgu + ((ulong)p.cap + pr) * FF + base);
  float4 vg = fwht128_sg32(cg, lid) * INV * float4(half4(*(device const packed_half4 *)(blob + O_GSVH + base * 2u)));
  float4 vu = fwht128_sg32(cu, lid) * INV * float4(half4(*(device const packed_half4 *)(blob + O_USVH + base * 2u)));
  half4  z  = half4((vg / (float4(1.0f) + exp(-vg))) * vu);
  half4  ds = half4(*(device const packed_half4 *)(blob + O_DSUH + base * 2u));
  float4 v  = fwht128_sg32(float4(z * ds), lid) * R_SCALE;
  *(device half4 *)(Z + (ulong)pr * FF + base) = half4(v);
}

// Grid: (20, nt, 1), TG 32 (register-only fwht128_sg32, ZERO barriers!)
kernel void pf_comb(
    device const PfUnit *units       [[buffer(0)]],
    device const uint   *unit_of_row [[buffer(1)]],
    device const float  *Yd          [[buffer(2)]],
    device const uint   *touched     [[buffer(3)]],
    device const uint   *tptr        [[buffer(4)]],
    device const PfCp   *cps         [[buffer(5)]],
    device float        *y           [[buffer(6)]],
    uint2 tg  [[threadgroup_position_in_grid]],
    uint  lid [[thread_index_in_threadgroup]])
{
  const uint blk = tg.x, ti = tg.y, base = blk * 128u + lid * 4u;
  float4 acc = float4(0.0f);
  for (uint c = tptr[ti]; c < tptr[ti + 1]; c++) {
    PfCp cp = cps[c];
    float4 yd = *(device const float4 *)(Yd + (ulong)cp.pr * H + base);
    float4 dsv = float4(half4(*(device const packed_half4 *)(units[unit_of_row[cp.pr]].blob + O_DSVH + base * 2u)));
    acc += cp.w * (fwht128_sg32(yd, lid) * INV * dsv);
  }
  device float4 *yp = (device float4 *)(y + (ulong)touched[ti] * H + base);
  *yp = *yp + acc;
}
)MSL";

struct ColdGroup {
  uint32_t slot_idx;
  uint32_t cnt;
  uint32_t rows[4];
  float    ws[4];
  uint32_t _pad[2];
};

struct DispatchParams {
  uint32_t n_grps;
  uint32_t m_rows;
  uint64_t slot_stride;
  uint32_t chunk_slots;
  uint32_t _pad;
};

struct PfUnitH { uint64_t blob; uint32_t row0, nrows; };
struct PfParamsH { uint32_t nrows, cap, p0, p1; };
struct PfTileH { uint32_t u, r0, nv, pad; };
struct PfCpH { uint32_t pr; float w; };
struct ExtraPiece { uintptr_t base, end; id<MTLBuffer> buf; };

struct Exl3MetalK4 {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLCommandQueue> ka_queue;
  id<MTLComputePipelineState> p_had_gu, p_gu_sk, p_swiglu, p_dn_sk, p_dn_comb, p_ka;
  id<MTLComputePipelineState> p_pf_unq8, p_pf_pkq8, p_pf_unq4, p_pf_pkq4, p_pf_rot, p_pf_gu32, p_pf_gu64, p_pf_mid, p_pf_d32, p_pf_d64, p_pf_comb;
  id<MTLBuffer> arena_bufs[8];
  uintptr_t arena_base[8], arena_end[8];
  std::vector<ExtraPiece> extra_pieces;
  id<MTLBuffer> ka_buf;
  int n_chunks;
  uint32_t chunk_slots;
  uint64_t slot_stride;
  uint32_t max_jobs, max_rows;
  id<MTLBuffer> x_buf, jobs_buf, xh_gu_buf, part_gu_buf, xh_d_buf, part_d_buf, y_buf;

  // Streaming Prefill Scratch (allocated lazily on first pf_begin!)
  id<MTLBuffer> pf_x_h, pf_y, pf_q8;
  size_t pf_n_tok_cap = 0;
  int pf_cur_ntok = 0;
  id<MTLBuffer> pf_A, pf_C, pf_Z, pf_Yd;
  size_t pf_row_cap = 0;
  id<MTLBuffer> pf_tbl[2];
  size_t pf_tbl_cap[2] = {0, 0};
  id<MTLCommandBuffer> pf_begin_cb = nil;
  id<MTLCommandBuffer> pf_cb[2] = {nil, nil};

  // Async in-flight command buffer state (for overlapping Metal with B70 USB SRAM_HOT + Batch B submit!)
  id<MTLCommandBuffer> inflight_cb;
  int inflight_m;

  // Auto-idling M4 GPU keep-awake thread (active only within 100 ms of a real Metal dispatch -> 0W when idle!)
  std::atomic<bool> ka_stop{false};
  std::atomic<bool> ka_pause{false};
  std::atomic<int64_t> ka_last_ns{0};
  std::thread ka_thread;
};

static inline int64_t mono_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

extern "C" {

Exl3MetalK4 *exl3m_k4_create(void *arena_ptr, size_t arena_bytes, size_t slot_stride, int max_jobs, int max_rows) {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "exl3m_k4: no Metal device\n"); return nullptr; }
    NSError *err = nil;
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.fastMathEnabled = YES;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMetalSource] options:opts error:&err];
    if (!lib) {
      fprintf(stderr, "exl3m_k4: MSL compile failed: %s\n", [[err localizedDescription] UTF8String]);
      return nullptr;
    }
    auto mk = [&](const char *name) -> id<MTLComputePipelineState> {
      id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
      if (!fn) { fprintf(stderr, "exl3m_k4: missing fn %s\n", name); return nil; }
      NSError *e = nil;
      id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:fn error:&e];
      if (!ps) fprintf(stderr, "exl3m_k4: pso %s failed: %s\n", name, [[e localizedDescription] UTF8String]);
      return ps;
    };
    Exl3MetalK4 *ctx = new Exl3MetalK4();
    ctx->device = dev;
    ctx->queue = [dev newCommandQueue];
    ctx->ka_queue = [dev newCommandQueue];
    ctx->inflight_cb = nil;
    ctx->inflight_m = 0;
    ctx->p_had_gu = mk("k4_had_gu");
    ctx->p_gu_sk  = mk("k4_gu_splitk");
    ctx->p_swiglu = mk("k4_swiglu_hadd");
    ctx->p_dn_sk  = mk("k4_down_splitk");
    ctx->p_dn_comb = mk("k4_down_combine");
    ctx->p_ka      = mk("m4_keepawake_ping");
    ctx->p_pf_unq8 = mk("pf_unpack_q8_to_h");
    ctx->p_pf_pkq8 = mk("pf_pack_f32_to_q8");
    ctx->p_pf_unq4 = mk("pf_unpack_q4_to_h");
    ctx->p_pf_pkq4 = mk("pf_pack_f32_to_q4");
    ctx->p_pf_rot  = mk("pf_rot_in_h");
    ctx->p_pf_gu32 = mk("pf_gemm_gu_fd");
    ctx->p_pf_gu64 = mk("pf_gemm_gu_fd64");
    ctx->p_pf_mid  = mk("pf_mid");
    ctx->p_pf_d32  = mk("pf_gemm_d_fd");
    ctx->p_pf_d64  = mk("pf_gemm_d_fd64");
    ctx->p_pf_comb = mk("pf_comb");
    if (!ctx->p_had_gu || !ctx->p_gu_sk || !ctx->p_swiglu || !ctx->p_dn_sk || !ctx->p_dn_comb || !ctx->p_ka ||
        !ctx->p_pf_unq8 || !ctx->p_pf_pkq8 || !ctx->p_pf_unq4 || !ctx->p_pf_pkq4 || !ctx->p_pf_rot || !ctx->p_pf_gu32 || !ctx->p_pf_gu64 ||
        !ctx->p_pf_mid || !ctx->p_pf_d32 || !ctx->p_pf_d64 || !ctx->p_pf_comb) {
      delete ctx; return nullptr;
    }
    // Wrap host page-aligned arena in <= 2.4 GiB MTLBuffer chunks (each < Apple M4 8.88 GiB maxBufferLength!)
    uint32_t total_slots = (uint32_t)(arena_bytes / slot_stride);
    uint32_t cslots = 1024u; // 1024 * 2,490,368 = 2.375 GiB per chunk (up to 8 chunks = 8,192 slots = 19 GiB!)
    ctx->chunk_slots = cslots;
    ctx->n_chunks = (int)((total_slots + cslots - 1u) / cslots);
    if (ctx->n_chunks > 8) { fprintf(stderr, "exl3m_k4: too many chunks (%d > 8)\n", ctx->n_chunks); delete ctx; return nullptr; }
    for (int ci = 0; ci < 8; ++ci) {
      if (ci < ctx->n_chunks) {
        size_t s0 = (size_t)ci * cslots;
        size_t cnt = (s0 + cslots <= total_slots) ? cslots : (total_slots - s0);
        uint8_t *ptr = (uint8_t *)arena_ptr + s0 * slot_stride;
        size_t len = cnt * slot_stride;
        ctx->arena_bufs[ci] = [dev newBufferWithBytesNoCopy:ptr length:len
                                                    options:MTLResourceStorageModeShared deallocator:nil];
        if (!ctx->arena_bufs[ci]) {
          fprintf(stderr, "exl3m_k4: newBufferWithBytesNoCopy failed on chunk %d (%zu bytes)\n", ci, len);
          delete ctx; return nullptr;
        }
        ctx->arena_base[ci] = (uintptr_t)ptr;
        ctx->arena_end[ci]  = (uintptr_t)ptr + len;
      } else {
        ctx->arena_bufs[ci] = ctx->arena_bufs[0];
        ctx->arena_base[ci] = 0;
        ctx->arena_end[ci]  = 0;
      }
    }
    ctx->slot_stride = slot_stride;
    uint32_t max_grps = (max_jobs < 160) ? (uint32_t)max_jobs : 160u;
    ctx->max_jobs = max_grps;
    ctx->max_rows = max_rows;
    ctx->x_buf       = [dev newBufferWithLength:(size_t)max_rows * 2560 * 2 options:MTLResourceStorageModeShared];
    ctx->jobs_buf    = [dev newBufferWithLength:(size_t)max_grps * sizeof(ColdGroup) options:MTLResourceStorageModeShared];
    ctx->xh_gu_buf   = [dev newBufferWithLength:(size_t)max_grps * 2 * 4 * 2560 * 2 options:MTLResourceStorageModePrivate];
    ctx->part_gu_buf = [dev newBufferWithLength:(size_t)max_grps * 2 * 8 * 4 * 640 * 4 options:MTLResourceStorageModePrivate];
    ctx->xh_d_buf    = [dev newBufferWithLength:(size_t)max_grps * 4 * 640 * 2 options:MTLResourceStorageModePrivate];
    ctx->part_d_buf  = [dev newBufferWithLength:(size_t)max_grps * 4 * 4 * 2560 * 4 options:MTLResourceStorageModePrivate];
    ctx->y_buf       = [dev newBufferWithLength:(size_t)max_rows * 2560 * 4 options:MTLResourceStorageModeShared];
    ctx->ka_buf      = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];

    const char *ka_env = getenv("B70_METAL_KEEPAWAKE");
    int ka_on = (ka_env && ka_env[0] == '0') ? 0 : 1;
    if (ka_on) {
      ctx->ka_stop.store(false);
      ctx->ka_pause.store(false);
      ctx->ka_last_ns.store(0);
      ctx->ka_thread = std::thread([ctx]() {
        uint32_t iters = 8000u;
        while (!ctx->ka_stop.load(std::memory_order_relaxed)) {
          int64_t last = ctx->ka_last_ns.load(std::memory_order_relaxed);
          int64_t now  = mono_ns();
          if (last > 0 && (now - last) < 100000000LL) { // Active within last 100 ms
            if (!ctx->ka_pause.load(std::memory_order_relaxed)) {
              @autoreleasepool {
                id<MTLCommandBuffer> cb = [ctx->ka_queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ctx->p_ka];
                [enc setBuffer:ctx->ka_buf offset:0 atIndex:0];
                [enc setBytes:&iters length:4 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(80, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
              }
            }
            usleep(250);
          } else {
            usleep(5000); // Idle: 5ms sleep, zero GPU activity!
          }
        }
      });
    }
    return ctx;
  }
}

const char *exl3m_k4_device_name(Exl3MetalK4 *ctx) {
  return [[ctx->device name] UTF8String];
}

int exl3m_k4_submit_async(Exl3MetalK4 *ctx, const uint16_t *x_fp16, int m_rows,
                          int n_jobs, const uint32_t *slot_idx, const uint32_t *row_idx, const float *weights) {
  if (n_jobs == 0) {
    ctx->inflight_cb = nil;
    ctx->inflight_m = m_rows;
    return 0;
  }
  if (n_jobs > 256 || m_rows > (int)ctx->max_rows) return -1;
  ctx->ka_last_ns.store(mono_ns(), std::memory_order_relaxed);
  ctx->ka_pause.store(true, std::memory_order_relaxed);
  @autoreleasepool {
    memcpy([ctx->x_buf contents], x_fp16, (size_t)m_rows * 2560 * 2);
    ColdGroup *grps = (ColdGroup *)[ctx->jobs_buf contents];
    uint32_t n_grps = 0;
    for (int i = 0; i < n_jobs; ++i) {
      uint32_t sl = slot_idx[i];
      int found = -1;
      for (int g = (int)n_grps - 1; g >= 0; --g) {
        if (grps[g].slot_idx == sl && grps[g].cnt < 4u) { found = g; break; }
      }
      if (found < 0) {
        if (n_grps >= ctx->max_jobs) return -1;
        found = (int)n_grps++;
        memset(&grps[found], 0, sizeof(ColdGroup));
        grps[found].slot_idx = sl;
      }
      uint32_t t = grps[found].cnt++;
      grps[found].rows[t] = row_idx[i];
      grps[found].ws[t]   = weights[i];
    }
    DispatchParams dp = {n_grps, (uint32_t)m_rows, ctx->slot_stride, ctx->chunk_slots, 0u};
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    for (int ci = 0; ci < 8; ++ci) [enc setBuffer:ctx->arena_bufs[ci] offset:0 atIndex:(5 + ci)];

    [enc setComputePipelineState:ctx->p_had_gu];
    [enc setBuffer:ctx->x_buf offset:0 atIndex:0];
    [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc setBuffer:ctx->xh_gu_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(20, 2, n_grps) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ctx->p_gu_sk];
    [enc setBuffer:ctx->xh_gu_buf offset:0 atIndex:0];
    [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc setBuffer:ctx->part_gu_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(40, 2, n_grps * 8) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ctx->p_swiglu];
    [enc setBuffer:ctx->part_gu_buf offset:0 atIndex:0];
    [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc setBuffer:ctx->xh_d_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(5, n_grps, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ctx->p_dn_sk];
    [enc setBuffer:ctx->xh_d_buf offset:0 atIndex:0];
    [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc setBuffer:ctx->part_d_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(160, n_grps * 4, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ctx->p_dn_comb];
    [enc setBuffer:ctx->part_d_buf offset:0 atIndex:0];
    [enc setBuffer:ctx->jobs_buf offset:0 atIndex:2];
    [enc setBytes:&dp length:sizeof(dp) atIndex:3];
    [enc setBuffer:ctx->y_buf offset:0 atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(20, m_rows, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc endEncoding];
    [cb commit];
    ctx->inflight_cb = cb;
    ctx->inflight_m = m_rows;
    return 0;
  }
}

int exl3m_k4_wait(Exl3MetalK4 *ctx, float *y_out_fp32, double *gpu_ms_out) {
  if (!ctx->inflight_cb) {
    if (ctx->inflight_m > 0) memset(y_out_fp32, 0, (size_t)ctx->inflight_m * 2560 * sizeof(float));
    if (gpu_ms_out) *gpu_ms_out = 0.0;
    return 0;
  }
  @autoreleasepool {
    id<MTLCommandBuffer> cb = ctx->inflight_cb;
    ctx->inflight_cb = nil;
    [cb waitUntilCompleted];
    ctx->ka_last_ns.store(mono_ns(), std::memory_order_relaxed);
    ctx->ka_pause.store(false, std::memory_order_relaxed);
    if (cb.status != MTLCommandBufferStatusCompleted) {
      fprintf(stderr, "exl3m_k4: CB error: %s\n", [[cb.error localizedDescription] UTF8String]);
      return -2;
    }
    if (gpu_ms_out) *gpu_ms_out = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    memcpy(y_out_fp32, [ctx->y_buf contents], (size_t)ctx->inflight_m * 2560 * sizeof(float));
    return 0;
  }
}

int exl3m_k4_run(Exl3MetalK4 *ctx, const uint16_t *x_fp16, int m_rows,
                 int n_jobs, const uint32_t *slot_idx, const uint32_t *row_idx, const float *weights,
                 float *y_out_fp32, double *gpu_ms_out) {
  int rc = exl3m_k4_submit_async(ctx, x_fp16, m_rows, n_jobs, slot_idx, row_idx, weights);
  if (rc != 0) return rc;
  return exl3m_k4_wait(ctx, y_out_fp32, gpu_ms_out);
}

void exl3m_k4_destroy(Exl3MetalK4 *ctx) {
  if (!ctx) return;
  ctx->ka_stop.store(true, std::memory_order_relaxed);
  if (ctx->ka_thread.joinable()) ctx->ka_thread.join();
  @autoreleasepool {
    ctx->inflight_cb = nil;
    ctx->pf_begin_cb = nil;
    ctx->pf_cb[0] = nil;
    ctx->pf_cb[1] = nil;
    delete ctx;
  }
}

// =================================================================================================
// Streaming K=4 Fused-Decode simdgroup_matrix Prefill API
// =================================================================================================
int exl3m_k4_register_extra(Exl3MetalK4 *ctx, void *base, size_t len) {
  @autoreleasepool {
    id<MTLBuffer> buf = [ctx->device newBufferWithBytesNoCopy:base length:len
                                                      options:MTLResourceStorageModeShared deallocator:nil];
    if (!buf) { fprintf(stderr, "exl3m_k4: register_extra failed (%zu bytes)\n", len); return -1; }
    ctx->extra_pieces.push_back({(uintptr_t)base, (uintptr_t)base + len, buf});
    return 0;
  }
}

static bool resolve_blob_addr(Exl3MetalK4 *ctx, const void *ptr, uint64_t &gpu_addr, id<MTLBuffer> __strong &buf_out) {
  uintptr_t a = (uintptr_t)ptr;
  for (int ci = 0; ci < ctx->n_chunks; ++ci) {
    if (a >= ctx->arena_base[ci] && a + 2476812ULL <= ctx->arena_end[ci]) {
      gpu_addr = ctx->arena_bufs[ci].gpuAddress + (a - ctx->arena_base[ci]);
      buf_out = ctx->arena_bufs[ci];
      return true;
    }
  }
  for (auto &ep : ctx->extra_pieces) {
    if (a >= ep.base && a + 2476812ULL <= ep.end) {
      gpu_addr = ep.buf.gpuAddress + (a - ep.base);
      buf_out = ep.buf;
      return true;
    }
  }
  return false;
}

int exl3m_k4_pf_begin(Exl3MetalK4 *ctx, const void *x_in, int n_tok, int is_q8) {
  if (n_tok < 1 || n_tok > 32768) return -1;
  ctx->ka_last_ns.store(mono_ns(), std::memory_order_relaxed);
  ctx->ka_pause.store(true, std::memory_order_relaxed);
  @autoreleasepool {
    if ((size_t)n_tok > ctx->pf_n_tok_cap) {
      size_t cap = std::max<size_t>((size_t)n_tok, 2048);
      ctx->pf_x_h = [ctx->device newBufferWithLength:cap * 2560ULL * 2ULL options:MTLResourceStorageModeShared];
      ctx->pf_y   = [ctx->device newBufferWithLength:cap * 2560ULL * 4ULL options:MTLResourceStorageModeShared];
      ctx->pf_q8  = [ctx->device newBufferWithLength:cap * 2720ULL        options:MTLResourceStorageModeShared];
      if (!ctx->pf_x_h || !ctx->pf_y || !ctx->pf_q8) return -2;
      ctx->pf_n_tok_cap = cap;
    }
    if (ctx->pf_row_cap < 4160) {
      size_t rcap = 4160;
      ctx->pf_A  = [ctx->device newBufferWithLength:2ULL * rcap * 2560ULL * 2ULL options:MTLResourceStorageModePrivate];
      ctx->pf_C  = [ctx->device newBufferWithLength:2ULL * rcap * 640ULL  * 4ULL options:MTLResourceStorageModePrivate];
      ctx->pf_Z  = [ctx->device newBufferWithLength:rcap * 640ULL  * 2ULL       options:MTLResourceStorageModePrivate];
      ctx->pf_Yd = [ctx->device newBufferWithLength:rcap * 2560ULL * 4ULL       options:MTLResourceStorageModePrivate];
      if (!ctx->pf_A || !ctx->pf_C || !ctx->pf_Z || !ctx->pf_Yd) return -3;
      ctx->pf_row_cap = rcap;
    }
    ctx->pf_cur_ntok = n_tok;
    if (is_q8 == 1)      memcpy([ctx->pf_q8 contents], x_in, (size_t)n_tok * 2720ULL);
    else if (is_q8 == 2) memcpy([ctx->pf_q8 contents], x_in, (size_t)n_tok * 1440ULL);
    else                 memcpy([ctx->pf_x_h contents], x_in, (size_t)n_tok * 2560ULL * 2ULL);

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl fillBuffer:ctx->pf_y range:NSMakeRange(0, (size_t)n_tok * 2560ULL * 4ULL) value:0];
    [bl endEncoding];
    if (is_q8 == 1 || is_q8 == 2) {
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setComputePipelineState:(is_q8 == 2 ? ctx->p_pf_unq4 : ctx->p_pf_unq8)];
      [en setBuffer:ctx->pf_q8 offset:0 atIndex:0];
      [en setBuffer:ctx->pf_x_h offset:0 atIndex:1];
      [en dispatchThreadgroups:MTLSizeMake(80, (NSUInteger)n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [en endEncoding];
    }
    [cb commit];
    ctx->pf_begin_cb = cb;
    return 0;
  }
}

int exl3m_k4_pf_wait_begin(Exl3MetalK4 *ctx, double *gpu_ms_out) {
  @autoreleasepool {
    if (ctx->pf_begin_cb) {
      id<MTLCommandBuffer> cb = ctx->pf_begin_cb; ctx->pf_begin_cb = nil;
      [cb waitUntilCompleted];
      if (gpu_ms_out) *gpu_ms_out += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    return 0;
  }
}

const uint16_t *exl3m_k4_pf_x_ptr(Exl3MetalK4 *ctx) {
  return (const uint16_t *)[ctx->pf_x_h contents];
}

float *exl3m_k4_pf_y_ptr(Exl3MetalK4 *ctx) {
  return (float *)[ctx->pf_y contents];
}

int exl3m_k4_pf_wait_slot(Exl3MetalK4 *ctx, int tbl_slot, double *gpu_ms_out) {
  if (tbl_slot < 0 || tbl_slot > 1) return -1;
  @autoreleasepool {
    id<MTLCommandBuffer> cb = ctx->pf_cb[tbl_slot];
    if (!cb) return 0;
    ctx->pf_cb[tbl_slot] = nil;
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) {
      fprintf(stderr, "exl3m_k4_pf: CB error: %s\n", [[cb.error localizedDescription] UTF8String]);
      return -2;
    }
    if (gpu_ms_out) *gpu_ms_out += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    return 0;
  }
}

int exl3m_k4_pf_submit_batch(Exl3MetalK4 *ctx, int tbl_slot, int n_units, const void *const *unit_ptrs,
                             int n_pairs, const int32_t *pair_u, const int32_t *pair_row, const float *pair_w) {
  if (tbl_slot < 0 || tbl_slot > 1 || n_units <= 0 || n_pairs <= 0) return 0;
  ctx->ka_last_ns.store(mono_ns(), std::memory_order_relaxed);
  ctx->ka_pause.store(true, std::memory_order_relaxed);
  @autoreleasepool {
    if (ctx->pf_cb[tbl_slot]) {
      // Wait for prior use of this table slot before overwriting pf_tbl[tbl_slot]
      id<MTLCommandBuffer> prev = ctx->pf_cb[tbl_slot];
      ctx->pf_cb[tbl_slot] = nil;
      [prev waitUntilCompleted];
    }
    const int n_tok = ctx->pf_cur_ntok;
    // Counting sort pairs by unit index 0..n_units-1
    std::vector<uint32_t> ucnt((size_t)n_units + 1, 0);
    for (int p = 0; p < n_pairs; ++p) ucnt[(size_t)pair_u[p] + 1]++;
    for (int u = 0; u < n_units; ++u) ucnt[(size_t)u + 1] += ucnt[(size_t)u];
    std::vector<uint32_t> order((size_t)n_pairs);
    {
      std::vector<uint32_t> fill(ucnt.begin(), ucnt.end() - 1);
      for (int p = 0; p < n_pairs; ++p) order[fill[(size_t)pair_u[p]]++] = (uint32_t)p;
    }
    std::vector<int> active_u;
    active_u.reserve(n_units);
    for (int u = 0; u < n_units; ++u) if (ucnt[u + 1] > ucnt[u]) active_u.push_back(u);
    if (active_u.empty()) return 0;

    // Resolve GPU addresses & collect unique MTLBuffers
    std::vector<uint64_t> u_addr(active_u.size());
    std::vector<id<MTLBuffer>> used_bufs;
    for (size_t i = 0; i < active_u.size(); ++i) {
      id<MTLBuffer> b = nil;
      if (!resolve_blob_addr(ctx, unit_ptrs[active_u[i]], u_addr[i], b)) {
        fprintf(stderr, "exl3m_k4_pf: unregistered blob ptr %p (u=%d)\n", unit_ptrs[active_u[i]], active_u[i]);
        return -3;
      }
      bool dup = false;
      for (auto &x : used_bufs) if (x == b) { dup = true; break; }
      if (!dup) used_bufs.push_back(b);
    }

    // Partition active units into super-chunks of <= 8192 rows (2x fewer pf_comb passes over pf_y!)
    constexpr uint32_t CHUNK_ROWS = 8192u;
    struct Sup { size_t i0, i1; uint32_t rows; };
    std::vector<Sup> sups;
    {
      size_t i0 = 0; uint32_t rows = 0;
      for (size_t i = 0; i < active_u.size(); ++i) {
        uint32_t nr = ucnt[active_u[i] + 1] - ucnt[active_u[i]];
        if (i > i0 && rows + nr > CHUNK_ROWS) { sups.push_back({i0, i, rows}); i0 = i; rows = 0; }
        rows += nr;
      }
      sups.push_back({i0, active_u.size(), rows});
    }
    uint32_t max_rows = 0;
    size_t tbl_need = 4096;
    for (auto &sp : sups) {
      max_rows = std::max(max_rows, sp.rows);
      size_t G = sp.i1 - sp.i0, R = sp.rows;
      tbl_need += 2048 + G * 16 + R * 8 + (R / 32 + G + 2) * 32 + R * 16 + (size_t)n_tok * 4;
    }
    if (max_rows + 64 > ctx->pf_row_cap) {
      size_t rcap = max_rows + 64;
      ctx->pf_A  = [ctx->device newBufferWithLength:2ULL * rcap * 2560ULL * 2ULL options:MTLResourceStorageModePrivate];
      ctx->pf_C  = [ctx->device newBufferWithLength:2ULL * rcap * 640ULL  * 4ULL options:MTLResourceStorageModePrivate];
      ctx->pf_Z  = [ctx->device newBufferWithLength:rcap * 640ULL  * 2ULL       options:MTLResourceStorageModePrivate];
      ctx->pf_Yd = [ctx->device newBufferWithLength:rcap * 2560ULL * 4ULL       options:MTLResourceStorageModePrivate];
      ctx->pf_row_cap = rcap;
    }
    if (tbl_need > ctx->pf_tbl_cap[tbl_slot]) {
      size_t ncap = std::max(tbl_need, ctx->pf_tbl_cap[tbl_slot] + ctx->pf_tbl_cap[tbl_slot] / 2);
      ctx->pf_tbl[tbl_slot] = [ctx->device newBufferWithLength:(ncap + 255) & ~(size_t)255 options:MTLResourceStorageModeShared];
      ctx->pf_tbl_cap[tbl_slot] = ncap;
    }

    char *tbl = (char *)[ctx->pf_tbl[tbl_slot] contents];
    size_t toff = 0;
    auto take = [&](size_t n) { toff = (toff + 255) & ~(size_t)255; size_t o = toff; toff += n; return o; };
    std::vector<int32_t> row_slot((size_t)n_tok, -1);

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
    for (auto &b : used_bufs) [en useResource:b usage:MTLResourceUsageRead];
    const MTLSize tg32  = MTLSizeMake(32, 1, 1);
    const MTLSize tg128 = MTLSizeMake(128, 1, 1);

    for (auto &sp : sups) {
      const size_t G = sp.i1 - sp.i0;
      const uint32_t R = sp.rows;
      size_t o_units = take(G * sizeof(PfUnitH));
      size_t o_uor   = take((size_t)R * 4);
      size_t o_src   = take((size_t)R * 4);
      size_t ntiles_max = (size_t)R / 32 + G + 2;
      size_t o_t32   = take(ntiles_max * sizeof(PfTileH));
      size_t o_t64   = take(ntiles_max * sizeof(PfTileH));

      PfUnitH *U = (PfUnitH *)(tbl + o_units);
      uint32_t *uor = (uint32_t *)(tbl + o_uor);
      int32_t *src = (int32_t *)(tbl + o_src);
      PfTileH *t32 = (PfTileH *)(tbl + o_t32);
      PfTileH *t64 = (PfTileH *)(tbl + o_t64);
      uint32_t n32 = 0, n64 = 0, pr = 0;
      std::vector<float> pw(R);
      std::vector<uint32_t> prow(R);

      for (size_t g = 0; g < G; ++g) {
        int u = active_u[sp.i0 + g];
        uint32_t nr = ucnt[u + 1] - ucnt[u];
        U[g] = { u_addr[sp.i0 + g], pr, nr };
        for (uint32_t i = 0; i < nr; ++i, ++pr) {
          uint32_t p = order[ucnt[u] + i];
          uor[pr] = (uint32_t)g;
          src[pr] = pair_row[p];
          pw[pr]  = pair_w[p];
          prow[pr] = (uint32_t)pair_row[p];
        }
        uint32_t r = 0;
        while (r < nr) {
          uint32_t rem = nr - r;
          if (rem > 32) { t64[n64++] = {(uint32_t)g, U[g].row0 + r, std::min<uint32_t>(64, rem), 0}; r += 64; }
          else          { t32[n32++] = {(uint32_t)g, U[g].row0 + r, rem, 0}; r += 32; }
        }
      }

      PfParamsH pp = { R, (uint32_t)ctx->pf_row_cap, 0, 0 };
      [en setComputePipelineState:ctx->p_pf_rot];
      [en setBuffer:ctx->pf_x_h offset:0 atIndex:0];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:1];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_uor   atIndex:2];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_src   atIndex:3];
      [en setBuffer:ctx->pf_A offset:0 atIndex:4];
      [en setBytes:&pp length:sizeof(pp) atIndex:5];
      [en dispatchThreadgroups:MTLSizeMake(20, R, 2) threadsPerThreadgroup:tg32];

      if (n32) {
        [en setComputePipelineState:ctx->p_pf_gu32];
        [en setBuffer:ctx->pf_A offset:0 atIndex:0];
        [en setBuffer:ctx->pf_C offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t32 atIndex:2];
        [en setBytes:&pp length:sizeof(pp) atIndex:3];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:4];
        [en dispatchThreadgroups:MTLSizeMake(10, n32, 2) threadsPerThreadgroup:tg128];
      }
      if (n64) {
        [en setComputePipelineState:ctx->p_pf_gu64];
        [en setBuffer:ctx->pf_A offset:0 atIndex:0];
        [en setBuffer:ctx->pf_C offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t64 atIndex:2];
        [en setBytes:&pp length:sizeof(pp) atIndex:3];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:4];
        [en dispatchThreadgroups:MTLSizeMake(10, n64, 2) threadsPerThreadgroup:tg128];
      }

      [en setComputePipelineState:ctx->p_pf_mid];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:0];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_uor   atIndex:1];
      [en setBuffer:ctx->pf_C offset:0 atIndex:2];
      [en setBuffer:ctx->pf_Z offset:0 atIndex:3];
      [en setBytes:&pp length:sizeof(pp) atIndex:4];
      [en dispatchThreadgroups:MTLSizeMake(5, R, 1) threadsPerThreadgroup:tg32];

      if (n32) {
        [en setComputePipelineState:ctx->p_pf_d32];
        [en setBuffer:ctx->pf_Z offset:0 atIndex:0];
        [en setBuffer:ctx->pf_Yd offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t32 atIndex:2];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:3];
        [en dispatchThreadgroups:MTLSizeMake(40, n32, 1) threadsPerThreadgroup:tg128];
      }
      if (n64) {
        [en setComputePipelineState:ctx->p_pf_d64];
        [en setBuffer:ctx->pf_Z offset:0 atIndex:0];
        [en setBuffer:ctx->pf_Yd offset:0 atIndex:1];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_t64 atIndex:2];
        [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units atIndex:3];
        [en dispatchThreadgroups:MTLSizeMake(40, n64, 1) threadsPerThreadgroup:tg128];
      }

      // CSR combine into pf_y (+=)
      size_t o_touched = take((size_t)R * 4);
      size_t o_tptr    = take(((size_t)R + 1) * 4);
      size_t o_cps     = take((size_t)R * sizeof(PfCpH));
      uint32_t *touched = (uint32_t *)(tbl + o_touched);
      uint32_t *tptr    = (uint32_t *)(tbl + o_tptr);
      PfCpH *cps        = (PfCpH *)(tbl + o_cps);
      uint32_t nt = 0;
      for (uint32_t i = 0; i < R; ++i) {
        int32_t &rs = row_slot[prow[i]];
        if (rs < 0) { rs = (int32_t)nt; touched[nt++] = prow[i]; }
      }
      std::vector<uint32_t> cnt(nt + 1, 0);
      for (uint32_t i = 0; i < R; ++i) cnt[(size_t)row_slot[prow[i]] + 1]++;
      for (uint32_t i = 0; i < nt; ++i) cnt[i + 1] += cnt[i];
      memcpy(tptr, cnt.data(), ((size_t)nt + 1) * 4);
      {
        std::vector<uint32_t> fill(cnt.begin(), cnt.end() - 1);
        for (uint32_t i = 0; i < R; ++i) cps[fill[(size_t)row_slot[prow[i]]]++] = { i, pw[i] };
      }
      for (uint32_t i = 0; i < nt; ++i) row_slot[touched[i]] = -1;

      [en setComputePipelineState:ctx->p_pf_comb];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_units   atIndex:0];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_uor     atIndex:1];
      [en setBuffer:ctx->pf_Yd offset:0 atIndex:2];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_touched atIndex:3];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_tptr    atIndex:4];
      [en setBuffer:ctx->pf_tbl[tbl_slot] offset:o_cps     atIndex:5];
      [en setBuffer:ctx->pf_y offset:0 atIndex:6];
      if (nt) [en dispatchThreadgroups:MTLSizeMake(20, nt, 1) threadsPerThreadgroup:tg32];
    }

    [en endEncoding];
    [cb commit];
    ctx->pf_cb[tbl_slot] = cb;
    return 0;
  }
}

int exl3m_k4_pf_wait_compute(Exl3MetalK4 *ctx, double *gpu_ms_out) {
  @autoreleasepool {
    double gms = 0.0;
    if (ctx->pf_begin_cb) {
      id<MTLCommandBuffer> cb = ctx->pf_begin_cb; ctx->pf_begin_cb = nil;
      [cb waitUntilCompleted];
      gms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
    }
    for (int s = 0; s < 2; ++s) {
      if (ctx->pf_cb[s]) {
        id<MTLCommandBuffer> cb = ctx->pf_cb[s]; ctx->pf_cb[s] = nil;
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
          fprintf(stderr, "exl3m_k4_pf_wait_compute: CB error: %s\n", [[cb.error localizedDescription] UTF8String]);
          return -2;
        }
        gms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
      }
    }
    if (gpu_ms_out) *gpu_ms_out += gms;
    return 0;
  }
}

int exl3m_k4_pf_pack_out(Exl3MetalK4 *ctx, void *y_out, int is_q8, double *gpu_ms_out) {
  @autoreleasepool {
    double gms = 0.0;
    const int n_tok = ctx->pf_cur_ntok;
    if (is_q8 == 1 || is_q8 == 2) {
      id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
      id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
      [en setComputePipelineState:(is_q8 == 2 ? ctx->p_pf_pkq4 : ctx->p_pf_pkq8)];
      [en setBuffer:ctx->pf_y  offset:0 atIndex:0];
      [en setBuffer:ctx->pf_q8 offset:0 atIndex:1];
      [en dispatchThreadgroups:MTLSizeMake(80, (NSUInteger)n_tok, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
      [en endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      gms += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
      memcpy(y_out, [ctx->pf_q8 contents], (size_t)n_tok * (is_q8 == 2 ? 1440ULL : 2720ULL));
    } else {
      memcpy(y_out, [ctx->pf_y contents], (size_t)n_tok * 2560ULL * 4ULL);
    }
    ctx->ka_last_ns.store(mono_ns(), std::memory_order_relaxed);
    ctx->ka_pause.store(false, std::memory_order_relaxed);
    if (gpu_ms_out) *gpu_ms_out += gms;
    return 0;
  }
}

int exl3m_k4_pf_finish(Exl3MetalK4 *ctx, void *y_out, int is_q8, double *gpu_ms_out) {
  int rc = exl3m_k4_pf_wait_compute(ctx, gpu_ms_out);
  if (rc != 0) return rc;
  return exl3m_k4_pf_pack_out(ctx, y_out, is_q8, gpu_ms_out);
}

} // extern "C"
