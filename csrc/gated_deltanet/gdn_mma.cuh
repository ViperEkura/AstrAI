/*
 * Shared device primitives for the Gated DeltaNet chunk kernels.
 *
 * All matrix work uses the m16n8k16 bf16->fp32 tensor-core atom with fp32
 * accumulation.  Operands live in padded shared-memory tiles: A is row-major
 * [M, K] and B is addressed either through its transposed [N, K] copy or
 * directly from a row-major [K, N] tile (the transposing loaders read the two
 * packed halves separately).  Fragment layouts follow the PTX contract:
 *   A: a0 (row gid,   col 2t), a1 (row gid+8, col 2t),
 *      a2 (row gid,   col 2t+8), a3 (row gid+8, col 2t+8)
 *   B: b0 (k 2t, n gid; k 2t+1, n gid), b1 (k 2t+8, n gid; k 2t+9, n gid)
 *   C: c0/c1 (row gid, col 2t/2t+1), c2/c3 (row gid+8, same cols)
 *
 * The loaders assume every shared tile starts 16-byte aligned and every row
 * stride is even (all strides here are).
 */

#pragma once

#include <cuda_bf16.h>
#include <cstdint>

#include <utils/define.cuh>

namespace astrai::gdn {

using bf16 = __nv_bfloat16;

// Shared strides (in elements).  Padding keeps the 16-byte rows and spreads
// the bank accesses of the 128-wide and 64-wide tiles.
constexpr int kStride128 = 128 + 8; // bf16 tiles [.., 128]
constexpr int kStride64 = 64 + 8;   // bf16 tiles [.., 64]
constexpr int kStrideF64 = 64 + 4;  // fp32 tiles [.., 64]
constexpr int kStrideV = 64 + 8;    // bf16 value tiles [.., 64]

__device__ __forceinline__ float to_f32(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 to_bf16(float x) { return __float2bfloat16(x); }

__device__ __forceinline__ unsigned pack2f(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<unsigned*>(&p);
}

__device__ __forceinline__ unsigned pack2bf(bf16 a, bf16 b) {
    __nv_bfloat162 p;
    p.x = a;
    p.y = b;
    return *reinterpret_cast<unsigned*>(&p);
}

__device__ __forceinline__ float2 unpack2(unsigned bits) {
    __nv_bfloat162 p = *reinterpret_cast<__nv_bfloat162*>(&bits);
    return __bfloat1622float2(p);
}

__device__ __forceinline__ void mma_bf16(float d[4],
                                         const unsigned a[4],
                                         const unsigned b[2],
                                         const float c[4]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
                   "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void mma_acc(float c[4], const unsigned a[4], const unsigned b[2]) {
    float d[4];
    mma_bf16(d, a, b, c);
    c[0] = d[0];
    c[1] = d[1];
    c[2] = d[2];
    c[3] = d[3];
}

__device__ __forceinline__ unsigned ldu(const bf16* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

// A fragment from a row-major [M, K] bf16 tile.
__device__ __forceinline__ void ld_a(unsigned a[4],
                                     const bf16* s,
                                     int ld,
                                     int row,
                                     int col,
                                     int lane) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = col + 2 * tid;
    a[0] = ldu(s + (row + gid) * ld + off);
    a[1] = ldu(s + (row + gid + 8) * ld + off);
    a[2] = ldu(s + (row + gid) * ld + off + 8);
    a[3] = ldu(s + (row + gid + 8) * ld + off + 8);
}

// A fragment with per-row output scaling (row scale supplied by the caller as
// two floats for the lane's two rows).
__device__ __forceinline__ void ld_a_scaled(unsigned a[4],
                                            const bf16* s,
                                            int ld,
                                            int row,
                                            int col,
                                            int lane,
                                            float scale_row0,
                                            float scale_row1) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = col + 2 * tid;
    float2 v0 = unpack2(ldu(s + (row + gid) * ld + off));
    float2 v1 = unpack2(ldu(s + (row + gid + 8) * ld + off));
    float2 v2 = unpack2(ldu(s + (row + gid) * ld + off + 8));
    float2 v3 = unpack2(ldu(s + (row + gid + 8) * ld + off + 8));
    a[0] = pack2f(v0.x * scale_row0, v0.y * scale_row0);
    a[1] = pack2f(v1.x * scale_row1, v1.y * scale_row1);
    a[2] = pack2f(v2.x * scale_row0, v2.y * scale_row0);
    a[3] = pack2f(v3.x * scale_row1, v3.y * scale_row1);
}

// B fragment where the tile is stored as [N, K] row-major (B^T).
__device__ __forceinline__ void ld_bt(unsigned b[2],
                                      const bf16* bt,
                                      int ld,
                                      int n,
                                      int k,
                                      int lane) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = k + 2 * tid;
    b[0] = ldu(bt + (n + gid) * ld + off);
    b[1] = ldu(bt + (n + gid) * ld + off + 8);
}

// B fragment where the tile is stored row-major [K, N].
__device__ __forceinline__ void ld_b_row(unsigned b[2],
                                         const bf16* bmat,
                                         int ld,
                                         int k,
                                         int n,
                                         int lane) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int col = n + gid;
    const int r0 = k + 2 * tid;
    b[0] = pack2bf(bmat[r0 * ld + col], bmat[(r0 + 1) * ld + col]);
    b[1] = pack2bf(bmat[(r0 + 8) * ld + col], bmat[(r0 + 9) * ld + col]);
}

// B fragment from a row-major [K, N] fp32 tile, rounded to bf16 on the fly.
__device__ __forceinline__ void ld_b_row_f32(unsigned b[2],
                                             const float* bmat,
                                             int ld,
                                             int k,
                                             int n,
                                             int lane) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int col = n + gid;
    const int r0 = k + 2 * tid;
    b[0] = pack2f(bmat[r0 * ld + col], bmat[(r0 + 1) * ld + col]);
    b[1] = pack2f(bmat[(r0 + 8) * ld + col], bmat[(r0 + 9) * ld + col]);
}

// B fragment from a row-major [K, N] bf16 tile with per-K-row beta scaling.
__device__ __forceinline__ void ld_b_row_beta(unsigned b[2],
                                              const bf16* bmat,
                                              int ld,
                                              int k,
                                              int n,
                                              int lane,
                                              const float* beta) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int col = n + gid;
    const int r0 = k + 2 * tid;
    const float b0 = beta[r0];
    const float b1 = beta[r0 + 1];
    const float b8 = beta[r0 + 8];
    const float b9 = beta[r0 + 9];
    b[0] = pack2f(to_f32(bmat[r0 * ld + col]) * b0,
                  to_f32(bmat[(r0 + 1) * ld + col]) * b1);
    b[1] = pack2f(to_f32(bmat[(r0 + 8) * ld + col]) * b8,
                  to_f32(bmat[(r0 + 9) * ld + col]) * b9);
}

// Store one m16n8 accumulator tile to a row-major bf16 buffer.
__device__ __forceinline__ void st_c_bf16(const float c[4],
                                          bf16* out,
                                          int ld,
                                          int row,
                                          int col,
                                          int lane) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = col + 2 * tid;
    *reinterpret_cast<unsigned*>(out + (row + gid) * ld + off) = pack2f(c[0], c[1]);
    *reinterpret_cast<unsigned*>(out + (row + gid + 8) * ld + off) = pack2f(c[2], c[3]);
}

__device__ __forceinline__ void st_c_bf16_scaled(const float c[4],
                                                 bf16* out,
                                                 int ld,
                                                 int row,
                                                 int col,
                                                 int lane,
                                                 float scale) {
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = col + 2 * tid;
    *reinterpret_cast<unsigned*>(out + (row + gid) * ld + off) =
        pack2f(c[0] * scale, c[1] * scale);
    *reinterpret_cast<unsigned*>(out + (row + gid + 8) * ld + off) =
        pack2f(c[2] * scale, c[3] * scale);
}

// Row index and column pair owned by a lane inside a C tile.

// Row-masked C stores for packed chunks (rows may be < 64 for a partial chunk).
__device__ __forceinline__ void st_c_bf16_rows(const float c[4],
                                               bf16* out,
                                               int ld,
                                               int row,
                                               int col,
                                               int lane,
                                               int rows) {
    if (rows == 64) {
        *reinterpret_cast<unsigned*>(out + (row + (lane >> 2)) * ld + col + 2 * (lane & 3)) =
            pack2f(c[0], c[1]);
        *reinterpret_cast<unsigned*>(out + (row + (lane >> 2) + 8) * ld + col + 2 * (lane & 3)) =
            pack2f(c[2], c[3]);
        return;
    }
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = col + 2 * tid;
    if (row + gid < rows)
        *reinterpret_cast<unsigned*>(out + (row + gid) * ld + off) = pack2f(c[0], c[1]);
    if (row + gid + 8 < rows)
        *reinterpret_cast<unsigned*>(out + (row + gid + 8) * ld + off) = pack2f(c[2], c[3]);
}

__device__ __forceinline__ void st_c_bf16_scaled_rows(const float c[4],
                                                      bf16* out,
                                                      int ld,
                                                      int row,
                                                      int col,
                                                      int lane,
                                                      float scale,
                                                      int rows) {
    if (rows == 64) {
        *reinterpret_cast<unsigned*>(out + (row + (lane >> 2)) * ld + col + 2 * (lane & 3)) =
            pack2f(c[0] * scale, c[1] * scale);
        *reinterpret_cast<unsigned*>(out + (row + (lane >> 2) + 8) * ld + col + 2 * (lane & 3)) =
            pack2f(c[2] * scale, c[3] * scale);
        return;
    }
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = col + 2 * tid;
    if (row + gid < rows)
        *reinterpret_cast<unsigned*>(out + (row + gid) * ld + off) =
            pack2f(c[0] * scale, c[1] * scale);
    if (row + gid + 8 < rows)
        *reinterpret_cast<unsigned*>(out + (row + gid + 8) * ld + off) =
            pack2f(c[2] * scale, c[3] * scale);
}

__device__ __forceinline__ void ld_c_bf16_rows(float c[4],
                                               const bf16* in,
                                               int ld,
                                               int row,
                                               int col,
                                               int lane,
                                               int rows) {
    if (rows == 64) {
        const int gid = lane >> 2;
        const int off = col + 2 * (lane & 3);
        const float2 a = unpack2(ldu(in + (row + gid) * ld + off));
        const float2 b = unpack2(ldu(in + (row + gid + 8) * ld + off));
        c[0] = a.x; c[1] = a.y; c[2] = b.x; c[3] = b.y;
        return;
    }
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int off = col + 2 * tid;
    const int r0 = row + gid;
    const int r1 = r0 + 8;
    const float2 a = r0 < rows ? unpack2(ldu(in + r0 * ld + off)) : make_float2(0.0f, 0.0f);
    const float2 b = r1 < rows ? unpack2(ldu(in + r1 * ld + off)) : make_float2(0.0f, 0.0f);
    c[0] = a.x;
    c[1] = a.y;
    c[2] = b.x;
    c[3] = b.y;
}

__device__ __forceinline__ int c_row0(int row, int lane) { return row + (lane >> 2); }
__device__ __forceinline__ int c_row1(int row, int lane) { return row + (lane >> 2) + 8; }
__device__ __forceinline__ int c_col(int col, int lane) { return col + 2 * (lane & 3); }

} // namespace astrai::gdn
