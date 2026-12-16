/*
 * Pure-CUDA Gated DeltaNet launch contract (zero Torch dependency).
 *
 * Chunked operators for the Qwen-style linear attention geometry used by the
 * layer: bf16 activations, 128-wide key/value heads and the kernels' native
 * 64-token chunk.  Activations are head-major ``[B, H, T, D]`` unless stated
 * otherwise so the per-chunk matrix work is contiguous.
 */

#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace astrai::gdn {

constexpr int kChunk = 64;
constexpr int kHeadDim = 128;

struct PackedMetaParams {
    const int* cu_seqlens; // [docs + 1] int32 packed token offsets
    int* chunk_offsets;    // [docs + 1] per-document chunk prefix
    int* chunk_token;      // [nt] packed token start of each chunk slot
    int* chunk_rows;       // [nt] valid rows in each chunk (0 for unused slot)
    int docs;
    int nt;
    int total_tokens;
};

void launch_gdn_packed_meta(const PackedMetaParams& params, cudaStream_t stream);

struct PackedPrepParams {
    const void* q;        // [B, T, H, 128] bf16, projection layout
    const void* k;
    const void* v;
    const float* g;       // [B, T, H] fp32
    const float* beta;    // [B, T, H] fp32
    void* qh;             // [B, H, T, 128] bf16
    void* kh;
    void* vh;
    float* gh;            // [B, H, T] fp32
    float* beta_h;        // [B, H, T] fp32
    int64_t q_batch_stride;
    int64_t k_batch_stride;
    int64_t v_batch_stride;
    const int* chunk_token;
    const int* chunk_rows;
    int batch;
    int heads;
    int seq;
    int nt;
    float eps;
};

void launch_gdn_packed_prep(const PackedPrepParams& params, cudaStream_t stream);

struct WyFwdParams {
    const void* k;      // [B, H, T, 128] bf16, L2-normalized
    const float* beta;  // [B, H, T] fp32
    const float* g;     // [B, H, T] fp32 chunk-local cumulative log decay
    void* aw;           // [B, H, NT, 64, 64] bf16
    void* au;           // [B, H, NT, 64, 64] bf16
    int batch;
    int heads;
    int seq;
    const int* chunk_token;
    const int* chunk_rows;
    int nt;
};

void launch_gdn_wy_fwd(const WyFwdParams& params, cudaStream_t stream);

struct WuFwdParams {
    const void* k;      // [B, H, T, 128] bf16
    const void* v;      // [B, H, T, 128] bf16
    const float* beta;  // [B, H, T] fp32
    const void* aw;     // [B, H, NT, 64, 64] bf16
    const void* au;     // [B, H, NT, 64, 64] bf16
    void* w;            // [B, H, T, 128] bf16
    void* u;            // [B, H, T, 128] bf16
    int batch;
    int heads;
    int seq;
    const int* chunk_token;
    const int* chunk_rows;
    int nt;
};

void launch_gdn_wu_fwd(const WuFwdParams& params, cudaStream_t stream);

struct FwdHParams {
    const void* k;       // [B, H, T, 128] bf16
    const void* w;       // [B, H, T, 128] bf16
    const void* u;       // [B, H, T, 128] bf16
    const float* g;      // [B, H, T] fp32
    const void* h0;      // optional [B, H, 128, 128] fp32
    void* ht;            // optional [B, H, 128, 128] fp32 final state
    void* h;             // [B, H, NT, 128, 128] bf16 state before each chunk
    void* v_new;         // [B, H, T, 128] bf16
    int batch;
    int heads;
    int seq;
    const int* chunk_token;
    const int* chunk_rows;
    const int* chunk_offsets;
    int nt;
    int docs;
};

void launch_gdn_fwd_h(const FwdHParams& params, cudaStream_t stream);

struct FwdOParams {
    const void* q;      // [B, H, T, 128] bf16
    const void* k;      // [B, H, T, 128] bf16
    const void* v_new;  // [B, H, T, 128] bf16
    const void* h;      // [B, H, NT, 128, 128] bf16
    const float* g;     // [B, H, T] fp32
    void* o;            // [B, T, H, 128] bf16 (token-major)
    float scale;
    int batch;
    int heads;
    int seq;
    const int* chunk_token;
    const int* chunk_rows;
    int nt;
};

void launch_gdn_fwd_o(const FwdOParams& params, cudaStream_t stream);

// ---------------------------------------------------------------- backward

struct BwdDvLocalParams {
    const void* q;      // [B, H, T, 128] bf16
    const void* k;      // [B, H, T, 128] bf16
    const float* g;     // [B, H, T] fp32
    const void* do_tm;  // [B, T, H, 128] bf16 (token-major)
    void* dv;           // [B, H, T, 128] bf16
    float scale;
    int batch;
    int heads;
    int seq;
    const int* chunk_token;
    const int* chunk_rows;
    int nt;
};

void launch_gdn_bwd_dv_local(const BwdDvLocalParams& params, cudaStream_t stream);

struct BwdDhuParams {
    const void* q;        // [B, H, T, 128] bf16
    const void* k;        // [B, H, T, 128] bf16
    const void* w;        // [B, H, T, 128] bf16
    const float* g;       // [B, H, T] fp32
    const float* dht;     // optional [B, H, 128, 128] fp32
    const void* do_tm;    // [B, T, H, 128] bf16
    const void* dv_local; // [B, H, T, 128] bf16
    void* dh;             // [B, H, NT, 128, 128] bf16 (gradient at chunk end)
    float* dh0;           // optional [B, H, 128, 128] fp32
    void* dv_new;         // [B, H, T, 128] bf16 (total gradient wrt v_new)
    float scale;
    int batch;
    int heads;
    int seq;
    const int* chunk_token;
    const int* chunk_rows;
    const int* chunk_offsets;
    int nt;
    int docs;
};

void launch_gdn_bwd_dhu(const BwdDhuParams& params, cudaStream_t stream);

struct BwdDqkwgParams {
    const void* q;       // [B, H, T, 128] bf16
    const void* k;       // [B, H, T, 128] bf16
    const void* v_new;   // [B, H, T, 128] bf16
    const void* w;       // [B, H, T, 128] bf16
    const float* g;      // [B, H, T] fp32
    const void* h;       // [B, H, NT, 128, 128] bf16
    const void* dh;      // [B, H, NT, 128, 128] bf16
    const void* do_tm;   // [B, T, H, 128] bf16
    const void* dv;      // [B, H, T, 128] bf16
    void* dq;            // [B, H, T, 128] bf16
    void* dk;            // [B, H, T, 128] bf16
    void* dw;            // [B, H, T, 128] bf16
    float* dg;           // [2, B, H, T] fp32 (per K-tile partial)
    float scale;
    int batch;
    int heads;
    int seq;
    const int* chunk_token;
    const int* chunk_rows;
    int nt;
};

void launch_gdn_bwd_dqkwg(const BwdDqkwgParams& params, cudaStream_t stream);

struct WyBwdParams {
    const void* k;       // [B, H, T, 128] bf16
    const void* v;       // [B, H, T, 128] bf16
    const float* beta;   // [B, H, T] fp32
    const float* g;      // [B, H, T] fp32
    const void* aw;      // [B, H, NT, 64, 64] bf16
    const void* au;      // [B, H, NT, 64, 64] bf16
    const void* dw;      // [B, H, T, 128] bf16
    const void* du;      // [B, H, T, 128] bf16
    void* dk;            // [B, H, T, 128] bf16
    void* dv;            // [B, H, T, 128] bf16
    float* dbeta;        // [B, H, T] fp32
    float* dg;           // [B, H, T] fp32
    int batch;
    int heads;
    int seq;
    const int* chunk_token;
    const int* chunk_rows;
    int nt;
};

void launch_gdn_wy_bwd(const WyBwdParams& params, cudaStream_t stream);

struct BwdPrepParams {
    const void* q;      // raw [B, T, H, 128] bf16 projection layout
    const void* k;
    const void* v;
    const void* dq;     // [B, H, T, 128] bf16 gradient wrt normalized q
    const void* dk;     // [B, H, T, 128] bf16
    const void* dv;     // [B, H, T, 128] bf16
    void* dq_out;       // same layout as q
    void* dk_out;       // same layout as k
    void* dv_out;       // same layout as v
    int64_t q_batch_stride;
    int64_t k_batch_stride;
    int64_t v_batch_stride;
    int64_t dq_batch_stride;
    int64_t dk_batch_stride;
    int64_t dv_batch_stride;
    int batch;
    int heads;
    int seq;
    float eps;
    const int* chunk_token;
    const int* chunk_rows;
    int nt;
};

void launch_gdn_bwd_prep(const BwdPrepParams& params, cudaStream_t stream);

struct BwdGatesParams {
    const float* dg_part;   // [2, B, H, T] fp32 partial gradients wrt scanned gate
    const float* dbeta;     // [B, H, T] fp32
    float* dg_out;          // [B, T, H] fp32 gradient wrt raw log decay
    float* dbeta_out;       // [B, T, H] fp32
    int batch;
    int heads;
    int seq;
    const int* chunk_token;
    const int* chunk_rows;
    int nt;
};

void launch_gdn_bwd_gates(const BwdGatesParams& params, cudaStream_t stream);

} // namespace astrai::gdn
