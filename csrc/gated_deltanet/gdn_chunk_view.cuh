/* Chunk view helpers shared by dense and packed GDN kernels. */
#pragma once

#include "gdn_mma.cuh"

namespace astrai::gdn {

struct ChunkView {
    int token0; // token offset inside the packed sequence axis
    int rows;   // valid rows in this 64-row chunk
};

template <bool Packed>
__device__ __forceinline__ ChunkView load_chunk_view(int c,
                                                     const int* __restrict__ chunk_token,
                                                     const int* __restrict__ chunk_rows) {
    if constexpr (Packed) return {chunk_token[c], chunk_rows[c]};
    return {c * kChunk, kChunk};
}

// Chunk-local gate cumsum for padded rows repeats the last valid value so
// that exp(G_last) is still the decay over the real tokens of a partial chunk.
__device__ __forceinline__ float load_gate_value(const float* __restrict__ g,
                                                 int64_t token_base,
                                                 int row,
                                                 int rows) {
    if (rows == kChunk) return g[token_base + row];
    if (row < rows) return g[token_base + row];
    if (rows > 0) return g[token_base + rows - 1];
    return 0.0f;
}

__device__ __forceinline__ float load_beta_value(const float* __restrict__ beta,
                                                 int64_t token_base,
                                                 int row,
                                                 int rows) {
    if (rows == kChunk) return beta[token_base + row];
    return row < rows ? beta[token_base + row] : 0.0f;
}

} // namespace astrai::gdn
