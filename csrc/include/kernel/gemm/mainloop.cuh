#pragma once
/*
 * GEMM collective mainloops:
 *   - GemmMainloopBase: shared operand rings, Split-K slicing, fragment loaders,
 *     and the pipelined warp MMA inner tile (mma_tile).
 *   - GemmCollectiveMainloop: cp.async + crosswise staging (SM80/SM89 and fallback).
 *   - GemmTmaMainloop: dedicated SM90+ TMA + warp-level mbarrier staging.
 * SM120 MXFP8 block-scale plumbing lives in mma/sm120.cuh.
 */

#include <type_traits>

#include <api/native/gemm.h>
#include <datatype/dequant.cuh>
#include <kernel/gemm/operand.cuh>
#include <memory/pipeline.cuh>
#include <memory/tma.cuh>
#include <mma/ldmatrix.cuh>
#include <mma/mma.cuh>
#include <policy/gemm.cuh>
#include <utils/define.cuh>
#include <utils/tensor.cuh>

namespace astrai {
namespace gemm {

namespace detail {

template <int N, int I = 0, typename Fn> DEVICE_FORCEINLINE void static_for(Fn&& fn) {
    if constexpr (I < N) {
        fn(std::integral_constant<int, I>{});
        static_for<N, I + 1>(fn);
    }
}

struct NoOp {
    template <typename... Args> DEVICE_FORCEINLINE void operator()(Args&&...) const {}
};

} // namespace detail

/* TMA full barriers mark ready copies; empty barriers protect slots until consumers finish. */
template <bool kRank3A = false, bool kRank3B = false> struct GemmTmaContext {
    const void* map_a = nullptr;
    const void* map_b = nullptr;
    uint64_t* bars = nullptr;
    int depth = 0; // ring slots (kStages + 1): 2*depth barriers
    int z = 0;     // batch coordinate (rank-3 descriptors)

    DEVICE_FORCEINLINE uint64_t* full(int slot) const { return bars + slot; }
    DEVICE_FORCEINLINE uint64_t* empty(int slot) const { return bars + depth + slot; }
};

/* Shared operand rings, fragment loaders, Split-K slicing, and pipelined warp MMA core. */
template <typename Policy, bool kMxScale = false> struct GemmMainloopBase {
    using Traits = typename Policy::Traits;
    using Operands = GemmOperands<Policy>;
    using A = typename Operands::A;
    using B = typename Operands::B;
    using ElemA = typename Traits::ElemA;
    using ElemB = typename Traits::ElemB;
    using MmaT = typename Traits::MmaT;
    using MmaOp = typename Traits::MmaOp;
    using AccTensor = typename Traits::AccTensor;
    static constexpr bool kDequantA = Traits::kDequantA;
    static constexpr bool kDequantB = Traits::kDequantB;
    using DequantA = quant::DequantPair<ElemA, MmaT>;
    using DequantB = quant::DequantPair<ElemB, MmaT>;
    static constexpr int kBlockM = Traits::kBlockM;
    static constexpr int kBlockN = Traits::kBlockN;
    static constexpr int kTile = Traits::kTile;
    static constexpr int kStages = Traits::kStages;
    static constexpr int kMt = Traits::kMt;
    static constexpr int kNt = Traits::kNt;
    static constexpr int kSegs = kTile / Traits::kMmaK;
    static_assert(kStages >= 1 && kStages <= 8);
    static constexpr bool kOutputReclaimsRings =
        kBlockM * kBlockN * sizeof(typename Policy::OutT) <= A::kBytes + B::kBytes;

    const typename A::Ring ring_a;
    const typename B::Ring ring_b;
    const mma::MxScaleArgs mx_args;
    const int64_t m, n, k;
    const int tid;
    const int64_t block_m, block_n;
    const int warp_m, warp_n;
    const int a_row0, b_row0;
    const int64_t tile_begin;
    const int64_t tile_count;

    __device__ GemmMainloopBase(char* smem,
                                int64_t m,
                                int64_t n,
                                int64_t k,
                                int tid,
                                int2 block,
                                const uint8_t* a_mx = nullptr,
                                const uint8_t* b_mx = nullptr,
                                int64_t a_mx_ld = 0,
                                int64_t b_mx_ld = 0,
                                int split_id = 0,
                                int split_k = 1)
        : ring_a(astrai::make_ring<ElemA, typename A::SharedLayout, A::kDepth>(smem)),
          ring_b(astrai::make_ring<ElemB, typename B::SharedLayout, B::kDepth>(smem + A::kBytes)),
          mx_args{a_mx, b_mx, a_mx_ld, b_mx_ld}, m(m), n(n), k(k), tid(tid), block_m(block.x),
          block_n(block.y), warp_m((tid >> 5) / Traits::kWarpsN),
          warp_n((tid >> 5) % Traits::kWarpsN), a_row0(warp_m * Traits::kWarpM),
          b_row0(warp_n * Traits::kWarpN), tile_begin(split_k_begin(k, split_id, split_k)),
          tile_count(split_k_count(k, split_id, split_k, tile_begin)) {}

  protected:
    static DEVICE_FORCEINLINE int64_t split_k_begin(int64_t k, int split_id, int split_k) {
        if (split_k <= 1) return 0;
        constexpr int kAlign = kTile > 64 ? kTile : 64;
        const int64_t chunks = ((k + kAlign - 1) / kAlign + split_k - 1) / split_k;
        return int64_t(split_id) * chunks * (kAlign / kTile);
    }

    static DEVICE_FORCEINLINE int64_t split_k_count(int64_t k,
                                                    int split_id,
                                                    int split_k,
                                                    int64_t begin) {
        const int64_t total = (k + kTile - 1) / kTile;
        if (split_k <= 1) return total;
        return max(int64_t{0}, min(total, split_k_begin(k, split_id + 1, split_k)) - begin);
    }

    DEVICE_FORCEINLINE bool can_mx_interior() const {
        return mma::mx_interior_ok<kBlockM, kBlockN, kSegs>(mx_args, block_m, block_n, m, n,
                                                            tile_begin, tile_count);
    }

    template <bool kMxInterior>
    DEVICE_FORCEINLINE mma::MxScalePipe<MmaOp, kMt, kNt, kSegs, kMxScale, kMxInterior>
    make_mx_pipe(int lane, std::bool_constant<kMxInterior>) const {
        if constexpr (!kMxScale) {
            return {};
        } else {
            const int64_t a_row0_g = block_m * kBlockM + a_row0 + (lane >> 2) + (lane & 1) * 8;
            const int64_t b_col0_g = block_n * kBlockN + b_row0 + (lane >> 2);
            return {mx_args, lane, a_row0_g, b_col0_g, tile_begin * kSegs, m, n};
        }
    }

    static DEVICE_FORCEINLINE void
    advance_rd(unsigned& a_rd, unsigned a_rd_end, unsigned& b_rd, unsigned b_rd_end) {
        a_rd += static_cast<unsigned>(A::kStageBytes);
        if (a_rd == a_rd_end) a_rd -= static_cast<unsigned>(A::kDepth * A::kStageBytes);
        b_rd += static_cast<unsigned>(B::kStageBytes);
        if (b_rd == b_rd_end) b_rd -= static_cast<unsigned>(B::kDepth * B::kStageBytes);
    }

    struct BFragPair : ArrayEngine<unsigned, 4> {
        DEVICE_FORCEINLINE typename MmaOp::BFrag cell(int i) const {
            return {storage[2 * i + 0], storage[2 * i + 1]};
        }
    };

    static constexpr unsigned kMtStep = 16u * kTile * sizeof(ElemA);
    static constexpr unsigned kNtStep = 8u * kTile * sizeof(ElemB);
    static constexpr unsigned kSegXorA = (unsigned)Traits::kMmaK * sizeof(ElemA);
    static constexpr unsigned kSegXorB = (unsigned)Traits::kMmaK * sizeof(ElemB);
    static constexpr bool kPairB = !kDequantB && !B::kPacked && !B::kTranspose && (kNt % 2 == 0);
    static_assert(!kPairB || kTile * sizeof(ElemB) <= 128,
                  "paired B x4 requires canonical swizzle span <= 128 bytes");
    static_assert(!kPairB || kNt % 2 == 0, "B pairing needs even kNt");
    static_assert(!kPairB || !B::kTranspose, "2-byte crosswise B never pairs (chunk budget)");
    static constexpr unsigned kPairStep = 16u * kTile * sizeof(ElemB);
    static constexpr unsigned kMtXor = 32u;
    static constexpr unsigned kNtXor = 16u;
    static constexpr unsigned kTransSegA = (unsigned)Traits::kMmaK * kBlockM * sizeof(ElemA);
    static constexpr unsigned kTransSegB = (unsigned)Traits::kMmaK * kBlockN * sizeof(ElemB);

    static DEVICE_FORCEINLINE typename MmaOp::BFrag pick_b_frag(
        const typename MmaOp::BFrag (&frag2)[kNt], const BFragPair (&frag4)[kNt / 2], int nt) {
        if constexpr (kPairB)
            return frag4[nt >> 1].cell(nt & 1);
        else
            return frag2[nt];
    }

    static DEVICE_FORCEINLINE void
    load_a_smem(typename MmaOp::AFrag& frag, unsigned seg_base, int mt) {
        constexpr bool kTrans = A::kTranspose || A::kPacked;
        const unsigned addr =
            mt == 0 ? seg_base
                    : (kTrans ? (seg_base ^ unsigned(mt * kMtXor)) : (seg_base + mt * kMtStep));
        astrai::ldmatrix_x4_lane<kTrans>(frag, addr);
    }

    template <typename SmemLayoutT, typename ElemT>
    static DEVICE_FORCEINLINE unsigned canonical_lane_off(int64_t row, int chunk_half, int lane) {
        constexpr int kChunkShift = log2_const<16 / sizeof(ElemT)>::value;
        const unsigned lswz =
            static_cast<unsigned>(((lane & 7) >> SmemLayoutT::kRowShift) & SmemLayoutT::kMask);
        return static_cast<unsigned>((row * kTile + ((chunk_half ^ lswz) << kChunkShift)) *
                                     sizeof(ElemT));
    }

    DEVICE_FORCEINLINE unsigned a_lane_off(int lane) const {
        return canonical_lane_off<typename A::Canonical, ElemA>(
            a_row0 + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4, lane);
    }

    DEVICE_FORCEINLINE unsigned b_lane_off(int lane) const {
        return canonical_lane_off<typename B::Canonical, ElemB>(b_row0 + (lane & 7),
                                                                (lane >> 3) & 1, lane);
    }

    DEVICE_FORCEINLINE unsigned b4_lane_off(int lane) const {
        return b_lane_off(lane) + (lane >> 4) * kPairStep / 2;
    }

    DEVICE_FORCEINLINE void load_a_frags_at(
        typename MmaOp::AFrag& frag, typename A::Tile stage, int k_seg, int mt, int lane) const {
        const int q = lane >> 2, c2 = (lane & 3) * 2;
        const int row = a_row0 + mt * 16 + q;
        const ElemA* p0 = stage(row, k_seg * 16 + c2);
        const ElemA* p8 = stage(row + 8, k_seg * 16 + c2);
        frag[0] = DequantA::pair(*(const unsigned short*)p0);
        frag[1] = DequantA::pair(*(const unsigned short*)p8);
        frag[2] = DequantA::pair(*(const unsigned short*)(p0 + 8));
        frag[3] = DequantA::pair(*(const unsigned short*)(p8 + 8));
    }

    DEVICE_FORCEINLINE void load_b_frags(typename MmaOp::BFrag (&frag2)[kNt],
                                         BFragPair (&frag4)[kNt / 2],
                                         unsigned seg_base) const {
#pragma unroll
        for (int p = 0; p < kNt / 2; ++p) {
            if constexpr (B::kTranspose || B::kPacked) {
                astrai::ldmatrix_x2_lane<true>(frag2[p * 2], seg_base ^ (unsigned)(p * 2 * kNtXor));
                astrai::ldmatrix_x2_lane<true>(frag2[p * 2 + 1],
                                               seg_base ^ (unsigned)((p * 2 + 1) * kNtXor));
            } else if constexpr (kPairB) {
                astrai::ldmatrix_x4_lane(frag4[p], seg_base + p * kPairStep);
            } else {
                astrai::ldmatrix_x2_lane(frag2[p * 2], seg_base + p * 2 * kNtStep);
                astrai::ldmatrix_x2_lane(frag2[p * 2 + 1], seg_base + (p * 2 + 1) * kNtStep);
            }
        }
    }

    DEVICE_FORCEINLINE void load_b_frags_at(typename MmaOp::BFrag (&frag2)[kNt],
                                            BFragPair (&frag4)[kNt / 2],
                                            typename B::Tile stage,
                                            int k_seg,
                                            unsigned seg_base,
                                            int lane) const {
        if constexpr (kDequantB) {
            const int q = lane >> 2, c2 = (lane & 3) * 2;
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                const int row = b_row0 + nt * 8 + q;
                const ElemB* p0 = stage(row, k_seg * 16 + c2);
                const ElemB* p1 = stage(row, k_seg * 16 + c2 + 8);
                frag2[nt][0] = DequantB::pair(*(const unsigned short*)p0);
                frag2[nt][1] = DequantB::pair(*(const unsigned short*)p1);
            }
        } else {
            load_b_frags(frag2, frag4, seg_base);
        }
    }

    /* Software-pipelined warp MMA over one K-tile, shared by cp.async and TMA mainloops. */
    template <typename MxPipe,
              typename OnCell = detail::NoOp,
              typename OnMt = detail::NoOp,
              typename OnKSeg = detail::NoOp>
    DEVICE_FORCEINLINE void mma_tile(AccTensor& acc,
                                     MxPipe& mx,
                                     int64_t tile_index,
                                     unsigned a_rd,
                                     unsigned b_rd,
                                     int lane,
                                     OnCell&& on_cell = {},
                                     OnMt&& on_mt = {},
                                     OnKSeg&& on_kseg = {}) const {
        unsigned a_seg[kSegs], b_seg[kSegs];
#pragma unroll
        for (int s = 0; s < kSegs; ++s) {
            a_seg[s] = (A::kTranspose || A::kPacked) ? (a_rd + (unsigned)(s * kTransSegA))
                                                     : (a_rd ^ (unsigned)(s * kSegXorA));
            b_seg[s] = (B::kTranspose || B::kPacked) ? (b_rd + (unsigned)(s * kTransSegB))
                                                     : (b_rd ^ (unsigned)(s * kSegXorB));
        }

        typename MmaOp::BFrag b_frag[2][kNt];
        BFragPair b_frag4[2][kNt / 2];
        typename MmaOp::AFrag a_frag[kDequantA ? kMt : 2];
        typename B::Tile b_tile{nullptr};
        if constexpr (kDequantB) b_tile = astrai::stage_of(ring_b, tile_index);
        load_b_frags_at(b_frag[0], b_frag4[0], b_tile, 0, b_seg[0], lane);
        if constexpr (!kDequantA) load_a_smem(a_frag[0], a_seg[0], 0);
        const auto mx_mask = mx.prepare_prefetch(tile_index, tile_count);

        detail::static_for<kSegs>([&](auto k_seg_c) {
            constexpr int k_seg = k_seg_c.value;
            constexpr int bcur = k_seg & 1, bnext = bcur ^ 1;
            if constexpr (k_seg + 1 < kSegs)
                load_b_frags_at(b_frag[bnext], b_frag4[bnext], b_tile, k_seg + 1, b_seg[k_seg + 1],
                                lane);
            if constexpr (kDequantA) {
                const auto a_tile = astrai::stage_of(ring_a, tile_index);
#pragma unroll
                for (int mt = 0; mt < kMt; ++mt)
                    load_a_frags_at(a_frag[mt], a_tile, k_seg, mt, lane);
            }
            detail::static_for<kMt>([&](auto mt_c) {
                constexpr int mt = mt_c.value;
                constexpr int a_slot = kDequantA ? mt : ((k_seg * kMt + mt) & 1);
                if constexpr (!kDequantA) {
                    if constexpr (mt + 1 < kMt)
                        load_a_smem(a_frag[a_slot ^ 1], a_seg[k_seg], mt + 1);
                    else if constexpr (k_seg + 1 < kSegs)
                        load_a_smem(a_frag[a_slot ^ 1], a_seg[k_seg + 1], 0);
                }
                detail::static_for<kNt>([&](auto nt_c) {
                    constexpr int nt = nt_c.value;
                    const auto& bf = pick_b_frag(b_frag[bcur], b_frag4[bcur], nt);
                    mx.fma(*acc(mt, nt), a_frag[a_slot], bf, mt_c, nt_c, k_seg_c);
                    mx.prefetch_b(mx_mask, k_seg_c, mt_c, nt_c);
                    on_cell(k_seg_c, mt_c, nt_c);
                });
                mx.prefetch_a(mx_mask, k_seg_c, mt_c);
                on_mt(mt_c);
            });
            on_kseg(k_seg_c);
        });
    }
};

/* cp.async + crosswise mainloop (SM80/SM89 primary path and TMA runtime fallback). */
template <typename Policy, bool kMxScale = false>
struct GemmCollectiveMainloop : GemmMainloopBase<Policy, kMxScale> {
    using Base = GemmMainloopBase<Policy, kMxScale>;
    using typename Base::A;
    using typename Base::AccTensor;
    using typename Base::B;
    using typename Base::ElemA;
    using typename Base::ElemB;

    const ElemA* const a;
    const ElemB* const b;
    const int64_t a_ld, b_ld;
    const bool use_interior_copy;

    __device__ GemmCollectiveMainloop(char* smem,
                                      const ElemA* a,
                                      const ElemB* b,
                                      int64_t m,
                                      int64_t n,
                                      int64_t k,
                                      int64_t a_ld,
                                      int64_t b_ld,
                                      int tid,
                                      int2 block,
                                      const uint8_t* a_mx = nullptr,
                                      const uint8_t* b_mx = nullptr,
                                      int64_t a_mx_ld = 0,
                                      int64_t b_mx_ld = 0,
                                      int split_id = 0,
                                      int split_k = 1)
        : Base(smem, m, n, k, tid, block, a_mx, b_mx, a_mx_ld, b_mx_ld, split_id, split_k), a(a),
          b(b), a_ld(a_ld), b_ld(b_ld),
          use_interior_copy(split_k == 1 && !A::kRegisterLoad && !B::kRegisterLoad &&
                            ((int64_t)block.x * Base::kBlockM + Base::kBlockM <= m) &&
                            ((int64_t)block.y * Base::kBlockN + Base::kBlockN <= n) &&
                            A::aligned(a, a_ld) && B::aligned(b, b_ld) && (k % Base::kTile) == 0) {}

    template <bool Interior = false>
    DEVICE_FORCEINLINE void
    copy_async(typename A::Tile tile_a, typename B::Tile tile_b, int64_t k_base) const {
        A::template copy_async<Interior>(tile_a, a, this->m, this->k, a_ld, this->tid, k_base,
                                         this->block_m * Base::kBlockM);
        B::template copy_async<Interior>(tile_b, b, this->n, this->k, b_ld, this->tid, k_base,
                                         this->block_n * Base::kBlockN);
    }

    DEVICE_FORCEINLINE void prologue() const {
        const astrai::PipelineSync<Base::kStages> pipe;
#pragma unroll
        for (int stage = 0; stage < Base::kStages; ++stage) {
            if (stage < this->tile_count) {
                const auto tile_a = stage_of(this->ring_a, stage);
                const auto tile_b = stage_of(this->ring_b, stage);
                const int64_t k_base = (this->tile_begin + (int64_t)stage) * Base::kTile;
                if (use_interior_copy)
                    copy_async<true>(tile_a, tile_b, k_base);
                else
                    copy_async(tile_a, tile_b, k_base);
                A::prime_registers(tile_a, a, this->m, this->k, a_ld, this->tid, k_base,
                                   this->block_m * Base::kBlockM);
                B::prime_registers(tile_b, b, this->n, this->k, b_ld, this->tid, k_base,
                                   this->block_n * Base::kBlockN);
            }
            pipe.producer_commit();
        }
    }

    template <bool kInterior, bool kMxInterior = false>
    DEVICE_FORCEINLINE void run_loop(AccTensor& acc) const {
        const int lane = this->tid & 31;
        const astrai::PipelineSync<Base::kStages> pipe{};
        typename A::template Prefetch<kInterior> carry_a(
            this->ring_a, a, a_ld, this->block_m * Base::kBlockM, this->tid, Base::kStages);
        typename B::template Prefetch<kInterior> carry_b(
            this->ring_b, b, b_ld, this->block_n * Base::kBlockN, this->tid, Base::kStages);
        typename A::RegisterCarry sync_a;
        typename B::RegisterCarry sync_b;
        auto mx = this->make_mx_pipe(lane, std::bool_constant<kMxInterior>{});

        unsigned a_rd = __cvta_generic_to_shared(this->ring_a.engine.ptr) + a_init_off(lane);
        unsigned b_rd = __cvta_generic_to_shared(this->ring_b.engine.ptr) + b_init_off(lane);
        const unsigned a_rd_end = a_rd + (unsigned)(A::kDepth * A::kStageBytes);
        const unsigned b_rd_end = b_rd + (unsigned)(B::kDepth * B::kStageBytes);

        mx.prologue(this->tile_count);

        for (int64_t tile_index = 0; tile_index < this->tile_count; ++tile_index) {
            mx.load_tile(tile_index);
            const bool prefetch = tile_index + Base::kStages < this->tile_count;
            pipe.consumer_wait();

            if constexpr (!kInterior) {
                if (prefetch) {
                    const int64_t next_k =
                        (this->tile_begin + tile_index + Base::kStages) * Base::kTile;
                    copy_async(astrai::stage_of(this->ring_a, tile_index + Base::kStages),
                               astrai::stage_of(this->ring_b, tile_index + Base::kStages), next_k);
                    if constexpr (A::kRegisterLoad)
                        sync_a.issue(a, this->m, this->k, a_ld, this->tid, next_k,
                                     this->block_m * Base::kBlockM);
                    if constexpr (B::kRegisterLoad)
                        sync_b.issue(b, this->n, this->k, b_ld, this->tid, next_k,
                                     this->block_n * Base::kBlockN);
                }
            }

            this->mma_tile(
                acc, mx, tile_index, a_rd, b_rd, lane, detail::NoOp{},
                [&](auto mt_c) {
                    if constexpr (kInterior && Base::kSegs == 1 && decltype(mt_c)::value == 0) {
                        carry_a.emit(prefetch);
                        carry_b.emit(prefetch);
                    }
                },
                [&](auto k_seg_c) {
                    if constexpr (kInterior && Base::kSegs > 1) {
                        if constexpr (decltype(k_seg_c)::value == 0) carry_a.emit(prefetch);
                        if constexpr (decltype(k_seg_c)::value ==
                                      (Base::kSegs > 2 ? Base::kSegs - 2 : Base::kSegs - 1))
                            carry_b.emit(prefetch);
                    }
                });

            mx.step(tile_index);
            if constexpr (!kInterior) {
                if (prefetch) {
                    const int64_t next_k =
                        (this->tile_begin + tile_index + Base::kStages) * Base::kTile;
                    if constexpr (A::kRegisterLoad)
                        sync_a.commit(astrai::stage_of(this->ring_a, tile_index + Base::kStages), a,
                                      this->m, this->k, a_ld, this->tid, next_k,
                                      this->block_m * Base::kBlockM);
                    if constexpr (B::kRegisterLoad)
                        sync_b.commit(astrai::stage_of(this->ring_b, tile_index + Base::kStages), b,
                                      this->n, this->k, b_ld, this->tid, next_k,
                                      this->block_n * Base::kBlockN);
                }
            }
            pipe.producer_commit();
            Base::advance_rd(a_rd, a_rd_end, b_rd, b_rd_end);
            if constexpr (kInterior) {
                carry_a.advance();
                carry_b.advance();
            }
        }
    }

    DEVICE_FORCEINLINE void accumulate(AccTensor& acc) const {
        auto run_mx = [&](auto mx_int) {
            constexpr bool kMxInt = decltype(mx_int)::value;
            if (use_interior_copy)
                run_loop<true, kMxInt>(acc);
            else
                run_loop<false, kMxInt>(acc);
        };
        if constexpr (Base::Traits::kMxCell && kMxScale) {
            if (this->can_mx_interior())
                run_mx(std::true_type{});
            else
                run_mx(std::false_type{});
        } else {
            run_mx(std::false_type{});
        }
    }

  private:
    template <typename SmemLayoutT, typename ElemT>
    static DEVICE_FORCEINLINE unsigned trans_lane_off(int krow, int col, int block_extent) {
        const unsigned lswz =
            static_cast<unsigned>((krow >> SmemLayoutT::kRowShift) & SmemLayoutT::kMask);
        return static_cast<unsigned>(
            ((int64_t)krow * block_extent + (((col >> 3) ^ lswz) << 3) + (col & 7)) *
            sizeof(ElemT));
    }

    DEVICE_FORCEINLINE unsigned a_trans_lane_off(int lane) const {
        return trans_lane_off<typename A::Transposed, ElemA>(
            (lane & 7) + ((lane >> 4) << 3), this->a_row0 + (((lane >> 3) & 1) << 3),
            Base::kBlockM);
    }
    DEVICE_FORCEINLINE unsigned b_trans_lane_off(int lane) const {
        return trans_lane_off<typename B::Transposed, ElemB>((lane & 7) + (((lane >> 3) & 1) << 3),
                                                             this->b_row0, Base::kBlockN);
    }
    DEVICE_FORCEINLINE unsigned a_pack_lane_off(int lane) const {
        return trans_lane_off<typename A::Packed, unsigned short>(
            (lane & 7) + ((lane >> 4) << 3), this->a_row0 + (((lane >> 3) & 1) << 3),
            Base::kBlockM);
    }
    DEVICE_FORCEINLINE unsigned b_pack_lane_off(int lane) const {
        return trans_lane_off<typename B::Packed, unsigned short>(
            (lane & 7) + (((lane >> 3) & 1) << 3), this->b_row0, Base::kBlockN);
    }
    DEVICE_FORCEINLINE unsigned a_init_off(int lane) const {
        return A::kPacked ? a_pack_lane_off(lane)
                          : (A::kTranspose ? a_trans_lane_off(lane) : this->a_lane_off(lane));
    }
    DEVICE_FORCEINLINE unsigned b_init_off(int lane) const {
        return B::kPacked
                   ? b_pack_lane_off(lane)
                   : (B::kTranspose
                          ? b_trans_lane_off(lane)
                          : (Base::kPairB ? this->b4_lane_off(lane) : this->b_lane_off(lane)));
    }
};

/* Dedicated SM90+ TMA mainloop: elect.sync UTMALDG + warp-level early empty mbarrier release. */
template <typename Policy, bool kMxScale = false>
struct GemmTmaMainloop : GemmMainloopBase<Policy, kMxScale> {
    using Base = GemmMainloopBase<Policy, kMxScale>;
    using typename Base::A;
    using typename Base::AccTensor;
    using typename Base::B;
    using typename Base::ElemA;
    using typename Base::ElemB;

    static_assert(Policy::kUseTma, "GemmTmaMainloop requires a TMA policy");
    static_assert(!A::kTranspose && !A::kPacked && !B::kTranspose && !B::kPacked,
                  "TMA staging requires dual-congruous canonical operands");

    using Base::Base;

    template <bool kRank3A, bool kRank3B>
    DEVICE_FORCEINLINE void issue_stage(const GemmTmaContext<kRank3A, kRank3B>& tma,
                                        int tile,
                                        int slot,
                                        bool wait_empty,
                                        uint32_t empty_phase) const {
        if (wait_empty) astrai::mbarrier_wait_parity(tma.empty(slot), empty_phase);
        uint64_t* bar = tma.full(slot);
        astrai::mbarrier_arrive_expect_tx(bar,
                                          (uint32_t)((uint64_t)A::kStageBytes + B::kStageBytes));
        const int x = (int)((this->tile_begin + (int64_t)tile) * Base::kTile);
        astrai::tma_load<kRank3A>(
            tma.map_a, bar,
            this->ring_a.engine.ptr +
                (size_t)slot * A::Ring::Layout::kStageChunks * (16 / (int)sizeof(ElemA)),
            x * (int)sizeof(ElemA), (int)(this->block_m * Base::kBlockM), tma.z);
        astrai::tma_load<kRank3B>(
            tma.map_b, bar,
            this->ring_b.engine.ptr +
                (size_t)slot * B::Ring::Layout::kStageChunks * (16 / (int)sizeof(ElemB)),
            x * (int)sizeof(ElemB), (int)(this->block_n * Base::kBlockN), tma.z);
    }

    template <bool kRank3A, bool kRank3B>
    DEVICE_FORCEINLINE void prologue(const GemmTmaContext<kRank3A, kRank3B>& tma) const {
        if ((this->tid >> 5) == 0 && astrai::elect_one_sync()) {
#pragma unroll
            for (int stage = 0; stage < Base::kStages; ++stage) {
                if (stage < this->tile_count) issue_stage(tma, stage, stage, false, 0u);
            }
        }
    }

    template <bool kRank3A, bool kRank3B, bool kMxInterior = false>
    DEVICE_FORCEINLINE void run_loop(AccTensor& acc,
                                     const GemmTmaContext<kRank3A, kRank3B>& tma) const {
        const int lane = this->tid & 31;
        const int warp_id = this->tid >> 5;
        int cur_slot = 0;
        uint32_t cur_phase = 0u;
        int prod_slot = Base::kStages;
        uint32_t prod_empty_phase = 0u;
        bool prod_wait_empty = false;

        auto mx = this->make_mx_pipe(lane, std::bool_constant<kMxInterior>{});
        unsigned a_rd = __cvta_generic_to_shared(this->ring_a.engine.ptr) + this->a_lane_off(lane);
        unsigned b_rd = __cvta_generic_to_shared(this->ring_b.engine.ptr) +
                        (Base::kPairB ? this->b4_lane_off(lane) : this->b_lane_off(lane));
        const unsigned a_rd_end = a_rd + (unsigned)(A::kDepth * A::kStageBytes);
        const unsigned b_rd_end = b_rd + (unsigned)(B::kDepth * B::kStageBytes);

        mx.prologue(this->tile_count);

        for (int64_t tile_index = 0; tile_index < this->tile_count; ++tile_index) {
            mx.load_tile(tile_index);
            const bool prefetch = tile_index + Base::kStages < this->tile_count;
            astrai::mbarrier_wait_parity(tma.full(cur_slot), cur_phase);

            if (prefetch && warp_id == 0 && astrai::elect_one_sync()) {
                issue_stage(tma, static_cast<int>(tile_index + Base::kStages), prod_slot,
                            prod_wait_empty, prod_empty_phase);
                if (++prod_slot == A::kDepth) {
                    prod_slot = 0;
                    if (prod_wait_empty)
                        prod_empty_phase ^= 1u;
                    else
                        prod_wait_empty = true;
                }
            }

            this->mma_tile(
                acc, mx, tile_index, a_rd, b_rd, lane, [&](auto k_seg_c, auto mt_c, auto nt_c) {
                    /* Early warp-level release once final SMEM fragments enter MMA. */
                    if constexpr (decltype(k_seg_c)::value == Base::kSegs - 1 &&
                                  decltype(mt_c)::value == Base::kMt - 1 &&
                                  decltype(nt_c)::value == (Base::kMt > 1 ? 0 : Base::kNt - 1)) {
                        __syncwarp();
                        if (astrai::elect_one_sync()) astrai::mbarrier_arrive(tma.empty(cur_slot));
                    }
                });

            mx.step(tile_index);
            if (++cur_slot == A::kDepth) {
                cur_slot = 0;
                cur_phase ^= 1u;
            }
            Base::advance_rd(a_rd, a_rd_end, b_rd, b_rd_end);
        }
    }

    template <bool kRank3A, bool kRank3B>
    DEVICE_FORCEINLINE void accumulate(AccTensor& acc,
                                       const GemmTmaContext<kRank3A, kRank3B>& tma) const {
        if constexpr (Base::Traits::kMxCell && kMxScale) {
            if (this->can_mx_interior())
                run_loop<kRank3A, kRank3B, true>(acc, tma);
            else
                run_loop<kRank3A, kRank3B, false>(acc, tma);
        } else {
            run_loop<kRank3A, kRank3B, false>(acc, tma);
        }
    }
};

} // namespace gemm
} // namespace astrai
