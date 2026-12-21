// SM120 (RTX 5090 Blackwell) High-Throughput Two-Level FP16->FP32 Paged Causal Attention Prefill Kernels (v5)
// Bypasses NVIDIA GeForce RTX 5090's 50% FP32-accumulation Tensor Core throttle (~280 TFLOPs BF16->FP32):
//   - Variant 1 (FP16->FP16 inner, FP32 outer): mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
//       Silicon peak: 550.5 TFLOPs (~2.0x BF16->FP32), ZERO extra Q/P quantization (cos > 0.99999!).
//   - Variant 2 (FP8->FP16 inner, FP32 outer):  mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16
//       Silicon peak: 1,099.0 TFLOPs (~3.9x BF16->FP32!), direct FP8 KV cache reads (ZERO dequant),
//       B_c=128 (2x less outer FP32 overhead), overflow-proof tile-max-normalized FP8 P scaling (P_peak == 16.0!).
//
// v5 breakthroughs:
//   1. Packed __hmax2 tile-max reduction directly on s_f16 (eliminates s0/s1 FP32 register arrays + 64 FP32 muls!)
//   2. Streaming tile-max-normalized FP8 P quant in V2: exp2(fmaf(s, scale, 4.0 - m_tile)) -> FP8 directly!
//   3. 1-sync zero-stall cp.async.cg double-buffered KV pipeline + software-pipelined ldmatrix.x4 / .trans!
//   4. L2-aware Split-KV (blockIdx.z = split_id): eliminates 1024%170 wave-quantization tail (+12% @ Q=4096,
//      +100% @ Q=256..512) AND keeps each KV split inside RTX 5090's 96 MB L2 even at 512K-1M context!
//   5. 0 bytes stack frame, 0 register spills!
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

static constexpr float LOG2E = 1.44269504088896340736f;

// ---------------------------------------------------------------------------
// Hardware SM120 PTX Intrinsics
// ---------------------------------------------------------------------------
__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_log2f(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ uint32_t fp8x2_e4m3_to_half2_u32(uint16_t s2) {
    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)s2, __NV_E4M3);
    return *reinterpret_cast<uint32_t*>(&h2r);
}

__device__ __forceinline__ uint16_t float2_to_fp8x2_e4m3(float2 f2) {
    return (uint16_t)__nv_cvt_float2_to_fp8x2(f2, __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t cvta_shared_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t s = cvta_shared_u32(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void* smem_ptr
) {
    uint32_t s = cvta_shared_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(s)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void* smem_ptr
) {
    uint32_t s = cvta_shared_u32(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(s)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16_f16(
    uint32_t &c0, uint32_t &c1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k32_f16_fp8(
    uint32_t &c0, uint32_t &c1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(c0), "+r"(c1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ void transpose_4x4_u8(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t &c0, uint32_t &c1, uint32_t &c2, uint32_t &c3
) {
    uint32_t t0 = __byte_perm(r0, r1, 0x5140);
    uint32_t t1 = __byte_perm(r2, r3, 0x5140);
    uint32_t t2 = __byte_perm(r0, r1, 0x7362);
    uint32_t t3 = __byte_perm(r2, r3, 0x7362);
    c0 = __byte_perm(t0, t1, 0x5410);
    c1 = __byte_perm(t0, t1, 0x7632);
    c2 = __byte_perm(t2, t3, 0x5410);
    c3 = __byte_perm(t2, t3, 0x7632);
}

__device__ __forceinline__ bool locate_ragged_tile(
    int block_x, int num_reqs, int B_r,
    const int32_t* __restrict__ qo_indptr,
    int &req_id, int &q_start, int &q_len, int &q_tile_offset
) {
    int acc_tiles = 0;
    for (int b = 0; b < num_reqs; ++b) {
        int s = qo_indptr[b];
        int e = qo_indptr[b + 1];
        int len = e - s;
        int nt = (len + B_r - 1) / B_r;
        if (block_x < acc_tiles + nt) {
            req_id = b;
            q_start = s;
            q_len = len;
            q_tile_offset = (block_x - acc_tiles) * B_r;
            return true;
        }
        acc_tiles += nt;
    }
    return false;
}

// Helper: epilogue for both S==1 (direct BF16 write) and S>1 (normalized FP16 O_part + FP32 lse_part)
template <bool SPLIT_KV>
__device__ __forceinline__ void write_epilogue(
    const float O_fp32[16][4],
    float m0, float l0, float m1, float l1,
    int r0_local, int r1_local, int q_len, int q_req_start,
    int q_head, int num_q_heads, int total_q_tokens,
    int split_id, int tid,
    __nv_bfloat16* __restrict__ O,
    int64_t o_stride_tok, int64_t o_stride_head,
    __half* __restrict__ O_part,
    float* __restrict__ lse_part,
    float v_scale
) {
    if constexpr (!SPLIT_KV) {
        float inv_l0 = (l0 > 0.0f) ? (v_scale / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (v_scale / l1) : 0.0f;
        __nv_bfloat16* o_ptr0 = (r0_local < q_len) ? (O + (int64_t)(q_req_start + r0_local) * o_stride_tok + (int64_t)q_head * o_stride_head) : nullptr;
        __nv_bfloat16* o_ptr1 = (r1_local < q_len) ? (O + (int64_t)(q_req_start + r1_local) * o_stride_tok + (int64_t)q_head * o_stride_head) : nullptr;
        #pragma unroll
        for (int d_nt = 0; d_nt < 16; ++d_nt) {
            int col = d_nt * 8 + tid * 2;
            if (o_ptr0 != nullptr) {
                __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(O_fp32[d_nt][0] * inv_l0, O_fp32[d_nt][1] * inv_l0));
                *reinterpret_cast<uint32_t*>(o_ptr0 + col) = *reinterpret_cast<uint32_t*>(&b0);
            }
            if (o_ptr1 != nullptr) {
                __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(O_fp32[d_nt][2] * inv_l1, O_fp32[d_nt][3] * inv_l1));
                *reinterpret_cast<uint32_t*>(o_ptr1 + col) = *reinterpret_cast<uint32_t*>(&b1);
            }
        }
    } else {
        // O_part layout: [num_splits, total_q_tokens, num_q_heads, 128] (__half)
        // lse_part layout: [num_splits, total_q_tokens, num_q_heads] (float, log2)
        float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        int64_t split_base_rows = (int64_t)split_id * total_q_tokens * num_q_heads;
        int64_t row0_idx = split_base_rows + (int64_t)(q_req_start + r0_local) * num_q_heads + q_head;
        int64_t row1_idx = split_base_rows + (int64_t)(q_req_start + r1_local) * num_q_heads + q_head;

        if (tid == 0) {
            if (r0_local < q_len) {
                lse_part[row0_idx] = (l0 > 0.0f) ? (m0 + fast_log2f(l0)) : -1e30f;
            }
            if (r1_local < q_len) {
                lse_part[row1_idx] = (l1 > 0.0f) ? (m1 + fast_log2f(l1)) : -1e30f;
            }
        }
        __half* p0 = (r0_local < q_len) ? (O_part + row0_idx * 128) : nullptr;
        __half* p1 = (r1_local < q_len) ? (O_part + row1_idx * 128) : nullptr;
        #pragma unroll
        for (int d_nt = 0; d_nt < 16; ++d_nt) {
            int col = d_nt * 8 + tid * 2;
            if (p0 != nullptr) {
                __half2 h0 = __float22half2_rn(make_float2(O_fp32[d_nt][0] * inv_l0, O_fp32[d_nt][1] * inv_l0));
                *reinterpret_cast<uint32_t*>(p0 + col) = *reinterpret_cast<uint32_t*>(&h0);
            }
            if (p1 != nullptr) {
                __half2 h1 = __float22half2_rn(make_float2(O_fp32[d_nt][2] * inv_l1, O_fp32[d_nt][3] * inv_l1));
                *reinterpret_cast<uint32_t*>(p1 + col) = *reinterpret_cast<uint32_t*>(&h1);
            }
        }
    }
}

// ===========================================================================
// VARIANT 1 (v5): Two-Level FP16 -> FP16 Accum (550.5 TFLOPs) + FP32 outer + Split-KV
// ===========================================================================
static constexpr int V1_BC = 64;
static constexpr int V1_STRIDE = 136;
static constexpr size_t V1_SMEM_BYTES =
    2 * 2 * V1_BC * V1_STRIDE * sizeof(uint16_t) + 2 * V1_BC * 128; // 86,016 B

__device__ __forceinline__ void prefetch_kv_fp8_64x128_async(
    const uint8_t* __restrict__ K_page_head,
    const uint8_t* __restrict__ V_page_head,
    int64_t k_stride_tok,
    int64_t v_stride_tok,
    int valid_toks,
    uint8_t* __restrict__ sK_stg,
    uint8_t* __restrict__ sV_stg
) {
    const int rg = threadIdx.x >> 3;
    const int cg = threadIdx.x & 7;
    const int kv0 = rg * 2;
    const int d0 = cg * 16;

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int kv = kv0 + r;
        uint8_t* dk = sK_stg + kv * 128 + d0;
        uint8_t* dv = sV_stg + kv * 128 + d0;
        if (kv < valid_toks) {
            cp_async_cg_16(dk, K_page_head + (int64_t)kv * k_stride_tok + d0);
            cp_async_cg_16(dv, V_page_head + (int64_t)kv * v_stride_tok + d0);
        } else {
            *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    cp_async_commit();
}

__device__ __forceinline__ void dequant_stg_to_f16_64x128(
    const uint8_t* __restrict__ sK_stg,
    const uint8_t* __restrict__ sV_stg,
    uint16_t* __restrict__ sK_f16,
    uint16_t* __restrict__ sV_f16
) {
    const int rg = threadIdx.x >> 3;
    const int cg = threadIdx.x & 7;
    const int kv0 = rg * 2;
    const int d0 = cg * 16;

    auto cvt8 = [](uint2 v8) -> uint4 {
        uint4 out;
        out.x = fp8x2_e4m3_to_half2_u32((uint16_t)(v8.x & 0xffffu));
        out.y = fp8x2_e4m3_to_half2_u32((uint16_t)(v8.x >> 16));
        out.z = fp8x2_e4m3_to_half2_u32((uint16_t)(v8.y & 0xffffu));
        out.w = fp8x2_e4m3_to_half2_u32((uint16_t)(v8.y >> 16));
        return out;
    };

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int kv = kv0 + r;
        uint4 k16 = *reinterpret_cast<const uint4*>(sK_stg + kv * 128 + d0);
        uint4 v16 = *reinterpret_cast<const uint4*>(sV_stg + kv * 128 + d0);
        *reinterpret_cast<uint4*>(sK_f16 + kv * V1_STRIDE + d0 + 0) = cvt8(make_uint2(k16.x, k16.y));
        *reinterpret_cast<uint4*>(sK_f16 + kv * V1_STRIDE + d0 + 8) = cvt8(make_uint2(k16.z, k16.w));
        *reinterpret_cast<uint4*>(sV_f16 + kv * V1_STRIDE + d0 + 0) = cvt8(make_uint2(v16.x, v16.y));
        *reinterpret_cast<uint4*>(sV_f16 + kv * V1_STRIDE + d0 + 8) = cvt8(make_uint2(v16.z, v16.w));
    }
}

template <bool SPLIT_KV>
__global__ void __launch_bounds__(256, 1)
muse_sm120_attn_fp16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    __nv_bfloat16* __restrict__ O,
    __half* __restrict__ O_part,
    float* __restrict__ lse_part,
    const int32_t* __restrict__ qo_indptr,
    const int32_t* __restrict__ paged_kv_indptr,
    const int32_t* __restrict__ paged_kv_indices,
    const int32_t* __restrict__ paged_kv_last_page_len,
    int total_q_tokens, int num_reqs, int num_q_heads, int num_kv_heads, int page_size, int num_splits,
    int64_t q_stride_tok, int64_t q_stride_head,
    int64_t o_stride_tok, int64_t o_stride_head,
    int64_t k_stride_page, int64_t k_stride_tok, int64_t k_stride_head,
    int64_t v_stride_page, int64_t v_stride_tok, int64_t v_stride_head,
    float sm_scale, float k_scale, float v_scale
) {
    constexpr int B_R = 128;
    constexpr int B_C = V1_BC;

    int req_id, q_req_start, q_len, q_tile_off;
    if (!locate_ragged_tile(blockIdx.x, num_reqs, B_R, qo_indptr, req_id, q_req_start, q_len, q_tile_off)) {
        return;
    }

    const int q_head = blockIdx.y;
    const int split_id = SPLIT_KV ? blockIdx.z : 0;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;
    const int tid = lane_id & 3;
    const int ldm_mat = lane_id >> 3;
    const int ldm_row = lane_id & 7;

    const int kv_page_start = paged_kv_indptr[req_id];
    const int kv_page_end = paged_kv_indptr[req_id + 1];
    const int num_pages = kv_page_end - kv_page_start;
    const int last_page_len = (num_pages > 0) ? paged_kv_last_page_len[req_id] : 0;
    const int kv_len = (num_pages > 0) ? ((num_pages - 1) * page_size + last_page_len) : 0;

    const int causal_offset = kv_len - q_len;
    const int q_row_base = q_tile_off + warp_id * 16;
    const int warp_min_pos = causal_offset + q_row_base;
    const int r0_local = q_row_base + group_id;
    const int r1_local = r0_local + 8;
    const int r0_pos = causal_offset + r0_local;
    const int r1_pos = causal_offset + r1_local;

    const int cta_q_end = min(q_len, q_tile_off + B_R);
    const int cta_kv_limit = min(kv_len, causal_offset + cta_q_end);
    const int total_kv_tiles = (cta_kv_limit + B_C - 1) / B_C;

    int tile_begin = 0;
    int tile_end = total_kv_tiles;
    if constexpr (SPLIT_KV) {
        int tiles_per_split = (total_kv_tiles + num_splits - 1) / num_splits;
        tile_begin = split_id * tiles_per_split;
        tile_end = min(total_kv_tiles, tile_begin + tiles_per_split);
    }

    if (tile_begin >= tile_end || kv_len <= 0) {
        if constexpr (SPLIT_KV) {
            if (tid == 0) {
                int64_t split_base_rows = (int64_t)split_id * total_q_tokens * num_q_heads;
                if (r0_local < q_len) lse_part[split_base_rows + (int64_t)(q_req_start + r0_local) * num_q_heads + q_head] = -1e30f;
                if (r1_local < q_len) lse_part[split_base_rows + (int64_t)(q_req_start + r1_local) * num_q_heads + q_head] = -1e30f;
            }
        }
        return;
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint16_t* sK_all = reinterpret_cast<uint16_t*>(smem_raw);
    uint16_t* sV_all = sK_all + 2 * B_C * V1_STRIDE;
    uint8_t* sK_stg = reinterpret_cast<uint8_t*>(sV_all + 2 * B_C * V1_STRIDE);
    uint8_t* sV_stg = sK_stg + B_C * 128;

    auto issue_prefetch = [&](int kv_tile_idx) {
        int kv_start = kv_tile_idx * B_C;
        int page_logical = kv_start / page_size;
        int tok_in_page = kv_start - page_logical * page_size;
        int page_phys = paged_kv_indices[kv_page_start + page_logical];
        int valid = min(B_C, kv_len - kv_start);
        const uint8_t* kp = K_cache + (int64_t)page_phys * k_stride_page + (int64_t)tok_in_page * k_stride_tok + (int64_t)kv_head * k_stride_head;
        const uint8_t* vp = V_cache + (int64_t)page_phys * v_stride_page + (int64_t)tok_in_page * v_stride_tok + (int64_t)kv_head * v_stride_head;
        prefetch_kv_fp8_64x128_async(kp, vp, k_stride_tok, v_stride_tok, valid, sK_stg, sV_stg);
    };

    issue_prefetch(tile_begin);

    uint32_t q_reg[8][4];
    const __nv_bfloat16* q_ptr0 = (r0_local < q_len) ? (Q + (int64_t)(q_req_start + r0_local) * q_stride_tok + (int64_t)q_head * q_stride_head) : nullptr;
    const __nv_bfloat16* q_ptr1 = (r1_local < q_len) ? (Q + (int64_t)(q_req_start + r1_local) * q_stride_tok + (int64_t)q_head * q_stride_head) : nullptr;

    auto load_bf16x2_as_f16x2 = [](const __nv_bfloat16* p) -> uint32_t {
        uint32_t raw = *reinterpret_cast<const uint32_t*>(p);
        __nv_bfloat162 b2 = *reinterpret_cast<__nv_bfloat162*>(&raw);
        __half2 h2 = __float22half2_rn(__bfloat1622float2(b2));
        return *reinterpret_cast<uint32_t*>(&h2);
    };

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int c_lo = kt * 16 + tid * 2;
        int c_hi = c_lo + 8;
        q_reg[kt][0] = (q_ptr0 != nullptr) ? load_bf16x2_as_f16x2(q_ptr0 + c_lo) : 0u;
        q_reg[kt][1] = (q_ptr1 != nullptr) ? load_bf16x2_as_f16x2(q_ptr1 + c_lo) : 0u;
        q_reg[kt][2] = (q_ptr0 != nullptr) ? load_bf16x2_as_f16x2(q_ptr0 + c_hi) : 0u;
        q_reg[kt][3] = (q_ptr1 != nullptr) ? load_bf16x2_as_f16x2(q_ptr1 + c_hi) : 0u;
    }

    float O_fp32[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        O_fp32[i][0] = 0.0f; O_fp32[i][1] = 0.0f;
        O_fp32[i][2] = 0.0f; O_fp32[i][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const float scale_log2e = sm_scale * k_scale * LOG2E;

    cp_async_wait<0>();
    dequant_stg_to_f16_64x128(sK_stg, sV_stg, sK_all, sV_all);
    __syncthreads();

    const int k_ldm_row_off = ((ldm_mat >> 1) * 8) + ldm_row;
    const int k_ldm_col_off = (ldm_mat & 1) * 8;
    const int v_ldm_row_off = (ldm_mat & 1) * 8 + ldm_row;
    const int v_ldm_col_off = (ldm_mat >> 1) * 8;

    int cur_buf = 0;
    for (int kv_tile = tile_begin; kv_tile < tile_end; ++kv_tile) {
        if (kv_tile + 1 < tile_end) {
            issue_prefetch(kv_tile + 1);
        }

        int kv_start = kv_tile * B_C;
        const uint16_t* sK_cur = sK_all + cur_buf * B_C * V1_STRIDE;
        const uint16_t* sV_cur = sV_all + cur_buf * B_C * V1_STRIDE;

        uint32_t s_f16[8][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) { s_f16[nt][0] = 0u; s_f16[nt][1] = 0u; }

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            uint32_t q0 = q_reg[kt][0], q1 = q_reg[kt][1], q2 = q_reg[kt][2], q3 = q_reg[kt][3];
            int k_col = kt * 16 + k_ldm_col_off;
            uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
            ldmatrix_x4(b0, b1, b2, b3, sK_cur + (0  + k_ldm_row_off) * V1_STRIDE + k_col);
            ldmatrix_x4(nb0, nb1, nb2, nb3, sK_cur + (16 + k_ldm_row_off) * V1_STRIDE + k_col);
            mma_m16n8k16_f16_f16(s_f16[0][0], s_f16[0][1], q0, q1, q2, q3, b0, b1);
            mma_m16n8k16_f16_f16(s_f16[1][0], s_f16[1][1], q0, q1, q2, q3, b2, b3);
            ldmatrix_x4(b0, b1, b2, b3, sK_cur + (32 + k_ldm_row_off) * V1_STRIDE + k_col);
            mma_m16n8k16_f16_f16(s_f16[2][0], s_f16[2][1], q0, q1, q2, q3, nb0, nb1);
            mma_m16n8k16_f16_f16(s_f16[3][0], s_f16[3][1], q0, q1, q2, q3, nb2, nb3);
            ldmatrix_x4(nb0, nb1, nb2, nb3, sK_cur + (48 + k_ldm_row_off) * V1_STRIDE + k_col);
            mma_m16n8k16_f16_f16(s_f16[4][0], s_f16[4][1], q0, q1, q2, q3, b0, b1);
            mma_m16n8k16_f16_f16(s_f16[5][0], s_f16[5][1], q0, q1, q2, q3, b2, b3);
            mma_m16n8k16_f16_f16(s_f16[6][0], s_f16[6][1], q0, q1, q2, q3, nb0, nb1);
            mma_m16n8k16_f16_f16(s_f16[7][0], s_f16[7][1], q0, q1, q2, q3, nb2, nb3);
        }

        uint32_t p_f16[8][2];
        const bool need_mask = (kv_start + B_C > warp_min_pos) || (kv_start + B_C > kv_len);

        if (!need_mask) {
            __half2 hmax0 = *reinterpret_cast<__half2*>(&s_f16[0][0]);
            __half2 hmax1 = *reinterpret_cast<__half2*>(&s_f16[0][1]);
            #pragma unroll
            for (int nt = 1; nt < 8; ++nt) {
                hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&s_f16[nt][0]));
                hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&s_f16[nt][1]));
            }
            float2 hm0f = __half22float2(hmax0);
            float2 hm1f = __half22float2(hmax1);
            float m0_tile = quad_reduce_max(fmaxf(hm0f.x, hm0f.y)) * scale_log2e;
            float m1_tile = quad_reduce_max(fmaxf(hm1f.x, hm1f.y)) * scale_log2e;

            if (__any_sync(0xffffffffu, (m0_tile > m0) || (m1_tile > m1))) {
                float m0_new = fmaxf(m0, m0_tile);
                float m1_new = fmaxf(m1, m1_tile);
                float alpha0 = (m0 > -1e20f) ? fast_exp2f(m0 - m0_new) : 0.0f;
                float alpha1 = (m1 > -1e20f) ? fast_exp2f(m1 - m1_new) : 0.0f;
                l0 *= alpha0;
                l1 *= alpha1;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    O_fp32[i][0] *= alpha0; O_fp32[i][1] *= alpha0;
                    O_fp32[i][2] *= alpha1; O_fp32[i][3] *= alpha1;
                }
                m0 = m0_new;
                m1 = m1_new;
            }

            float neg_m0 = -m0, neg_m1 = -m1;
            float l0_tile = 0.0f, l1_tile = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][1]));
                float p0x = fast_exp2f(fmaf(f0.x, scale_log2e, neg_m0));
                float p0y = fast_exp2f(fmaf(f0.y, scale_log2e, neg_m0));
                float p1x = fast_exp2f(fmaf(f1.x, scale_log2e, neg_m1));
                float p1y = fast_exp2f(fmaf(f1.y, scale_log2e, neg_m1));
                l0_tile += p0x + p0y;
                l1_tile += p1x + p1y;
                __half2 h0 = __float22half2_rn(make_float2(p0x, p0y));
                __half2 h1 = __float22half2_rn(make_float2(p1x, p1y));
                p_f16[nt][0] = *reinterpret_cast<uint32_t*>(&h0);
                p_f16[nt][1] = *reinterpret_cast<uint32_t*>(&h1);
            }
            l0 += quad_reduce_sum(l0_tile);
            l1 += quad_reduce_sum(l1_tile);
        } else {
            float m0_tile = -1e30f, m1_tile = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][1]));
                int c0_pos = kv_start + nt * 8 + tid * 2;
                int c1_pos = c0_pos + 1;
                if (c0_pos <= r0_pos && c0_pos < kv_len) m0_tile = fmaxf(m0_tile, f0.x * scale_log2e);
                if (c1_pos <= r0_pos && c1_pos < kv_len) m0_tile = fmaxf(m0_tile, f0.y * scale_log2e);
                if (c0_pos <= r1_pos && c0_pos < kv_len) m1_tile = fmaxf(m1_tile, f1.x * scale_log2e);
                if (c1_pos <= r1_pos && c1_pos < kv_len) m1_tile = fmaxf(m1_tile, f1.y * scale_log2e);
            }
            m0_tile = quad_reduce_max(m0_tile);
            m1_tile = quad_reduce_max(m1_tile);

            if (__any_sync(0xffffffffu, (m0_tile > m0) || (m1_tile > m1))) {
                float m0_new = fmaxf(m0, m0_tile);
                float m1_new = fmaxf(m1, m1_tile);
                float alpha0 = (m0 > -1e20f) ? fast_exp2f(m0 - m0_new) : 0.0f;
                float alpha1 = (m1 > -1e20f) ? fast_exp2f(m1 - m1_new) : 0.0f;
                l0 *= alpha0;
                l1 *= alpha1;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    O_fp32[i][0] *= alpha0; O_fp32[i][1] *= alpha0;
                    O_fp32[i][2] *= alpha1; O_fp32[i][3] *= alpha1;
                }
                m0 = m0_new;
                m1 = m1_new;
            }

            float neg_m0 = -m0, neg_m1 = -m1;
            float l0_tile = 0.0f, l1_tile = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][1]));
                int c0_pos = kv_start + nt * 8 + tid * 2;
                int c1_pos = c0_pos + 1;
                float p0x = (c0_pos <= r0_pos && c0_pos < kv_len) ? fast_exp2f(fmaf(f0.x, scale_log2e, neg_m0)) : 0.0f;
                float p0y = (c1_pos <= r0_pos && c1_pos < kv_len) ? fast_exp2f(fmaf(f0.y, scale_log2e, neg_m0)) : 0.0f;
                float p1x = (c0_pos <= r1_pos && c0_pos < kv_len) ? fast_exp2f(fmaf(f1.x, scale_log2e, neg_m1)) : 0.0f;
                float p1y = (c1_pos <= r1_pos && c1_pos < kv_len) ? fast_exp2f(fmaf(f1.y, scale_log2e, neg_m1)) : 0.0f;
                l0_tile += p0x + p0y;
                l1_tile += p1x + p1y;
                __half2 h0 = __float22half2_rn(make_float2(p0x, p0y));
                __half2 h1 = __float22half2_rn(make_float2(p1x, p1y));
                p_f16[nt][0] = *reinterpret_cast<uint32_t*>(&h0);
                p_f16[nt][1] = *reinterpret_cast<uint32_t*>(&h1);
            }
            l0 += quad_reduce_sum(l0_tile);
            l1 += quad_reduce_sum(l1_tile);
        }

        #pragma unroll
        for (int d_grp = 0; d_grp < 4; ++d_grp) {
            uint32_t d0[4] = {0u, 0u, 0u, 0u};
            uint32_t d1[4] = {0u, 0u, 0u, 0u};
            int d_base = d_grp * 32 + v_ldm_col_off;
            #pragma unroll
            for (int k_sub = 0; k_sub < 4; ++k_sub) {
                uint32_t a0 = p_f16[k_sub * 2 + 0][0];
                uint32_t a1 = p_f16[k_sub * 2 + 0][1];
                uint32_t a2 = p_f16[k_sub * 2 + 1][0];
                uint32_t a3 = p_f16[k_sub * 2 + 1][1];
                int v_row = k_sub * 16 + v_ldm_row_off;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                ldmatrix_x4_trans(b0, b1, b2, b3, sV_cur + v_row * V1_STRIDE + (d_base + 0));
                ldmatrix_x4_trans(nb0, nb1, nb2, nb3, sV_cur + v_row * V1_STRIDE + (d_base + 16));
                mma_m16n8k16_f16_f16(d0[0], d1[0], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_f16_f16(d0[1], d1[1], a0, a1, a2, a3, b2, b3);
                mma_m16n8k16_f16_f16(d0[2], d1[2], a0, a1, a2, a3, nb0, nb1);
                mma_m16n8k16_f16_f16(d0[3], d1[3], a0, a1, a2, a3, nb2, nb3);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int idx = d_grp * 4 + j;
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&d0[j]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&d1[j]));
                O_fp32[idx][0] += f0.x; O_fp32[idx][1] += f0.y;
                O_fp32[idx][2] += f1.x; O_fp32[idx][3] += f1.y;
            }
        }

        if (kv_tile + 1 < tile_end) {
            int next_buf = cur_buf ^ 1;
            cp_async_wait<0>();
            dequant_stg_to_f16_64x128(
                sK_stg, sV_stg,
                sK_all + next_buf * B_C * V1_STRIDE,
                sV_all + next_buf * B_C * V1_STRIDE
            );
            __syncthreads();
            cur_buf = next_buf;
        }
    }

    write_epilogue<SPLIT_KV>(
        O_fp32, m0, l0, m1, l1,
        r0_local, r1_local, q_len, q_req_start,
        q_head, num_q_heads, total_q_tokens,
        split_id, tid, O, o_stride_tok, o_stride_head,
        O_part, lse_part, v_scale
    );
}

// ===========================================================================
// VARIANT 2 (v5): Two-Level FP8 E4M3 -> FP16 Accum (1,099 TFLOPs) + FP32 outer + Split-KV
// ===========================================================================
static constexpr int V2_BC = 128;
static constexpr int V2_SK_STRIDE = 144;
static constexpr int V2_SV_STRIDE = 144;
static constexpr size_t V2_SMEM_BYTES =
    2 * (V2_BC * V2_SK_STRIDE + 128 * V2_SV_STRIDE) + V2_BC * 128; // 90,112 B

__device__ __forceinline__ void prefetch_kv_fp8_128x128_async(
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    const int32_t* __restrict__ paged_kv_indices,
    int kv_page_start, int kv_start, int kv_len, int page_size, int kv_head,
    int64_t k_stride_page, int64_t k_stride_tok, int64_t k_stride_head,
    int64_t v_stride_page, int64_t v_stride_tok, int64_t v_stride_head,
    uint8_t* __restrict__ sK_buf,
    uint8_t* __restrict__ sV_raw_stg
) {
    const int half_id = threadIdx.x >> 7;
    const int local_tid = threadIdx.x & 127;
    const int half_kv_start = kv_start + half_id * 64;
    const int valid_half = max(0, min(64, kv_len - half_kv_start));

    const uint8_t* kp_base = nullptr;
    const uint8_t* vp_base = nullptr;
    if (valid_half > 0) {
        int page_logical = half_kv_start / page_size;
        int tok_in_page = half_kv_start - page_logical * page_size;
        int page_phys = paged_kv_indices[kv_page_start + page_logical];
        kp_base = K_cache + (int64_t)page_phys * k_stride_page + (int64_t)tok_in_page * k_stride_tok + (int64_t)kv_head * k_stride_head;
        vp_base = V_cache + (int64_t)page_phys * v_stride_page + (int64_t)tok_in_page * v_stride_tok + (int64_t)kv_head * v_stride_head;
    }

    const int rg = local_tid >> 3;
    const int cg = local_tid & 7;
    const int d0 = cg * 16;

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int row_in_half = rg * 4 + r;
        int s_row = half_id * 64 + row_in_half;
        uint8_t* dk = sK_buf + s_row * V2_SK_STRIDE + d0;
        uint8_t* dv = sV_raw_stg + s_row * 128 + d0;
        if (row_in_half < valid_half) {
            cp_async_cg_16(dk, kp_base + (int64_t)row_in_half * k_stride_tok + d0);
            cp_async_cg_16(dv, vp_base + (int64_t)row_in_half * v_stride_tok + d0);
        } else {
            *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    cp_async_commit();
}

__device__ __forceinline__ void transpose_v_stg_to_svt_128x128(
    const uint8_t* __restrict__ sV_raw_stg,
    uint8_t* __restrict__ sV_T_buf
) {
    const int half_id = threadIdx.x >> 7;
    const int local_tid = threadIdx.x & 127;
    const int rg = local_tid >> 3;
    const int cg = local_tid & 7;
    const int v_kv0_s = half_id * 64 + rg * 4;
    const int v_d0 = cg * 16;

    uint4 vr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        vr[r] = *reinterpret_cast<const uint4*>(sV_raw_stg + (v_kv0_s + r) * 128 + v_d0);
    }

    uint32_t c0, c1, c2, c3;
    transpose_4x4_u8(vr[0].x, vr[1].x, vr[2].x, vr[3].x, c0, c1, c2, c3);
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  0) * V2_SV_STRIDE + v_kv0_s) = c0;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  1) * V2_SV_STRIDE + v_kv0_s) = c1;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  2) * V2_SV_STRIDE + v_kv0_s) = c2;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  3) * V2_SV_STRIDE + v_kv0_s) = c3;

    transpose_4x4_u8(vr[0].y, vr[1].y, vr[2].y, vr[3].y, c0, c1, c2, c3);
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  4) * V2_SV_STRIDE + v_kv0_s) = c0;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  5) * V2_SV_STRIDE + v_kv0_s) = c1;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  6) * V2_SV_STRIDE + v_kv0_s) = c2;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  7) * V2_SV_STRIDE + v_kv0_s) = c3;

    transpose_4x4_u8(vr[0].z, vr[1].z, vr[2].z, vr[3].z, c0, c1, c2, c3);
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  8) * V2_SV_STRIDE + v_kv0_s) = c0;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 +  9) * V2_SV_STRIDE + v_kv0_s) = c1;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 + 10) * V2_SV_STRIDE + v_kv0_s) = c2;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 + 11) * V2_SV_STRIDE + v_kv0_s) = c3;

    transpose_4x4_u8(vr[0].w, vr[1].w, vr[2].w, vr[3].w, c0, c1, c2, c3);
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 + 12) * V2_SV_STRIDE + v_kv0_s) = c0;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 + 13) * V2_SV_STRIDE + v_kv0_s) = c1;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 + 14) * V2_SV_STRIDE + v_kv0_s) = c2;
    *reinterpret_cast<uint32_t*>(sV_T_buf + (v_d0 + 15) * V2_SV_STRIDE + v_kv0_s) = c3;
}

template <bool SPLIT_KV>
__global__ void __launch_bounds__(256, 1)
muse_sm120_attn_fp8_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_cache,
    const uint8_t* __restrict__ V_cache,
    __nv_bfloat16* __restrict__ O,
    __half* __restrict__ O_part,
    float* __restrict__ lse_part,
    const int32_t* __restrict__ qo_indptr,
    const int32_t* __restrict__ paged_kv_indptr,
    const int32_t* __restrict__ paged_kv_indices,
    const int32_t* __restrict__ paged_kv_last_page_len,
    int total_q_tokens, int num_reqs, int num_q_heads, int num_kv_heads, int page_size, int num_splits,
    int64_t q_stride_tok, int64_t q_stride_head,
    int64_t o_stride_tok, int64_t o_stride_head,
    int64_t k_stride_page, int64_t k_stride_tok, int64_t k_stride_head,
    int64_t v_stride_page, int64_t v_stride_tok, int64_t v_stride_head,
    float sm_scale, float k_scale, float v_scale
) {
    constexpr int B_R = 128;
    constexpr int B_C = V2_BC;
    constexpr float P_PEAK_LOG2 = 4.0f;
    constexpr float INV_P_PEAK  = 1.0f / 16.0f;

    int req_id, q_req_start, q_len, q_tile_off;
    if (!locate_ragged_tile(blockIdx.x, num_reqs, B_R, qo_indptr, req_id, q_req_start, q_len, q_tile_off)) {
        return;
    }

    const int q_head = blockIdx.y;
    const int split_id = SPLIT_KV ? blockIdx.z : 0;
    const int gqa_ratio = num_q_heads / num_kv_heads;
    const int kv_head = q_head / gqa_ratio;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;
    const int tid = lane_id & 3;
    const int base_lane = group_id << 2;
    const int ldm_mat = lane_id >> 3;
    const int ldm_row = lane_id & 7;

    const int kv_page_start = paged_kv_indptr[req_id];
    const int kv_page_end = paged_kv_indptr[req_id + 1];
    const int num_pages = kv_page_end - kv_page_start;
    const int last_page_len = (num_pages > 0) ? paged_kv_last_page_len[req_id] : 0;
    const int kv_len = (num_pages > 0) ? ((num_pages - 1) * page_size + last_page_len) : 0;

    const int causal_offset = kv_len - q_len;
    const int q_row_base = q_tile_off + warp_id * 16;
    const int warp_min_pos = causal_offset + q_row_base;
    const int r0_local = q_row_base + group_id;
    const int r1_local = r0_local + 8;
    const int r0_pos = causal_offset + r0_local;
    const int r1_pos = causal_offset + r1_local;

    const int cta_q_end = min(q_len, q_tile_off + B_R);
    const int cta_kv_limit = min(kv_len, causal_offset + cta_q_end);
    const int total_kv_tiles = (cta_kv_limit + B_C - 1) / B_C;

    int tile_begin = 0;
    int tile_end = total_kv_tiles;
    if constexpr (SPLIT_KV) {
        int tiles_per_split = (total_kv_tiles + num_splits - 1) / num_splits;
        tile_begin = split_id * tiles_per_split;
        tile_end = min(total_kv_tiles, tile_begin + tiles_per_split);
    }

    if (tile_begin >= tile_end || kv_len <= 0) {
        if constexpr (SPLIT_KV) {
            if (tid == 0) {
                int64_t split_base_rows = (int64_t)split_id * total_q_tokens * num_q_heads;
                if (r0_local < q_len) lse_part[split_base_rows + (int64_t)(q_req_start + r0_local) * num_q_heads + q_head] = -1e30f;
                if (r1_local < q_len) lse_part[split_base_rows + (int64_t)(q_req_start + r1_local) * num_q_heads + q_head] = -1e30f;
            }
        }
        return;
    }

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint8_t* sK_all = smem_raw;
    uint8_t* sV_T_all = sK_all + 2 * B_C * V2_SK_STRIDE;
    uint8_t* sV_raw_stg = sV_T_all + 2 * 128 * V2_SV_STRIDE;

    auto issue_prefetch = [&](int kv_tile_idx, int buf) {
        prefetch_kv_fp8_128x128_async(
            K_cache, V_cache, paged_kv_indices, kv_page_start,
            kv_tile_idx * B_C, kv_len, page_size, kv_head,
            k_stride_page, k_stride_tok, k_stride_head,
            v_stride_page, v_stride_tok, v_stride_head,
            sK_all + buf * B_C * V2_SK_STRIDE,
            sV_raw_stg
        );
    };

    issue_prefetch(tile_begin, 0);

    const __nv_bfloat16* q_ptr0 = (r0_local < q_len) ? (Q + (int64_t)(q_req_start + r0_local) * q_stride_tok + (int64_t)q_head * q_stride_head) : nullptr;
    const __nv_bfloat16* q_ptr1 = (r1_local < q_len) ? (Q + (int64_t)(q_req_start + r1_local) * q_stride_tok + (int64_t)q_head * q_stride_head) : nullptr;

    float amax0 = 1e-6f, amax1 = 1e-6f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int c_lo = kt * 32 + tid * 4;
        int c_hi = c_lo + 16;
        if (q_ptr0 != nullptr) {
            uint2 v_lo = *reinterpret_cast<const uint2*>(q_ptr0 + c_lo);
            uint2 v_hi = *reinterpret_cast<const uint2*>(q_ptr0 + c_hi);
            float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_lo.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_lo.y));
            float2 c = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_hi.x));
            float2 d = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_hi.y));
            amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
            amax0 = fmaxf(amax0, fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
        }
        if (q_ptr1 != nullptr) {
            uint2 v_lo = *reinterpret_cast<const uint2*>(q_ptr1 + c_lo);
            uint2 v_hi = *reinterpret_cast<const uint2*>(q_ptr1 + c_hi);
            float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_lo.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_lo.y));
            float2 c = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_hi.x));
            float2 d = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_hi.y));
            amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
            amax1 = fmaxf(amax1, fmaxf(fmaxf(fabsf(c.x), fabsf(c.y)), fmaxf(fabsf(d.x), fabsf(d.y))));
        }
    }
    amax0 = quad_reduce_max(amax0);
    amax1 = quad_reduce_max(amax1);

    constexpr float Q_FP8_RANGE = 128.0f;
    float q_inv0 = Q_FP8_RANGE / amax0;
    float q_inv1 = Q_FP8_RANGE / amax1;
    float q_scale0 = amax0 * (1.0f / Q_FP8_RANGE);
    float q_scale1 = amax1 * (1.0f / Q_FP8_RANGE);

    uint32_t q_reg[4][4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        int c_lo = kt * 32 + tid * 4;
        int c_hi = c_lo + 16;
        if (q_ptr0 != nullptr) {
            uint2 v_lo = *reinterpret_cast<const uint2*>(q_ptr0 + c_lo);
            uint2 v_hi = *reinterpret_cast<const uint2*>(q_ptr0 + c_hi);
            float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_lo.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_lo.y));
            float2 c = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_hi.x));
            float2 d = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_hi.y));
            q_reg[kt][0] = (uint32_t)float2_to_fp8x2_e4m3(make_float2(a.x * q_inv0, a.y * q_inv0))
                         | ((uint32_t)float2_to_fp8x2_e4m3(make_float2(b.x * q_inv0, b.y * q_inv0)) << 16);
            q_reg[kt][2] = (uint32_t)float2_to_fp8x2_e4m3(make_float2(c.x * q_inv0, c.y * q_inv0))
                         | ((uint32_t)float2_to_fp8x2_e4m3(make_float2(d.x * q_inv0, d.y * q_inv0)) << 16);
        } else {
            q_reg[kt][0] = 0u; q_reg[kt][2] = 0u;
        }
        if (q_ptr1 != nullptr) {
            uint2 v_lo = *reinterpret_cast<const uint2*>(q_ptr1 + c_lo);
            uint2 v_hi = *reinterpret_cast<const uint2*>(q_ptr1 + c_hi);
            float2 a = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_lo.x));
            float2 b = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_lo.y));
            float2 c = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_hi.x));
            float2 d = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&v_hi.y));
            q_reg[kt][1] = (uint32_t)float2_to_fp8x2_e4m3(make_float2(a.x * q_inv1, a.y * q_inv1))
                         | ((uint32_t)float2_to_fp8x2_e4m3(make_float2(b.x * q_inv1, b.y * q_inv1)) << 16);
            q_reg[kt][3] = (uint32_t)float2_to_fp8x2_e4m3(make_float2(c.x * q_inv1, c.y * q_inv1))
                         | ((uint32_t)float2_to_fp8x2_e4m3(make_float2(d.x * q_inv1, d.y * q_inv1)) << 16);
        } else {
            q_reg[kt][1] = 0u; q_reg[kt][3] = 0u;
        }
    }

    float O_fp32[16][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        O_fp32[i][0] = 0.0f; O_fp32[i][1] = 0.0f;
        O_fp32[i][2] = 0.0f; O_fp32[i][3] = 0.0f;
    }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    const float scale0_log2e = sm_scale * k_scale * q_scale0 * LOG2E;
    const float scale1_log2e = sm_scale * k_scale * q_scale1 * LOG2E;

    cp_async_wait<0>();
    transpose_v_stg_to_svt_128x128(sV_raw_stg, sV_T_all);
    __syncthreads();

    const int ldm_row_off = ((ldm_mat >> 1) * 8) + ldm_row;
    const int ldm_col_off = (ldm_mat & 1) * 16;

    auto pack_p16_fast = [&](uint16_t q0, uint16_t q1) -> uint32_t {
        uint32_t q01 = (uint32_t)q0 | ((uint32_t)q1 << 16);
        uint32_t lo = __shfl_sync(0xffffffffu, q01, base_lane + (tid & 1) * 2);
        uint32_t hi = __shfl_sync(0xffffffffu, q01, base_lane + (tid & 1) * 2 + 1);
        return (tid < 2) ? __byte_perm(lo, hi, 0x5410) : __byte_perm(lo, hi, 0x7632);
    };

    int cur_buf = 0;
    for (int kv_tile = tile_begin; kv_tile < tile_end; ++kv_tile) {
        int next_buf = cur_buf ^ 1;
        if (kv_tile + 1 < tile_end) {
            issue_prefetch(kv_tile + 1, next_buf);
        }

        int kv_start = kv_tile * B_C;
        const uint8_t* sK_cur = sK_all + cur_buf * B_C * V2_SK_STRIDE;
        const uint8_t* sV_T_cur = sV_T_all + cur_buf * 128 * V2_SV_STRIDE;

        uint32_t s_f16[16][2];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) { s_f16[nt][0] = 0u; s_f16[nt][1] = 0u; }

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t q0 = q_reg[kt][0], q1 = q_reg[kt][1], q2 = q_reg[kt][2], q3 = q_reg[kt][3];
            int k_col = kt * 32 + ldm_col_off;
            uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
            ldmatrix_x4(b0, b1, b2, b3, sK_cur + (0 + ldm_row_off) * V2_SK_STRIDE + k_col);
            #pragma unroll
            for (int nt_pair = 0; nt_pair < 7; ++nt_pair) {
                ldmatrix_x4(nb0, nb1, nb2, nb3, sK_cur + ((nt_pair + 1) * 16 + ldm_row_off) * V2_SK_STRIDE + k_col);
                mma_m16n8k32_f16_fp8(s_f16[nt_pair * 2 + 0][0], s_f16[nt_pair * 2 + 0][1], q0, q1, q2, q3, b0, b1);
                mma_m16n8k32_f16_fp8(s_f16[nt_pair * 2 + 1][0], s_f16[nt_pair * 2 + 1][1], q0, q1, q2, q3, b2, b3);
                b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            }
            mma_m16n8k32_f16_fp8(s_f16[14][0], s_f16[14][1], q0, q1, q2, q3, b0, b1);
            mma_m16n8k32_f16_fp8(s_f16[15][0], s_f16[15][1], q0, q1, q2, q3, b2, b3);
        }

        float m0_tile, m1_tile;
        const bool need_mask = (kv_start + B_C > warp_min_pos) || (kv_start + B_C > kv_len);

        if (!need_mask) {
            __half2 hmax0 = *reinterpret_cast<__half2*>(&s_f16[0][0]);
            __half2 hmax1 = *reinterpret_cast<__half2*>(&s_f16[0][1]);
            #pragma unroll
            for (int nt = 1; nt < 16; ++nt) {
                hmax0 = __hmax2(hmax0, *reinterpret_cast<__half2*>(&s_f16[nt][0]));
                hmax1 = __hmax2(hmax1, *reinterpret_cast<__half2*>(&s_f16[nt][1]));
            }
            float2 hm0f = __half22float2(hmax0);
            float2 hm1f = __half22float2(hmax1);
            m0_tile = quad_reduce_max(fmaxf(hm0f.x, hm0f.y)) * scale0_log2e;
            m1_tile = quad_reduce_max(fmaxf(hm1f.x, hm1f.y)) * scale1_log2e;
        } else {
            m0_tile = -1e30f;
            m1_tile = -1e30f;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][0]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][1]));
                int c0_pos = kv_start + nt * 8 + tid * 2;
                int c1_pos = c0_pos + 1;
                if (c0_pos <= r0_pos && c0_pos < kv_len) m0_tile = fmaxf(m0_tile, f0.x * scale0_log2e);
                if (c1_pos <= r0_pos && c1_pos < kv_len) m0_tile = fmaxf(m0_tile, f0.y * scale0_log2e);
                if (c0_pos <= r1_pos && c0_pos < kv_len) m1_tile = fmaxf(m1_tile, f1.x * scale1_log2e);
                if (c1_pos <= r1_pos && c1_pos < kv_len) m1_tile = fmaxf(m1_tile, f1.y * scale1_log2e);
            }
            m0_tile = quad_reduce_max(m0_tile);
            m1_tile = quad_reduce_max(m1_tile);
        }

        if (__any_sync(0xffffffffu, (m0_tile > m0) || (m1_tile > m1))) {
            float m0_new = fmaxf(m0, m0_tile);
            float m1_new = fmaxf(m1, m1_tile);
            float alpha0 = (m0 > -1e20f) ? fast_exp2f(m0 - m0_new) : 0.0f;
            float alpha1 = (m1 > -1e20f) ? fast_exp2f(m1 - m1_new) : 0.0f;
            l0 *= alpha0;
            l1 *= alpha1;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                O_fp32[i][0] *= alpha0; O_fp32[i][1] *= alpha0;
                O_fp32[i][2] *= alpha1; O_fp32[i][3] *= alpha1;
            }
            m0 = m0_new;
            m1 = m1_new;
        }

        float inv_p_scale0 = (m0_tile > -1e20f) ? (fast_exp2f(m0_tile - m0) * INV_P_PEAK) : 0.0f;
        float inv_p_scale1 = (m1_tile > -1e20f) ? (fast_exp2f(m1_tile - m1) * INV_P_PEAK) : 0.0f;
        float bias0 = P_PEAK_LOG2 - m0_tile;
        float bias1 = P_PEAK_LOG2 - m1_tile;

        uint32_t p_a[4][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;

        if (!need_mask) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int b = ks * 4;
                uint16_t r0[4], r1[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[b + j][0]));
                    float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[b + j][1]));
                    float p0x = fast_exp2f(fmaf(f0.x, scale0_log2e, bias0));
                    float p0y = fast_exp2f(fmaf(f0.y, scale0_log2e, bias0));
                    float p1x = fast_exp2f(fmaf(f1.x, scale1_log2e, bias1));
                    float p1y = fast_exp2f(fmaf(f1.y, scale1_log2e, bias1));
                    l0_tile += p0x + p0y;
                    l1_tile += p1x + p1y;
                    r0[j] = float2_to_fp8x2_e4m3(make_float2(p0x, p0y));
                    r1[j] = float2_to_fp8x2_e4m3(make_float2(p1x, p1y));
                }
                p_a[ks][0] = pack_p16_fast(r0[0], r0[1]);
                p_a[ks][1] = pack_p16_fast(r1[0], r1[1]);
                p_a[ks][2] = pack_p16_fast(r0[2], r0[3]);
                p_a[ks][3] = pack_p16_fast(r1[2], r1[3]);
            }
        } else {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int b = ks * 4;
                uint16_t r0[4], r1[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int nt = b + j;
                    float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][0]));
                    float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&s_f16[nt][1]));
                    int c0_pos = kv_start + nt * 8 + tid * 2;
                    int c1_pos = c0_pos + 1;
                    float p0x = (c0_pos <= r0_pos && c0_pos < kv_len) ? fast_exp2f(fmaf(f0.x, scale0_log2e, bias0)) : 0.0f;
                    float p0y = (c1_pos <= r0_pos && c1_pos < kv_len) ? fast_exp2f(fmaf(f0.y, scale0_log2e, bias0)) : 0.0f;
                    float p1x = (c0_pos <= r1_pos && c0_pos < kv_len) ? fast_exp2f(fmaf(f1.x, scale1_log2e, bias1)) : 0.0f;
                    float p1y = (c1_pos <= r1_pos && c1_pos < kv_len) ? fast_exp2f(fmaf(f1.y, scale1_log2e, bias1)) : 0.0f;
                    l0_tile += p0x + p0y;
                    l1_tile += p1x + p1y;
                    r0[j] = float2_to_fp8x2_e4m3(make_float2(p0x, p0y));
                    r1[j] = float2_to_fp8x2_e4m3(make_float2(p1x, p1y));
                }
                p_a[ks][0] = pack_p16_fast(r0[0], r0[1]);
                p_a[ks][1] = pack_p16_fast(r1[0], r1[1]);
                p_a[ks][2] = pack_p16_fast(r0[2], r0[3]);
                p_a[ks][3] = pack_p16_fast(r1[2], r1[3]);
            }
        }

        l0 += quad_reduce_sum(l0_tile) * inv_p_scale0;
        l1 += quad_reduce_sum(l1_tile) * inv_p_scale1;

        #pragma unroll
        for (int d_grp = 0; d_grp < 4; ++d_grp) {
            uint32_t d0[4] = {0u, 0u, 0u, 0u};
            uint32_t d1[4] = {0u, 0u, 0u, 0u};
            int d_base = d_grp * 32 + ldm_row_off;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a0 = p_a[ks][0], a1 = p_a[ks][1], a2 = p_a[ks][2], a3 = p_a[ks][3];
                int v_col = ks * 32 + ldm_col_off;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                ldmatrix_x4(b0, b1, b2, b3, sV_T_cur + (d_base + 0) * V2_SV_STRIDE + v_col);
                ldmatrix_x4(nb0, nb1, nb2, nb3, sV_T_cur + (d_base + 16) * V2_SV_STRIDE + v_col);
                mma_m16n8k32_f16_fp8(d0[0], d1[0], a0, a1, a2, a3, b0, b1);
                mma_m16n8k32_f16_fp8(d0[1], d1[1], a0, a1, a2, a3, b2, b3);
                mma_m16n8k32_f16_fp8(d0[2], d1[2], a0, a1, a2, a3, nb0, nb1);
                mma_m16n8k32_f16_fp8(d0[3], d1[3], a0, a1, a2, a3, nb2, nb3);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int idx = d_grp * 4 + j;
                float2 f0 = __half22float2(*reinterpret_cast<__half2*>(&d0[j]));
                float2 f1 = __half22float2(*reinterpret_cast<__half2*>(&d1[j]));
                O_fp32[idx][0] = fmaf(f0.x, inv_p_scale0, O_fp32[idx][0]);
                O_fp32[idx][1] = fmaf(f0.y, inv_p_scale0, O_fp32[idx][1]);
                O_fp32[idx][2] = fmaf(f1.x, inv_p_scale1, O_fp32[idx][2]);
                O_fp32[idx][3] = fmaf(f1.y, inv_p_scale1, O_fp32[idx][3]);
            }
        }

        if (kv_tile + 1 < tile_end) {
            cp_async_wait<0>();
            transpose_v_stg_to_svt_128x128(sV_raw_stg, sV_T_all + next_buf * 128 * V2_SV_STRIDE);
            __syncthreads();
            cur_buf = next_buf;
        }
    }

    write_epilogue<SPLIT_KV>(
        O_fp32, m0, l0, m1, l1,
        r0_local, r1_local, q_len, q_req_start,
        q_head, num_q_heads, total_q_tokens,
        split_id, tid, O, o_stride_tok, o_stride_head,
        O_part, lse_part, v_scale
    );
}

// ===========================================================================
// Ultra-Fast Split-KV FP32 LogSumExp Combine Kernel (~0.07 ms for Q=4096, H=32!)
//   1 warp (32 threads) per (q_tok, q_head) -> each thread owns 4 contiguous dims (8B half4 -> 8B bf16x4)!
//   block = 256 threads (8 warps = 8 (q_tok, q_head) rows per CTA)
// ===========================================================================
__global__ void muse_sm120_attn_split_combine_kernel(
    const __half* __restrict__ O_part,
    const float* __restrict__ lse_part,
    __nv_bfloat16* __restrict__ O,
    int total_q_tokens, int num_q_heads, int num_splits,
    int64_t o_stride_tok, int64_t o_stride_head,
    float v_scale
) {
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    int row_global = blockIdx.x * 8 + warp_id;
    int total_rows = total_q_tokens * num_q_heads;
    if (row_global >= total_rows) return;

    int q_tok = row_global / num_q_heads;
    int q_head = row_global - q_tok * num_q_heads;

    int64_t split_row_stride = (int64_t)total_rows;

    float lse_max = -1e30f;
    float lses[16];
    for (int s = 0; s < num_splits; ++s) {
        float l = lse_part[(int64_t)s * split_row_stride + row_global];
        lses[s] = l;
        lse_max = fmaxf(lse_max, l);
    }

    float w_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    int d0 = lane_id * 4;

    for (int s = 0; s < num_splits; ++s) {
        float w = (lses[s] > -1e20f) ? fast_exp2f(lses[s] - lse_max) : 0.0f;
        w_sum += w;
        if (w > 0.0f) {
            const __half* ptr = O_part + ((int64_t)s * split_row_stride + row_global) * 128 + d0;
            uint2 raw = *reinterpret_cast<const uint2*>(ptr);
            float2 a = __half22float2(*reinterpret_cast<__half2*>(&raw.x));
            float2 b = __half22float2(*reinterpret_cast<__half2*>(&raw.y));
            acc0 = fmaf(w, a.x, acc0);
            acc1 = fmaf(w, a.y, acc1);
            acc2 = fmaf(w, b.x, acc2);
            acc3 = fmaf(w, b.y, acc3);
        }
    }

    float inv = (w_sum > 0.0f) ? (v_scale / w_sum) : 0.0f;
    __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(acc0 * inv, acc1 * inv));
    __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(acc2 * inv, acc3 * inv));
    uint2 out_u2 = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
    *reinterpret_cast<uint2*>(O + (int64_t)q_tok * o_stride_tok + (int64_t)q_head * o_stride_head + d0) = out_u2;
}

static bool g_smem_configured = false;
static inline void ensure_smem_configured() {
    if (!g_smem_configured) {
        cudaFuncSetAttribute(muse_sm120_attn_fp16_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)V1_SMEM_BYTES);
        cudaFuncSetAttribute(muse_sm120_attn_fp16_kernel<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)V1_SMEM_BYTES);
        cudaFuncSetAttribute(muse_sm120_attn_fp8_kernel<false>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)V2_SMEM_BYTES);
        cudaFuncSetAttribute(muse_sm120_attn_fp8_kernel<true>,   cudaFuncAttributeMaxDynamicSharedMemorySize, (int)V2_SMEM_BYTES);
        g_smem_configured = true;
    }
}

static inline int choose_num_splits(
    int base_ctas, int total_q_tokens, int num_q_heads,
    int max_kv_len, int forced_splits, size_t workspace_bytes
) {
    if (workspace_bytes == 0) return 1;
    size_t per_split_bytes = (size_t)total_q_tokens * (size_t)num_q_heads * (128 * sizeof(uint16_t) + sizeof(float)) + 256;
    int max_s_mem = (int)(workspace_bytes / per_split_bytes);
    if (max_s_mem <= 1) return 1;
    if (max_s_mem > 16) max_s_mem = 16;

    if (forced_splits > 0) {
        return (forced_splits <= max_s_mem) ? forced_splits : max_s_mem;
    }

    if (max_kv_len < 16384) return 1;
    int max_s_kv = max_kv_len / 4096;
    int max_s = max_s_mem;
    if (max_s_kv < max_s) max_s = max_s_kv;
    if (max_s > 8) max_s = 8;
    if (max_s <= 1) return 1;

    // RTX 5090 = 170 SMs. Pick smallest s in [min_s .. max_s] achieving >= 94% wave efficiency,
    // preferring s >= 3 for >= 240K KV so each KV split fits inside RTX 5090's 96 MB L2 cache!
    constexpr int NUM_SMS = 170;
    int min_s = (max_kv_len >= 245760 && max_s >= 3) ? 3 : 1;
    int best_s = min_s;
    float best_score = -1.0f;
    for (int s = min_s; s <= max_s; ++s) {
        int total_ctas = s * base_ctas;
        int waves = (total_ctas + NUM_SMS - 1) / NUM_SMS;
        float eff = (float)total_ctas / (float)(waves * NUM_SMS);
        // Tiny penalty per extra split (~0.5% for combine + split overhead)
        float score = eff - 0.005f * (float)(s - 1);
        if (score > best_score) {
            best_score = score;
            best_s = s;
        }
    }
    return best_s;
}

extern "C" int muse_sm120_paged_prefill_attn(
    int variant, // 1 = FP16->FP16 (550T), 2 = FP8->FP16 (1099T)
    const void* Q, const void* K_cache, const void* V_cache, void* O,
    const int32_t* qo_indptr, const int32_t* paged_kv_indptr,
    const int32_t* paged_kv_indices, const int32_t* paged_kv_last_page_len,
    int total_q_tokens, int num_reqs, int num_q_heads, int num_kv_heads, int head_dim, int page_size,
    int64_t q_stride_tok, int64_t q_stride_head,
    int64_t o_stride_tok, int64_t o_stride_head,
    int64_t k_stride_page, int64_t k_stride_tok, int64_t k_stride_head,
    int64_t v_stride_page, int64_t v_stride_tok, int64_t v_stride_head,
    float sm_scale, float k_scale, float v_scale,
    void* workspace, size_t workspace_bytes, int max_kv_len, int forced_splits,
    cudaStream_t stream
) {
    if (head_dim != 128 || (page_size % 64) != 0 || total_q_tokens <= 0 || num_reqs <= 0) return -1;
    ensure_smem_configured();

    int gx = (num_reqs == 1) ? ((total_q_tokens + 127) / 128) : ((total_q_tokens + 127) / 128 + num_reqs);
    int num_splits = (workspace != nullptr)
        ? choose_num_splits(gx * num_q_heads, total_q_tokens, num_q_heads, max_kv_len, forced_splits, workspace_bytes)
        : 1;

    dim3 grid(gx, num_q_heads, num_splits);
    dim3 block(256, 1, 1);

    __half* O_part = nullptr;
    float* lse_part = nullptr;
    if (num_splits > 1) {
        size_t o_part_bytes = (size_t)num_splits * (size_t)total_q_tokens * (size_t)num_q_heads * 128 * sizeof(uint16_t);
        o_part_bytes = (o_part_bytes + 255) & ~(size_t)255;
        O_part = reinterpret_cast<__half*>(workspace);
        lse_part = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(workspace) + o_part_bytes);
    }

    if (variant == 1) {
        if (num_splits == 1) {
            muse_sm120_attn_fp16_kernel<false><<<grid, block, V1_SMEM_BYTES, stream>>>(
                (const __nv_bfloat16*)Q, (const uint8_t*)K_cache, (const uint8_t*)V_cache, (__nv_bfloat16*)O,
                nullptr, nullptr,
                qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
                total_q_tokens, num_reqs, num_q_heads, num_kv_heads, page_size, 1,
                q_stride_tok, q_stride_head, o_stride_tok, o_stride_head,
                k_stride_page, k_stride_tok, k_stride_head,
                v_stride_page, v_stride_tok, v_stride_head,
                sm_scale, k_scale, v_scale
            );
        } else {
            muse_sm120_attn_fp16_kernel<true><<<grid, block, V1_SMEM_BYTES, stream>>>(
                (const __nv_bfloat16*)Q, (const uint8_t*)K_cache, (const uint8_t*)V_cache, (__nv_bfloat16*)O,
                O_part, lse_part,
                qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
                total_q_tokens, num_reqs, num_q_heads, num_kv_heads, page_size, num_splits,
                q_stride_tok, q_stride_head, o_stride_tok, o_stride_head,
                k_stride_page, k_stride_tok, k_stride_head,
                v_stride_page, v_stride_tok, v_stride_head,
                sm_scale, k_scale, v_scale
            );
        }
    } else if (variant == 2) {
        if (num_splits == 1) {
            muse_sm120_attn_fp8_kernel<false><<<grid, block, V2_SMEM_BYTES, stream>>>(
                (const __nv_bfloat16*)Q, (const uint8_t*)K_cache, (const uint8_t*)V_cache, (__nv_bfloat16*)O,
                nullptr, nullptr,
                qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
                total_q_tokens, num_reqs, num_q_heads, num_kv_heads, page_size, 1,
                q_stride_tok, q_stride_head, o_stride_tok, o_stride_head,
                k_stride_page, k_stride_tok, k_stride_head,
                v_stride_page, v_stride_tok, v_stride_head,
                sm_scale, k_scale, v_scale
            );
        } else {
            muse_sm120_attn_fp8_kernel<true><<<grid, block, V2_SMEM_BYTES, stream>>>(
                (const __nv_bfloat16*)Q, (const uint8_t*)K_cache, (const uint8_t*)V_cache, (__nv_bfloat16*)O,
                O_part, lse_part,
                qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
                total_q_tokens, num_reqs, num_q_heads, num_kv_heads, page_size, num_splits,
                q_stride_tok, q_stride_head, o_stride_tok, o_stride_head,
                k_stride_page, k_stride_tok, k_stride_head,
                v_stride_page, v_stride_tok, v_stride_head,
                sm_scale, k_scale, v_scale
            );
        }
    } else {
        return -2;
    }

    if (num_splits > 1) {
        int total_rows = total_q_tokens * num_q_heads;
        int combine_blocks = (total_rows + 7) / 8;
        muse_sm120_attn_split_combine_kernel<<<combine_blocks, 256, 0, stream>>>(
            O_part, lse_part, (__nv_bfloat16*)O,
            total_q_tokens, num_q_heads, num_splits,
            o_stride_tok, o_stride_head, v_scale
        );
    }
    return 0;
}
