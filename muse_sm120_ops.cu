// SM120 (RTX 5090 Blackwell) Custom Zero-Extra-VRAM Kernels for Muse-Glimmer 1.5 30B NVFP4:
//   1. v4 Zero-Repack NVFP4 W4A16 GEMM (reads CUTLASS W4A4's exact weight + swizzled 128x4 FP8 scale layout,
//      ZERO extra VRAM, fused inline BF16->FP16 + SM120 hardware FP8x2/FP4x2->FP16x2 + f16 Tensor Core MMA).
//   2. Fused Rank-1 Abliteration + GemmaRMSNorm + Residual Add (single-pass FP32 dot + sub + RMSNorm + add,
//      3.76 us @ M=16 vs 29.4 us cuBLAS+Triton -> saves ~2.7 ms per decode step!).
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ __half2 fp8x2_e4m3_to_half2(uint16_t s2) {
    __half2_raw h2r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)s2, __NV_E4M3);
    return *reinterpret_cast<__half2*>(&h2r);
}

__device__ __forceinline__ uint32_t e2m1x2_to_half2_scaled(uint8_t byte_val, __half2 sf_h2) {
    __half2_raw h2r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte_val, __NV_E2M1);
    __half2 h2 = __hmul2(*reinterpret_cast<__half2*>(&h2r), sf_h2);
    return *reinterpret_cast<uint32_t*>(&h2);
}

__device__ __forceinline__ size_t swizzled_sf_offset_4g(int r, int g_blk, int k_blk_stride) {
    int n_blk = r >> 7;
    int n_q   = (r >> 5) & 3;
    int n_r   = r & 31;
    return (((((size_t)n_blk * k_blk_stride + g_blk) * 32 + n_r) * 4 + n_q) * 4);
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float &c0, float &c1, float &c2, float &c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ uint4 bf16x8_to_fp16x8(uint4 v) {
    auto cvt2 = [](uint32_t b2raw) -> uint32_t {
        __nv_bfloat162 b2 = *reinterpret_cast<__nv_bfloat162*>(&b2raw);
        float2 f2 = __bfloat1622float2(b2);
        __half2 h2 = __float22half2_rn(f2);
        return *reinterpret_cast<uint32_t*>(&h2);
    };
    return make_uint4(cvt2(v.x), cvt2(v.y), cvt2(v.z), cvt2(v.w));
}

// ---------------------------------------------------------------------------
// 1. v4 Zero-Repack SM120 NVFP4 W4A16 GEMM (inline BF16->FP16, single launch)
// ---------------------------------------------------------------------------
template <int M_TILES, int WARPS_N, int N_PER_WARP, bool SPLIT_K>
__global__ void __launch_bounds__(WARPS_N * 32, 4)
nvfp4_w4a16_v4_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_sf,
    const float* __restrict__ W_gs,
    void* __restrict__ Y_out,
    int M, int N, int K, int split_k
) {
    constexpr int M_MAX = M_TILES * 16;
    constexpr int K_STEP = 128;
    constexpr int SX_STRIDE = K_STEP + 8;
    constexpr int CTA_N = WARPS_N * N_PER_WARP * 8;

    const int warp_id = threadIdx.x >> 5;
    const int lane_id = threadIdx.x & 31;
    const int group_id = lane_id >> 2;
    const int tid = lane_id & 3;
    const int base_lane = group_id << 2;

    const int block_n = blockIdx.x * CTA_N;
    const int split_id = SPLIT_K ? blockIdx.y : 0;

    const int total_k_steps = K >> 7;
    const int steps_per_split = SPLIT_K ? ((total_k_steps + split_k - 1) / split_k) : total_k_steps;
    const int ks_begin = split_id * steps_per_split;
    const int ks_end = min(total_k_steps, ks_begin + steps_per_split);
    if (ks_begin >= ks_end) return;

    const int k_half = K >> 1;
    const int k_blk_stride = K >> 6;

    __shared__ __half s_x[2][M_MAX][SX_STRIDE];

    float acc[N_PER_WARP][M_TILES][4];
    #pragma unroll
    for (int nw = 0; nw < N_PER_WARP; ++nw)
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc[nw][mt][0] = 0.0f; acc[nw][mt][1] = 0.0f;
            acc[nw][mt][2] = 0.0f; acc[nw][mt][3] = 0.0f;
        }

    const uint8_t* w_ptr[N_PER_WARP];
    const uint8_t* sf_ptr[N_PER_WARP];
    #pragma unroll
    for (int nw = 0; nw < N_PER_WARP; ++nw) {
        int rn = block_n + (warp_id * N_PER_WARP + nw) * 8 + group_id;
        w_ptr[nw] = (rn < N) ? (W + (size_t)rn * k_half + tid * 16) : nullptr;
        sf_ptr[nw] = (rn < N && tid < 2) ? (W_sf + swizzled_sf_offset_4g(rn, tid, k_blk_stride)) : nullptr;
    }

    auto load_x_tile = [&](int ks, int buf) {
        const int k_base = ks * K_STEP;
        constexpr int VECS_PER_ROW = K_STEP / 8;
        constexpr int TOTAL_VECS = M_MAX * VECS_PER_ROW;
        constexpr int THREADS = WARPS_N * 32;
        #pragma unroll
        for (int idx = threadIdx.x; idx < TOTAL_VECS; idx += THREADS) {
            int m = idx / VECS_PER_ROW;
            int v = idx % VECS_PER_ROW;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (m < M) {
                uint4 raw = __ldg(reinterpret_cast<const uint4*>(X + (size_t)m * K + k_base + v * 8));
                val = bf16x8_to_fp16x8(raw);
            }
            *reinterpret_cast<uint4*>(&s_x[buf][m][v * 8]) = val;
        }
    };

    load_x_tile(ks_begin, 0);
    __syncthreads();

    int cur_buf = 0;
    for (int ks = ks_begin; ks < ks_end; ++ks) {
        int next_buf = cur_buf ^ 1;
        uint4 w_cur[N_PER_WARP];
        uint32_t sf_cur[N_PER_WARP];
        const size_t kb = (size_t)ks * 64;
        const size_t sb = (size_t)ks * 1024;
        #pragma unroll
        for (int nw = 0; nw < N_PER_WARP; ++nw) {
            if (w_ptr[nw] != nullptr) {
                w_cur[nw] = __ldg(reinterpret_cast<const uint4*>(w_ptr[nw] + kb));
                sf_cur[nw] = (sf_ptr[nw] != nullptr) ? __ldg(reinterpret_cast<const uint32_t*>(sf_ptr[nw] + sb)) : 0u;
            } else {
                w_cur[nw] = make_uint4(0, 0, 0, 0);
                sf_cur[nw] = 0u;
            }
        }
        if (ks + 1 < ks_end) load_x_tile(ks + 1, next_buf);

        __half2 sf_h2_pairs[N_PER_WARP][4];
        #pragma unroll
        for (int nw = 0; nw < N_PER_WARP; ++nw) {
            uint32_t s0 = __shfl_sync(0xffffffffu, sf_cur[nw], base_lane);
            uint32_t s1 = __shfl_sync(0xffffffffu, sf_cur[nw], base_lane + 1);
            sf_h2_pairs[nw][0] = fp8x2_e4m3_to_half2((uint16_t)(s0 & 0xffff));
            sf_h2_pairs[nw][1] = fp8x2_e4m3_to_half2((uint16_t)(s0 >> 16));
            sf_h2_pairs[nw][2] = fp8x2_e4m3_to_half2((uint16_t)(s1 & 0xffff));
            sf_h2_pairs[nw][3] = fp8x2_e4m3_to_half2((uint16_t)(s1 >> 16));
        }

        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            int k_sub = g * 16;
            uint32_t a0[M_TILES], a1[M_TILES], a2[M_TILES], a3[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = mt * 16 + group_id;
                int m1 = m0 + 8;
                a0[mt] = *reinterpret_cast<const uint32_t*>(&s_x[cur_buf][m0][k_sub + tid * 2]);
                a1[mt] = *reinterpret_cast<const uint32_t*>(&s_x[cur_buf][m1][k_sub + tid * 2]);
                a2[mt] = *reinterpret_cast<const uint32_t*>(&s_x[cur_buf][m0][k_sub + 8 + tid * 2]);
                a3[mt] = *reinterpret_cast<const uint32_t*>(&s_x[cur_buf][m1][k_sub + 8 + tid * 2]);
            }
            int owner = base_lane + (g >> 1);
            #pragma unroll
            for (int nw = 0; nw < N_PER_WARP; ++nw) {
                uint32_t src_lo = (g & 1) ? w_cur[nw].z : w_cur[nw].x;
                uint32_t src_hi = (g & 1) ? w_cur[nw].w : w_cur[nw].y;
                uint32_t w_lo = __shfl_sync(0xffffffffu, src_lo, owner);
                uint32_t w_hi = __shfl_sync(0xffffffffu, src_hi, owner);
                __half2 pair = sf_h2_pairs[nw][g >> 1];
                __half2 sf_h2 = (g & 1) ? __high2half2(pair) : __low2half2(pair);
                uint32_t b0 = e2m1x2_to_half2_scaled((w_lo >> (tid * 8)) & 0xff, sf_h2);
                uint32_t b1 = e2m1x2_to_half2_scaled((w_hi >> (tid * 8)) & 0xff, sf_h2);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    mma_m16n8k16_f16(acc[nw][mt][0], acc[nw][mt][1], acc[nw][mt][2], acc[nw][mt][3],
                                     a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                }
            }
        }
        if (ks + 1 < ks_end) {
            __syncthreads();
            cur_buf = next_buf;
        }
    }

    if constexpr (!SPLIT_K) {
        const float gs = W_gs[0];
        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_out);
        #pragma unroll
        for (int nw = 0; nw < N_PER_WARP; ++nw) {
            int n_col0 = block_n + (warp_id * N_PER_WARP + nw) * 8 + tid * 2;
            if (n_col0 < N) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int m0 = mt * 16 + group_id;
                    int m1 = m0 + 8;
                    if (m0 < M) {
                        __nv_bfloat162 v0 = __float22bfloat162_rn(make_float2(acc[nw][mt][0] * gs, acc[nw][mt][1] * gs));
                        *reinterpret_cast<uint32_t*>(Y + (size_t)m0 * N + n_col0) = *reinterpret_cast<uint32_t*>(&v0);
                    }
                    if (m1 < M) {
                        __nv_bfloat162 v1 = __float22bfloat162_rn(make_float2(acc[nw][mt][2] * gs, acc[nw][mt][3] * gs));
                        *reinterpret_cast<uint32_t*>(Y + (size_t)m1 * N + n_col0) = *reinterpret_cast<uint32_t*>(&v1);
                    }
                }
            }
        }
    } else {
        float* out_base = reinterpret_cast<float*>(Y_out) + (size_t)split_id * M * N;
        #pragma unroll
        for (int nw = 0; nw < N_PER_WARP; ++nw) {
            int n_col0 = block_n + (warp_id * N_PER_WARP + nw) * 8 + tid * 2;
            if (n_col0 < N) {
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int m0 = mt * 16 + group_id;
                    int m1 = m0 + 8;
                    if (m0 < M) *reinterpret_cast<float2*>(out_base + (size_t)m0 * N + n_col0) = make_float2(acc[nw][mt][0], acc[nw][mt][1]);
                    if (m1 < M) *reinterpret_cast<float2*>(out_base + (size_t)m1 * N + n_col0) = make_float2(acc[nw][mt][2], acc[nw][mt][3]);
                }
            }
        }
    }
}

__global__ void reduce_splitk_bf16_v4(
    const float* __restrict__ partial, const float* __restrict__ W_gs,
    __nv_bfloat16* __restrict__ Y, size_t MN, int split_k
) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 >= MN) {
        float gs = W_gs[0];
        for (size_t j = i; j < MN && j < i + 4; ++j) {
            float s = 0.0f;
            for (int k = 0; k < split_k; ++k) s += partial[(size_t)k * MN + j];
            Y[j] = __float2bfloat16(s * gs);
        }
        return;
    }
    float4 sum = make_float4(0, 0, 0, 0);
    for (int k = 0; k < split_k; ++k) {
        float4 v = *reinterpret_cast<const float4*>(partial + (size_t)k * MN + i);
        sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
    }
    float gs = W_gs[0];
    __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(sum.x * gs, sum.y * gs));
    __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(sum.z * gs, sum.w * gs));
    *reinterpret_cast<uint2*>(Y + i) = make_uint2(*reinterpret_cast<uint32_t*>(&b0), *reinterpret_cast<uint32_t*>(&b1));
}

template <int WARPS_N, int N_PER_WARP>
static void launch_v4(
    const void* X, const void* W, const void* W_sf, const void* W_gs,
    void* Y, void* ws, int M, int N, int K, int split_k, cudaStream_t stream
) {
    constexpr int CTA_N = WARPS_N * N_PER_WARP * 8;
    int gx = (N + CTA_N - 1) / CTA_N;
    dim3 b(WARPS_N * 32, 1, 1);
    if (split_k <= 1) {
        dim3 g(gx, 1, 1);
        if (M <= 16) nvfp4_w4a16_v4_kernel<1, WARPS_N, N_PER_WARP, false><<<g, b, 0, stream>>>((const __nv_bfloat16*)X, (const uint8_t*)W, (const uint8_t*)W_sf, (const float*)W_gs, Y, M, N, K, 1);
        else nvfp4_w4a16_v4_kernel<2, WARPS_N, N_PER_WARP, false><<<g, b, 0, stream>>>((const __nv_bfloat16*)X, (const uint8_t*)W, (const uint8_t*)W_sf, (const float*)W_gs, Y, M, N, K, 1);
    } else {
        dim3 g(gx, split_k, 1);
        if (M <= 16) nvfp4_w4a16_v4_kernel<1, WARPS_N, N_PER_WARP, true><<<g, b, 0, stream>>>((const __nv_bfloat16*)X, (const uint8_t*)W, (const uint8_t*)W_sf, (const float*)W_gs, ws, M, N, K, split_k);
        else nvfp4_w4a16_v4_kernel<2, WARPS_N, N_PER_WARP, true><<<g, b, 0, stream>>>((const __nv_bfloat16*)X, (const uint8_t*)W, (const uint8_t*)W_sf, (const float*)W_gs, ws, M, N, K, split_k);
        size_t MN = (size_t)M * N;
        reduce_splitk_bf16_v4<<<(int)((MN + 1023) / 1024), 256, 0, stream>>>((const float*)ws, (const float*)W_gs, (__nv_bfloat16*)Y, MN, split_k);
    }
}

extern "C" int nvfp4_w4a16_sm120_gemm(
    const void* X, const void* W, const void* W_sf, const void* W_gs,
    void* Y, void* ws, int M, int N, int K, int mode, int split_k, cudaStream_t stream
) {
    if (M <= 0 || M > 32 || (K % 128) != 0 || (N % 8) != 0) return -1;
    if (mode == 0) launch_v4<4, 2>(X, W, W_sf, W_gs, Y, ws, M, N, K, split_k, stream);
    else if (mode == 1) launch_v4<4, 4>(X, W, W_sf, W_gs, Y, ws, M, N, K, split_k, stream);
    else if (mode == 2) launch_v4<8, 2>(X, W, W_sf, W_gs, Y, ws, M, N, K, split_k, stream);
    else launch_v4<4, 1>(X, W, W_sf, W_gs, Y, ws, M, N, K, split_k, stream);
    return 0;
}

extern "C" int nvfp4_w4a16_sm120_auto(
    const void* X, const void* W, const void* W_sf, const void* W_gs,
    void* Y, void* ws, int M, int N, int K, cudaStream_t stream
) {
    if (M <= 0 || M > 32 || (K % 128) != 0 || (N % 8) != 0) return -1;
    int mode = (N >= 16384) ? 2 : 0; // CTA_N=128 for gate_up, CTA_N=64 for down/qkv/out_gate/o_proj
    int cta_n = (mode == 2) ? 128 : 64;
    int gx = (N + cta_n - 1) / cta_n;
    int target_ctas = (K >= 16384) ? 680 : 510;
    int sk = 1;
    while (gx * sk < target_ctas && sk < 16 && (K / 128) >= sk * 2) sk <<= 1;
    return nvfp4_w4a16_sm120_gemm(X, W, W_sf, W_gs, Y, ws, M, N, K, mode, sk, stream);
}

// ---------------------------------------------------------------------------
// 2. Fused Rank-1 Abliteration + GemmaRMSNorm + Residual Add (3.76 us @ M=16!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

template <int THREADS>
__global__ void __launch_bounds__(THREADS, 2)
fused_ablit_gemma_rmsnorm_add_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Residual,
    const float* __restrict__ V,
    const float* __restrict__ SV,
    const __nv_bfloat16* __restrict__ W_norm,
    __nv_bfloat16* __restrict__ Out,
    int D, float eps
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int NUM_WARPS = THREADS / 32;

    const __nv_bfloat16* x_row = X + (size_t)row * D;
    const __nv_bfloat16* r_row = Residual + (size_t)row * D;
    __nv_bfloat16* o_row = Out + (size_t)row * D;

    constexpr int MAX_ITERS = 3; // up to D = 12288
    float x_reg[MAX_ITERS][8];
    float sv_reg[MAX_ITERS][8];

    const int n_vec8 = D >> 3;
    float local_dot = 0.0f;
    int cnt = 0;

    for (int vi = tid; vi < n_vec8; vi += THREADS) {
        uint4 xv = reinterpret_cast<const uint4*>(x_row)[vi];
        const float4* v_p = reinterpret_cast<const float4*>(V + vi * 8);
        const float4* sv_p = reinterpret_cast<const float4*>(SV + vi * 8);
        float4 v0 = v_p[0], v1 = v_p[1];
        float4 sv0 = sv_p[0], sv1 = sv_p[1];

        __nv_bfloat162 b0 = *reinterpret_cast<__nv_bfloat162*>(&xv.x);
        __nv_bfloat162 b1 = *reinterpret_cast<__nv_bfloat162*>(&xv.y);
        __nv_bfloat162 b2 = *reinterpret_cast<__nv_bfloat162*>(&xv.z);
        __nv_bfloat162 b3 = *reinterpret_cast<__nv_bfloat162*>(&xv.w);
        float2 f0 = __bfloat1622float2(b0);
        float2 f1 = __bfloat1622float2(b1);
        float2 f2 = __bfloat1622float2(b2);
        float2 f3 = __bfloat1622float2(b3);

        x_reg[cnt][0] = f0.x; x_reg[cnt][1] = f0.y;
        x_reg[cnt][2] = f1.x; x_reg[cnt][3] = f1.y;
        x_reg[cnt][4] = f2.x; x_reg[cnt][5] = f2.y;
        x_reg[cnt][6] = f3.x; x_reg[cnt][7] = f3.y;

        sv_reg[cnt][0] = sv0.x; sv_reg[cnt][1] = sv0.y;
        sv_reg[cnt][2] = sv0.z; sv_reg[cnt][3] = sv0.w;
        sv_reg[cnt][4] = sv1.x; sv_reg[cnt][5] = sv1.y;
        sv_reg[cnt][6] = sv1.z; sv_reg[cnt][7] = sv1.w;

        local_dot += f0.x * v0.x + f0.y * v0.y + f1.x * v0.z + f1.y * v0.w
                   + f2.x * v1.x + f2.y * v1.y + f3.x * v1.z + f3.y * v1.w;
        cnt++;
    }

    __shared__ float smem[NUM_WARPS];
    local_dot = warp_reduce_sum(local_dot);
    if (lane == 0) smem[warp] = local_dot;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float proj = smem[0];

    float local_sq = 0.0f;
    for (int c = 0; c < cnt; ++c) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float y = x_reg[c][j] - proj * sv_reg[c][j];
            x_reg[c][j] = y;
            local_sq += y * y;
        }
    }

    local_sq = warp_reduce_sum(local_sq);
    if (lane == 0) smem[warp] = local_sq;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    int c = 0;
    for (int vi = tid; vi < n_vec8; vi += THREADS, ++c) {
        uint4 wv = reinterpret_cast<const uint4*>(W_norm)[vi];
        uint4 rv = reinterpret_cast<const uint4*>(r_row)[vi];

        __nv_bfloat162 wb0 = *reinterpret_cast<__nv_bfloat162*>(&wv.x);
        __nv_bfloat162 wb1 = *reinterpret_cast<__nv_bfloat162*>(&wv.y);
        __nv_bfloat162 wb2 = *reinterpret_cast<__nv_bfloat162*>(&wv.z);
        __nv_bfloat162 wb3 = *reinterpret_cast<__nv_bfloat162*>(&wv.w);
        float2 wf0 = __bfloat1622float2(wb0);
        float2 wf1 = __bfloat1622float2(wb1);
        float2 wf2 = __bfloat1622float2(wb2);
        float2 wf3 = __bfloat1622float2(wb3);

        __nv_bfloat162 rb0 = *reinterpret_cast<__nv_bfloat162*>(&rv.x);
        __nv_bfloat162 rb1 = *reinterpret_cast<__nv_bfloat162*>(&rv.y);
        __nv_bfloat162 rb2 = *reinterpret_cast<__nv_bfloat162*>(&rv.z);
        __nv_bfloat162 rb3 = *reinterpret_cast<__nv_bfloat162*>(&rv.w);

        __nv_bfloat162 n0 = __float22bfloat162_rn(make_float2(x_reg[c][0] * inv_rms * (1.0f + wf0.x), x_reg[c][1] * inv_rms * (1.0f + wf0.y)));
        __nv_bfloat162 n1 = __float22bfloat162_rn(make_float2(x_reg[c][2] * inv_rms * (1.0f + wf1.x), x_reg[c][3] * inv_rms * (1.0f + wf1.y)));
        __nv_bfloat162 n2 = __float22bfloat162_rn(make_float2(x_reg[c][4] * inv_rms * (1.0f + wf2.x), x_reg[c][5] * inv_rms * (1.0f + wf2.y)));
        __nv_bfloat162 n3 = __float22bfloat162_rn(make_float2(x_reg[c][6] * inv_rms * (1.0f + wf3.x), x_reg[c][7] * inv_rms * (1.0f + wf3.y)));

        __nv_bfloat162 o0 = __hadd2(rb0, n0);
        __nv_bfloat162 o1 = __hadd2(rb1, n1);
        __nv_bfloat162 o2 = __hadd2(rb2, n2);
        __nv_bfloat162 o3 = __hadd2(rb3, n3);

        uint4 ov = make_uint4(
            *reinterpret_cast<uint32_t*>(&o0),
            *reinterpret_cast<uint32_t*>(&o1),
            *reinterpret_cast<uint32_t*>(&o2),
            *reinterpret_cast<uint32_t*>(&o3)
        );
        reinterpret_cast<uint4*>(o_row)[vi] = ov;
    }
}

extern "C" int muse_fused_ablit_gemma_rmsnorm_add(
    const void* X, const void* Residual, const void* V, const void* SV,
    const void* W_norm, void* Out, int M, int D, float eps, cudaStream_t stream
) {
    if (M <= 0 || (D % 8) != 0 || D > 12288) return -1;
    fused_ablit_gemma_rmsnorm_add_kernel<512><<<M, 512, 0, stream>>>(
        (const __nv_bfloat16*)X, (const __nv_bfloat16*)Residual,
        (const float*)V, (const float*)SV,
        (const __nv_bfloat16*)W_norm, (__nv_bfloat16*)Out, D, eps);
    return 0;
}
