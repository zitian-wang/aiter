#pragma once

/*
 * FP4 KV Cache Paged Attention Kernel V2
 * 
 * This is a copy of V1 with minor optimizations for comparison.
 * Uses the same software dequantization as V1.
 */

#include "dtype_fp8.cuh"
#include "float.h"
#include "hip_compat.h"
#include "pa_common.cuh"
#include "pa_kernels.cuh"
#include "quant_utils.cuh"
#include <algorithm>
#include <hip/hip_bf16.h>
#include <type_traits>

#if defined(__HIPCC__) && (defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__))
#define __HIP__GFX9__
#endif

#if defined(NDEBUG)
#undef NDEBUG
#include <assert.h>
#define UNREACHABLE_CODE assert(false);
#define NDEBUG
#else
#define UNREACHABLE_CODE assert(false);
#endif

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define DIVIDE_ROUND_UP(a, b) (((a) + (b)-1) / (b))

namespace vllm {

enum class Fp4KVCacheDataType
{
    kAuto    = 0,
    kFp4E2M1 = 1,
};

} // namespace vllm

// FP4 E2M1 lookup table - same as V1
__device__ __constant__ float FP4_LUT_V2[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Unpack FP4x2 to two floats - same as V1
__device__ __forceinline__ void unpack_fp4x2_v2(uint8_t packed, float& val0, float& val1)
{
    uint8_t fp4_0 = packed & 0x0F;
    uint8_t fp4_1 = (packed >> 4) & 0x0F;
    val0 = FP4_LUT_V2[fp4_0];
    val1 = FP4_LUT_V2[fp4_1];
}

#if defined(__HIP__GFX9__)

template <typename scalar_t, typename output_t,
          int BLOCK_SIZE, int HEAD_SIZE, int NUM_THREADS, 
          bool ALIBI_ENABLED, int GQA_RATIO, int MTP=1, 
          vllm::Fp8QuantMethod QUANT_METHOD=vllm::Fp8QuantMethod::kPerTensor>
__global__
__launch_bounds__(NUM_THREADS) void paged_attention_ll4mi_QKV_fp4_v2_kernel(
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float scale,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const int* __restrict__ query_start_loc_ptr,
    const int max_num_blocks_per_seq,
    const float* __restrict__ alibi_slopes,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    output_t* __restrict__ out,
    const float* q_scale_ptr,
    const float* k_scale_ptr,
    const float* v_scale_ptr)
{
    constexpr int NWARPS             = NUM_THREADS / WARP_SIZE;
    constexpr int HEAD_LOOP          = DIVIDE_ROUND_UP(HEAD_SIZE, 256 / sizeof(scalar_t));
    constexpr int HEAD_SIZE_PER_LOOP = DIVIDE_ROUND_UP(HEAD_SIZE, HEAD_LOOP);
    const auto warpid                = threadIdx.x / WARP_SIZE;
    const auto laneid                = threadIdx.x % WARP_SIZE;
    const int lane4id                = laneid % 4;
    const int lane16id               = laneid % 16;
    const int rowid                  = laneid / 16;

    const auto seq_idx   = blockIdx.x;
    
    if(query_start_loc_ptr != nullptr &&
       (query_start_loc_ptr[seq_idx + 1] - query_start_loc_ptr[seq_idx]) != 1)
    {
        return;
    }

    const auto partition_idx = blockIdx.y;
    constexpr int T_PAR_SIZE = 256;
    const auto max_num_partitions = gridDim.y;
    const int context_len = context_lens[seq_idx];
    const int partition_start_token_idx = partition_idx * T_PAR_SIZE;
    
    if(partition_start_token_idx >= context_len)
    {
        return;
    }

    constexpr int MTP_PER_THREAD = MTP;
    constexpr int MTP_PARALLEL_THREADS   = MTP / MTP_PER_THREAD;
    constexpr int GQA_RATIO_LOOP         = DIVIDE_ROUND_UP(GQA_RATIO, 16);
    constexpr int GQA_RATIO_PER_LOOP     = GQA_RATIO / GQA_RATIO_LOOP;
    constexpr int GQA_RATIO_MTP_PARALLEL = GQA_RATIO_PER_LOOP * MTP_PARALLEL_THREADS;

    __shared__ _B16x4 shared_logits[GQA_RATIO_LOOP][HEAD_LOOP][MTP_PER_THREAD][NWARPS][4][16][4];

    constexpr int CONTIGUOUS_SCALAR_ELEMS_16B = 16 / sizeof(scalar_t);
    constexpr int TOKENS_PER_WARP = T_PAR_SIZE / NWARPS;
    constexpr int TLOOP = TOKENS_PER_WARP / 16;

    const auto wg_start_head_idx    = blockIdx.z * GQA_RATIO_PER_LOOP;
    const auto wg_start_kv_head_idx = blockIdx.z;
    const auto total_num_heads      = gridDim.z * GQA_RATIO;

    const int* block_table_seq = block_tables + seq_idx * max_num_blocks_per_seq;

    const int warp_mtp_idx = warpid / (4 / MTP_PARALLEL_THREADS);
    const int warp_row_idx = warpid % (4 / MTP_PARALLEL_THREADS);

    const int local_qhead_idx     = 4 * warpid + rowid;
    const int local_mtp_qhead_idx = 4 * warp_row_idx + rowid;
    const int global_qhead_idx    = wg_start_head_idx + local_mtp_qhead_idx;
    const int64_t query_start_off = static_cast<int64_t>(
        query_start_loc_ptr ? query_start_loc_ptr[seq_idx] : seq_idx * MTP + warp_mtp_idx);

    // Load Q to shared memory
    _B16x8 Qlocal[GQA_RATIO_LOOP][HEAD_LOOP][MTP_PER_THREAD][HEAD_SIZE_PER_LOOP / 16];

    for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
    {
        for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
        {
            const scalar_t* q_ptr =
                q + (query_start_off + mtp * MTP_PARALLEL_THREADS) * q_stride +
                (global_qhead_idx + gqa_ratio_loop * GQA_RATIO_PER_LOOP) * HEAD_SIZE;

            for(int head_loop = 0; head_loop < HEAD_LOOP; head_loop++)
            {
                const int qhead_element =
                    lane16id * CONTIGUOUS_SCALAR_ELEMS_16B + head_loop * HEAD_SIZE_PER_LOOP;
                if(((global_qhead_idx + gqa_ratio_loop * GQA_RATIO_PER_LOOP) < total_num_heads) && (qhead_element < HEAD_SIZE))
                {
                    const scalar_t* q_fetch_ptr = q_ptr + qhead_element;
                    const _B16x8* q_fetch_ptr_16B = reinterpret_cast<const _B16x8*>(q_fetch_ptr);
                    _B16x8 tmp = *q_fetch_ptr_16B;
                    const int offset1 = lane16id / 4;
                    shared_logits[gqa_ratio_loop][head_loop][mtp][offset1][lane4id]
                                 [local_qhead_idx][0] = tmp.xy[0];
                    shared_logits[gqa_ratio_loop][head_loop][mtp][offset1][lane4id]
                                 [local_qhead_idx][1] = tmp.xy[1];
                }
            }
        }
    }
    __syncthreads();

    // Load Q from shared memory to registers
    constexpr int QKHELOOP = HEAD_SIZE_PER_LOOP / 16;
    for(int qkhe_depth = 0; qkhe_depth < QKHELOOP; qkhe_depth++)
    {
        for(int i = 0; i < 2; i++)
        {
            for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
            {
                for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
                {
                    for(int head_loop = 0; head_loop < HEAD_LOOP; head_loop++)
                    {
                        Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth].xy[i] =
                            shared_logits[gqa_ratio_loop][head_loop][mtp][qkhe_depth][rowid]
                                         [lane16id % GQA_RATIO_MTP_PARALLEL][i];
                    }
                }
            }
        }
    }

    float k_scale = k_scale_ptr ? *k_scale_ptr : 1.0f;
    float v_scale = v_scale_ptr ? *v_scale_ptr : 1.0f;

    const uint8_t* k_ptr = k_cache + wg_start_kv_head_idx * kv_head_stride;
    const uint8_t* v_ptr = v_cache + wg_start_kv_head_idx * kv_head_stride;

    float qk_scores[GQA_RATIO_LOOP][MTP_PER_THREAD][TLOOP][4];
    
    for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++) {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++) {
            for(int token_depth = 0; token_depth < TLOOP; token_depth++) {
                for(int i = 0; i < 4; i++) {
                    qk_scores[gqa_ratio_loop][mtp][token_depth][i] = 0.0f;
                }
            }
        }
    }

    // Process K tokens - exactly like V1
    for(int token_depth = 0; token_depth < TLOOP; token_depth++)
    {
        const int klocal_token_idx = TOKENS_PER_WARP * warpid + token_depth * 16 + lane16id;
        const int kglobal_token_idx = partition_start_token_idx + klocal_token_idx;
        
        if(kglobal_token_idx >= context_len) continue;
        
        const int kblock_idx = kglobal_token_idx / BLOCK_SIZE;
        const int kblock_offset = kglobal_token_idx % BLOCK_SIZE;
        const int kphysical_block = block_table_seq[kblock_idx];
        
        float k_vals[HEAD_SIZE];
        const uint8_t* k_block_ptr = k_ptr + kphysical_block * kv_block_stride;
        
        // Load and unpack FP4 K values - same as V1
        for(int h = 0; h < HEAD_SIZE / 2; h++) {
            const uint8_t* k_elem_ptr = k_block_ptr + h * BLOCK_SIZE + kblock_offset;
            uint8_t packed = *k_elem_ptr;
            unpack_fp4x2_v2(packed, k_vals[h*2], k_vals[h*2 + 1]);
        }
        
        // Apply K scale - same as V1
        for(int h = 0; h < HEAD_SIZE; h++) {
            k_vals[h] *= k_scale;
        }
        
        // Compute dot product with Q
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                float dot = 0.0f;
                for(int head_loop = 0; head_loop < HEAD_LOOP; head_loop++)
                {
                    for(int qkhe_depth = 0; qkhe_depth < QKHELOOP; qkhe_depth++)
                    {
                        _B16x8 q_reg = Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth];
                        __hip_bfloat16* q_bf16 = reinterpret_cast<__hip_bfloat16*>(&q_reg);
                        
                        int base_idx = head_loop * HEAD_SIZE_PER_LOOP + qkhe_depth * 16;
                        for(int i = 0; i < 8; i++) {
                            if(base_idx + i < HEAD_SIZE) {
                                dot += __bfloat162float(q_bf16[i]) * k_vals[base_idx + i];
                            }
                        }
                    }
                }
                
                dot *= scale;
                qk_scores[gqa_ratio_loop][mtp][token_depth][rowid] = dot;
            }
        }
    }

    // Apply alibi if enabled
    if constexpr(ALIBI_ENABLED)
    {
        float alibi_slope[GQA_RATIO_LOOP];
        for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
        {
            const int alibi_head_idx =
                wg_start_head_idx + lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP;
            alibi_slope[gqa_ratio_loop] =
                (lane16id < GQA_RATIO_PER_LOOP) ? alibi_slopes[alibi_head_idx] : 0.f;
        }
        
        for(int token_depth = 0; token_depth < TLOOP; token_depth++)
        {
            const int local_token_idx = partition_start_token_idx + TOKENS_PER_WARP * warpid + token_depth * 16 + rowid * 4;
            const int alibi_offset = local_token_idx - context_len + 1;
            for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
            {
                for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
                {
                    for(int i = 0; i < 4; i++)
                    {
                        qk_scores[gqa_ratio_loop][mtp][token_depth][i] +=
                            alibi_slope[gqa_ratio_loop] * (alibi_offset + i);
                    }
                }
            }
        }
    }

    // Compute softmax - exactly like V1
    float qk_max[GQA_RATIO_LOOP][MTP_PER_THREAD];
    float exp_sum[GQA_RATIO_LOOP][MTP_PER_THREAD];
    
    for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++) {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++) {
            qk_max[gqa_ratio_loop][mtp] = -FLT_MAX;
            exp_sum[gqa_ratio_loop][mtp] = 0.0f;
        }
    }

    for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
    {
        const int q_token_idx = warp_mtp_idx + mtp * MTP_PARALLEL_THREADS;
        for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
        {
            // Find max
            for(int token_depth = 0; token_depth < TLOOP; token_depth++)
            {
                const int local_token_idx = partition_start_token_idx + TOKENS_PER_WARP * warpid + token_depth * 16 + rowid * 4;
                for(int i = 0; i < 4; i++)
                {
                    if((local_token_idx + i) < (context_len * (warp_mtp_idx + 1) - MTP + q_token_idx + 1))
                    {
                        qk_max[gqa_ratio_loop][mtp] = fmaxf(qk_max[gqa_ratio_loop][mtp],
                                                            qk_scores[gqa_ratio_loop][mtp][token_depth][i]);
                    }
                }
            }

            // Warp reduce max
            for(int mask = WARP_SIZE / 2; mask >= 16; mask /= 2)
            {
                qk_max[gqa_ratio_loop][mtp] = fmaxf(qk_max[gqa_ratio_loop][mtp],
                                                    __shfl_xor(qk_max[gqa_ratio_loop][mtp], mask));
            }

            // Compute exp and sum
            for(int token_depth = 0; token_depth < TLOOP; token_depth++)
            {
                const int local_token_idx = partition_start_token_idx + TOKENS_PER_WARP * warpid + token_depth * 16 + rowid * 4;
                for(int i = 0; i < 4; i++)
                {
                    const float diff = qk_scores[gqa_ratio_loop][mtp][token_depth][i] - qk_max[gqa_ratio_loop][mtp];
                    const float tmp = ((local_token_idx + i) <
                                       (context_len * (warp_mtp_idx + 1) - MTP + q_token_idx + 1))
                                          ? __expf(diff)
                                          : 0.0f;
                    qk_scores[gqa_ratio_loop][mtp][token_depth][i] = tmp;
                    exp_sum[gqa_ratio_loop][mtp] += tmp;
                }
            }

            // Warp reduce sum
            for(int mask = WARP_SIZE / 2; mask >= 16; mask /= 2)
            {
                exp_sum[gqa_ratio_loop][mtp] += __shfl_xor(exp_sum[gqa_ratio_loop][mtp], mask);
            }
        }
    }

    __syncthreads();

    // Write exp_sum and max_logits
    float* shared_mem = reinterpret_cast<float*>(shared_logits);
    if(laneid < 16)
    {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                const int local_head_idx = laneid + gqa_ratio_loop * GQA_RATIO_PER_LOOP;
                if(local_head_idx < GQA_RATIO)
                {
                    const int64_t head_idx = wg_start_head_idx + local_head_idx;
                    const int64_t idx = (query_start_off + mtp * MTP_PARALLEL_THREADS) * total_num_heads * max_num_partitions +
                                       head_idx * max_num_partitions + partition_idx;
                    exp_sums[idx] = exp_sum[gqa_ratio_loop][mtp];
                    max_logits[idx] = qk_max[gqa_ratio_loop][mtp];
                }
            }
        }
    }

    // Initialize output accumulator
    float output_acc[GQA_RATIO_LOOP][MTP_PER_THREAD][HEAD_SIZE];
    for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++) {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++) {
            for(int h = 0; h < HEAD_SIZE; h++) {
                output_acc[gqa_ratio_loop][mtp][h] = 0.0f;
            }
        }
    }

    // Accumulate weighted V values - exactly like V1
    for(int token_depth = 0; token_depth < TLOOP; token_depth++)
    {
        const int vlocal_token_idx = TOKENS_PER_WARP * warpid + token_depth * 16 + lane16id;
        const int vglobal_token_idx = partition_start_token_idx + vlocal_token_idx;
        
        if(vglobal_token_idx >= context_len) continue;
        
        const int vblock_idx = vglobal_token_idx / BLOCK_SIZE;
        const int vblock_offset = vglobal_token_idx % BLOCK_SIZE;
        const int vphysical_block = block_table_seq[vblock_idx];
        
        float v_vals[HEAD_SIZE];
        const uint8_t* v_block_ptr = v_ptr + vphysical_block * kv_block_stride;
        
        // Load and unpack FP4 V values
        for(int h = 0; h < HEAD_SIZE / 2; h++) {
            const uint8_t* v_elem_ptr = v_block_ptr + h * BLOCK_SIZE + vblock_offset;
            uint8_t packed = *v_elem_ptr;
            unpack_fp4x2_v2(packed, v_vals[h*2], v_vals[h*2 + 1]);
        }
        
        // Apply V scale
        for(int h = 0; h < HEAD_SIZE; h++) {
            v_vals[h] *= v_scale;
        }
        
        // Accumulate weighted V
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                float weight = qk_scores[gqa_ratio_loop][mtp][token_depth][rowid];
                for(int h = 0; h < HEAD_SIZE; h++) {
                    output_acc[gqa_ratio_loop][mtp][h] += weight * v_vals[h];
                }
            }
        }
    }

    __syncthreads();

    // Write output
    if(warpid == 0)
    {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                const int64_t hsz_maxp_mult = static_cast<int64_t>(HEAD_SIZE * max_num_partitions);
                
                output_t* out_ptr = out +
                                    (query_start_off + mtp * MTP_PARALLEL_THREADS) *
                                        total_num_heads * hsz_maxp_mult +
                                    partition_idx * HEAD_SIZE;
                
                for(int h = 0; h < HEAD_SIZE; h += 8)
                {
                    if(h + lane16id * 8 / HEAD_SIZE == 0 && lane16id * 8 % HEAD_SIZE + 8 <= HEAD_SIZE)
                    {
                        const int head_elem_idx = lane16id * 8 % HEAD_SIZE;
                        const int local_head_idx = rowid;
                        
                        if(local_head_idx < GQA_RATIO_MTP_PARALLEL)
                        {
                            const int64_t out_head_idx =
                                static_cast<int64_t>(wg_start_head_idx + local_head_idx +
                                                     gqa_ratio_loop * GQA_RATIO_PER_LOOP);
                            output_t* out_ptr2 = out_ptr + out_head_idx * hsz_maxp_mult;
                            
                            for(int i = 0; i < 8 && head_elem_idx + i < HEAD_SIZE; i++)
                            {
                                if constexpr(std::is_same<output_t, __hip_bfloat16>::value)
                                {
                                    out_ptr2[head_elem_idx + i] = __float2bfloat16(output_acc[gqa_ratio_loop][mtp][head_elem_idx + i]);
                                }
                                else
                                {
                                    out_ptr2[head_elem_idx + i] = static_cast<output_t>(output_acc[gqa_ratio_loop][mtp][head_elem_idx + i]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#else
template <typename scalar_t, typename output_t,
          int BLOCK_SIZE, int HEAD_SIZE, int NUM_THREADS, 
          bool ALIBI_ENABLED, int GQA_RATIO, int MTP=1, 
          vllm::Fp8QuantMethod QUANT_METHOD=vllm::Fp8QuantMethod::kPerTensor>
__global__
__launch_bounds__(NUM_THREADS) void paged_attention_ll4mi_QKV_fp4_v2_kernel(
    const scalar_t* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float scale,
    const int* __restrict__ block_tables,
    const int* __restrict__ context_lens,
    const int* __restrict__ query_start_loc_ptr,
    const int max_num_blocks_per_seq,
    const float* __restrict__ alibi_slopes,
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    float* __restrict__ exp_sums,
    float* __restrict__ max_logits,
    output_t* __restrict__ out,
    const float* q_scale_ptr,
    const float* k_scale_ptr, const float* v_scale_ptr) {
  UNREACHABLE_CODE
}
#endif

