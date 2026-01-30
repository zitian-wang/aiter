#pragma once

/*
 * Copyright (C) Advanced Micro Devices, Inc. All rights reserved.
 * Copyright (C) 2024-2025, The vLLM team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * FP4 KV Cache Paged Attention Kernel
 * 
 * This kernel supports FP4 (MXFP4 E2M1) format for KV cache.
 * FP4 values are packed as 2 values per byte (fp4x2).
 * 
 * The FP4 format (E2M1) has the following values:
 * 0000 = 0.0,  0001 = 0.5,  0010 = 1.0,  0011 = 1.5
 * 0100 = 2.0,  0101 = 3.0,  0110 = 4.0,  0111 = 6.0
 * 1000 = -0.0, 1001 = -0.5, 1010 = -1.0, 1011 = -1.5
 * 1100 = -2.0, 1101 = -3.0, 1110 = -4.0, 1111 = -6.0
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

// FP4 KV cache data type enum
enum class Fp4KVCacheDataType
{
    kAuto    = 0,  // Not FP4
    kFp4E2M1 = 1,  // MXFP4 E2M1 format
};

} // namespace vllm

// FP4 lookup table for dequantization (E2M1 format)
// Each 4-bit value maps to a float
__device__ __constant__ float FP4_TO_FLOAT_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Unpack FP4x2 (two FP4 values packed in one byte) to two floats
__device__ __forceinline__ void unpack_fp4x2_to_float2(uint8_t packed, float& val0, float& val1)
{
    uint8_t fp4_0 = packed & 0x0F;        // Lower 4 bits
    uint8_t fp4_1 = (packed >> 4) & 0x0F; // Upper 4 bits
    val0 = FP4_TO_FLOAT_LUT[fp4_0];
    val1 = FP4_TO_FLOAT_LUT[fp4_1];
}

// Unpack FP4x2 to two bf16 values
__device__ __forceinline__ void unpack_fp4x2_to_bf16x2(uint8_t packed, __hip_bfloat16& val0, __hip_bfloat16& val1)
{
    float f0, f1;
    unpack_fp4x2_to_float2(packed, f0, f1);
    val0 = __float2bfloat16(f0);
    val1 = __float2bfloat16(f1);
}

// Unpack 8 bytes (16 FP4 values) to 16 bf16 values
__device__ __forceinline__ void unpack_fp4x16_to_bf16x16(const uint8_t* packed, __hip_bfloat16* out)
{
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        unpack_fp4x2_to_bf16x2(packed[i], out[i*2], out[i*2 + 1]);
    }
}

// Unpack 8 bytes (16 FP4 values) to 16 float values
__device__ __forceinline__ void unpack_fp4x16_to_floatx16(const uint8_t* packed, float* out)
{
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        unpack_fp4x2_to_float2(packed[i], out[i*2], out[i*2 + 1]);
    }
}

#if defined(__HIP__GFX9__)

// grid (num_seqs, max_num_partitions, num_kv_heads)
// block (256)
// FP4 KV cache kernel - dequantizes FP4 to BF16 for computation
template <typename scalar_t, typename output_t,
          int BLOCK_SIZE, int HEAD_SIZE, int NUM_THREADS, 
          bool ALIBI_ENABLED, int GQA_RATIO, int MTP=1, 
          vllm::Fp8QuantMethod QUANT_METHOD=vllm::Fp8QuantMethod::kPerTensor>
__global__
__launch_bounds__(NUM_THREADS) void paged_attention_ll4mi_QKV_fp4_kernel(
    const scalar_t* __restrict__ q,         // [num_seqs*mtp, num_heads, head_size]
    const uint8_t* __restrict__ k_cache,    // [num_blocks, num_kv_heads, head_size/2, block_size] (FP4x2 packed)
    const uint8_t* __restrict__ v_cache,    // [num_blocks, num_kv_heads, head_size/2, block_size] (FP4x2 packed)
    const float scale,
    const int* __restrict__ block_tables,   // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ context_lens,   // [num_seqs]
    const int* __restrict__ query_start_loc_ptr,   // [num_seqs]
    const int max_num_blocks_per_seq,
    const float* __restrict__ alibi_slopes, // [num_heads]
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    float* __restrict__ exp_sums,           // [num_seqs*mtp, num_heads, max_num_partitions]
    float* __restrict__ max_logits,         // [num_seqs*mtp, num_heads, max_num_partitions]
    output_t* __restrict__ out,             // [num_seqs*mtp, num_heads, max_num_partitions, head_size]
    const float* q_scale_ptr,               // [num_seqs*mtp, num_heads]
    const float* k_scale_ptr,               // Per-block or per-tensor scale for K
    const float* v_scale_ptr)               // Per-block or per-tensor scale for V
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
    const int num_blocks = max_num_blocks_per_seq * gridDim.x;
    
    // NOTE queries with sequence len > 1 are prefills and taken care by another kernel.
    if(query_start_loc_ptr != nullptr &&
       (query_start_loc_ptr[seq_idx + 1] - query_start_loc_ptr[seq_idx]) != 1)
    {
        return;
    }

    const auto partition_idx = blockIdx.y;

    constexpr int T_PAR_SIZE = 256; // token partition size set to 256

    const auto max_num_partitions = gridDim.y;

    const int context_len = context_lens[seq_idx];

    const int partition_start_token_idx = partition_idx * T_PAR_SIZE;
    // exit if partition is out of context for seq
    if(partition_start_token_idx >= context_len)
    {
        return;
    }

    constexpr int MTP_PER_THREAD = MTP;
    constexpr int MTP_PARALLEL_THREADS   = MTP / MTP_PER_THREAD;
    constexpr int GQA_RATIO_LOOP         = DIVIDE_ROUND_UP(GQA_RATIO, 16);
    constexpr int GQA_RATIO_PER_LOOP     = GQA_RATIO / GQA_RATIO_LOOP;
    constexpr int GQA_RATIO_MTP_PARALLEL = GQA_RATIO_PER_LOOP * MTP_PARALLEL_THREADS;
    constexpr int GQA_RATIO4             = DIVIDE_ROUND_UP(GQA_RATIO_MTP_PARALLEL, 4);

    // shared memory for logits and intermediate results
    __shared__ _B16x4 shared_logits[GQA_RATIO_LOOP][HEAD_LOOP][MTP_PER_THREAD][NWARPS][4][16][4];

    constexpr int ROWS_PER_WARP = WARP_SIZE / 16;
    constexpr int CONTIGUOUS_SCALAR_ELEMS_16B = 16 / sizeof(scalar_t);
    constexpr int TOKENS_PER_WARP = T_PAR_SIZE / NWARPS;
    constexpr int TLOOP = TOKENS_PER_WARP / 16;

    const auto wg_start_head_idx    = blockIdx.z * GQA_RATIO_PER_LOOP;
    const auto wg_start_kv_head_idx = blockIdx.z;
    const auto total_num_heads      = gridDim.z * GQA_RATIO;

    const int num_context_blocks = DIVIDE_ROUND_UP(context_len, BLOCK_SIZE);
    const int last_ctx_block     = num_context_blocks - 1;

    const int* block_table_seq = block_tables + seq_idx * max_num_blocks_per_seq;

    // Fetch Q in shared across warps and then write to registers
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

    // Get K scale (per-tensor or per-block)
    float k_scale = k_scale_ptr ? *k_scale_ptr : 1.0f;
    float v_scale = v_scale_ptr ? *v_scale_ptr : 1.0f;

    // Compute QK attention scores
    // For FP4, we need to:
    // 1. Load FP4 packed data
    // 2. Unpack to BF16/FP32
    // 3. Apply scale
    // 4. Compute dot product with Q

    // K cache pointer for this KV head
    const uint8_t* k_ptr = k_cache + wg_start_kv_head_idx * kv_head_stride;

    // Compute QK for each token in the partition
    float qk_scores[GQA_RATIO_LOOP][MTP_PER_THREAD][TLOOP][4];
    
    // Initialize scores
    for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++) {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++) {
            for(int token_depth = 0; token_depth < TLOOP; token_depth++) {
                for(int i = 0; i < 4; i++) {
                    qk_scores[gqa_ratio_loop][mtp][token_depth][i] = 0.0f;
                }
            }
        }
    }

    // Process K tokens
    for(int token_depth = 0; token_depth < TLOOP; token_depth++)
    {
        const int klocal_token_idx = TOKENS_PER_WARP * warpid + token_depth * 16 + lane16id;
        const int kglobal_token_idx = partition_start_token_idx + klocal_token_idx;
        
        if(kglobal_token_idx >= context_len) continue;
        
        const int kblock_idx = kglobal_token_idx / BLOCK_SIZE;
        const int kblock_offset = kglobal_token_idx % BLOCK_SIZE;
        const int kphysical_block = block_table_seq[kblock_idx];
        
        // Load K values (FP4 packed)
        // K cache layout: [num_blocks, num_kv_heads, head_size/2, block_size]
        // Each byte contains 2 FP4 values
        
        float k_vals[HEAD_SIZE];
        const uint8_t* k_block_ptr = k_ptr + kphysical_block * kv_block_stride;
        
        // Load and unpack FP4 K values
        for(int h = 0; h < HEAD_SIZE / 2; h++) {
            const uint8_t* k_elem_ptr = k_block_ptr + h * BLOCK_SIZE + kblock_offset;
            uint8_t packed = *k_elem_ptr;
            unpack_fp4x2_to_float2(packed, k_vals[h*2], k_vals[h*2 + 1]);
        }
        
        // Apply K scale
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
                        // Get Q values from registers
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
                
                // Apply attention scale
                dot *= scale;
                
                // Store score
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

    // Compute softmax
    float qk_max[GQA_RATIO_LOOP][MTP_PER_THREAD];
    float exp_sum[GQA_RATIO_LOOP][MTP_PER_THREAD];
    
    // Initialize
    for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++) {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++) {
            qk_max[gqa_ratio_loop][mtp] = -FLT_MAX;
            exp_sum[gqa_ratio_loop][mtp] = 0.0f;
        }
    }

    // Find max
    for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
    {
        const int q_token_idx = warp_mtp_idx + mtp * MTP_PARALLEL_THREADS;
        for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
        {
            for(int token_depth = 0; token_depth < TLOOP; token_depth++)
            {
                const int local_token_idx = partition_start_token_idx + TOKENS_PER_WARP * warpid + token_depth * 16 + rowid * 4;
                for(int i = 0; i < 4; i++)
                {
                    const float tmp = ((local_token_idx + i) <
                                       (context_len * (warp_mtp_idx + 1) - MTP + q_token_idx + 1))
                                          ? qk_scores[gqa_ratio_loop][mtp][token_depth][i]
                                          : -FLT_MAX;
                    qk_max[gqa_ratio_loop][mtp] = fmaxf(qk_max[gqa_ratio_loop][mtp], tmp);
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

    // Write qk_max and exp_sum to shared memory for partition-level reduction
    float* shared_mem = reinterpret_cast<float*>(shared_logits);
    if(laneid < 16)
    {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                if((lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP) < GQA_RATIO){
                    const int qk_max_offset =
                        warpid * 16 * GQA_RATIO_LOOP * MTP_PER_THREAD +
                        (lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP) * MTP_PER_THREAD + mtp;
                    shared_mem[qk_max_offset] = qk_max[gqa_ratio_loop][mtp];
                    const int exp_sum_offset =
                        NWARPS * 16 * GQA_RATIO_LOOP * MTP_PER_THREAD + qk_max_offset;
                    shared_mem[exp_sum_offset] = exp_sum[gqa_ratio_loop][mtp];
                }
            }
        }
    }

    __syncthreads();

    // Compute partition-level max and sum
    float partition_qk_max[GQA_RATIO_LOOP][MTP_PER_THREAD];
    float partition_exp_sum[GQA_RATIO_LOOP][MTP_PER_THREAD];
    float inv_sum_scale[GQA_RATIO_LOOP][MTP_PER_THREAD];

    for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++) {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++) {
            partition_qk_max[gqa_ratio_loop][mtp] = -FLT_MAX;
            partition_exp_sum[gqa_ratio_loop][mtp] = 0.0f;
        }
    }

    for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
    {
        for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
        {
            float warp_qk_max_exp[NWARPS];
            for(int w = 0; w < NWARPS; w++)
            {
                warp_qk_max_exp[w] =
                    shared_mem[w * 16 * GQA_RATIO_LOOP * MTP_PER_THREAD +
                            (lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP) * MTP_PER_THREAD +
                            mtp];
                partition_qk_max[gqa_ratio_loop][mtp] =
                    fmaxf(partition_qk_max[gqa_ratio_loop][mtp], warp_qk_max_exp[w]);
            }

            for(int w = 0; w < NWARPS; w++)
            {
                warp_qk_max_exp[w] =
                    __expf(warp_qk_max_exp[w] - partition_qk_max[gqa_ratio_loop][mtp]);
                partition_exp_sum[gqa_ratio_loop][mtp] +=
                    shared_mem[NWARPS * 16 * GQA_RATIO_LOOP * MTP_PER_THREAD +
                            w * 16 * GQA_RATIO_LOOP * MTP_PER_THREAD +
                            (lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP) * MTP_PER_THREAD +
                            mtp] *
                    warp_qk_max_exp[w];
            }
            inv_sum_scale[gqa_ratio_loop][mtp] =
                __fdividef(1.f, partition_exp_sum[gqa_ratio_loop][mtp] + 1e-6f) *
                warp_qk_max_exp[warpid];
        }
    }

    // Normalize attention weights
    for(int token_depth = 0; token_depth < TLOOP; token_depth++)
    {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                for(int i = 0; i < 4; i++)
                {
                    qk_scores[gqa_ratio_loop][mtp][token_depth][i] *= inv_sum_scale[gqa_ratio_loop][mtp];
                }
            }
        }
    }

    // Write partition max_logits and exp_sum
    if(threadIdx.x < GQA_RATIO_MTP_PARALLEL)
    {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                const int qhead_idx = lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP;
                const int64_t offset =
                    static_cast<int64_t>(query_start_off + mtp * MTP_PARALLEL_THREADS) *
                        static_cast<int64_t>(total_num_heads) *
                        static_cast<int64_t>(max_num_partitions) +
                    (static_cast<int64_t>(wg_start_head_idx) + static_cast<int64_t>(qhead_idx)) *
                        static_cast<int64_t>(max_num_partitions) +
                    static_cast<int64_t>(partition_idx);
                max_logits[offset] = partition_qk_max[gqa_ratio_loop][mtp];
                exp_sums[offset]   = partition_exp_sum[gqa_ratio_loop][mtp];
            }
        }
    }

    __syncthreads();

    // Compute attention output: weighted sum of V
    const uint8_t* v_ptr = v_cache + wg_start_kv_head_idx * kv_head_stride;
    
    float output_acc[GQA_RATIO_LOOP][MTP_PER_THREAD][HEAD_SIZE];
    
    // Initialize output accumulator
    for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++) {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++) {
            for(int h = 0; h < HEAD_SIZE; h++) {
                output_acc[gqa_ratio_loop][mtp][h] = 0.0f;
            }
        }
    }

    // Accumulate weighted V values
    for(int token_depth = 0; token_depth < TLOOP; token_depth++)
    {
        const int vlocal_token_idx = TOKENS_PER_WARP * warpid + token_depth * 16 + lane16id;
        const int vglobal_token_idx = partition_start_token_idx + vlocal_token_idx;
        
        if(vglobal_token_idx >= context_len) continue;
        
        const int vblock_idx = vglobal_token_idx / BLOCK_SIZE;
        const int vblock_offset = vglobal_token_idx % BLOCK_SIZE;
        const int vphysical_block = block_table_seq[vblock_idx];
        
        // Load V values (FP4 packed)
        float v_vals[HEAD_SIZE];
        const uint8_t* v_block_ptr = v_ptr + vphysical_block * kv_block_stride;
        
        // Load and unpack FP4 V values
        for(int h = 0; h < HEAD_SIZE / 2; h++) {
            const uint8_t* v_elem_ptr = v_block_ptr + h * BLOCK_SIZE + vblock_offset;
            uint8_t packed = *v_elem_ptr;
            unpack_fp4x2_to_float2(packed, v_vals[h*2], v_vals[h*2 + 1]);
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
                            
                            // Convert float to output type and write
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
// Non-GFX9 fallback
template <typename scalar_t, typename output_t,
          int BLOCK_SIZE, int HEAD_SIZE, int NUM_THREADS, 
          bool ALIBI_ENABLED, int GQA_RATIO, int MTP=1, 
          vllm::Fp8QuantMethod QUANT_METHOD=vllm::Fp8QuantMethod::kPerTensor>
__global__
__launch_bounds__(NUM_THREADS) void paged_attention_ll4mi_QKV_fp4_kernel(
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

