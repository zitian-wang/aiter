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

#if defined(__HIP__GFX9__)
// grid (num_seqs, max_num_partitions, num_kv_heads)
// block (256)
// clang-format off
template <typename scalar_t, typename output_t, typename cache_t,
          vllm::Fp8KVCacheDataType KV_DTYPE, int BLOCK_SIZE,
          int HEAD_SIZE, int NUM_THREADS, bool ALIBI_ENABLED, int GQA_RATIO, int MTP=1, vllm::Fp8QuantMethod QUANT_METHOD=vllm::Fp8QuantMethod::kPerTensor, bool V_SHUFFLE=false>
__global__
__launch_bounds__(NUM_THREADS) void paged_attention_ll4mi_QKV_mfma16_kernel(
    const scalar_t* __restrict__ q,         // [num_seqs*mtp, num_heads, head_size]
    const cache_t* __restrict__ k_cache,    // [num_blocks, num_kv_heads, head_size/x, block_size, x]
    const cache_t* __restrict__ v_cache,    // [num_blocks, num_kv_heads, head_size, block_size]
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
    const float* k_scale_ptr, const float* v_scale_ptr,
    float* __restrict__ debug_buffer,       // Debug buffer: [debug_size] - can be nullptr
    scalar_t* __restrict__ debug_q_buffer,  // Debug Q buffer: same size as Q data processed - can be nullptr
    cache_t* __restrict__ debug_k_buffer,   // Debug K buffer: same size as K data processed - can be nullptr
    cache_t* __restrict__ debug_v_buffer,   // Debug V buffer: same size as V cache - can be nullptr
    float* __restrict__ debug_softmax_buffer, // raw paged [S,H,P,slots]; compact view on PyTorch side - can be nullptr
    const int debug_softmax_max_len) {        // slots per partition (e.g. 2048)
    // clang-format on
    // DEBUG: Early unconditional write to verify buffer is accessible (any thread can do this)
    if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0)
    {
        atomicAdd(reinterpret_cast<unsigned int*>(&debug_buffer[0]), 1U);
    }

    constexpr int NWARPS             = NUM_THREADS / WARP_SIZE;
    // constexpr int HEAD_LOOP          = DIVIDE_ROUND_UP(HEAD_SIZE, 128);
    constexpr int HEAD_LOOP          = DIVIDE_ROUND_UP(HEAD_SIZE, 256 / sizeof(scalar_t));
    constexpr int HEAD_SIZE_PER_LOOP = DIVIDE_ROUND_UP(HEAD_SIZE, HEAD_LOOP);
    const auto warpid                = threadIdx.x / WARP_SIZE;
    const auto laneid                = threadIdx.x % WARP_SIZE;
    const int lane4id                = laneid % 4;
    const int lane16id               = laneid % 16;
    const int rowid                  = laneid / 16;

    const auto seq_idx   = blockIdx.x;
    const int num_blocks = max_num_blocks_per_seq * gridDim.x;
    // NOTE queries with sequence len > 1 are prefills and taken care by another
    // kernel.
    if(query_start_loc_ptr != nullptr &&
       (query_start_loc_ptr[seq_idx + 1] - query_start_loc_ptr[seq_idx]) != 1)
    {
        return;
    }

    const auto partition_idx = blockIdx.y;

    constexpr int T_PAR_SIZE = 256; // token partition size set to 256

    const auto max_num_partitions = gridDim.y;

    const int context_len = context_lens[seq_idx];

    const int partition_start_token_idx = partition_idx * T_PAR_SIZE; // partition_size;
    // exit if partition is out of context for seq
    if(partition_start_token_idx >= context_len)
    {
        return;
    }

    constexpr int MAX_ELEMENTS_PER_QUERY = 16 / GQA_RATIO;
    // constexpr int MTP_PER_THREAD         = DIVIDE_ROUND_UP(MTP, MAX_ELEMENTS_PER_QUERY);
    constexpr int MTP_PER_THREAD = MTP;

    constexpr int MTP_PARALLEL_THREADS   = MTP / MTP_PER_THREAD;
    constexpr int GQA_RATIO_LOOP         = DIVIDE_ROUND_UP(GQA_RATIO, 16);
    constexpr int GQA_RATIO_PER_LOOP     = GQA_RATIO / GQA_RATIO_LOOP;
    constexpr int GQA_RATIO_MTP_PARALLEL = GQA_RATIO_PER_LOOP * MTP_PARALLEL_THREADS;
    constexpr int GQA_RATIO4             = DIVIDE_ROUND_UP(GQA_RATIO_MTP_PARALLEL, 4);

    // shared_logits is used for multiple purposes. FP4: last dim 8 to store 4 floats per slot (2 slots per floatx4)
    constexpr int LOGITS_LAST_DIM = (KV_DTYPE == vllm::Fp8KVCacheDataType::kFp4) ? 8 : 4;
    __shared__ _B16x4 shared_logits[GQA_RATIO_LOOP][HEAD_LOOP][MTP_PER_THREAD][NWARPS][4][16]
                                  [LOGITS_LAST_DIM];

    // for QK mfma16x16, layout is QHead/Tokenx16 across every 16 lanes, 16 Bytes
    // HeadElements in each lane, 4x16B HeadElements across 4 rows of warp
    constexpr int ROWS_PER_WARP = WARP_SIZE / 16; // rows refers to 16 lanes; refer DDP (Data
                                                  // Parallel Processing) terminology
    // Helper to get actual elements per 16-byte load accounting for packing
    // Note: Must be defined as constexpr variable, not function, for use in constexpr context
    constexpr int CONTIGUOUS_KV_ELEMS_16B_LOAD =
        (KV_DTYPE == vllm::Fp8KVCacheDataType::kFp4) ? 32 : (16 / sizeof(cache_t));
    constexpr int QKHE_PER_FETCH =
        CONTIGUOUS_KV_ELEMS_16B_LOAD *
        ROWS_PER_WARP; // each fetch across a warp fetches these many elements
    // QK_SIZE_RATIO: For FP4, need to account for packing (2 values per byte)
    constexpr int QK_SIZE_RATIO = (KV_DTYPE == vllm::Fp8KVCacheDataType::kFp4)
                                      ? (sizeof(scalar_t) * 2 / sizeof(cache_t))
                                      : (sizeof(scalar_t) / sizeof(cache_t));
    constexpr int QKHELOOP = HEAD_SIZE_PER_LOOP / QKHE_PER_FETCH; // 4xQKHE_16B across
                                                                  // warp

    _B16x8 Qlocal[GQA_RATIO_LOOP][HEAD_LOOP][MTP_PER_THREAD][QKHELOOP]
                 [QK_SIZE_RATIO]; // note that 16 contiguous elements of Q should
                                  // be fetched per lane for 8 bit cache types :
                                  // QK_SIZE_RATIO changes for this

    constexpr int CONTIGUOUS_SCALAR_ELEMS_16B = 16 / sizeof(scalar_t);

    constexpr int TOKENS_PER_WARP =
        T_PAR_SIZE / NWARPS; // sub partition of tokens per warp for qk calculation
    constexpr int TLOOP = TOKENS_PER_WARP / 16; // each mfma16x16x16 instruction processes 16 tokens

    // can be interpreted as B8x16 for 8 bit types
    _B16x8 Klocal[HEAD_LOOP][TLOOP][QKHELOOP];

    const auto wg_start_head_idx    = blockIdx.z * GQA_RATIO_PER_LOOP;
    const auto wg_start_kv_head_idx = blockIdx.z;
    const auto total_num_heads      = gridDim.z * GQA_RATIO;

    // for QK mfma, tokens in multiples of TOKENS_PER_WARP are spread across warps
    // each mfma takes QH16xT16x16HE across warp
    // repeat mfmas across QKHELOOP dimension
    // output layout from QKmfma : QH16xT4x4 16 qheads across 16 lanes, 16 tokens
    // across 4 rows x 4 tokens per lane

    const int num_context_blocks = DIVIDE_ROUND_UP(context_len, BLOCK_SIZE);
    const int last_ctx_block     = num_context_blocks - 1;

    const int* block_table_seq = block_tables + seq_idx * max_num_blocks_per_seq;

    int kphysical_block_number[TLOOP];
    int kphysical_block_offset[TLOOP];

    // fetch k physical block numbers
    for(int token_depth = 0; token_depth < TLOOP; token_depth++)
    {
        const int klocal_token_idx  = TOKENS_PER_WARP * warpid + token_depth * 16 + lane16id;
        const int kglobal_token_idx = partition_start_token_idx + klocal_token_idx;
        const int kblock_idx =
            (kglobal_token_idx < context_len) ? kglobal_token_idx / BLOCK_SIZE : last_ctx_block;
        kphysical_block_number[token_depth] = block_table_seq[kblock_idx];
        kphysical_block_offset[token_depth] = kglobal_token_idx % BLOCK_SIZE;
    }

    // fetch Q in shared across warps and then write to registers
    const int warp_mtp_idx = warpid / (4 / MTP_PARALLEL_THREADS);
    const int warp_row_idx = warpid % (4 / MTP_PARALLEL_THREADS);

    const int local_qhead_idx     = 4 * warpid + rowid;
    const int local_mtp_qhead_idx = 4 * warp_row_idx + rowid;
    const int global_qhead_idx    = wg_start_head_idx + local_mtp_qhead_idx;
    // Decode (query_start_loc_ptr == nullptr): one query per sequence, so all warps use seq_idx.
    // Prefill: query_start_loc_ptr gives per-seq start; warp_mtp_idx spreads queries across warps.
    const int64_t query_start_off = static_cast<int64_t>(
        query_start_loc_ptr ? query_start_loc_ptr[seq_idx] : seq_idx * MTP);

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

                    const scalar_t* q_fetch_ptr   = q_ptr + qhead_element;
                    const _B16x8* q_fetch_ptr_16B = reinterpret_cast<const _B16x8*>(q_fetch_ptr);
                    _B16x8 tmp                    = *q_fetch_ptr_16B;

                    // DEBUG: Write Q data back to debug buffer (same indexing as load)
                    if(debug_q_buffer != nullptr)
                    {
                        // Calculate offset from q base pointer (in scalar_t elements)
                        // q_fetch_ptr and q are both scalar_t*, so q_offset is in elements
                        const int64_t q_offset = q_fetch_ptr - q;
                        // Write to debug buffer at same offset
                        // Both q and debug_q_buffer should have the same layout, so offset is
                        // correct
                        scalar_t* q_debug_write_ptr = debug_q_buffer + q_offset;
                        _B16x8* q_debug_write_ptr_16B =
                            reinterpret_cast<_B16x8*>(q_debug_write_ptr);
                        *q_debug_write_ptr_16B = tmp;
                    }

                    if constexpr(KV_DTYPE == vllm::Fp8KVCacheDataType::kAuto ||
                                 std::is_same<scalar_t, uint8_t>::value)
                    {
                        const int offset1 =
                            lane16id /
                            4; // 16 contiguous chunks of head elems are spread across 4x4lanes
                        shared_logits[gqa_ratio_loop][head_loop][mtp][offset1][lane4id]
                                     [local_qhead_idx][0] = tmp.xy[0];
                        shared_logits[gqa_ratio_loop][head_loop][mtp][offset1][lane4id]
                                     [local_qhead_idx][1] = tmp.xy[1];
                    }
                    else
                    {
                        for(int i = 0; i < 2; i++)
                        {
                            const int head_elem = lane16id * 2 + i; // element id in _B16x4 terms
                            const int offset3   = head_elem % 4;
                            const int offset2   = (head_elem / 4) % 4;
                            const int offset1   = head_elem / 4 / 4;
                            shared_logits[gqa_ratio_loop][head_loop][mtp][offset1][offset2]
                                        [local_qhead_idx][offset3] = tmp.xy[i];
                        }
                    }
                }
            }
        }
    }
    __syncthreads();
    for(int qkhe_depth = 0; qkhe_depth < QKHELOOP; qkhe_depth++)
    {
        for(int qkratio = 0; qkratio < QK_SIZE_RATIO; qkratio++)
        {
            for(int i = 0; i < 2; i++)
            {
                for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
                {
                    for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
                    {
                        for(int head_loop = 0; head_loop < HEAD_LOOP; head_loop++)
                        {
                            Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][qkratio].xy[i] =
                                shared_logits[gqa_ratio_loop][head_loop][mtp][qkhe_depth][rowid]
                                             [lane16id % GQA_RATIO_MTP_PARALLEL][2 * qkratio + i];
                        }
                    }
                }
            }
        }
    }

    const cache_t* k_ptr = k_cache + wg_start_kv_head_idx * kv_head_stride;

    const int row_head_elem = rowid * CONTIGUOUS_KV_ELEMS_16B_LOAD;
    // fetch K values
    for(int token_depth = 0; token_depth < TLOOP; token_depth++)
    {
        const int64_t kblock_number = static_cast<int64_t>(kphysical_block_number[token_depth]);
        const cache_t* k_ptr2       = k_ptr + kblock_number * kv_block_stride;
        // Cache layout: [num_blocks, num_kv_heads, head_size/x, block_size, x]
        // where x = CONTIGUOUS_KV_ELEMS_16B_LOAD (16 for FP8, 32 for FP4)
        // kphysical_block_offset is the token index (0 to BLOCK_SIZE-1)
        // To get to token t, we need to skip t tokens in the block_size dimension
        // Each token takes (head_size/x) groups in the head_size/x dimension
        // So stride per token = (head_size/x) * x * sizeof(cache_t) = head_size * sizeof(cache_t)
        // elements For FP8: head_size * 1 = head_size elements For FP4: head_size * 1 = head_size
        // elements, but head_size is in FP4 values, so = head_size/2 bytes Actually, the stride is
        // calculated as: token_idx * (head_size / CONTIGUOUS_KV_ELEMS_16B_LOAD) *
        // CONTIGUOUS_KV_ELEMS_16B_LOAD Which simplifies to: token_idx * head_size elements For FP8:
        // token_idx * head_size elements = token_idx * head_size bytes For FP4: token_idx *
        // head_size elements = token_idx * (head_size/2) bytes (because 2 values per byte) Cache
        // layout: [num_blocks, num_kv_heads, head_size/x, block_size, x] where x =
        // CONTIGUOUS_KV_ELEMS_16B_LOAD kphysical_block_offset is token index (0 to BLOCK_SIZE-1) To
        // get to token t: skip t * (head_size/x) groups in head_size/x dimension Stride per token =
        // (head_size/x) * x = head_size elements For FP8: head_size elements = head_size bytes For
        // FP4: head_size elements = head_size/2 bytes (packed, 2 values per byte) But we're working
        // with cache_t* (uint8_t*), so stride in elements: FP8: head_size elements = head_size
        // bytes = head_size cache_t elements FP4: head_size elements = head_size/2 bytes =
        // head_size/2 cache_t elements However, the original FP8 code uses
        // CONTIGUOUS_KV_ELEMS_16B_LOAD (16) which is wrong unless... Actually, looking at the cache
        // layout more carefully: The stride from one token to the next in the block_size dimension
        // is: (head_size / CONTIGUOUS_KV_ELEMS_16B_LOAD) * CONTIGUOUS_KV_ELEMS_16B_LOAD = head_size
        // elements For FP8: head_size = 128, so stride = 128 elements = 128 bytes For FP4:
        // head_size = 128, so stride = 128 elements = 64 bytes (packed) But the original code uses
        // CONTIGUOUS_KV_ELEMS_16B_LOAD (16) which suggests... Wait, maybe kv_block_stride already
        // accounts for the head dimension, and we just need the token offset? Let me use the same
        // pattern but adjusted for FP4
        const cache_t* k_ptr3;
        if constexpr(KV_DTYPE == vllm::Fp8KVCacheDataType::kFp4)
        {
            // FP4: Cache layout [num_blocks, num_kv_heads, head_size/32, block_size, 32]
            // Stride from token 0 to token 1 = (head_size/32) * 32 bytes = head_size/2 bytes = 64
            // bytes So stride in cache_t elements = HEAD_SIZE / 2 = 64
            const int token_stride = HEAD_SIZE / 2; // 128 / 2 = 64 elements
            k_ptr3                 = k_ptr2 + kphysical_block_offset[token_depth] * token_stride;
        }
        else
        {
            // FP8: Original code - uses CONTIGUOUS_KV_ELEMS_16B_LOAD (16)
            // This appears to be incorrect but works due to how kv_block_stride is calculated
            // Keeping original for FP8 to maintain compatibility
            k_ptr3 = k_ptr2 + kphysical_block_offset[token_depth] * CONTIGUOUS_KV_ELEMS_16B_LOAD;
        }

        for(int qkhe_depth = 0; qkhe_depth < QKHELOOP; qkhe_depth++)
        {
            for(int head_loop = 0; head_loop < HEAD_LOOP; head_loop++)
            {
                const int head_elem =
                    row_head_elem + qkhe_depth * QKHE_PER_FETCH + head_loop * HEAD_SIZE_PER_LOOP;
                const int offset1 = head_elem / CONTIGUOUS_KV_ELEMS_16B_LOAD;
                const int offset2 = head_elem % CONTIGUOUS_KV_ELEMS_16B_LOAD;
                const cache_t* k_fetch_ptr;
                if constexpr(KV_DTYPE == vllm::Fp8KVCacheDataType::kFp4)
                {
                    // FP4: Cache layout [num_blocks, num_kv_heads, num_groups, block_size,
                    // bytes_per_group] After permute: stride = (8192, 1024, 16, 64, 1) offset1 is
                    // the group index (0-3 for head_size=128, num_groups=4) offset2 is the FP4
                    // value index within the group (0-31) For FP4, 2 values per byte, so offset2 in
                    // bytes = offset2 / 2
                    //
                    // k_ptr3 points to the start of token t in block b, head h
                    // To get to group g: add g * stride[2] = g * 16 bytes
                    // To get to byte offset within group: add offset2_bytes
                    // So: k_fetch_ptr = k_ptr3 + offset1 * stride[2] + offset2_bytes
                    //    = k_ptr3 + offset1 * 16 + offset2_bytes
                    const int offset2_bytes = offset2 / 2; // Convert FP4 value index to byte index
                    // Use stride[2] = 16 bytes (not BLOCK_SIZE * 16 = 256!)
                    const int group_stride = 16; // stride[2] for num_groups dimension
                    k_fetch_ptr            = k_ptr3 + offset1 * group_stride + offset2_bytes;
                }
                else
                {
                    // FP8: Original calculation
                    k_fetch_ptr =
                        k_ptr3 + offset1 * BLOCK_SIZE * CONTIGUOUS_KV_ELEMS_16B_LOAD + offset2;
                }
                const _B16x8* k_fetch_ptr_16B = reinterpret_cast<const _B16x8*>(k_fetch_ptr);
                _B16x8 k_tmp                  = *k_fetch_ptr_16B;
                Klocal[head_loop][token_depth][qkhe_depth] = k_tmp;

                // DEBUG: Write K cache data back to debug buffer (same indexing as load)
                if(debug_k_buffer != nullptr)
                {
                    // Calculate offset from k_cache base pointer (in cache_t elements)
                    // k_fetch_ptr and k_cache are both cache_t*, so k_offset is in elements
                    // For FP4, cache_t is uint8_t, so offset is in bytes
                    const int64_t k_offset = k_fetch_ptr - k_cache;
                    // Write to debug buffer at same offset
                    // Both k_cache and debug_k_buffer should have the same layout, so offset is
                    // correct
                    cache_t* k_debug_write_ptr    = debug_k_buffer + k_offset;
                    _B16x8* k_debug_write_ptr_16B = reinterpret_cast<_B16x8*>(k_debug_write_ptr);
                    *k_debug_write_ptr_16B        = k_tmp;
                }

                // DEBUG: Write K cache data to small debug buffer (first thread, first iteration
                // only)
                if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                   head_loop == 0 && token_depth == 0 && qkhe_depth == 0)
                {
                    uint8_t* k_bytes =
                        reinterpret_cast<uint8_t*>(&Klocal[head_loop][token_depth][qkhe_depth]);
                    for(int i = 0; i < 16; i++)
                    {
                        debug_buffer[1 + i] = static_cast<float>(k_bytes[i]);
                    }
                }
            }
        }
    }

    // DEBUG: Write Q data to debug buffer (after Q fetching, first thread only)
    if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0)
    {
        // Write Q input floats (if scalar_t is BF16)
        if constexpr(std::is_same<scalar_t, __hip_bfloat16>::value)
        {
            for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
            {
                for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
                {
                    for(int head_loop = 0; head_loop < HEAD_LOOP; head_loop++)
                    {
                        for(int qkhe_depth = 0; qkhe_depth < QKHELOOP; qkhe_depth++)
                        {
                            if(mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 && qkhe_depth == 0)
                            {
                                auto Qtmp = Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][0];
                                scalar_t* qptr = reinterpret_cast<scalar_t*>(&Qtmp);
                                for(int i = 0; i < 8; i++)
                                {
                                    debug_buffer[17 + i] = __bfloat162float(qptr[i]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    float alibi_slope[GQA_RATIO_LOOP];
    if constexpr(ALIBI_ENABLED)
    {
        for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
        {
            const int alibi_head_idx =
                wg_start_head_idx + lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP;
            alibi_slope[gqa_ratio_loop] =
                (lane16id < GQA_RATIO_PER_LOOP) ? alibi_slopes[alibi_head_idx] : 0.f;
        }
    }

    constexpr int VTOKENS_PER_LANE =
        TOKENS_PER_WARP / ROWS_PER_WARP; // 64/4 = 16 contiguous vtokens per lane

    constexpr int VTLOOP = NWARPS; // corresponds to tokens across warps
    constexpr int VTLANELOOP =
        DIVIDE_ROUND_UP(VTOKENS_PER_LANE,
                        CONTIGUOUS_KV_ELEMS_16B_LOAD); // optimized for 16B fetches; assumes
                                                       // minimum block size is 16
    constexpr int VHELOOP = HEAD_SIZE / 16 / NWARPS;

    int vphysical_block_number[VTLOOP];
    int vphysical_block_offset[VTLOOP];

    // fetch v physical block numbers
    for(int vtoken_depth = 0; vtoken_depth < VTLOOP; vtoken_depth++)
    {
        const int vlocal_token_idx =
            vtoken_depth * VTOKENS_PER_LANE * ROWS_PER_WARP + rowid * VTOKENS_PER_LANE;
        // Safe to use an int32_t here assuming we are working with < 2 billion
        // tokens
        const int vglobal_token_idx = partition_start_token_idx + vlocal_token_idx;
        const int vblock_idx =
            (vglobal_token_idx < context_len) ? vglobal_token_idx / BLOCK_SIZE : last_ctx_block;
        vphysical_block_number[vtoken_depth] = block_table_seq[vblock_idx];
        vphysical_block_offset[vtoken_depth] = vglobal_token_idx % BLOCK_SIZE;
    }

    _B16x8 Vlocal[VTLOOP][VHELOOP][VTLANELOOP]; // this could be B8x16 too

    const cache_t* v_ptr = v_cache + wg_start_kv_head_idx * kv_head_stride;

    // v fetches are 16head elems across lanes x 16 tokens per lane
    for(int vhe_depth = 0; vhe_depth < VHELOOP; vhe_depth++)
    {
        const int vhead_elem = vhe_depth * NWARPS * 16 + warpid * 16 + lane16id;
        if constexpr(V_SHUFFLE)
        {
            const cache_t* v_ptr2 = v_ptr + vhead_elem * CONTIGUOUS_KV_ELEMS_16B_LOAD;
            for(int vtoken_depth = 0; vtoken_depth < VTLOOP; vtoken_depth++)
            {
                const int64_t vblock_number =
                    static_cast<int64_t>(vphysical_block_number[vtoken_depth]);
                const int offset =
                    vphysical_block_offset[vtoken_depth] / CONTIGUOUS_KV_ELEMS_16B_LOAD;
                const cache_t* v_ptr3 = v_ptr2 + vblock_number * kv_block_stride;
                for(int vfetch_depth = 0; vfetch_depth < VTLANELOOP; vfetch_depth++)
                {
                    const cache_t* v_fetch_ptr =
                        v_ptr3 + (offset + vfetch_depth) * HEAD_SIZE * CONTIGUOUS_KV_ELEMS_16B_LOAD;
                    const _B16x8* v_fetch_ptr_16B = reinterpret_cast<const _B16x8*>(v_fetch_ptr);
                    Vlocal[vtoken_depth][vhe_depth][vfetch_depth] = *v_fetch_ptr_16B;
                    if(debug_v_buffer != nullptr)
                    {
                        const int64_t v_offset = v_fetch_ptr - v_cache;
                        *reinterpret_cast<_B16x8*>(debug_v_buffer + v_offset) =
                            Vlocal[vtoken_depth][vhe_depth][vfetch_depth];
                    }
                }
            }
        }
        else
        {
            const cache_t* v_ptr2 = v_ptr + vhead_elem * BLOCK_SIZE;
            for(int vtoken_depth = 0; vtoken_depth < VTLOOP; vtoken_depth++)
            {
                const int64_t vblock_number =
                    static_cast<int64_t>(vphysical_block_number[vtoken_depth]);
                const cache_t* v_ptr3 = v_ptr2 + (vblock_number * kv_block_stride) +
                                        vphysical_block_offset[vtoken_depth];
                for(int vfetch_depth = 0; vfetch_depth < VTLANELOOP; vfetch_depth++)
                {
                    const cache_t* v_fetch_ptr =
                        v_ptr3 + vfetch_depth * CONTIGUOUS_KV_ELEMS_16B_LOAD;
                    const _B16x8* v_fetch_ptr_16B = reinterpret_cast<const _B16x8*>(v_fetch_ptr);
                    Vlocal[vtoken_depth][vhe_depth][vfetch_depth] = *v_fetch_ptr_16B;
                    if(debug_v_buffer != nullptr)
                    {
                        const int64_t v_offset = v_fetch_ptr - v_cache;
                        *reinterpret_cast<_B16x8*>(debug_v_buffer + v_offset) =
                            Vlocal[vtoken_depth][vhe_depth][vfetch_depth];
                    }
                }
            }
        }
    }
    // End of data loading - debug buffers are written above
    // MFMA computation parts
    // calculate post qk mfma scale
    const int qkout_token_idx = partition_start_token_idx + TOKENS_PER_WARP * warpid + rowid * 4;
    floatx4 d_out[GQA_RATIO_LOOP][MTP_PER_THREAD][TLOOP];
    // qk mfma
    for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
    {
        for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
        {
            float q_scale = 1.0;
            if constexpr(std::is_same<scalar_t, uint8_t>::value) {
                if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerTensor)
                {
                    q_scale = q_scale_ptr != nullptr ? *q_scale_ptr : float(1.0);
                }
                else if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerHead)
                {
                    const int q_scale_idx =
                        (query_start_off + mtp * MTP_PARALLEL_THREADS) * total_num_heads +
                        global_qhead_idx + gqa_ratio_loop * GQA_RATIO_PER_LOOP;
                    const bool is_valid =
                        (global_qhead_idx + gqa_ratio_loop * GQA_RATIO_PER_LOOP) < total_num_heads;
                    const float default_scale = is_valid ? 1.0 : q_scale_ptr[0];
                    q_scale = q_scale_ptr != nullptr && is_valid ? *(q_scale_ptr + q_scale_idx)
                                                                 : default_scale;
                }
            }
            for(int token_depth = 0; token_depth < TLOOP; token_depth++)
            {
                d_out[gqa_ratio_loop][mtp][token_depth] = {0};
                for(int head_loop = 0; head_loop < HEAD_LOOP; head_loop++)
                {
                    for(int qkhe_depth = 0; qkhe_depth < QKHELOOP; qkhe_depth++)
                    {
                        if constexpr(KV_DTYPE == vllm::Fp8KVCacheDataType::kAuto)
                        {
                            // DEBUG: Write to debug buffer for FP8 comparison (first thread only,
                            // first iteration)
                            if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                               mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                               qkhe_depth == 0 && token_depth == 0)
                            {
                                // Write K cache bytes
                                auto Ktmp        = Klocal[head_loop][token_depth][qkhe_depth];
                                uint8_t* k_bytes = reinterpret_cast<uint8_t*>(&Ktmp);
                                for(int i = 0; i < 16; i++)
                                {
                                    debug_buffer[1 + i] = static_cast<float>(k_bytes[i]);
                                }
                                // Write Q input floats (if scalar_t is BF16)
                                if constexpr(std::is_same<scalar_t, __hip_bfloat16>::value)
                                {
                                    auto Qtmp =
                                        Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][0];
                                    scalar_t* qptr = reinterpret_cast<scalar_t*>(&Qtmp);
                                    for(int i = 0; i < 8; i++)
                                    {
                                        debug_buffer[17 + i] = __bfloat162float(qptr[i]);
                                    }
                                }
                                // Write d_out before MFMA
                                for(int i = 0; i < 4; i++)
                                {
                                    debug_buffer[45 + i] =
                                        d_out[gqa_ratio_loop][mtp][token_depth][i];
                                }
                            }

                            for(int qkratio = 0; qkratio < QK_SIZE_RATIO; qkratio++)
                            {
#if defined(__gfx950__)
                                d_out[gqa_ratio_loop][mtp][token_depth] =
                                    gcn_mfma16x16x32_instr<scalar_t, 0, 0, 0>(
                                        Klocal[head_loop][token_depth][qkhe_depth],
                                        Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][qkratio],
                                        d_out[gqa_ratio_loop][mtp][token_depth]);

                                // DEBUG: Write d_out after MFMA (first iteration only)
                                if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                                   mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                                   qkhe_depth == 0 && token_depth == 0 && qkratio == 0)
                                {
                                    for(int i = 0; i < 4; i++)
                                    {
                                        debug_buffer[49 + i] =
                                            d_out[gqa_ratio_loop][mtp][token_depth][i];
                                    }
                                    // Check for NaN
                                    bool has_nan = false;
                                    for(int i = 0; i < 4; i++)
                                    {
                                        if(__builtin_isnan(
                                               d_out[gqa_ratio_loop][mtp][token_depth][i]))
                                        {
                                            has_nan = true;
                                            break;
                                        }
                                    }
                                    debug_buffer[53] = has_nan ? 1.0f : 0.0f;
                                }
#else
                                for(int i = 0; i < 2; i++)
                                {
                                    d_out[gqa_ratio_loop][mtp][token_depth] =
                                        gcn_mfma16x16x16_instr<scalar_t, 0, 0, 0>(
                                            Klocal[head_loop][token_depth][qkhe_depth].xy[i],
                                            Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth]
                                                  [qkratio]
                                                      .xy[i],
                                            d_out[gqa_ratio_loop][mtp][token_depth]);
                                }
#endif
                            }
                        }
                        else if constexpr(KV_DTYPE == vllm::Fp8KVCacheDataType::kFp4)
                        { // kv cache dtype fp4
                            // FP4 uses 16x16x128 MFMA instruction (128 K elements = 64 bytes for
                            // FP4) Current load gives 16 bytes = 32 FP4 values Need to accumulate
                            // across QKHELOOP to get full 128 K elements For now, accumulate
                            // results from multiple head element chunks

                            // DEBUG: Write marker unconditionally when FP4 path is taken
                            // Use atomic operation so any thread can write safely
                            // This verifies: 1) FP4 path is taken, 2) buffer pointer is valid
                            if(debug_buffer != nullptr)
                            {
                                // Use atomic add to increment counter (any thread can do this)
                                atomicAdd(reinterpret_cast<unsigned int*>(&debug_buffer[0]), 1U);
                            }

                            auto Ktmp = Klocal[head_loop][token_depth][qkhe_depth];

                            // DEBUG: Write to debug buffer (first thread only, first iteration)
                            // Debug buffer layout: [0: marker, 1-16: K bytes, 17-24: Q floats,
                            // 25-28: FP4 uint32_t, 29-44: FP4 packed, 45-48: d_out before, 49-52:
                            // d_out after, 53: NaN flag]
                            if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                               mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                               qkhe_depth == 0 && token_depth == 0)
                            {
                                // Write K cache bytes (as floats for easy reading)
                                uint8_t* k_bytes = reinterpret_cast<uint8_t*>(&Ktmp);
                                for(int i = 0; i < 16; i++)
                                {
                                    debug_buffer[1 + i] = static_cast<float>(k_bytes[i]);
                                }
                            }

                            // Prepare Q: need to convert scalar_t to FP4 format
                            // Use hardware intrinsics for proper FP4 conversion
                            // Convert to _B16x8 (16 bytes) to match K and use the _B16x8 MFMA
                            // overload
                            _B16x8 Q_fp4_packed;
                            if constexpr(std::is_same<scalar_t, uint8_t>::value)
                            {
                                // Q is already quantized (FP8), need to convert FP8->FP4
                                // For now, use FP8 data directly (may need proper conversion)
                                auto Qtmp = Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][0];
                                // Use _B16x8 directly - safe copy
                                Q_fp4_packed.xy[0] = Qtmp.xy[0];
                                Q_fp4_packed.xy[1] = Qtmp.xy[1];
                            }
                            else if constexpr(std::is_same<scalar_t, _Float16>::value)
                            {
                                // Q is FP16, convert to FP4 using hardware intrinsic
                                auto Qtmp = Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][0];
                                // Extract FP16 values from _B16x8 (16 bytes = 8 FP16 values)
                                scalar_t* qptr = reinterpret_cast<scalar_t*>(&Qtmp);
                                // Convert all 8 FP16 values to FP4
                                using fp16x2_t = _Float16 __attribute__((ext_vector_type(2)));
                                // Convert 8 FP16 values to 8 bytes of FP4 (16 FP4 values)
                                // Each conversion produces 1 byte (2 FP4 values)
                                unsigned int fp4_0 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(
                                    0, fp16x2_t{qptr[0], qptr[1]}, 1.0f, 0);
                                unsigned int fp4_1 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(
                                    0, fp16x2_t{qptr[2], qptr[3]}, 1.0f, 0);
                                unsigned int fp4_2 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(
                                    0, fp16x2_t{qptr[4], qptr[5]}, 1.0f, 0);
                                unsigned int fp4_3 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f16(
                                    0, fp16x2_t{qptr[6], qptr[7]}, 1.0f, 0);

                                // Pack into _B16x8: each uint32_t contains 1 byte (2 FP4 values)
                                // _B16x4 is 8 bytes (4 * uint16_t), so we need to pack 4 bytes into
                                // each
                                uint8_t fp4_bytes[8];
                                fp4_bytes[0] = fp4_0 & 0xFF;
                                fp4_bytes[1] = fp4_1 & 0xFF;
                                fp4_bytes[2] = fp4_2 & 0xFF;
                                fp4_bytes[3] = fp4_3 & 0xFF;
                                // Replicate to fill 8 bytes
                                for(int i = 0; i < 4; i++)
                                {
                                    fp4_bytes[i + 4] = fp4_bytes[i];
                                }
                                // Copy to _B16x8 using memcpy for safety
                                __builtin_memcpy(
                                    &Q_fp4_packed.xy[0], &fp4_bytes[0], sizeof(_B16x4));
                                __builtin_memcpy(
                                    &Q_fp4_packed.xy[1], &fp4_bytes[4], sizeof(_B16x4));
                            }
                            else if constexpr(std::is_same<scalar_t, __hip_bfloat16>::value)
                            {
                                // Q is BF16, convert to FP4 using hardware intrinsic
                                // _B16x8 contains 8 BF16 values (16 bytes = 8 BF16)
                                auto Qtmp = Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][0];
                                // Extract all 8 BF16 values and convert to float first, then to FP4
                                scalar_t* qptr = reinterpret_cast<scalar_t*>(&Qtmp);
                                // Convert all 8 BF16 values to float
                                float qf[8];
                                for(int i = 0; i < 8; i++)
                                {
                                    qf[i] = __bfloat162float(qptr[i]);
                                }

                                // DEBUG: Write Q input values to buffer
                                if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                                   mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                                   qkhe_depth == 0 && token_depth == 0)
                                {
                                    for(int i = 0; i < 8; i++)
                                    {
                                        debug_buffer[17 + i] = qf[i];
                                    }
                                }

                                // Use F32->FP4 conversion: (old_vdst, float1, float2, scale,
                                // format) Takes 2 floats + scale, returns uint32_t containing
                                // int16x2_t The instruction returns int16x2_t, but builtin returns
                                // uint32_t CK extracts: bit_cast<int8x2_t>(c[0])[0] - first byte of
                                // first int16_t So we need to extract the low byte (bits 0-7) of
                                // the uint32_t Process 8 floats: 4 calls to get 4 bytes (2+2+2+2)
                                unsigned int fp4_0 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(
                                    0, qf[0], qf[1], 1.0f, 0);
                                unsigned int fp4_1 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(
                                    0, qf[2], qf[3], 1.0f, 0);
                                unsigned int fp4_2 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(
                                    0, qf[4], qf[5], 1.0f, 0);
                                unsigned int fp4_3 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(
                                    0, qf[6], qf[7], 1.0f, 0);

                                // Extract FP4 bytes: The builtin returns uint32_t containing
                                // int16x2_t The FP4 data is in the low byte (bits 0-7) - same as
                                // CK's bit_cast<int8x2_t>(c[0])[0] DEBUG: Write conversion results
                                // to buffer
                                if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                                   mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                                   qkhe_depth == 0 && token_depth == 0)
                                {
                                    // Write FP4 conversion uint32_t results (store as float using
                                    // bit_cast)
                                    union
                                    {
                                        unsigned int u;
                                        float f;
                                    } uf0, uf1, uf2, uf3;
                                    uf0.u            = fp4_0;
                                    uf1.u            = fp4_1;
                                    uf2.u            = fp4_2;
                                    uf3.u            = fp4_3;
                                    debug_buffer[25] = uf0.f;
                                    debug_buffer[26] = uf1.f;
                                    debug_buffer[27] = uf2.f;
                                    debug_buffer[28] = uf3.f;
                                }

                                // Pack into _B16x8 (16 bytes): each uint32_t contains 1 byte (2 FP4
                                // values) Extract low byte (bits 0-7) - this matches CK's
                                // extraction
                                uint8_t fp4_packed[16];
                                fp4_packed[0] = fp4_0 & 0xFF; // Low byte of first int16_t
                                fp4_packed[1] = fp4_1 & 0xFF;
                                fp4_packed[2] = fp4_2 & 0xFF;
                                fp4_packed[3] = fp4_3 & 0xFF;
                                // Replicate to fill 16 bytes (4 bytes repeated 4 times)
                                for(int i = 0; i < 4; i++)
                                {
                                    fp4_packed[i + 4]  = fp4_packed[i];
                                    fp4_packed[i + 8]  = fp4_packed[i];
                                    fp4_packed[i + 12] = fp4_packed[i];
                                }

                                // DEBUG: Write packed Q to buffer
                                if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                                   mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                                   qkhe_depth == 0 && token_depth == 0)
                                {
                                    for(int i = 0; i < 16; i++)
                                    {
                                        debug_buffer[29 + i] = static_cast<float>(fp4_packed[i]);
                                    }
                                }

                                // Copy to _B16x8 using memcpy for safety
                                __builtin_memcpy(
                                    &Q_fp4_packed.xy[0], &fp4_packed[0], sizeof(_B16x4));
                                __builtin_memcpy(
                                    &Q_fp4_packed.xy[1], &fp4_packed[8], sizeof(_B16x4));
                            }

                            // Call FP4 MFMA instruction using _B16x8 overload
                            // Use the full 16 bytes from both K and Q directly
#if defined(__gfx950__)
                            // DEBUG: Write d_out before MFMA to buffer
                            if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                               mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                               qkhe_depth == 0 && token_depth == 0)
                            {
                                floatx4 d_out_before = d_out[gqa_ratio_loop][mtp][token_depth];
                                debug_buffer[45]     = d_out_before[0];
                                debug_buffer[46]     = d_out_before[1];
                                debug_buffer[47]     = d_out_before[2];
                                debug_buffer[48]     = d_out_before[3];
                            }

                            d_out[gqa_ratio_loop][mtp][token_depth] = gcn_mfma16x16x128_fp4_instr(
                                Ktmp, // Use full _B16x8 (16 bytes) - wrapper handles padding to 32
                                      // bytes
                                Q_fp4_packed, // Use full _B16x8 (16 bytes) - wrapper handles
                                              // padding to 32 bytes
                                d_out[gqa_ratio_loop][mtp][token_depth]);

                            // DEBUG: Write d_out after MFMA to buffer
                            if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                               mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                               qkhe_depth == 0 && token_depth == 0)
                            {
                                floatx4 d_out_after = d_out[gqa_ratio_loop][mtp][token_depth];
                                debug_buffer[49]    = d_out_after[0];
                                debug_buffer[50]    = d_out_after[1];
                                debug_buffer[51]    = d_out_after[2];
                                debug_buffer[52]    = d_out_after[3];
                                // Mark if NaN detected
                                debug_buffer[53] =
                                    (__isnan(d_out_after[0]) || __isnan(d_out_after[1]) ||
                                     __isnan(d_out_after[2]) || __isnan(d_out_after[3]))
                                        ? 1.0f
                                        : 0.0f;
                            }
#else
                            static_assert(false, "FP4 MFMA requires gfx950+");
#endif
                        }
                        else
                        { // kv cache dtype fp8
                            // DEBUG: Write to debug buffer for FP8 comparison (first thread only,
                            // first iteration)
                            if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                               mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                               qkhe_depth == 0 && token_depth == 0)
                            {
                                // Write K cache bytes
                                auto Ktmp        = Klocal[head_loop][token_depth][qkhe_depth];
                                uint8_t* k_bytes = reinterpret_cast<uint8_t*>(&Ktmp);
                                for(int i = 0; i < 16; i++)
                                {
                                    debug_buffer[1 + i] = static_cast<float>(k_bytes[i]);
                                }
                                // Write Q input floats (if scalar_t is BF16)
                                if constexpr(std::is_same<scalar_t, __hip_bfloat16>::value)
                                {
                                    auto Qtmp =
                                        Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][0];
                                    scalar_t* qptr = reinterpret_cast<scalar_t*>(&Qtmp);
                                    for(int i = 0; i < 8; i++)
                                    {
                                        debug_buffer[17 + i] = __bfloat162float(qptr[i]);
                                    }
                                }
                                // Write d_out before MFMA
                                for(int i = 0; i < 4; i++)
                                {
                                    debug_buffer[45 + i] =
                                        d_out[gqa_ratio_loop][mtp][token_depth][i];
                                }
                            }

                            auto Ktmp       = Klocal[head_loop][token_depth][qkhe_depth];
                            _B8x16 Ktmp8x16 = *reinterpret_cast<_B8x16*>(&Ktmp);

                            for(int qkratio = 0; qkratio < 2; qkratio++)
                            {
                                _T8x8 Ktmp8x8, Qtmp8x8;
                                Ktmp8x8.b8x8 = Ktmp8x16.xy[qkratio];
                                if constexpr(std::is_same<scalar_t, uint8_t>::value) {
                                    Qtmp8x8.b8x8 = *reinterpret_cast<_B8x8*>(
                                        &Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][0]
                                             .xy[qkratio]);
                                }
                                else
                                {
                                    for(int i = 0; i < 2; i++)
                                    {
                                        scalar_t* qptr = reinterpret_cast<scalar_t*>(
                                            &Qlocal[gqa_ratio_loop][head_loop][mtp][qkhe_depth][qkratio]
                                                .xy[i]);
                                        Qtmp8x8.b16x4[i * 2] = __builtin_amdgcn_cvt_pk_fp8_f32(
                                            to_float<scalar_t>(qptr[0]),
                                            to_float<scalar_t>(qptr[1]),
                                            0,
                                            false);
                                        Qtmp8x8.b16x4[i * 2 + 1] = __builtin_amdgcn_cvt_pk_fp8_f32(
                                            to_float<scalar_t>(qptr[2]),
                                            to_float<scalar_t>(qptr[3]),
                                            0,
                                            false);
                                    }
                                }
                                d_out[gqa_ratio_loop][mtp][token_depth] =
                                    gcn_mfma16x16x32_instr<__hip_fp8_e4m3, 0, 0, 0>(
                                        Ktmp8x8.i64,
                                        Qtmp8x8.i64,
                                        d_out[gqa_ratio_loop][mtp][token_depth]);

                                // DEBUG: Write d_out after MFMA (first iteration only)
                                if(debug_buffer != nullptr && threadIdx.x == 0 && blockIdx.x == 0 &&
                                   mtp == 0 && gqa_ratio_loop == 0 && head_loop == 0 &&
                                   qkhe_depth == 0 && token_depth == 0 && qkratio == 0)
                                {
                                    for(int i = 0; i < 4; i++)
                                    {
                                        debug_buffer[49 + i] =
                                            d_out[gqa_ratio_loop][mtp][token_depth][i];
                                    }
                                    // Check for NaN
                                    bool has_nan = false;
                                    for(int i = 0; i < 4; i++)
                                    {
                                        if(__builtin_isnan(
                                               d_out[gqa_ratio_loop][mtp][token_depth][i]))
                                        {
                                            has_nan = true;
                                            break;
                                        }
                                    }
                                    debug_buffer[53] = has_nan ? 1.0f : 0.0f;
                                }
                            }
                        }
                    }
                }
                d_out[gqa_ratio_loop][mtp][token_depth] *= scale * q_scale;
                if constexpr(KV_DTYPE != vllm::Fp8KVCacheDataType::kAuto)
                {
                    if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerTensor)
                    {
                        d_out[gqa_ratio_loop][mtp][token_depth] *=
                            k_scale_ptr ? *k_scale_ptr : float(1.0);
                    }
                    else if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerHead)
                    {
                        const int klocal_token_idx =
                            TOKENS_PER_WARP * warpid + token_depth * 16 + lane16id;
                        const int kglobal_token_idx = partition_start_token_idx + klocal_token_idx;
                        const int k_scale_idx =
                            wg_start_kv_head_idx * num_blocks * BLOCK_SIZE + kglobal_token_idx;
                        d_out[gqa_ratio_loop][mtp][token_depth] *=
                            k_scale_ptr ? *(k_scale_ptr + k_scale_idx) : float(1.0);
                    }
                    else if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerToken)
                    {
                        // Per-token quantization: scale layout is [num_heads, total_tokens]
                        // where total_tokens = num_blocks * BLOCK_SIZE
                        // Scales are laid out block-by-block: [block0_token0, block0_token1, ...,
                        // block1_token0, ...]
                        const int klocal_token_idx =
                            TOKENS_PER_WARP * warpid + token_depth * 16 + lane16id;
                        const int kglobal_token_idx = partition_start_token_idx + klocal_token_idx;
                        const int logical_block_idx     = kglobal_token_idx / BLOCK_SIZE;
                        const int token_offset_in_block = kglobal_token_idx % BLOCK_SIZE;
                        const int total_tokens          = num_blocks * BLOCK_SIZE;
                        // Bounds: block_table_seq has max_num_blocks_per_seq entries; scale is [num_heads, total_tokens]
                        if(logical_block_idx < max_num_blocks_per_seq)
                        {
                            const int64_t physical_block_num =
                                static_cast<int64_t>(block_table_seq[logical_block_idx]);
                            const int scale_token_idx =
                                static_cast<int>(physical_block_num) * BLOCK_SIZE +
                                token_offset_in_block;
                            if(scale_token_idx >= 0 && scale_token_idx < total_tokens &&
                               k_scale_ptr)
                            {
                                const int k_scale_idx =
                                    wg_start_kv_head_idx * total_tokens + scale_token_idx;
                                d_out[gqa_ratio_loop][mtp][token_depth] *=
                                    *(k_scale_ptr + k_scale_idx);
                            }
                            else
                            {
                                d_out[gqa_ratio_loop][mtp][token_depth] *= float(1.0);
                            }
                        }
                        else
                        {
                            d_out[gqa_ratio_loop][mtp][token_depth] *= float(1.0);
                        }
                    }
                }
            }
        }
    }

    // apply alibi
    if constexpr(ALIBI_ENABLED)
    {
        for(int token_depth = 0; token_depth < TLOOP; token_depth++)
        {
            const int local_token_idx = qkout_token_idx + token_depth * 16;
            const int alibi_offset    = local_token_idx - context_len + 1;
            for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
            {
                for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
                {
                    for(int i = 0; i < 4; i++)
                    {
                        d_out[gqa_ratio_loop][mtp][token_depth][i] +=
                            alibi_slope[gqa_ratio_loop] * (alibi_offset + i);
                    }
                }
            }
        }
    }

    // ============================================================
    // SOFTMAX: enabled for intermediate verification (dump logits, compare with naive)
    // ============================================================
    // calculate qk_max and exp_sum per warp and write to shared memory
    // All in FP32: d_out (raw QK logits) is float; qk_max, exp_sum, partition_* are float
    float qk_max[GQA_RATIO_LOOP][MTP_PER_THREAD]  = {-FLT_MAX};
    float exp_sum[GQA_RATIO_LOOP][MTP_PER_THREAD] = {0.0f};

    for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
    {
        const int q_token_idx = warp_mtp_idx + mtp * MTP_PARALLEL_THREADS;
        const int token_valid_bound =
            context_len * (warp_mtp_idx + 1) - MTP + q_token_idx + 1;
        for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
        {
            for(int token_depth = 0; token_depth < TLOOP; token_depth++)
            {
                const int local_token_idx = qkout_token_idx + token_depth * 16;
                for(int i = 0; i < 4; i++)
                {
                    const float tmp = ((local_token_idx + i) < token_valid_bound)
                        ? d_out[gqa_ratio_loop][mtp][token_depth][i]
                        : -FLT_MAX;

                    qk_max[gqa_ratio_loop][mtp] = fmaxf(qk_max[gqa_ratio_loop][mtp], tmp);
                }
            }

            for(int mask = WARP_SIZE / 2; mask >= 16; mask /= 2)
            {
                qk_max[gqa_ratio_loop][mtp] = fmaxf(qk_max[gqa_ratio_loop][mtp],
                                                    __shfl_xor(qk_max[gqa_ratio_loop][mtp], mask));
            }

            for(int token_depth = 0; token_depth < TLOOP; token_depth++)
            {
                const int local_token_idx = qkout_token_idx + token_depth * 16;
                for(int i = 0; i < 4; i++)
                {
                    const float diff =
                        d_out[gqa_ratio_loop][mtp][token_depth][i] - qk_max[gqa_ratio_loop][mtp];
                    const float tmp = ((local_token_idx + i) < token_valid_bound)
                        ? __expf(diff)
                        : 0.0f;

                    d_out[gqa_ratio_loop][mtp][token_depth][i] = tmp;
                    exp_sum[gqa_ratio_loop][mtp] += tmp;
                }
            }

            for(int mask = WARP_SIZE / 2; mask >= 16; mask /= 2)
            {
                exp_sum[gqa_ratio_loop][mtp] += __shfl_xor(exp_sum[gqa_ratio_loop][mtp], mask);
            }
        }
    }
    __syncthreads(); // sync before writing to shared mem

    float* shared_mem = reinterpret_cast<float*>(shared_logits);
    if(laneid < 16)
    {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                if((lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP) < GQA_RATIO)
                {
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

    // calculate partition qk_max and exp_sum
    float inv_sum_scale[GQA_RATIO_LOOP][MTP_PER_THREAD]     = {0.0f};
    float partition_qk_max[GQA_RATIO_LOOP][MTP_PER_THREAD]  = {-FLT_MAX};
    float partition_exp_sum[GQA_RATIO_LOOP][MTP_PER_THREAD] = {0.0f};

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
    __syncthreads();
    // disable rtz conversion due to its impact on accuracy.
    constexpr bool LOGITS_RTZ_CONVERSION = false;

    // write logits to shared mem
    for(int token_depth = 0; token_depth < TLOOP; token_depth++)
    {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                d_out[gqa_ratio_loop][mtp][token_depth] *= inv_sum_scale[gqa_ratio_loop][mtp];
                // DEBUG: raw paged dump [S,H,P,slots]; conversion to compact view on PyTorch side.
                if(debug_softmax_buffer != nullptr &&
                   (lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP) < GQA_RATIO)
                {
                    const int head =
                        wg_start_head_idx + lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP;
                    const int64_t base = static_cast<int64_t>(seq_idx) * total_num_heads *
                                            max_num_partitions * debug_softmax_max_len +
                                        static_cast<int64_t>(head) * max_num_partitions *
                                            debug_softmax_max_len +
                                        static_cast<int64_t>(partition_idx) *
                                            debug_softmax_max_len;
                    for(int i = 0; i < 4; i++)
                    {
                        debug_softmax_buffer[base + threadIdx.x * (TLOOP * 4) + token_depth * 4 +
                                            i] = d_out[gqa_ratio_loop][mtp][token_depth][i];
                    }
                }
                // Store softmax logits for V matmul: FP4 keeps FP32 for precision; FP8 stores FP8; Auto stores bf16
                if constexpr(KV_DTYPE == vllm::Fp8KVCacheDataType::kAuto)
                {
                    if constexpr(LOGITS_RTZ_CONVERSION)
                    {
                        shared_logits[gqa_ratio_loop][0][mtp][warpid][token_depth][lane16id]
                                     [rowid] = from_floatx4_rtz<output_t>(
                                         d_out[gqa_ratio_loop][mtp][token_depth]);
                    }
                    else
                    {
                        shared_logits[gqa_ratio_loop][0][mtp][warpid][token_depth][lane16id]
                                     [rowid] = from_floatx4<output_t>(
                                         d_out[gqa_ratio_loop][mtp][token_depth]);
                    }
                }
                else if constexpr(KV_DTYPE == vllm::Fp8KVCacheDataType::kFp4)
                {
                    // FP4: store softmax in FP32 in same buffer (2 slots per floatx4); convert to FP4 only in V matmul
                    float* p0 =
                        reinterpret_cast<float*>(&shared_logits[gqa_ratio_loop][0][mtp][warpid]
                                                                 [token_depth][lane16id][rowid * 2]);
                    float* p1 =
                        reinterpret_cast<float*>(&shared_logits[gqa_ratio_loop][0][mtp][warpid]
                                                                 [token_depth][lane16id][rowid * 2 + 1]);
                    p0[0] = d_out[gqa_ratio_loop][mtp][token_depth][0];
                    p0[1] = d_out[gqa_ratio_loop][mtp][token_depth][1];
                    p1[0] = d_out[gqa_ratio_loop][mtp][token_depth][2];
                    p1[1] = d_out[gqa_ratio_loop][mtp][token_depth][3];
                }
                else
                {
                    // FP8 KV cache: store logits as FP8 in shared_logits
                    int rowid_8x8 = rowid / 2;
                    int offset    = rowid % 2;
                    _T8x8& logits_8x8 =
                        *reinterpret_cast<_T8x8*>(&shared_logits[gqa_ratio_loop][0][mtp][warpid]
                                                                [token_depth][lane16id][rowid_8x8]);
                    logits_8x8.b16x4[offset * 2] =
                        __builtin_amdgcn_cvt_pk_fp8_f32(d_out[gqa_ratio_loop][mtp][token_depth][0],
                                                        d_out[gqa_ratio_loop][mtp][token_depth][1],
                                                        0,
                                                        false);
                    logits_8x8.b16x4[offset * 2 + 1] =
                        __builtin_amdgcn_cvt_pk_fp8_f32(d_out[gqa_ratio_loop][mtp][token_depth][2],
                                                        d_out[gqa_ratio_loop][mtp][token_depth][3],
                                                        0,
                                                        false);
                }
            }
        }
    }

    if(threadIdx.x < GQA_RATIO_MTP_PARALLEL)
    {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            const int64_t write_query_idx = query_start_off + mtp * MTP_PARALLEL_THREADS;
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                const int qhead_idx = lane16id + gqa_ratio_loop * GQA_RATIO_PER_LOOP;
                const int64_t offset =
                    write_query_idx * static_cast<int64_t>(total_num_heads) *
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

    constexpr int ELEMS8_ELEMS4_RATIO  = 8 / 4;
    constexpr int ELEMS16_ELEMS8_RATIO = 16 / 8;

    _B16x4 outelems[GQA_RATIO_LOOP][MTP_PER_THREAD][VHELOOP];
    // Softmax V mfma
    // v layout: 16he across lanes x 16 tokens per lane
    for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
    {
        for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
        {
            for(int vhe_depth = 0; vhe_depth < VHELOOP; vhe_depth++)
            {
                floatx4 tmp_out = {0};
                for(int vtoken_depth = 0; vtoken_depth < VTLOOP; vtoken_depth++)
                {
                    if constexpr(KV_DTYPE == vllm::Fp8KVCacheDataType::kAuto)
                    {
                        for(int vfetch_depth = 0; vfetch_depth < VTLANELOOP; vfetch_depth++)
                        {
#if defined(__gfx950__)
                            _B16x8 tmp_in;
                            for(int i = 0; i < ELEMS8_ELEMS4_RATIO; i++)
                            {
                                const int offset = rowid * VTLANELOOP * ELEMS8_ELEMS4_RATIO +
                                                   vfetch_depth * ELEMS8_ELEMS4_RATIO + i;
                                const int offset1 = offset % ROWS_PER_WARP;
                                const int offset2 = offset / ROWS_PER_WARP;
                                tmp_in.xy[i] = shared_logits[gqa_ratio_loop][0][mtp][vtoken_depth]
                                                            [offset2][lane16id][offset1];
                            }
                            tmp_out = gcn_mfma16x16x32_instr<scalar_t, 0, 0, 0>(
                                Vlocal[vtoken_depth][vhe_depth][vfetch_depth], tmp_in, tmp_out);
#else
                            for(int i = 0; i < ELEMS8_ELEMS4_RATIO; i++)
                            {
                                const int offset = rowid * VTLANELOOP * ELEMS8_ELEMS4_RATIO +
                                                   vfetch_depth * ELEMS8_ELEMS4_RATIO + i;
                                const int offset1 = offset % ROWS_PER_WARP;
                                const int offset2 = offset / ROWS_PER_WARP;
                                // output format is 16 qheads across 16 lanes, 16 head elems spread
                                // across 4 rows
                                tmp_out = gcn_mfma16x16x16_instr<scalar_t, 0, 0, 0>(
                                    Vlocal[vtoken_depth][vhe_depth][vfetch_depth].xy[i],
                                    shared_logits[gqa_ratio_loop][0][mtp][vtoken_depth][offset2]
                                                 [lane16id][offset1],
                                    tmp_out);
                            }
#endif
                        }
                    }
                    else if constexpr(KV_DTYPE == vllm::Fp8KVCacheDataType::kFp4)
                    {
                        // FP4 V cache: use FP4 MFMA instruction
                        // Note: Logits are in float format from softmax
                        // The FP4 MFMA instruction may need logits converted to FP4 format
                        // For now, use a simplified approach - may need refinement
                        floatx4 tmp_out_depth = {0};
                        float v_scale         = 1.0;
                        if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerTensor)
                        {
                            v_scale = v_scale_ptr ? *v_scale_ptr : float(1.0);
                        }
                        else if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerHead)
                        {
                            const int vlocal_token_idx =
                                vtoken_depth * VTOKENS_PER_LANE * ROWS_PER_WARP +
                                rowid * VTOKENS_PER_LANE;
                            const int vglobal_token_idx =
                                partition_start_token_idx + vlocal_token_idx;
                            const int v_scale_idx =
                                wg_start_kv_head_idx * num_blocks * BLOCK_SIZE + vglobal_token_idx;
                            v_scale = v_scale_ptr ? *(v_scale_ptr + v_scale_idx) : float(1.0);
                        }
                        else if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerToken)
                        {
                            // Per-token: scale layout [num_heads, total_tokens] by physical block order (same as Q@K path)
                            const int vlocal_token_idx =
                                vtoken_depth * VTOKENS_PER_LANE * ROWS_PER_WARP +
                                rowid * VTOKENS_PER_LANE;
                            const int vglobal_token_idx =
                                partition_start_token_idx + vlocal_token_idx;
                            const int logical_block_idx     = vglobal_token_idx / BLOCK_SIZE;
                            const int token_offset_in_block = vglobal_token_idx % BLOCK_SIZE;
                            const int total_tokens          = num_blocks * BLOCK_SIZE;
                            if(logical_block_idx < max_num_blocks_per_seq && v_scale_ptr)
                            {
                                const int64_t physical_block_num =
                                    static_cast<int64_t>(block_table_seq[logical_block_idx]);
                                const int scale_token_idx =
                                    static_cast<int>(physical_block_num) * BLOCK_SIZE +
                                    token_offset_in_block;
                                if(scale_token_idx >= 0 && scale_token_idx < total_tokens)
                                {
                                    const int v_scale_idx =
                                        wg_start_kv_head_idx * total_tokens + scale_token_idx;
                                    v_scale = *(v_scale_ptr + v_scale_idx);
                                }
                            }
                        }

                        // V cache fp4: packed format (16 bytes = 32 FP4 values)
                        // Load 32 logits (8 x floatx4) from FP32 buffer; convert to 32 FP4 (16 bytes)
                        // Softmax kept in FP32 for precision (same as FP8 path); convert to FP4 only here
                        for(int vfetch_depth = 0; vfetch_depth < VTLANELOOP; vfetch_depth++)
                        {
                            _B16x8 Vtmp = Vlocal[vtoken_depth][vhe_depth][vfetch_depth];
                            // Vtmp is 16 bytes = 32 FP4 values (packed)

                            constexpr int LOGITS_ELEMS_FP4 = 8; // 8 floatx4 = 32 FP4 = 16 bytes
                            constexpr int LOGITS_ROWS     = 4;
                            uint8_t logits_fp4_bytes[16];
                            for(int i = 0; i < LOGITS_ELEMS_FP4; i++)
                            {
                                const int offset  = rowid * VTLANELOOP * LOGITS_ELEMS_FP4 +
                                                    vfetch_depth * LOGITS_ELEMS_FP4 + i;
                                const int offset1 = offset % LOGITS_ROWS;
                                const int offset2 = offset / LOGITS_ROWS;
                                // Load from FP32 stored in shared_logits (2 slots per floatx4)
                                const float* p0 = reinterpret_cast<const float*>(
                                    &shared_logits[gqa_ratio_loop][0][mtp][vtoken_depth][offset2]
                                                  [lane16id][offset1 * 2]);
                                const float* p1 = reinterpret_cast<const float*>(
                                    &shared_logits[gqa_ratio_loop][0][mtp][vtoken_depth][offset2]
                                                  [lane16id][offset1 * 2 + 1]);
                                float logits_f[4];
                                logits_f[0] = p0[0];
                                logits_f[1] = p0[1];
                                logits_f[2] = p1[0];
                                logits_f[3] = p1[1];
                                unsigned int fp4_0 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(
                                    0, logits_f[0], logits_f[1], 1.0f, 0);
                                unsigned int fp4_1 = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(
                                    0, logits_f[2], logits_f[3], 1.0f, 0);
                                logits_fp4_bytes[i * 2]     = fp4_0 & 0xFF;
                                logits_fp4_bytes[i * 2 + 1] = fp4_1 & 0xFF;
                            }

                            _B16x8 logits_fp4_packed;
                            __builtin_memcpy(
                                &logits_fp4_packed.xy[0], &logits_fp4_bytes[0], sizeof(_B16x4));
                            __builtin_memcpy(
                                &logits_fp4_packed.xy[1], &logits_fp4_bytes[8], sizeof(_B16x4));

#if defined(__gfx950__)
                            // MFMA 16x16x128: result += A * B. We want logits @ V, so A = logits, B = V
                            tmp_out_depth = gcn_mfma16x16x128_fp4_instr(
                                logits_fp4_packed, Vtmp, tmp_out_depth);
#else
                            static_assert(false, "FP4 MFMA requires gfx950+");
#endif
                        }

                        tmp_out += tmp_out_depth * v_scale;
                    }
                    else
                    {
                        // KV cache fp8
                        floatx4 tmp_out_depth = {0};
                        float v_scale = 1.0;
                        if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerTensor)
                        {
                            v_scale = v_scale_ptr ? *v_scale_ptr : float(1.0);
                        }
                        else if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerHead)
                        {
                            const int vlocal_token_idx =
                                vtoken_depth * VTOKENS_PER_LANE * ROWS_PER_WARP +
                                rowid * VTOKENS_PER_LANE;
                            // Safe to use an int32_t here assuming we are working with < 2 billion
                            // tokens
                            const int vglobal_token_idx =
                                partition_start_token_idx + vlocal_token_idx;
                            const int v_scale_idx =
                                wg_start_kv_head_idx * num_blocks * BLOCK_SIZE + vglobal_token_idx;
                            v_scale = v_scale_ptr ? *(v_scale_ptr + v_scale_idx) : float(1.0);
                        }
                        else if constexpr(QUANT_METHOD == vllm::Fp8QuantMethod::kPerToken)
                        {
                            // Per-token quantization: scale layout is [num_heads, total_tokens]
                            // where total_tokens = num_blocks * BLOCK_SIZE (across all sequences)
                            const int vlocal_token_idx =
                                vtoken_depth * VTOKENS_PER_LANE * ROWS_PER_WARP +
                                rowid * VTOKENS_PER_LANE;
                            const int vglobal_token_idx =
                                partition_start_token_idx + vlocal_token_idx;
                            // Per-token quantization: scale layout is [num_heads, total_tokens]
                            const int logical_block_idx     = vglobal_token_idx / BLOCK_SIZE;
                            const int token_offset_in_block = vglobal_token_idx % BLOCK_SIZE;
                            const int seq_start_block_idx   = seq_idx * max_num_blocks_per_seq;
                            const int scale_token_idx =
                                (seq_start_block_idx + logical_block_idx) * BLOCK_SIZE +
                                token_offset_in_block;
                            const int total_tokens = num_blocks * BLOCK_SIZE;
                            const int v_scale_idx =
                                wg_start_kv_head_idx * total_tokens + scale_token_idx;
                            v_scale = v_scale_ptr ? *(v_scale_ptr + v_scale_idx) : float(1.0);
                        }

                        // KV cache fp8
                        for(int vfetch_depth = 0; vfetch_depth < VTLANELOOP; vfetch_depth++)
                        {
                            _B16x8 Vtmp = Vlocal[vtoken_depth][vhe_depth][vfetch_depth];
                            // reinterpret V format as 16 elements of 8bits
                            _B8x16 Vtmp8x16 = *reinterpret_cast<_B8x16*>(&Vtmp);
                            for(int j = 0; j < ELEMS16_ELEMS8_RATIO; j++)
                            {
                                _B8x8 Vtmp8x8 = Vtmp8x16.xy[j];
                                for(int i = 0; i < ELEMS8_ELEMS4_RATIO / 2; i++)
                                {
                                    const int offset =
                                        rowid * ELEMS16_ELEMS8_RATIO * ELEMS8_ELEMS4_RATIO +
                                        j * ELEMS8_ELEMS4_RATIO + i;
                                    const int offset1 = (offset % ROWS_PER_WARP) / 2;
                                    const int offset2 = offset / ROWS_PER_WARP;
                                    // output format is 16 qheads across 16 lanes, 16 head elems
                                    // spread across 4 rows
                                    tmp_out_depth = gcn_mfma16x16x32_instr<__hip_fp8_e4m3, 0, 0, 0>(
                                        reinterpret_cast<_T8x8*>(&Vtmp8x8)->i64,
                                        reinterpret_cast<_T8x8*>(
                                            &shared_logits[gqa_ratio_loop][0][mtp][vtoken_depth]
                                                          [offset2][lane16id][offset1])
                                            ->i64,
                                        tmp_out_depth);
                                }
                            }
                        }

                        tmp_out += tmp_out_depth * v_scale;
                    }
                }

                // apply post Softmax V mfma v_scale
                outelems[gqa_ratio_loop][mtp][vhe_depth] = from_floatx4<output_t>(tmp_out);
            }
        }
    }

    __syncthreads();

    // store Softmax-V mfma output to shared mem
    for(int vhe_depth = 0; vhe_depth < VHELOOP; vhe_depth++)
    {
        // lane16 id head dimension; rowid head element dimension
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                shared_logits[gqa_ratio_loop][0][mtp][warpid][vhe_depth][lane16id][rowid] =
                    outelems[gqa_ratio_loop][mtp][vhe_depth];
            }
        }
    }

    __syncthreads();

    // write to tmp_out with coalesced writes after reading from shared mem
    if(warpid == 0)
    {
        for(int mtp = 0; mtp < MTP_PER_THREAD; mtp++)
        {
            for(int gqa_ratio_loop = 0; gqa_ratio_loop < GQA_RATIO_LOOP; gqa_ratio_loop++)
            {
                for(int head_loop = 0; head_loop < HEAD_LOOP; head_loop++)
                {
                    _B16x8 vout[GQA_RATIO4];
                    // each lane writes out 16Bytes of tmp_out along head elem dimension
                    const int head_elem_idx = lane16id * 8 + head_loop * HEAD_SIZE_PER_LOOP;
                    if(head_elem_idx < HEAD_SIZE)
                    {
                        for(int h = 0; h < GQA_RATIO4; h++)
                        {
                            const int local_head_idx = 4 * h + rowid;
                            const int offset1        = (head_elem_idx / 16) % 4;
                            const int offset2        = head_elem_idx / 16 / NWARPS;
                            const int offset3        = (head_elem_idx / 4) % 4;
                            for(int i = 0; i < 2; i++)
                            {
                                vout[h].xy[i] = shared_logits[gqa_ratio_loop][0][mtp][offset1]
                                                             [offset2][local_head_idx][offset3 + i];
                            }
                        }

                        const int64_t hsz_maxp_mult =
                            static_cast<int64_t>(HEAD_SIZE * max_num_partitions);

                        output_t* out_ptr = out +
                                            (query_start_off + mtp * MTP_PARALLEL_THREADS) *
                                                total_num_heads * hsz_maxp_mult +
                                            partition_idx * HEAD_SIZE;
                        for(int h = 0; h < GQA_RATIO4; h++)
                        {
                            const int local_head_idx = 4 * h + rowid;
                            if(local_head_idx < GQA_RATIO_MTP_PARALLEL)
                            {
                                const int64_t out_head_idx =
                                    static_cast<int64_t>(wg_start_head_idx + local_head_idx +
                                                         gqa_ratio_loop * GQA_RATIO_PER_LOOP);
                                output_t* out_ptr2    = out_ptr + out_head_idx * hsz_maxp_mult;
                                output_t* out_ptr3    = out_ptr2 + head_elem_idx;
                                _B16x8* out_ptr_B16x8 = reinterpret_cast<_B16x8*>(out_ptr3);
                                *out_ptr_B16x8        = vout[h];
                            }
                        }
                    }
                }
            }
        }
    }
}

// Grid: (num_heads, num_seqs, mtp).
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE,
          int NPAR_LOOPS>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_ll4mi_reduce_kernel(
    OUTT* __restrict__ out,                      // [num_seqs*mtp, num_heads, head_size]
    const float* __restrict__ exp_sums,          // [num_seqs*mtp, num_heads,
                                                 // max_num_partitions]
    const float* __restrict__ max_logits,        // [num_seqs*mtp, num_heads,
                                                 // max_num_partitions]
    const scalar_t* __restrict__ tmp_out,        // [num_seqs*mtp, num_heads,
                                                 // max_num_partitions, head_size]
    const int* __restrict__ context_lens,        // [num_seqs]
    const int* __restrict__ query_start_loc_ptr, // [num_seqs]
    const int max_num_partitions,
    const float* __restrict__ fp8_out_scale_ptr)
{
    const auto MTP     = gridDim.z;
    const auto seq_idx = blockIdx.y;
    // NOTE queries with sequence len > 1 are prefills and taken care by another
    // kernel.
    if(query_start_loc_ptr != nullptr &&
       (query_start_loc_ptr[seq_idx + 1] - query_start_loc_ptr[seq_idx] != 1))
    {
        return;
    }

    const int context_len = context_lens[seq_idx];
    const int64_t query_start_off =
        static_cast<int64_t>(query_start_loc_ptr ? query_start_loc_ptr[seq_idx] : seq_idx * MTP);
    _paged_attention_ll4mi_reduce_kernel<scalar_t,
                                         OUTT,
                                         HEAD_SIZE,
                                         NUM_THREADS,
                                         PARTITION_SIZE,
                                         NPAR_LOOPS>(query_start_off,
                                                     context_len,
                                                     out,
                                                     exp_sums,
                                                     max_logits,
                                                     tmp_out,
                                                     max_num_partitions,
                                                     fp8_out_scale_ptr);
}
#else
// clang-format off
template <typename scalar_t, typename output_t, typename cache_t,
          vllm::Fp8KVCacheDataType KV_DTYPE, int BLOCK_SIZE,
          int HEAD_SIZE, int NUM_THREADS, bool ALIBI_ENABLED,
          int GQA_RATIO, int MTP=1, vllm::Fp8QuantMethod QUANT_METHOD=vllm::Fp8QuantMethod::kPerTensor, bool V_SHUFFLE=false>
__global__
__launch_bounds__(NUM_THREADS) void paged_attention_ll4mi_QKV_mfma16_kernel(
    const scalar_t* __restrict__ q,         // [num_seqs*mtp, num_heads, head_size]
    const cache_t* __restrict__ k_cache,    // [num_blocks, num_kv_heads, head_size/x, block_size, x]
    const cache_t* __restrict__ v_cache,    // [num_blocks, num_kv_heads, head_size, block_size]
    const float scale,
    const int* __restrict__ block_tables,    // [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ context_lens,    // [num_seqs]
    const int* __restrict__ query_start_loc_ptr,  // [num_seqs]
    const int max_num_blocks_per_seq,
    const float* __restrict__ alibi_slopes,  // [num_heads]
    const int q_stride,
    const int kv_block_stride,
    const int kv_head_stride,
    float* __restrict__ exp_sums,             // [num_seqs, num_heads, max_num_partitions]
    float* __restrict__ max_logits,           // [num_seqs, num_heads, max_num_partitions]
    output_t* __restrict__ out,               // [num_seqs, num_heads, max_num_partitions, head_size]
    const float* q_scale_ptr,
    const float* k_scale_ptr, const float* v_scale_ptr,
    float* __restrict__ debug_buffer,       // Debug buffer: [debug_size] - can be nullptr
    scalar_t* __restrict__ debug_q_buffer,  // Debug Q buffer: same size as Q data processed - can be nullptr
    cache_t* __restrict__ debug_k_buffer,   // Debug K buffer: same size as K data processed - can be nullptr
    cache_t* __restrict__ debug_v_buffer,   // Debug V buffer: same size as V cache - can be nullptr
    float* __restrict__ debug_softmax_buffer,
    const int debug_softmax_max_len) {
  UNREACHABLE_CODE
}

// Grid: (num_heads, num_seqs).
template <typename scalar_t, typename OUTT, int HEAD_SIZE, int NUM_THREADS,
          int PARTITION_SIZE, int NPAR_LOOPS>
__global__
__launch_bounds__(NUM_THREADS) void paged_attention_ll4mi_reduce_kernel(
    OUTT* __restrict__ out,                // [num_seqs, num_heads, head_size]
    const float* __restrict__ exp_sums,    // [num_seqs, num_heads, max_num_partitions]
    const float* __restrict__ max_logits,  // [num_seqs, num_heads, max_num_partitions]
    const scalar_t* __restrict__ tmp_out,  // [num_seqs, num_heads, max_num_partitions, head_size]
    const int* __restrict__ context_lens,  // [num_seqs]
    const int* __restrict__ query_start_loc_ptr,  // [num_seqs]
    const int max_num_partitions, const float* __restrict__ fp8_out_scale_ptr) {
  UNREACHABLE_CODE
}
#endif
