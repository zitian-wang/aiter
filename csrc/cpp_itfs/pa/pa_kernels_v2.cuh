#pragma once

#include "pa_common.cuh"

// Optimized reduce kernel with vectorized memory access and better work distribution
// Key optimizations:
// 1. Vectorized 16-byte loads/stores for better memory bandwidth
// 2. Each thread processes multiple elements (4 elements per thread)
// 3. Better parallelization of exp_sum computation
// 4. Reduced shared memory bank conflicts
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE,
          int NPAR_LOOPS>
__inline__ __device__ void _paged_attention_ll4mi_reduce_kernel_v2(
    const int64_t query_loc,
    int context_len,
    OUTT* __restrict__ out,               // [num_seqs*mtp, num_heads, head_size]
    const float* __restrict__ exp_sums,   // [num_seqs*mtp, num_heads, max_num_partitions]
    const float* __restrict__ max_logits, // [num_seqs*mtp, num_heads, max_num_partitions]
    const scalar_t* __restrict__ tmp_out, // [num_seqs*mtp, num_heads, max_num_partitions, head_size]
    const int max_num_partitions,
    const float* __restrict__ fp8_out_scale_ptr)
{
    const int num_heads = gridDim.x;
    const int head_idx  = blockIdx.x;
    const int seq_idx   = blockIdx.y;
    const auto MTP      = gridDim.z;
    const auto mtp      = blockIdx.z;

    const int num_partitions = DIVIDE_ROUND_UP(context_len, PARTITION_SIZE);
    constexpr int WARP_SIZE_LOCAL = 64;
    constexpr int NUM_WARPS = NUM_THREADS / WARP_SIZE_LOCAL;
    const int warpid = threadIdx.x / WARP_SIZE_LOCAL;
    const int laneid = threadIdx.x % WARP_SIZE_LOCAL;

    // Optimization: Use vectorized types for 4 elements at a time
    constexpr int ELEMS_PER_THREAD = 4;
    constexpr int THREADS_FOR_HEAD = HEAD_SIZE / ELEMS_PER_THREAD;  // 32 threads for HEAD_SIZE=128
    
    __shared__ float shared_global_exp_sum;
    __shared__ float shared_exp_sums[NPAR_LOOPS * WARP_SIZE_LOCAL];

    // All threads participate in computing exp_sums for better parallelism
    const int64_t base_idx = (seq_idx * MTP + mtp) * num_heads + head_idx;
    const float* max_logits_ptr = max_logits + base_idx * max_num_partitions;
    const float* exp_sums_ptr = exp_sums + base_idx * max_num_partitions;

    // First, find the global max_logit using all threads
    float local_max = -FLT_MAX;
    for (int i = threadIdx.x; i < num_partitions; i += NUM_THREADS) {
        local_max = fmaxf(local_max, max_logits_ptr[i]);
    }
    
    // Warp-level reduction for max
    #pragma unroll
    for (int mask = WARP_SIZE_LOCAL / 2; mask >= 1; mask /= 2) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, mask));
    }
    
    // Cross-warp reduction using shared memory
    __shared__ float warp_max[NUM_WARPS];
    if (laneid == 0) {
        warp_max[warpid] = local_max;
    }
    __syncthreads();
    
    float global_max = warp_max[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; w++) {
        global_max = fmaxf(global_max, warp_max[w]);
    }

    // Compute rescaled exp_sums
    float local_exp_sum = 0.0f;
    for (int i = threadIdx.x; i < num_partitions; i += NUM_THREADS) {
        float rescaled = exp_sums_ptr[i] * expf(max_logits_ptr[i] - global_max);
        shared_exp_sums[i] = rescaled;
        local_exp_sum += rescaled;
    }
    
    // Warp-level reduction for sum
    #pragma unroll
    for (int mask = WARP_SIZE_LOCAL / 2; mask >= 1; mask /= 2) {
        local_exp_sum += __shfl_xor(local_exp_sum, mask);
    }
    
    // Cross-warp reduction
    __shared__ float warp_sum[NUM_WARPS];
    if (laneid == 0) {
        warp_sum[warpid] = local_exp_sum;
    }
    __syncthreads();
    
    float global_exp_sum = warp_sum[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; w++) {
        global_exp_sum += warp_sum[w];
    }
    
    if (threadIdx.x == 0) {
        shared_global_exp_sum = global_exp_sum;
    }
    __syncthreads();

    // Now each thread processes ELEMS_PER_THREAD elements
    const int elem_start = (threadIdx.x % THREADS_FOR_HEAD) * ELEMS_PER_THREAD;
    
    if (elem_start < HEAD_SIZE) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE + elem_start;
        
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        
        // Process all partitions
        for (int p = 0; p < num_partitions; p++) {
            const scalar_t* src = tmp_out_base + p * HEAD_SIZE;
            float scale = shared_exp_sums[p];
            
            // Load 4 elements (vectorized if possible)
            float4 vals;
            if constexpr (sizeof(scalar_t) == 2) {
                // BF16/FP16: load as 2x uint32
                const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
                uint32_t v0 = src32[0];
                uint32_t v1 = src32[1];
                vals.x = to_float<scalar_t>(reinterpret_cast<scalar_t*>(&v0)[0]);
                vals.y = to_float<scalar_t>(reinterpret_cast<scalar_t*>(&v0)[1]);
                vals.z = to_float<scalar_t>(reinterpret_cast<scalar_t*>(&v1)[0]);
                vals.w = to_float<scalar_t>(reinterpret_cast<scalar_t*>(&v1)[1]);
            } else {
                vals.x = to_float<scalar_t>(src[0]);
                vals.y = to_float<scalar_t>(src[1]);
                vals.z = to_float<scalar_t>(src[2]);
                vals.w = to_float<scalar_t>(src[3]);
            }
            
            acc.x += vals.x * scale;
            acc.y += vals.y * scale;
            acc.z += vals.z * scale;
            acc.w += vals.w * scale;
        }
        
        // Apply final scaling
        const float inv_global_exp_sum = __fdividef(1.0f, shared_global_exp_sum + 1e-6f);
        const float out_scale = (fp8_out_scale_ptr != nullptr) ? 1.0f / (*fp8_out_scale_ptr) : 1.0f;
        const float final_scale = inv_global_exp_sum * out_scale;
        
        acc.x *= final_scale;
        acc.y *= final_scale;
        acc.z *= final_scale;
        acc.w *= final_scale;
        
        // Write output (vectorized)
        OUTT* out_ptr = out + base_idx * HEAD_SIZE + elem_start;
        out_ptr[0] = from_float<OUTT>(acc.x);
        out_ptr[1] = from_float<OUTT>(acc.y);
        out_ptr[2] = from_float<OUTT>(acc.z);
        out_ptr[3] = from_float<OUTT>(acc.w);
    }
}

// Specialized kernel for single partition - just copy with no reduction needed
template <typename scalar_t, typename OUTT, int HEAD_SIZE, int NUM_THREADS>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_single_partition_copy_kernel(
    OUTT* __restrict__ out,              // [num_seqs*mtp, num_heads, head_size]
    const scalar_t* __restrict__ tmp_out, // [num_seqs*mtp, num_heads, 1, head_size]
    const int num_heads,
    const int max_num_partitions)
{
    const int head_idx = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int mtp = blockIdx.z;
    const int MTP = gridDim.z;
    
    const int64_t base_idx = (seq_idx * MTP + mtp) * num_heads + head_idx;
    
    // Each thread copies multiple elements using vectorized access
    constexpr int ELEMS_PER_THREAD = 8;  // 16 bytes for BF16
    const int elem_start = threadIdx.x * ELEMS_PER_THREAD;
    
    if (elem_start < HEAD_SIZE) {
        const scalar_t* src = tmp_out + base_idx * max_num_partitions * HEAD_SIZE + elem_start;
        OUTT* dst = out + base_idx * HEAD_SIZE + elem_start;
        
        // Vectorized copy using 16-byte loads/stores
        if constexpr (sizeof(scalar_t) == 2 && sizeof(OUTT) == 2) {
            const uint4* src128 = reinterpret_cast<const uint4*>(src);
            uint4* dst128 = reinterpret_cast<uint4*>(dst);
            *dst128 = *src128;
        } else {
            #pragma unroll
            for (int i = 0; i < ELEMS_PER_THREAD; i++) {
                dst[i] = static_cast<OUTT>(src[i]);
            }
        }
    }
}
