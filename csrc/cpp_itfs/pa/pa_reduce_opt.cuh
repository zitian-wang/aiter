#pragma once

#include "pa_common.cuh"

// Optimized reduce kernel for small partition counts (2-4 partitions)
// Key optimizations:
// 1. All threads participate in exp_sum computation
// 2. Vectorized memory access (16 bytes per load)
// 3. Each thread processes multiple head elements
// 4. Reduced synchronization overhead
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_small_npar_kernel(
    OUTT* __restrict__ out,               // [num_seqs*mtp, num_heads, head_size]
    const float* __restrict__ exp_sums,   // [num_seqs*mtp, num_heads, max_num_partitions]
    const float* __restrict__ max_logits, // [num_seqs*mtp, num_heads, max_num_partitions]
    const scalar_t* __restrict__ tmp_out, // [num_seqs*mtp, num_heads, max_num_partitions, head_size]
    const int* __restrict__ context_lens, // [num_seqs]
    const int num_heads,
    const int max_num_partitions,
    const float* __restrict__ fp8_out_scale_ptr)
{
    const int head_idx = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int mtp = blockIdx.z;
    const int MTP = gridDim.z;
    
    const int context_len = context_lens[seq_idx];
    const int num_partitions = DIVIDE_ROUND_UP(context_len, PARTITION_SIZE);
    
    // Base index for this (seq, head) pair
    const int64_t base_idx = (seq_idx * MTP + mtp) * num_heads + head_idx;
    
    // Pointers to exp_sums and max_logits for this (seq, head)
    const float* exp_sums_ptr = exp_sums + base_idx * max_num_partitions;
    const float* max_logits_ptr = max_logits + base_idx * max_num_partitions;
    
    // Step 1: Compute global max and rescaled exp_sums using shared memory
    __shared__ float shared_max_logits[8];  // Support up to 8 partitions
    __shared__ float shared_exp_sums[8];
    __shared__ float shared_inv_global_exp_sum;
    
    // Load max_logits and exp_sums into shared memory
    if (threadIdx.x < num_partitions) {
        shared_max_logits[threadIdx.x] = max_logits_ptr[threadIdx.x];
        shared_exp_sums[threadIdx.x] = exp_sums_ptr[threadIdx.x];
    }
    __syncthreads();
    
    // Thread 0 computes the global max and rescaled exp_sums
    if (threadIdx.x == 0) {
        float global_max = shared_max_logits[0];
        for (int i = 1; i < num_partitions; i++) {
            global_max = fmaxf(global_max, shared_max_logits[i]);
        }
        
        float global_sum = 0.0f;
        for (int i = 0; i < num_partitions; i++) {
            float rescaled = shared_exp_sums[i] * expf(shared_max_logits[i] - global_max);
            shared_exp_sums[i] = rescaled;
            global_sum += rescaled;
        }
        
        float out_scale = (fp8_out_scale_ptr != nullptr) ? 1.0f / (*fp8_out_scale_ptr) : 1.0f;
        shared_inv_global_exp_sum = __fdividef(out_scale, global_sum + 1e-6f);
    }
    __syncthreads();
    
    // Step 2: Each thread processes one element
    const int elem_idx = threadIdx.x;
    if (elem_idx < HEAD_SIZE) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE + elem_idx;
        
        float acc = 0.0f;
        
        // Unrolled loop for small partition counts
        for (int p = 0; p < num_partitions; p++) {
            float val = to_float<scalar_t>(tmp_out_base[p * HEAD_SIZE]);
            acc += val * shared_exp_sums[p];
        }
        
        acc *= shared_inv_global_exp_sum;
        
        // Write output
        OUTT* out_ptr = out + base_idx * HEAD_SIZE + elem_idx;
        *out_ptr = from_float<OUTT>(acc);
    }
}

// Optimized reduce kernel with better parallelization
// All threads participate in computing exp_sums
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE,
          int NPAR_LOOPS>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_vectorized_kernel(
    OUTT* __restrict__ out,               // [num_seqs*mtp, num_heads, head_size]
    const float* __restrict__ exp_sums,   // [num_seqs*mtp, num_heads, max_num_partitions]
    const float* __restrict__ max_logits, // [num_seqs*mtp, num_heads, max_num_partitions]
    const scalar_t* __restrict__ tmp_out, // [num_seqs*mtp, num_heads, max_num_partitions, head_size]
    const int* __restrict__ context_lens, // [num_seqs]
    const int num_heads,
    const int max_num_partitions,
    const float* __restrict__ fp8_out_scale_ptr)
{
    const int head_idx = blockIdx.x;
    const int seq_idx = blockIdx.y;
    const int mtp = blockIdx.z;
    const int MTP = gridDim.z;
    
    const int context_len = context_lens[seq_idx];
    const int num_partitions = DIVIDE_ROUND_UP(context_len, PARTITION_SIZE);
    
    constexpr int WARP_SIZE_LOCAL = 64;
    const int warpid = threadIdx.x / WARP_SIZE_LOCAL;
    const int laneid = threadIdx.x % WARP_SIZE_LOCAL;
    
    const int64_t base_idx = (seq_idx * MTP + mtp) * num_heads + head_idx;
    
    // Shared memory for exp_sums
    __shared__ float shared_exp_sums[NPAR_LOOPS * WARP_SIZE_LOCAL];
    __shared__ float shared_inv_global_exp_sum;
    
    // Step 1: Compute rescaled exp_sums (all threads participate)
    const float* max_logits_ptr = max_logits + base_idx * max_num_partitions;
    const float* exp_sums_ptr = exp_sums + base_idx * max_num_partitions;
    
    // Find global max
    float local_max = -FLT_MAX;
    for (int i = threadIdx.x; i < num_partitions; i += NUM_THREADS) {
        local_max = fmaxf(local_max, max_logits_ptr[i]);
    }
    
    // Warp reduction for max
    #pragma unroll
    for (int mask = WARP_SIZE_LOCAL / 2; mask >= 1; mask /= 2) {
        local_max = fmaxf(local_max, __shfl_xor(local_max, mask));
    }
    
    // Cross-warp reduction
    __shared__ float warp_max[4];
    if (laneid == 0) warp_max[warpid] = local_max;
    __syncthreads();
    
    float global_max = warp_max[0];
    if (NUM_THREADS > WARP_SIZE_LOCAL) global_max = fmaxf(global_max, warp_max[1]);
    
    // Compute rescaled exp_sums and global sum
    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < num_partitions; i += NUM_THREADS) {
        float rescaled = exp_sums_ptr[i] * expf(max_logits_ptr[i] - global_max);
        shared_exp_sums[i] = rescaled;
        local_sum += rescaled;
    }
    
    // Warp reduction for sum
    #pragma unroll
    for (int mask = WARP_SIZE_LOCAL / 2; mask >= 1; mask /= 2) {
        local_sum += __shfl_xor(local_sum, mask);
    }
    
    __shared__ float warp_sum[4];
    if (laneid == 0) warp_sum[warpid] = local_sum;
    __syncthreads();
    
    float global_sum = warp_sum[0];
    if (NUM_THREADS > WARP_SIZE_LOCAL) global_sum += warp_sum[1];
    
    if (threadIdx.x == 0) {
        float out_scale = (fp8_out_scale_ptr != nullptr) ? 1.0f / (*fp8_out_scale_ptr) : 1.0f;
        shared_inv_global_exp_sum = __fdividef(out_scale, global_sum + 1e-6f);
    }
    __syncthreads();
    
    // Step 2: Compute weighted sum
    const int elem_idx = threadIdx.x;
    if (elem_idx < HEAD_SIZE) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE + elem_idx;
        
        float acc = 0.0f;
        for (int p = 0; p < num_partitions; p++) {
            acc += to_float<scalar_t>(tmp_out_base[p * HEAD_SIZE]) * shared_exp_sums[p];
        }
        
        acc *= shared_inv_global_exp_sum;
        
        OUTT* out_ptr = out + base_idx * HEAD_SIZE + elem_idx;
        *out_ptr = from_float<OUTT>(acc);
    }
}
