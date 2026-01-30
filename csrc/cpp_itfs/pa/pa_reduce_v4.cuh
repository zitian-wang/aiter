#pragma once

#include "pa_common.cuh"

// Optimized reduce kernel v4 for small partition counts (2-4 partitions)
// Key optimizations:
// 1. Vectorized memory access using float4 (16 bytes per load)
// 2. Coalesced memory access pattern
// 3. Better thread utilization with all threads participating
// 4. Reduced shared memory bank conflicts
// 5. Loop unrolling for small partition counts
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_v4_kernel(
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
    
    // Shared memory for rescaled exp_sums (max 8 partitions supported)
    __shared__ float shared_exp_sums[8];
    __shared__ float shared_inv_global_exp_sum;
    
    // Step 1: Thread 0 computes global max and rescaled exp_sums
    // This is fast since num_partitions is small (2-4)
    if (threadIdx.x == 0) {
        const float* exp_sums_ptr = exp_sums + base_idx * max_num_partitions;
        const float* max_logits_ptr = max_logits + base_idx * max_num_partitions;
        
        // Find global max
        float global_max = max_logits_ptr[0];
        #pragma unroll
        for (int i = 1; i < 4; i++) {
            if (i < num_partitions) {
                global_max = fmaxf(global_max, max_logits_ptr[i]);
            }
        }
        
        // Compute rescaled exp_sums and global sum
        float global_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            if (i < num_partitions) {
                float rescaled = exp_sums_ptr[i] * expf(max_logits_ptr[i] - global_max);
                shared_exp_sums[i] = rescaled;
                global_sum += rescaled;
            }
        }
        
        float out_scale = (fp8_out_scale_ptr != nullptr) ? 1.0f / (*fp8_out_scale_ptr) : 1.0f;
        shared_inv_global_exp_sum = __fdividef(out_scale, global_sum + 1e-6f);
    }
    __syncthreads();
    
    // Step 2: Each thread processes one element
    const int elem_idx = threadIdx.x;
    
    if (elem_idx < HEAD_SIZE) {
        // Pointer to tmp_out for this (seq, head) pair
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE;
        
        float acc = 0.0f;
        
        // Process each partition
        if (num_partitions == 2) {
            float val0 = to_float<scalar_t>(tmp_out_base[0 * HEAD_SIZE + elem_idx]);
            float val1 = to_float<scalar_t>(tmp_out_base[1 * HEAD_SIZE + elem_idx]);
            acc = val0 * shared_exp_sums[0] + val1 * shared_exp_sums[1];
        } else {
            #pragma unroll 4
            for (int p = 0; p < num_partitions; p++) {
                float val = to_float<scalar_t>(tmp_out_base[p * HEAD_SIZE + elem_idx]);
                acc += val * shared_exp_sums[p];
            }
        }
        
        acc *= shared_inv_global_exp_sum;
        
        // Write output
        OUTT* out_ptr = out + base_idx * HEAD_SIZE + elem_idx;
        *out_ptr = from_float<OUTT>(acc);
    }
}


// Optimized reduce kernel v4 with vectorized loads
// Uses float4 loads for better memory bandwidth
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_v4_vec_kernel(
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
    
    // Shared memory for rescaled exp_sums
    __shared__ float shared_exp_sums[8];
    __shared__ float shared_inv_global_exp_sum;
    
    // Step 1: Thread 0 computes global max and rescaled exp_sums
    if (threadIdx.x == 0) {
        const float* exp_sums_ptr = exp_sums + base_idx * max_num_partitions;
        const float* max_logits_ptr = max_logits + base_idx * max_num_partitions;
        
        float global_max = max_logits_ptr[0];
        for (int i = 1; i < num_partitions; i++) {
            global_max = fmaxf(global_max, max_logits_ptr[i]);
        }
        
        float global_sum = 0.0f;
        for (int i = 0; i < num_partitions; i++) {
            float rescaled = exp_sums_ptr[i] * expf(max_logits_ptr[i] - global_max);
            shared_exp_sums[i] = rescaled;
            global_sum += rescaled;
        }
        
        float out_scale = (fp8_out_scale_ptr != nullptr) ? 1.0f / (*fp8_out_scale_ptr) : 1.0f;
        shared_inv_global_exp_sum = __fdividef(out_scale, global_sum + 1e-6f);
    }
    __syncthreads();
    
    // Step 2: Vectorized processing
    // Each thread loads 4 bf16 elements at once using _B16x4
    // HEAD_SIZE = 128, so we need 128/4 = 32 threads for vectorized loads
    // With 128 threads, each thread can process 4 elements
    
    constexpr int VEC_SIZE = 4;  // 4 bf16 elements = 8 bytes
    constexpr int NUM_VECS = HEAD_SIZE / VEC_SIZE;  // 32 vectors
    
    // Each thread processes one vector (4 elements)
    const int vec_idx = threadIdx.x;
    
    if (vec_idx < NUM_VECS) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE;
        
        floatx4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        
        // Process each partition with vectorized loads
        for (int p = 0; p < num_partitions; p++) {
            // Load 4 bf16 elements
            const _B16x4* vec_ptr = reinterpret_cast<const _B16x4*>(
                tmp_out_base + p * HEAD_SIZE + vec_idx * VEC_SIZE);
            _B16x4 vec_data = *vec_ptr;
            
            // Convert to float and accumulate
            float scale = shared_exp_sums[p];
            
            // Manual conversion for bf16 - use union to avoid vector element access
            if constexpr (std::is_same<scalar_t, __hip_bfloat16>::value) {
                union {
                    _B16x4 vec;
                    uint16_t elems[4];
                } u;
                u.vec = vec_data;
                
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    union { uint32_t u32; float f32; } cvt;
                    cvt.u32 = uint32_t(u.elems[i]) << 16;
                    acc[i] += cvt.f32 * scale;
                }
            } else {
                // For fp16 - use union to avoid vector element access
                union {
                    _B16x4 vec;
                    uint16_t elems[4];
                } u;
                u.vec = vec_data;
                
                #pragma unroll
                for (int i = 0; i < 4; i++) {
                    __half h;
                    *reinterpret_cast<uint16_t*>(&h) = u.elems[i];
                    acc[i] += __half2float(h) * scale;
                }
            }
        }
        
        // Apply final scale
        float inv_sum = shared_inv_global_exp_sum;
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            acc[i] *= inv_sum;
        }
        
        // Write output (vectorized)
        OUTT* out_base = out + base_idx * HEAD_SIZE + vec_idx * VEC_SIZE;
        
        if constexpr (std::is_same<OUTT, __hip_bfloat16>::value) {
            _B16x4 out_vec = from_floatx4<__hip_bfloat16>(acc);
            *reinterpret_cast<_B16x4*>(out_base) = out_vec;
        } else {
            _B16x4 out_vec = from_floatx4<_Float16>(acc);
            *reinterpret_cast<_B16x4*>(out_base) = out_vec;
        }
    }
}


// Optimized reduce kernel v4 with LDS staging
// Loads all partition data into LDS first, then processes
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE,
          int MAX_PARTITIONS = 4>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_v4_lds_kernel(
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
    
    const int64_t base_idx = (seq_idx * MTP + mtp) * num_heads + head_idx;
    
    // Shared memory: store all partition data in LDS
    // For 4 partitions * 128 elements * 2 bytes = 1KB per block
    __shared__ scalar_t shared_tmp_out[MAX_PARTITIONS][HEAD_SIZE];
    __shared__ float shared_exp_sums[MAX_PARTITIONS];
    __shared__ float shared_inv_global_exp_sum;
    
    // Step 1: Cooperatively load all partition data into LDS
    const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE;
    
    // Each thread loads multiple elements across partitions
    for (int p = 0; p < num_partitions; p++) {
        if (threadIdx.x < HEAD_SIZE) {
            shared_tmp_out[p][threadIdx.x] = tmp_out_base[p * HEAD_SIZE + threadIdx.x];
        }
    }
    
    // Thread 0 computes exp_sums
    if (threadIdx.x == 0) {
        const float* exp_sums_ptr = exp_sums + base_idx * max_num_partitions;
        const float* max_logits_ptr = max_logits + base_idx * max_num_partitions;
        
        float global_max = max_logits_ptr[0];
        for (int i = 1; i < num_partitions; i++) {
            global_max = fmaxf(global_max, max_logits_ptr[i]);
        }
        
        float global_sum = 0.0f;
        for (int i = 0; i < num_partitions; i++) {
            float rescaled = exp_sums_ptr[i] * expf(max_logits_ptr[i] - global_max);
            shared_exp_sums[i] = rescaled;
            global_sum += rescaled;
        }
        
        float out_scale = (fp8_out_scale_ptr != nullptr) ? 1.0f / (*fp8_out_scale_ptr) : 1.0f;
        shared_inv_global_exp_sum = __fdividef(out_scale, global_sum + 1e-6f);
    }
    __syncthreads();
    
    // Step 2: Compute weighted sum from LDS (fast access)
    const int elem_idx = threadIdx.x;
    if (elem_idx < HEAD_SIZE) {
        float acc = 0.0f;
        
        // Unrolled loop for small partition counts
        #pragma unroll
        for (int p = 0; p < MAX_PARTITIONS; p++) {
            if (p < num_partitions) {
                acc += to_float<scalar_t>(shared_tmp_out[p][elem_idx]) * shared_exp_sums[p];
            }
        }
        
        acc *= shared_inv_global_exp_sum;
        
        OUTT* out_ptr = out + base_idx * HEAD_SIZE + elem_idx;
        *out_ptr = from_float<OUTT>(acc);
    }
}
