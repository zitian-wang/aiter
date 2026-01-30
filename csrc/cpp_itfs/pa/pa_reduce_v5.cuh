#pragma once

#include "pa_common.cuh"

// Highly optimized reduce kernel for exactly 2 partitions
// This is the most common case for context lengths 257-512
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_2part_kernel(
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
    
    // Base index for this (seq, head) pair
    const int64_t base_idx = (seq_idx * MTP + mtp) * num_heads + head_idx;
    
    // Shared memory for the two exp_sums and scale
    __shared__ float shared_scale0;
    __shared__ float shared_scale1;
    
    // Thread 0 computes the scales
    if (threadIdx.x == 0) {
        const float* exp_sums_ptr = exp_sums + base_idx * max_num_partitions;
        const float* max_logits_ptr = max_logits + base_idx * max_num_partitions;
        
        float max0 = max_logits_ptr[0];
        float max1 = max_logits_ptr[1];
        float global_max = fmaxf(max0, max1);
        
        float exp0 = exp_sums_ptr[0] * expf(max0 - global_max);
        float exp1 = exp_sums_ptr[1] * expf(max1 - global_max);
        float global_sum = exp0 + exp1;
        
        float out_scale = (fp8_out_scale_ptr != nullptr) ? 1.0f / (*fp8_out_scale_ptr) : 1.0f;
        float inv_sum = __fdividef(out_scale, global_sum + 1e-6f);
        
        shared_scale0 = exp0 * inv_sum;
        shared_scale1 = exp1 * inv_sum;
    }
    __syncthreads();
    
    // Each thread processes one element
    const int elem_idx = threadIdx.x;
    if (elem_idx < HEAD_SIZE) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE;
        
        // Load both partition values
        float val0 = to_float<scalar_t>(tmp_out_base[0 * HEAD_SIZE + elem_idx]);
        float val1 = to_float<scalar_t>(tmp_out_base[1 * HEAD_SIZE + elem_idx]);
        
        // Compute weighted sum
        float result = val0 * shared_scale0 + val1 * shared_scale1;
        
        // Write output
        OUTT* out_ptr = out + base_idx * HEAD_SIZE + elem_idx;
        *out_ptr = from_float<OUTT>(result);
    }
}


// Optimized reduce kernel for 2 partitions with vectorized loads
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_2part_vec_kernel(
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
    
    const int64_t base_idx = (seq_idx * MTP + mtp) * num_heads + head_idx;
    
    __shared__ float shared_scale0;
    __shared__ float shared_scale1;
    
    if (threadIdx.x == 0) {
        const float* exp_sums_ptr = exp_sums + base_idx * max_num_partitions;
        const float* max_logits_ptr = max_logits + base_idx * max_num_partitions;
        
        float max0 = max_logits_ptr[0];
        float max1 = max_logits_ptr[1];
        float global_max = fmaxf(max0, max1);
        
        float exp0 = exp_sums_ptr[0] * expf(max0 - global_max);
        float exp1 = exp_sums_ptr[1] * expf(max1 - global_max);
        float global_sum = exp0 + exp1;
        
        float out_scale = (fp8_out_scale_ptr != nullptr) ? 1.0f / (*fp8_out_scale_ptr) : 1.0f;
        float inv_sum = __fdividef(out_scale, global_sum + 1e-6f);
        
        shared_scale0 = exp0 * inv_sum;
        shared_scale1 = exp1 * inv_sum;
    }
    __syncthreads();
    
    // Vectorized processing - each thread handles 4 elements
    constexpr int VEC_SIZE = 4;
    constexpr int NUM_VECS = HEAD_SIZE / VEC_SIZE;  // 32 vectors for HEAD_SIZE=128
    
    const int vec_idx = threadIdx.x;
    if (vec_idx < NUM_VECS) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE;
        
        // Load 4 elements from each partition
        const _B16x4* vec_ptr0 = reinterpret_cast<const _B16x4*>(
            tmp_out_base + 0 * HEAD_SIZE + vec_idx * VEC_SIZE);
        const _B16x4* vec_ptr1 = reinterpret_cast<const _B16x4*>(
            tmp_out_base + 1 * HEAD_SIZE + vec_idx * VEC_SIZE);
        
        _B16x4 vec0 = *vec_ptr0;
        _B16x4 vec1 = *vec_ptr1;
        
        float scale0 = shared_scale0;
        float scale1 = shared_scale1;
        
        floatx4 result;
        
        // Convert and compute weighted sum
        if constexpr (std::is_same<scalar_t, __hip_bfloat16>::value) {
            union { _B16x4 vec; uint16_t elems[4]; } u0, u1;
            u0.vec = vec0;
            u1.vec = vec1;
            
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                union { uint32_t u32; float f32; } cvt0, cvt1;
                cvt0.u32 = uint32_t(u0.elems[i]) << 16;
                cvt1.u32 = uint32_t(u1.elems[i]) << 16;
                result[i] = cvt0.f32 * scale0 + cvt1.f32 * scale1;
            }
        } else {
            union { _B16x4 vec; uint16_t elems[4]; } u0, u1;
            u0.vec = vec0;
            u1.vec = vec1;
            
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                __half h0, h1;
                *reinterpret_cast<uint16_t*>(&h0) = u0.elems[i];
                *reinterpret_cast<uint16_t*>(&h1) = u1.elems[i];
                result[i] = __half2float(h0) * scale0 + __half2float(h1) * scale1;
            }
        }
        
        // Write output
        OUTT* out_base = out + base_idx * HEAD_SIZE + vec_idx * VEC_SIZE;
        if constexpr (std::is_same<OUTT, __hip_bfloat16>::value) {
            *reinterpret_cast<_B16x4*>(out_base) = from_floatx4<__hip_bfloat16>(result);
        } else {
            *reinterpret_cast<_B16x4*>(out_base) = from_floatx4<_Float16>(result);
        }
    }
}


// Generic optimized reduce kernel for small partition counts (2-8)
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_v5_kernel(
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
    
    // Shared memory for scales
    __shared__ float shared_scales[8];
    
    // Thread 0 computes all scales
    if (threadIdx.x == 0) {
        const float* exp_sums_ptr = exp_sums + base_idx * max_num_partitions;
        const float* max_logits_ptr = max_logits + base_idx * max_num_partitions;
        
        // Find global max
        float global_max = max_logits_ptr[0];
        for (int i = 1; i < num_partitions; i++) {
            global_max = fmaxf(global_max, max_logits_ptr[i]);
        }
        
        // Compute rescaled exp_sums and global sum
        float global_sum = 0.0f;
        for (int i = 0; i < num_partitions; i++) {
            float rescaled = exp_sums_ptr[i] * expf(max_logits_ptr[i] - global_max);
            shared_scales[i] = rescaled;
            global_sum += rescaled;
        }
        
        // Normalize scales
        float out_scale = (fp8_out_scale_ptr != nullptr) ? 1.0f / (*fp8_out_scale_ptr) : 1.0f;
        float inv_sum = __fdividef(out_scale, global_sum + 1e-6f);
        for (int i = 0; i < num_partitions; i++) {
            shared_scales[i] *= inv_sum;
        }
    }
    __syncthreads();
    
    // Each thread processes one element
    const int elem_idx = threadIdx.x;
    if (elem_idx < HEAD_SIZE) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE + elem_idx;
        
        float acc = 0.0f;
        
        // Unrolled loop for common cases
        if (num_partitions == 2) {
            acc = to_float<scalar_t>(tmp_out_base[0 * HEAD_SIZE]) * shared_scales[0] +
                  to_float<scalar_t>(tmp_out_base[1 * HEAD_SIZE]) * shared_scales[1];
        } else if (num_partitions == 3) {
            acc = to_float<scalar_t>(tmp_out_base[0 * HEAD_SIZE]) * shared_scales[0] +
                  to_float<scalar_t>(tmp_out_base[1 * HEAD_SIZE]) * shared_scales[1] +
                  to_float<scalar_t>(tmp_out_base[2 * HEAD_SIZE]) * shared_scales[2];
        } else if (num_partitions == 4) {
            acc = to_float<scalar_t>(tmp_out_base[0 * HEAD_SIZE]) * shared_scales[0] +
                  to_float<scalar_t>(tmp_out_base[1 * HEAD_SIZE]) * shared_scales[1] +
                  to_float<scalar_t>(tmp_out_base[2 * HEAD_SIZE]) * shared_scales[2] +
                  to_float<scalar_t>(tmp_out_base[3 * HEAD_SIZE]) * shared_scales[3];
        } else {
            for (int p = 0; p < num_partitions; p++) {
                acc += to_float<scalar_t>(tmp_out_base[p * HEAD_SIZE]) * shared_scales[p];
            }
        }
        
        OUTT* out_ptr = out + base_idx * HEAD_SIZE + elem_idx;
        *out_ptr = from_float<OUTT>(acc);
    }
}
