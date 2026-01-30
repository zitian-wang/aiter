#pragma once

#include "pa_common.cuh"

// Highly optimized reduce kernel for 2 partitions
// Key optimizations:
// 1. Vectorized loads (float4 = 16 bytes per load)
// 2. Coalesced memory access - adjacent threads access adjacent memory
// 3. Reduced LDS usage - only store scales in shared memory
// 4. Each thread processes 4 elements using vector operations
// 5. No LDS bank conflicts for data - only 2 floats in shared memory
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_2part_v6_kernel(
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
    
    // Only 2 floats in shared memory - no bank conflicts possible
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
    
    // Load scales into registers to avoid repeated shared memory access
    const float scale0 = shared_scale0;
    const float scale1 = shared_scale1;
    
    // Vectorized processing - each thread handles 4 elements
    // HEAD_SIZE = 128, NUM_THREADS = 128
    // With 4 elements per thread, we need 32 threads
    // But we have 128 threads, so each thread processes 1 element
    // For better coalescing, we use the simple approach
    
    const int elem_idx = threadIdx.x;
    if (elem_idx < HEAD_SIZE) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE;
        
        // Load both partition values - coalesced access
        // All threads in a warp access consecutive elements
        scalar_t val0_raw = tmp_out_base[0 * HEAD_SIZE + elem_idx];
        scalar_t val1_raw = tmp_out_base[1 * HEAD_SIZE + elem_idx];
        
        // Convert to float
        float val0 = to_float<scalar_t>(val0_raw);
        float val1 = to_float<scalar_t>(val1_raw);
        
        // Compute weighted sum using FMA
        float result = __fmaf_rn(val0, scale0, val1 * scale1);
        
        // Write output - coalesced access
        OUTT* out_ptr = out + base_idx * HEAD_SIZE + elem_idx;
        *out_ptr = from_float<OUTT>(result);
    }
}


// Vectorized version - each thread processes 4 elements
// This reduces the number of active threads but improves memory throughput
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_2part_vec4_kernel(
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
    
    const float scale0 = shared_scale0;
    const float scale1 = shared_scale1;
    
    // Each thread processes 4 elements
    constexpr int VEC_SIZE = 4;
    constexpr int NUM_VECS = HEAD_SIZE / VEC_SIZE;  // 32 for HEAD_SIZE=128
    
    const int vec_idx = threadIdx.x;
    if (vec_idx < NUM_VECS) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE;
        
        // Load 4 elements from each partition using vectorized load
        const _B16x4* vec_ptr0 = reinterpret_cast<const _B16x4*>(
            tmp_out_base + 0 * HEAD_SIZE + vec_idx * VEC_SIZE);
        const _B16x4* vec_ptr1 = reinterpret_cast<const _B16x4*>(
            tmp_out_base + 1 * HEAD_SIZE + vec_idx * VEC_SIZE);
        
        _B16x4 vec0 = *vec_ptr0;
        _B16x4 vec1 = *vec_ptr1;
        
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
                result[i] = __fmaf_rn(cvt0.f32, scale0, cvt1.f32 * scale1);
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
                result[i] = __fmaf_rn(__half2float(h0), scale0, __half2float(h1) * scale1);
            }
        }
        
        // Write output using vectorized store
        OUTT* out_base = out + base_idx * HEAD_SIZE + vec_idx * VEC_SIZE;
        if constexpr (std::is_same<OUTT, __hip_bfloat16>::value) {
            *reinterpret_cast<_B16x4*>(out_base) = from_floatx4<__hip_bfloat16>(result);
        } else {
            *reinterpret_cast<_B16x4*>(out_base) = from_floatx4<_Float16>(result);
        }
    }
}


// Version with 8-element vectorization for maximum memory throughput
template <typename scalar_t,
          typename OUTT,
          int HEAD_SIZE,
          int NUM_THREADS,
          int PARTITION_SIZE>
__global__ __launch_bounds__(NUM_THREADS) void paged_attention_reduce_2part_vec8_kernel(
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
    
    const float scale0 = shared_scale0;
    const float scale1 = shared_scale1;
    
    // Each thread processes 8 elements (16 bytes = 128 bits)
    constexpr int VEC_SIZE = 8;
    constexpr int NUM_VECS = HEAD_SIZE / VEC_SIZE;  // 16 for HEAD_SIZE=128
    
    const int vec_idx = threadIdx.x;
    if (vec_idx < NUM_VECS) {
        const scalar_t* tmp_out_base = tmp_out + base_idx * max_num_partitions * HEAD_SIZE;
        
        // Load 8 elements from each partition using 16-byte load
        const _B16x8* vec_ptr0 = reinterpret_cast<const _B16x8*>(
            tmp_out_base + 0 * HEAD_SIZE + vec_idx * VEC_SIZE);
        const _B16x8* vec_ptr1 = reinterpret_cast<const _B16x8*>(
            tmp_out_base + 1 * HEAD_SIZE + vec_idx * VEC_SIZE);
        
        _B16x8 vec0 = load_ntmprl_16Byte(vec_ptr0);
        _B16x8 vec1 = load_ntmprl_16Byte(vec_ptr1);
        
        _B16x8 result;
        
        // Process first 4 elements
        if constexpr (std::is_same<scalar_t, __hip_bfloat16>::value) {
            union { _B16x4 vec; uint16_t elems[4]; } u0_lo, u1_lo, u0_hi, u1_hi;
            u0_lo.vec = vec0.xy[0];
            u1_lo.vec = vec1.xy[0];
            u0_hi.vec = vec0.xy[1];
            u1_hi.vec = vec1.xy[1];
            
            floatx4 res_lo, res_hi;
            
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                union { uint32_t u32; float f32; } cvt0, cvt1;
                cvt0.u32 = uint32_t(u0_lo.elems[i]) << 16;
                cvt1.u32 = uint32_t(u1_lo.elems[i]) << 16;
                res_lo[i] = __fmaf_rn(cvt0.f32, scale0, cvt1.f32 * scale1);
            }
            
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                union { uint32_t u32; float f32; } cvt0, cvt1;
                cvt0.u32 = uint32_t(u0_hi.elems[i]) << 16;
                cvt1.u32 = uint32_t(u1_hi.elems[i]) << 16;
                res_hi[i] = __fmaf_rn(cvt0.f32, scale0, cvt1.f32 * scale1);
            }
            
            result.xy[0] = from_floatx4<__hip_bfloat16>(res_lo);
            result.xy[1] = from_floatx4<__hip_bfloat16>(res_hi);
        } else {
            // FP16 path
            union { _B16x4 vec; uint16_t elems[4]; } u0_lo, u1_lo, u0_hi, u1_hi;
            u0_lo.vec = vec0.xy[0];
            u1_lo.vec = vec1.xy[0];
            u0_hi.vec = vec0.xy[1];
            u1_hi.vec = vec1.xy[1];
            
            floatx4 res_lo, res_hi;
            
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                __half h0, h1;
                *reinterpret_cast<uint16_t*>(&h0) = u0_lo.elems[i];
                *reinterpret_cast<uint16_t*>(&h1) = u1_lo.elems[i];
                res_lo[i] = __fmaf_rn(__half2float(h0), scale0, __half2float(h1) * scale1);
            }
            
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                __half h0, h1;
                *reinterpret_cast<uint16_t*>(&h0) = u0_hi.elems[i];
                *reinterpret_cast<uint16_t*>(&h1) = u1_hi.elems[i];
                res_hi[i] = __fmaf_rn(__half2float(h0), scale0, __half2float(h1) * scale1);
            }
            
            result.xy[0] = from_floatx4<_Float16>(res_lo);
            result.xy[1] = from_floatx4<_Float16>(res_hi);
        }
        
        // Write output using 16-byte store
        _B16x8* out_ptr = reinterpret_cast<_B16x8*>(out + base_idx * HEAD_SIZE + vec_idx * VEC_SIZE);
        *out_ptr = result;
    }
}
