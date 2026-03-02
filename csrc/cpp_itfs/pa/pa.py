import ctypes
import math

from jinja2 import Template

from csrc.cpp_itfs.utils import AITER_CORE_DIR, compile_template_op

MD_NAME = "pa"

with open(f"{AITER_CORE_DIR}/csrc/cpp_itfs/pa/pa.cpp.jinja", "r") as f:
    src_template = Template(f.read())


def compile(
    gqa_ratio: int,
    head_size: int,
    npar_loops: int,
    dtype: str,
    kv_dtype: str,
    fp8_kv_dtype: str,
    out_dtype: str,
    block_size: int,
    alibi_enabled: str,
    mtp: int = 1,
    quant_method: str = "vllm::Fp8QuantMethod::kPerTensor",
    v_shuffle: bool = False,
    folder: str = None,
):
    return compile_template_op(
        src_template,
        MD_NAME,
        [
            f"{AITER_CORE_DIR}/csrc/cpp_itfs/utils.h",
            f"{AITER_CORE_DIR}/csrc/cpp_itfs/pa/pa.cuh",
            f"{AITER_CORE_DIR}/csrc/cpp_itfs/pa/pa_common.cuh",
            f"{AITER_CORE_DIR}/csrc/cpp_itfs/pa/pa_kernels.cuh",
            f"{AITER_CORE_DIR}/csrc/include",
            f"{AITER_CORE_DIR}/csrc/include/ck_tile",
        ],
        gqa_ratio=gqa_ratio,
        head_size=head_size,
        npar_loops=npar_loops,
        dtype=dtype,
        kv_dtype=kv_dtype,
        fp8_kv_dtype=fp8_kv_dtype,
        out_dtype=out_dtype,
        block_size=block_size,
        alibi_enabled=alibi_enabled,
        mtp=mtp,
        quant_method=quant_method,
        v_shuffle=v_shuffle,
        folder=folder,
    )


def paged_attention_rocm(
    out,
    exp_sums,
    max_logits,
    tmp_out,
    query,
    key_cache,
    value_cache,
    num_kv_heads,
    scale,
    block_tables,
    context_lens,
    block_size,
    max_context_len,
    alibi_slopes,
    kv_cache_dtype,
    key_scale=None,
    value_scale=None,
    fp8_out_scale=None,
    partition_size=256,
    mtp=1,
    query_scale=None,
    debug_buffer=None,
    debug_q_buffer=None,
    debug_k_buffer=None,
    debug_v_buffer=None,
    debug_softmax_buffer=None,
):
    import torch

    from csrc.cpp_itfs.torch_utils import torch_to_c_types

    dtype_map = {
        torch.bfloat16: "__hip_bfloat16",
        torch.float16: "_Float16",
        torch.float8_e4m3fnuz: "uint8_t",
        torch.float8_e4m3fn: "uint8_t",
    }
    # FP4 is packed format (2 values per byte), stored as uint8_t
    # Check if key_cache is FP4 (float4_e2m1fn_x2 or uint8 with fp4 format)
    if hasattr(torch, 'float4_e2m1fn_x2'):
        dtype_map[torch.float4_e2m1fn_x2] = "uint8_t"
    # Also handle uint8_t as potential FP4 format
    if torch.uint8 not in dtype_map:
        dtype_map[torch.uint8] = "uint8_t"

    warpSize = torch.cuda.get_device_properties(out.device).warp_size

    dtype = dtype_map[query.dtype]
    # For FP4, kv_cache_dtype should be "fp4" and key_cache.dtype should be uint8 or float4_e2m1fn_x2
    kv_dtype = dtype_map.get(key_cache.dtype, "uint8_t")  # Default to uint8_t for FP4
    out_dtype = dtype_map[out.dtype]

    num_seqs = block_tables.size(0)
    num_heads = query.size(1)
    head_size = query.size(2)
    q_stride = query.stride(0)
    max_num_blocks_per_seq = block_tables.size(1)
    kv_block_stride = key_cache.stride(0)
    kv_head_stride = key_cache.stride(1)
    gqa_ratio = int(num_heads / num_kv_heads)
    max_num_partitions = int(math.ceil(max_context_len / partition_size))
    npar_loops = int(math.ceil(max_num_partitions / warpSize))
    v_shuffle = value_cache.dim() == 5

    quant_method = "vllm::Fp8QuantMethod::kPerTensor"
    if key_scale is not None:
        # Determine quantization method based on scale tensor shape:
        # Per-tensor: [1] or scalar
        # Per-head: [num_heads, num_blocks, block_size] or flat equivalent
        # Per-token: [num_heads, num_blocks * block_size] (2D tensor)
        if key_scale.numel() == 1:
            quant_method = "vllm::Fp8QuantMethod::kPerTensor"
        elif key_scale.numel() == (key_cache.size(0) * block_size * num_kv_heads):
            # Both per-head and per-token have the same numel
            # Distinguish by shape: per-token is 2D [num_heads, total_tokens]
            # while per-head could be 3D [num_heads, num_blocks, block_size] or flat
            if len(key_scale.shape) == 2 and key_scale.shape[0] == num_kv_heads:
                # 2D shape [num_heads, total_tokens] indicates per-token
                quant_method = "vllm::Fp8QuantMethod::kPerToken"
            else:
                # Otherwise assume per-head
                quant_method = "vllm::Fp8QuantMethod::kPerHead"

    func = compile(
        gqa_ratio,
        head_size,
        npar_loops,
        dtype,
        kv_dtype,
        kv_cache_dtype,
        out_dtype,
        block_size,
        "true" if alibi_slopes is not None else "false",
        mtp,
        quant_method,
        v_shuffle,
    )

    alibi_slopes_ptr = (
        ctypes.cast(alibi_slopes.data_ptr(), ctypes.POINTER(ctypes.c_float))
        if alibi_slopes is not None
        else ctypes.POINTER(ctypes.c_int)()
    )

    context_lens_ptr = ctypes.cast(
        context_lens.data_ptr(), ctypes.POINTER(ctypes.c_int)
    )
    block_tables_ptr = ctypes.cast(
        block_tables.data_ptr(), ctypes.POINTER(ctypes.c_int)
    )

    fp8_out_scale_ptr = (
        ctypes.cast(fp8_out_scale.data_ptr(), ctypes.POINTER(ctypes.c_float))
        if fp8_out_scale
        else ctypes.POINTER(ctypes.c_int)()
    )

    (
        out_ptr,
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        exp_sums_ptr,
        max_logits_ptr,
        tmp_out_ptr,
        scale,
        num_seqs,
        num_kv_heads,
        num_heads,
        max_num_blocks_per_seq,
        max_context_len,
        q_stride,
        kv_block_stride,
        kv_head_stride,
        stream,
    ) = torch_to_c_types(
        out,
        query,
        key_cache,
        value_cache,
        exp_sums,
        max_logits,
        tmp_out,
        scale,
        num_seqs,
        num_kv_heads,
        num_heads,
        max_num_blocks_per_seq,
        max_context_len,
        q_stride,
        kv_block_stride,
        kv_head_stride,
        torch.cuda.current_stream(query.device),
    )
    q_scale_ptr = (
        ctypes.cast(query_scale.data_ptr(), ctypes.POINTER(ctypes.c_float))
        if query_scale is not None
        else ctypes.POINTER(ctypes.c_int)()
    )
    k_scale_ptr = (
        ctypes.cast(key_scale.data_ptr(), ctypes.POINTER(ctypes.c_float))
        if key_scale is not None
        else ctypes.POINTER(ctypes.c_int)()
    )
    v_scale_ptr = (
        ctypes.cast(value_scale.data_ptr(), ctypes.POINTER(ctypes.c_float))
        if value_scale is not None
        else ctypes.POINTER(ctypes.c_int)()
    )

    debug_buffer_ptr = (
        ctypes.cast(debug_buffer.data_ptr(), ctypes.POINTER(ctypes.c_float))
        if debug_buffer is not None
        else ctypes.POINTER(ctypes.c_float)()
    )

    debug_q_buffer_ptr = (
        ctypes.cast(debug_q_buffer.data_ptr(), ctypes.c_void_p)
        if debug_q_buffer is not None
        else ctypes.c_void_p(0)
    )

    debug_k_buffer_ptr = (
        ctypes.cast(debug_k_buffer.data_ptr(), ctypes.c_void_p)
        if debug_k_buffer is not None
        else ctypes.c_void_p(0)
    )

    debug_v_buffer_ptr = (
        ctypes.cast(debug_v_buffer.data_ptr(), ctypes.c_void_p)
        if debug_v_buffer is not None
        else ctypes.c_void_p(0)
    )

    # Raw all-logits dump: [num_seqs, num_heads, max_num_partitions, 2048]; pass last dim (2048).
    # Legacy 3D [num_seqs, num_heads, max_seq_len] used max_context_len; 4D uses shape[-1].
    debug_softmax_max_len = (
        int(debug_softmax_buffer.shape[-1])
        if debug_softmax_buffer is not None
        else 0
    )
    debug_softmax_buffer_ptr = (
        ctypes.cast(debug_softmax_buffer.data_ptr(), ctypes.POINTER(ctypes.c_float))
        if debug_softmax_buffer is not None
        else ctypes.POINTER(ctypes.c_float)()
    )

    func(
        out_ptr,
        exp_sums_ptr,
        max_logits_ptr,
        tmp_out_ptr,
        query_ptr,
        key_cache_ptr,
        value_cache_ptr,
        scale,
        block_tables_ptr,
        context_lens_ptr,
        max_context_len,
        num_seqs,
        num_kv_heads,
        num_heads,
        max_num_blocks_per_seq,
        q_stride,
        kv_block_stride,
        kv_head_stride,
        alibi_slopes_ptr,
        q_scale_ptr,
        k_scale_ptr,
        v_scale_ptr,
        fp8_out_scale_ptr,
        debug_buffer_ptr,
        debug_q_buffer_ptr,
        debug_k_buffer_ptr,
        debug_v_buffer_ptr,
        debug_softmax_buffer_ptr,
        debug_softmax_max_len,
        stream,
    )
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gqa_ratio", type=int, required=True)
    parser.add_argument("--head_size", type=int, required=True)
    parser.add_argument("--npar_loops", type=int, required=True)
    parser.add_argument("--dtype", type=str, required=True)
    parser.add_argument("--kv_dtype", type=str, required=True)
    parser.add_argument("--fp8_kv_dtype", type=str, required=True)
    parser.add_argument("--out_dtype", type=str, required=True)
    parser.add_argument("--block_size", type=int, required=True)
    parser.add_argument("--alibi_enabled", type=str, required=True)
    parser.add_argument("--mtp", type=int, default=1)
    parser.add_argument("--folder", type=str, default=None)
    args = parser.parse_args()
    compile(**vars(args))
