# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import csv
import statistics as stats
import math
import os
import random
from datetime import datetime
from typing import Optional, Sequence, Tuple
import nvtx
import torch
import torch.utils.benchmark as benchmark

from vllm.attention.utils.fa_utils import (
    flash_attn_varlen_func,
    get_flash_attn_version,
    get_scheduler_metadata,
)

# Number of per-iteration calls inside each timed statement
NUM_RUNS = 100


@torch.no_grad()
def _build_varlen_inputs(
    num_seqs: int,
    seq_len: int,
    *,
    max_model_len: int = 2048,
    page_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    num_kv_heads: int = 8,
    head_dim: int = 64,
    num_query_tokens_per_seq: int = 1,
    head_group_size: int = 8,
    causal: bool = True,
    sliding_window: Optional[Tuple[int, int]] = (-1, -1),
    device: str = "cuda",
    num_prefills: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
           int, int, torch.Tensor]:
    """Create random inputs for flash_attn_varlen_func with paged KV cache.

    Returns:
        q: (total_q, num_q_heads, head_dim)
        k_cache: (num_blocks, page_size, num_kv_heads, head_dim)
        v_cache: (num_blocks, page_size, num_kv_heads, head_dim)
        cu_seqlens_q: (num_seqs + 1,) int32
        seqused_k: (num_seqs,) int32
        max_seqlen_q: int
        max_seqlen_k: int
        block_table: (num_seqs, max_num_blocks_per_seq) int32
    """
    torch.set_default_device(device)
    torch.manual_seed(0)

    # Heads
    num_q_heads = num_kv_heads * head_group_size

    # Uniform kv lengths per sequence
    kv_lens: list[int] = [int(seq_len) for _ in range(num_seqs)]
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    max_seqlen_k = int(seq_len)

    # Page/block table - use max_model_len like real vLLM
    max_num_blocks_per_seq = (max_model_len + page_size - 1) // page_size
    # Allocate a large pool of blocks to minimize reuse collisions
    num_blocks_pool = max(1, int(1600000/ page_size))
    block_table = torch.randint(
        0,
        num_blocks_pool,
        (num_seqs, max_num_blocks_per_seq),
        dtype=torch.int32,
        device=device,
    )

    # Allocate K/V cache pool
    k_cache = torch.randn(
        (num_blocks_pool, page_size, num_kv_heads, head_dim),
        dtype=dtype,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)

    # Build queries (flattened varlen layout) with mixed prefill/decode
    # Prefill queries have 1024 tokens, decode queries have num_query_tokens_per_seq tokens
    prefill_tokens_per_seq = 1024
    decode_tokens_per_seq = num_query_tokens_per_seq
    num_decodes = num_seqs - num_prefills
    
    total_q = num_prefills * prefill_tokens_per_seq + num_decodes * decode_tokens_per_seq
    q = torch.randn((total_q, num_q_heads, head_dim), dtype=dtype, device=device)

    # cu_seqlens for queries with mixed lengths
    cu_seqlens_q = [0]
    current_pos = 0
    # Add prefill sequences (1024 tokens each)
    for _ in range(num_prefills):
        current_pos += prefill_tokens_per_seq
        cu_seqlens_q.append(current_pos)
    # Add decode sequences (num_query_tokens_per_seq tokens each)
    for _ in range(num_decodes):
        current_pos += decode_tokens_per_seq
        cu_seqlens_q.append(current_pos)
    
    cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, device=device)
    # Calculate max_seqlen_q based on actual sequences present
    if num_prefills > 0:
        max_seqlen_q = prefill_tokens_per_seq  # 1024
    else:
        max_seqlen_q = decode_tokens_per_seq   # 1

    max_seqlen_q = 1024
    # Unused in this builder but returned for completeness
    _ = causal
    _ = sliding_window

    return (
        q,
        k_cache,
        v_cache,
        cu_seqlens_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        block_table,
    )


def _time_fn_with_benchmark(fn, fn_name: str, globals_dict: dict, *, min_run_time: float = 1.0) -> benchmark.Measurement:
    """Use torch.utils.benchmark.Timer for more accurate timing."""
    return benchmark.Timer(
        stmt=f"{fn_name}()",
        globals=globals_dict,
        label="FlashAttention Varlen Benchmark",
        sub_label=f"Function: {fn_name}",
        description="flash_attn_varlen_func",
    ).blocked_autorange(min_run_time=min_run_time)


@torch.no_grad()
def benchmark_flash_attn_varlen(
    num_seqs: int,
    seq_len: int,
    *,
    max_model_len: int = 2048,
    page_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    num_kv_heads: int = 8,
    head_dim: int = 64,
    head_group_size: int = 8,
    num_query_tokens_per_seq: int = 1,
    causal: bool = True,
    sliding_window: Optional[Tuple[int, int]] = (-1, -1),
    warmup: int = 10,
    num_prefills: int = 0,
) -> list[benchmark.Measurement]:
    device = "cuda"
    torch.set_default_device(device)

    (
        q,
        k_cache,
        v_cache,
        cu_seqlens_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        block_table,
    ) = _build_varlen_inputs(
        num_seqs=num_seqs,
        seq_len=seq_len,
        max_model_len=max_model_len,
        page_size=page_size,
        dtype=dtype,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_query_tokens_per_seq=num_query_tokens_per_seq,
        head_group_size=head_group_size,
        causal=causal,
        sliding_window=sliding_window,
        device=device,
        num_prefills=num_prefills,
    )

    softmax_scale = 1.0 / math.sqrt(head_dim)
    out = torch.empty_like(q)
    
    # Create descale tensors to match real vLLM behavior
    # Shape: (num_sequences, num_heads)
    descale_shape = (cu_seqlens_q.shape[0] - 1, num_kv_heads)
    q_descale = torch.ones(descale_shape, dtype=torch.float32, device=device)
    k_descale = torch.ones(descale_shape, dtype=torch.float32, device=device)
    v_descale = torch.ones(descale_shape, dtype=torch.float32, device=device)
    
    # Create s_aux (attention sinks) to match real vLLM behavior
    # Shape: (num_query_heads,) - one sink value per query head
    num_query_heads = q.shape[1]
    s_aux = torch.randn(num_query_heads, dtype=torch.bfloat16, device=device)

    # Optional AOT scheduler metadata for FA3 only
    fa_version = get_flash_attn_version() or 2


    @nvtx.annotate(message="run_flash_attn", color="green")
    def run_flash_attn():
        return flash_attn_varlen_func(
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=sliding_window,
            block_table=block_table,
            softcap=0.0,
            scheduler_metadata=None,
            fa_version=fa_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            num_splits=0,
            s_aux=s_aux,
        )

    def run_flash_attn_from_graph():
        return flash_attn_varlen_func(
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=sliding_window,
            block_table=block_table,
            softcap=0.0,
            scheduler_metadata=None,
            fa_version=fa_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            s_aux=s_aux,
        )

    def replay_graph(graph, num_repeats):
        for _ in range(num_repeats):
            graph.replay()
        torch.cuda.synchronize()
    
    def run_flash_attn_multiple(num_repeats):
        for _ in range(num_repeats):
            run_flash_attn()
        # Ensure GPU kernels complete before timing ends
        torch.cuda.synchronize()

    # Create CUDA graph
    flash_attn_stream = torch.cuda.Stream()
    flash_attn_graph = torch.cuda.CUDAGraph()
    
    with torch.cuda.graph(flash_attn_graph, stream=flash_attn_stream):
        run_flash_attn_from_graph()
    torch.cuda.synchronize()

    # Prepare globals for benchmark.Timer
    globals_dict = {
        "flash_attn_varlen_func": flash_attn_varlen_func,
        "torch": torch,
        "q": q,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "out": out,
        "cu_seqlens_q": cu_seqlens_q,
        "seqused_k": seqused_k,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
        "softmax_scale": softmax_scale,
        "causal": causal,
        "sliding_window": sliding_window,
        "block_table": block_table,
        "fa_version": fa_version,
        "q_descale": q_descale,
        "k_descale": k_descale,
        "v_descale": v_descale,
        "s_aux": s_aux,
        "run_flash_attn": run_flash_attn,
        "run_flash_attn_from_graph": run_flash_attn_from_graph,
        "flash_attn_graph": flash_attn_graph,
        "replay_graph": replay_graph,
        "run_flash_attn_multiple": run_flash_attn_multiple,
    }

    # Benchmark both regular execution and CUDA graph replay
    min_run_time = 1.0  # Run for at least 1 second
    num_runs = NUM_RUNS  # Loop count inside each timed statement
    
    # Warmup regular execution
    for _ in range(warmup):
        run_flash_attn()
    
    # Create common sub_label for both measurements to appear in same row
    sub_label = f"seqs={num_seqs}, len={seq_len}, window={sliding_window}"
    
    # Benchmark regular execution: loop num_runs times, then synchronize
    print(f"  Benchmarking regular execution...")
    measurement_regular = benchmark.Timer(
        stmt="run_flash_attn_multiple(num_runs)",
        globals={**globals_dict, "num_runs": num_runs},
        label="FlashAttention Varlen Benchmark",
        sub_label=sub_label,
        description="w/o cuda graph",
    ).blocked_autorange(min_run_time=min_run_time)
    
    # Warmup CUDA graph replay
    replay_graph(flash_attn_graph, warmup)
    
    # Benchmark CUDA graph replay: loop num_runs times, replay synchronizes internally
    print(f"  Benchmarking CUDA graph replay...")
    measurement_graph = benchmark.Timer(
        stmt="replay_graph(flash_attn_graph, num_runs)",
        globals={**globals_dict, "num_runs": num_runs},
        label="FlashAttention Varlen Benchmark",
        sub_label=sub_label,
        description="with cuda graph",
    ).blocked_autorange(min_run_time=min_run_time)
    
    # Return both measurements for comparison (like benchmark_cutlass_fp4_moe.py)
    return [measurement_regular, measurement_graph]



if __name__ == "__main__":
    # Mirror the TRT benchmark sweep
    num_seqs_list = [256]
    seq_lens = [2048]
    sliding_window = [(-1, -1), (127, 0)]
    max_model_len = 4000  # Match typical model configuration
    num_prefills = 0  # Number of sequences that will have 1024 query tokens
    
    print(
        f"Running benchmark for flash_attn_varlen_func (q_dtype=bfloat16, causal=True, num_prefills={num_prefills})"
    )


    benchmark_measurements: list[benchmark.Measurement] = []
    
    for sw in sliding_window:
        for seq_len in seq_lens:
            for bs in num_seqs_list:
                measurements = benchmark_flash_attn_varlen(
                    num_seqs=bs,
                    seq_len=seq_len,
                    max_model_len=max_model_len,
                    dtype=torch.bfloat16,
                    page_size=16,
                    num_kv_heads=8,
                    head_group_size=8,
                    num_query_tokens_per_seq=1,
                    causal=True,
                    sliding_window=sw,
                    warmup=50,
                    num_prefills=num_prefills,
                )
                # Add both measurements to the list
                benchmark_measurements.extend(measurements)

    # Print detailed benchmark comparison if we have measurements
    if benchmark_measurements:
        print("\n" + "="*80)
        print("DETAILED BENCHMARK RESULTS")
        print("="*80)
        compare = benchmark.Compare(benchmark_measurements)
        compare.print()

        # Print a concise summary with median per run
        print("\nSUMMARY (median per run):")
        for m in benchmark_measurements:
            times = getattr(m, "times", None) or getattr(m, "raw_times", None)
            med = getattr(m, "median", None)
            if med is None:
                med = stats.median(times) if times else float("nan")
            per_run_ms = (med * 1000.0) / NUM_RUNS
            print(f"  {m.description} [{m.sub_label}]: median={per_run_ms:.3f}ms")

    # write_results_to_csv(all_results)


