#!/usr/bin/env python3
"""EXAFORGE K3 — Real Open-Weight HuggingFace LLM Production Benchmark (Prefill >=512t + Decode).

Loads a REAL open-weight model from HuggingFace (`Qwen/Qwen2.5-1.5B-Instruct` on 8 GB GPUs,
`Qwen/Qwen2.5-7B-Instruct` on 40/80 GB A100/H100) and audits every production metric:
  1. VRAM footprint (MB)
  2. Real Perplexity (PPL) on a multi-paragraph technical corpus + Logit Cosine Similarity vs FP16
  3. Real Generated Text comparison (greedy output + exact eager-vs-CUDAGraph parity)
  4. Fair Multi-Trial Prefill TTFT (`--prompt-tokens 512`, `--trials 5` with 95% bootstrap CI)
     and Autoregressive Decode Throughput (`tok/s` & `ms/tok` TPOT) with `StaticCache`:
       - HuggingFace FP16 (Eager & CUDA-Graphed)
       - HuggingFace `bitsandbytes` 4-bit NF4 (Eager & CUDA-Graphed)
       - HuggingFace `torchao` INT4 (`Int4WeightOnlyConfig`, Eager & CUDA-Graphed)
       - EXAFORGE `accelerate_hf` INT4 (fused Triton INT4->FP16 prefill + CUDA PTX LOP3-MMA decode)
  5. Explicit Kill Criterion K3 evaluation (`TTFT_EXAFORGE <= 1.5x TTFT_torchao` at >=512 prompt tokens)
     + full cryptographic source-tree & git provenance.

Saves complete audited JSON to `data/hf_real_llm_<model>_<gpu>.json`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from exaforge.core.provenance import collect_provenance
from exaforge.runtime.hf_accelerator import ExaforgeStaticDecodeRunner, accelerate_hf

EVAL_CORPUS = (
    "Modern GPU kernel optimization requires balancing arithmetic intensity against HBM bandwidth "
    "under the Roofline model. For autoregressive large language model decoding at small batch sizes "
    "(M = 1 to 8), matrix-vector multiplications are strictly memory-bandwidth bound: each weight matrix "
    "of size N by K must be streamed from DRAM once per token. Weight-only 4-bit group-wise quantization "
    "(group size 128) reduces DRAM traffic by nearly 4x compared to FP16, while preserving model perplexity "
    "within less than 0.2 points. Achieving near-peak hardware utilization on Ampere, Hopper, and Blackwell "
    "GPUs requires coalesced 128-byte cache-line loads, register-level bit-manipulation unpacking via LOP3 "
    "instructions directly into Tensor Core MMA fragments, and static CUDA Graph capture to eliminate "
    "Python host dispatch latency across all transformer layers."
)

GEN_PROMPT = (
    "Explain concisely in 4 bullet points why weight-only INT4 quantization accelerates LLM decode "
    "latency on modern NVIDIA GPUs:"
)

LONG_CONTEXT_PARAGRAPHS = (
    "Section 1 — Memory Hierarchy & Roofline Physics: Autoregressive transformer decoding operates "
    "in a strictly memory-bandwidth-bound regime whenever batch size M is small (1 to 8). On NVIDIA "
    "Ampere A100-SXM4 and Hopper H100-SXM5 GPUs, FP16 Tensor Core peak throughput exceeds 300 to 989 "
    "TFLOPs while HBM bandwidth ranges from 1.55 to 3.35 TB/s, placing the FP16 ridge point above 200 "
    "FLOPs per byte. Loading a single 7B-parameter FP16 checkpoint requires roughly 14 GB of DRAM reads "
    "per generated token, bounding single-stream decode latency to 7 to 10 milliseconds even at ideal "
    "bandwidth utilization.",
    "Section 2 — Prefill vs Decode Characteristics: Unlike single-token decode, prompt prefill with "
    "512 or more tokens shifts matrix multiplications into the compute-bound regime where Tensor Core "
    "GEMM throughput dominates. A naive PyTorch dequantization path materializes multiple intermediate "
    "bit-shifted and broadcasted tensors across HBM, causing prefill latency to spike 4x to 10x above "
    "FP16. Fusing group-128 nibble unpacking, zero-point subtraction, scale multiplication, and coalesced "
    "32-bit half2 stores into a single Triton pass reduces prefill dequantization memory traffic to the "
    "theoretical minimum before dispatching to cuBLAS.",
    "Section 3 — Register-Level Unpacking & PTX Tensor Cores: Efficient weight-only INT4 kernels "
    "avoid shared-memory bank conflicts and register spills by unpacking packed uint8 nibbles directly "
    "inside thread registers using single-instruction lop3.b32 bit-masking and __byte_perm swizzles "
    "aligned to commutative-K mma.sync.aligned.m16n8k16 fragments. Keeping register pressure at or below "
    "64 registers per thread with zero local-memory spill preserves high warp occupancy across 108 SMs "
    "on A100 and 132 SMs on H100 while hiding HBM latency via global split-K reductions.",
    "Section 4 — CUDA Graphs & Static KV Cache Serving: Production LLM inference engines must eliminate "
    "host-side Python dispatch overhead across 28 to 80 transformer layers. Capturing the entire "
    "single-token decode step inside a static CUDA Graph backed by a pre-allocated StaticCache removes "
    "hundreds of microsecond-scale kernel launch bubbles per token and ensures deterministic greedy "
    "token equivalence between eager and graph-replayed execution.",
    "Section 5 — Anti-Cheat Verification & Statistical Benchmarking: Credible kernel benchmarks must "
    "separate accuracy verification (using an exact FP32 oracle with TF32 disabled across normal, "
    "shifted-uniform, and extreme out-of-distribution inputs) from speed measurement (using TF32 enabled "
    "for fair PyTorch baselines, explicit GPU L2 cache eviction exceeding hardware L2 capacity, multi-"
    "replay event bracketing to eliminate 1.024 microsecond timer quantization, and non-parametric 95% "
    "bootstrap confidence intervals across repeated trials).",
)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def _bootstrap_median_ci95(
    samples: list[float], n_boot: int = 1000, seed: int = 2026
) -> tuple[float, float]:
    if not samples:
        return 0.0, 0.0
    if len(samples) == 1:
        v = round(samples[0], 3)
        return v, v
    rng = random.Random(seed)
    n = len(samples)
    meds = sorted(statistics.median(rng.choices(samples, k=n)) for _ in range(n_boot))
    return (
        round(meds[int(0.025 * (n_boot - 1))], 3),
        round(meds[int(0.975 * (n_boot - 1))], 3),
    )


def build_prompt_ids(
    tokenizer: Any,
    min_tokens: int,
    batch_size: int = 1,
    device: str = "cuda",
) -> torch.Tensor:
    """Build a deterministic prompt tensor with exact token length `min_tokens` (or legacy GEN_PROMPT if <=0)."""
    if min_tokens <= 0:
        ids = tokenizer(GEN_PROMPT, return_tensors="pt").input_ids
    else:
        suffix_ids = tokenizer("\n\n" + GEN_PROMPT, add_special_tokens=False).input_ids
        header_ids = tokenizer(
            "Technical Briefing on GPU LLM Inference Systems:\n\n", add_special_tokens=True
        ).input_ids
        body_ids: list[int] = list(header_ids)
        para_idx = 0
        target_prefix = max(0, min_tokens - len(suffix_ids))
        while len(body_ids) < target_prefix:
            para = LONG_CONTEXT_PARAGRAPHS[para_idx % len(LONG_CONTEXT_PARAGRAPHS)]
            chunk = tokenizer(f"\n[{para_idx + 1}] {para}\n", add_special_tokens=False).input_ids
            body_ids.extend(chunk)
            para_idx += 1
        combined = body_ids[:target_prefix] + suffix_ids
        if len(combined) < min_tokens:
            pad_tok = int(getattr(tokenizer, "eos_token_id", None) or body_ids[-1])
            combined.extend([pad_tok] * (min_tokens - len(combined)))
        combined = combined[:min_tokens]
        ids = torch.tensor([combined], dtype=torch.long)

    if batch_size > 1:
        ids = ids.repeat(batch_size, 1)
    return ids.to(device)


def torchao_skip_lm_head_filter(module: torch.nn.Module, fqn: str) -> bool:
    """Symmetric quantization filter matching EXAFORGE (`skip_modules=('lm_head',)`)."""
    return isinstance(module, torch.nn.Linear) and "lm_head" not in fqn


def _stabilize_gpu_clocks() -> None:
    if not torch.cuda.is_available():
        return
    with torch.no_grad():
        w = torch.randn(2048, 2048, dtype=torch.float16, device="cuda")
        for _ in range(15):
            _ = w @ w
        torch.cuda.synchronize()
        del w
    torch.cuda.empty_cache()


def evaluate_k3_prefill(
    results: dict[str, Any],
    prompt_tokens: int,
    max_ratio_vs_torchao: float = 1.5,
) -> dict[str, Any]:
    """Evaluate Bar Raiser Kill Criterion K3 (Prefill TTFT at >=512 prompt tokens vs torchao)."""
    exa_cg = results.get("exaforge_int4", {}).get("cudagraph", {})
    ao_block = results.get("hf_torchao_int4", {})
    fp16_cg = results.get("hf_fp16", {}).get("cudagraph", {})
    exa_ttft = exa_cg.get("ttft_ms")
    fp16_ttft = fp16_cg.get("ttft_ms")

    if exa_ttft is None:
        return {
            "status": "BLOCKED_EXAFORGE_MISSING",
            "rule": f"prompt_tokens >= 512 AND exaforge_cg_ttft_ms <= {max_ratio_vs_torchao:.2f}x torchao_cg_ttft_ms",
            "prompt_tokens": prompt_tokens,
            "exaforge_cg_ttft_ms": None,
            "fp16_cg_ttft_ms": fp16_ttft,
        }

    if prompt_tokens < 512:
        return {
            "status": "SKIPPED_SHORT_PROMPT",
            "rule": f"prompt_tokens >= 512 AND exaforge_cg_ttft_ms <= {max_ratio_vs_torchao:.2f}x torchao_cg_ttft_ms",
            "prompt_tokens": prompt_tokens,
            "exaforge_cg_ttft_ms": exa_ttft,
            "fp16_cg_ttft_ms": fp16_ttft,
        }

    if not ao_block.get("available") or ao_block.get("cudagraph", {}).get("ttft_ms") is None:
        return {
            "status": "BLOCKED_TORCHAO_UNAVAILABLE",
            "rule": f"prompt_tokens >= 512 AND exaforge_cg_ttft_ms <= {max_ratio_vs_torchao:.2f}x torchao_cg_ttft_ms",
            "prompt_tokens": prompt_tokens,
            "exaforge_cg_ttft_ms": exa_ttft,
            "torchao_cg_ttft_ms": None,
            "fp16_cg_ttft_ms": fp16_ttft,
        }

    ao_ttft = float(ao_block["cudagraph"]["ttft_ms"])
    exa_val = float(exa_ttft)
    threshold_ms = round(ao_ttft * max_ratio_vs_torchao, 2)
    ratio_vs_ao = round(exa_val / max(ao_ttft, 1e-9), 4)
    ratio_vs_fp16 = round(exa_val / max(float(fp16_ttft), 1e-9), 4) if fp16_ttft else None
    status = "PASS" if exa_val <= ao_ttft * max_ratio_vs_torchao else "KILL"
    return {
        "status": status,
        "rule": f"prompt_tokens >= 512 AND exaforge_cg_ttft_ms <= {max_ratio_vs_torchao:.2f}x torchao_cg_ttft_ms",
        "prompt_tokens": prompt_tokens,
        "exaforge_cg_ttft_ms": round(exa_val, 2),
        "torchao_cg_ttft_ms": round(ao_ttft, 2),
        "fp16_cg_ttft_ms": round(float(fp16_ttft), 2) if fp16_ttft else None,
        "max_allowed_ttft_ms": threshold_ms,
        "ratio_vs_torchao": ratio_vs_ao,
        "ratio_vs_fp16": ratio_vs_fp16,
    }


def _run_trials(
    runner: ExaforgeStaticDecodeRunner,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    trials: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Warm up runner explicitly, run `trials` timed passes, and aggregate medians + 95% CIs."""
    warmup_toks = min(16, max(2, max_new_tokens))
    _, _ = runner.generate_greedy(prompt_ids, max_new_tokens=warmup_toks)

    last_ids: torch.Tensor | None = None
    trial_stats: list[dict[str, Any]] = []
    for _ in range(max(1, trials)):
        ids, st = runner.generate_greedy(prompt_ids, max_new_tokens=max_new_tokens)
        last_ids = ids
        trial_stats.append(st)

    ttfts = [float(s["ttft_ms"]) for s in trial_stats]
    tps_list = [float(s["decode_tok_per_sec"]) for s in trial_stats]
    tpots = [float(s["tpot_ms"]) for s in trial_stats]
    dec_totals = [float(s["decode_total_ms"]) for s in trial_stats]

    ttft_lo, ttft_hi = _bootstrap_median_ci95(ttfts, seed=2026)
    tps_lo, tps_hi = _bootstrap_median_ci95(tps_list, seed=2027)

    base = dict(trial_stats[-1])
    base.update(
        {
            "trials": len(trial_stats),
            "ttft_ms": round(statistics.median(ttfts), 2),
            "ttft_ci95_low_ms": round(ttft_lo, 2),
            "ttft_ci95_high_ms": round(ttft_hi, 2),
            "ttft_trials_ms": [round(v, 2) for v in ttfts],
            "decode_total_ms": round(statistics.median(dec_totals), 2),
            "tpot_ms": round(statistics.median(tpots), 3),
            "decode_tok_per_sec": round(statistics.median(tps_list), 2),
            "decode_tok_per_sec_ci95": [round(tps_lo, 2), round(tps_hi, 2)],
            "decode_tok_per_sec_trials": [round(v, 2) for v in tps_list],
        }
    )
    assert last_ids is not None
    return last_ids, base


@torch.no_grad()
def measure_perplexity_and_logits(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
) -> tuple[float, torch.Tensor]:
    out = model(input_ids=input_ids, use_cache=False)
    logits = out.logits.float()  # (1, T, V)
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
    ppl = float(math.exp(min(float(loss.item()), 20.0)))
    return round(ppl, 4), logits[:, -1, :].detach().cpu()


def _free_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def main() -> int:
    parser = argparse.ArgumentParser(description="EXAFORGE K3 — Real HuggingFace LLM Benchmark")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=512,
        help="Deterministic prompt token length for K3 prefill audit (default: 512; 0 = short 28t prompt)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=10,
        help="Measured prefill+decode trials per backend after warmup (default: 10)",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip-bnb", action="store_true")
    parser.add_argument("--skip-torchao", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required.", file=sys.stderr)
        return 2

    gpu_name = torch.cuda.get_device_name(0)
    cc = ".".join(str(x) for x in torch.cuda.get_device_capability(0))
    out_path = args.output or (
        REPO_ROOT / "data" / f"hf_real_llm_{_slug(args.model)}_{_slug(gpu_name)}.json"
    )
    provenance = collect_provenance(REPO_ROOT)

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    corpus_ids = tokenizer(EVAL_CORPUS, return_tensors="pt").input_ids.to("cuda")
    prompt_ids = build_prompt_ids(
        tokenizer, min_tokens=args.prompt_tokens, batch_size=args.batch_size, device="cuda"
    )
    actual_prompt_tokens = int(prompt_ids.shape[1])
    max_cache_len = int(actual_prompt_tokens + args.max_new_tokens + 16)

    print("=" * 106)
    print("EXAFORGE K3 — REAL HUGGINGFACE LLM BENCHMARK (FUSED TRITON PREFILL + PTX DECODE)")
    print(
        f"Model: {args.model} | GPU: {gpu_name} (sm_{cc.replace('.', '')}) | "
        f"Prompt={actual_prompt_tokens}t | Batch={args.batch_size} | NewTok={args.max_new_tokens} | Trials={args.trials}"
    )
    print("=" * 106)

    results: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # 1. Baseline: Real HuggingFace FP16 (Eager + Fair CUDA Graph)
    # ------------------------------------------------------------------
    _free_gpu()
    _stabilize_gpu_clocks()
    print("\n[1/4] Loading Real HuggingFace FP16 baseline...", flush=True)
    fp16_model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    fp16_vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    fp16_ppl, fp16_last_logits = measure_perplexity_and_logits(fp16_model, corpus_ids)

    fp16_eager_runner = ExaforgeStaticDecodeRunner(
        fp16_model, max_cache_len=max_cache_len, batch_size=args.batch_size, use_cudagraph=False
    )
    fp16_ids, fp16_eager_stats = _run_trials(
        fp16_eager_runner, prompt_ids, args.max_new_tokens, args.trials
    )
    fp16_text = tokenizer.decode(fp16_ids[0, actual_prompt_tokens:], skip_special_tokens=True)

    fp16_cg_runner = ExaforgeStaticDecodeRunner(
        fp16_model, max_cache_len=max_cache_len, batch_size=args.batch_size, use_cudagraph=True
    )
    fp16_cg_runner.capture_decode_graph()
    _, fp16_cg_stats = _run_trials(fp16_cg_runner, prompt_ids, args.max_new_tokens, args.trials)

    results["hf_fp16"] = {
        "vram_mb": fp16_vram_mb,
        "compute_dtype": "float16",
        "perplexity": fp16_ppl,
        "logit_cosine_vs_fp16": 1.0,
        "eager": fp16_eager_stats,
        "cudagraph": fp16_cg_stats,
        "sample_output": fp16_text[:320],
    }
    print(
        f"  HF FP16      | VRAM={fp16_vram_mb:7.1f} MB | PPL={fp16_ppl:6.3f} | "
        f"TTFT(CG)={fp16_cg_stats['ttft_ms']:6.2f} ms | "
        f"Eager={fp16_eager_stats['decode_tok_per_sec']:6.1f} tok/s | "
        f"CG={fp16_cg_stats['decode_tok_per_sec']:6.1f} tok/s (active={fp16_cg_stats['cudagraph_active']})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. EXAFORGE: In-place INT4 + Fused Triton Prefill + CUDA PTX Decode
    # ------------------------------------------------------------------
    del fp16_eager_runner, fp16_cg_runner
    _free_gpu()
    print("\n[2/4] Accelerating real weights with exaforge.accelerate_hf(model, group_size=128)...", flush=True)
    exa_model, accel_report = accelerate_hf(fp16_model, group_size=args.group_size, verbose=False)
    del fp16_model
    _free_gpu()
    _stabilize_gpu_clocks()
    exa_vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
    exa_ppl, exa_last_logits = measure_perplexity_and_logits(exa_model, corpus_ids)
    exa_cos = round(
        float(F.cosine_similarity(exa_last_logits.flatten(), fp16_last_logits.flatten(), dim=0).item()),
        6,
    )
    exa_top1_match = bool(int(exa_last_logits.argmax().item()) == int(fp16_last_logits.argmax().item()))

    exa_eager_runner = ExaforgeStaticDecodeRunner(
        exa_model, max_cache_len=max_cache_len, batch_size=args.batch_size, use_cudagraph=False
    )
    exa_ids, exa_eager_stats = _run_trials(
        exa_eager_runner, prompt_ids, args.max_new_tokens, args.trials
    )

    exa_cg_runner = ExaforgeStaticDecodeRunner(
        exa_model, max_cache_len=max_cache_len, batch_size=args.batch_size, use_cudagraph=True
    )
    exa_cg_runner.capture_decode_graph()
    exa_cg_ids, exa_cg_stats = _run_trials(
        exa_cg_runner, prompt_ids, args.max_new_tokens, args.trials
    )
    exa_text = tokenizer.decode(exa_cg_ids[0, actual_prompt_tokens:], skip_special_tokens=True)
    cg_exact_token_match = bool(torch.equal(exa_ids, exa_cg_ids))

    results["exaforge_int4"] = {
        "vram_mb": exa_vram_mb,
        "compute_dtype": "float16",
        "lm_head_excluded": True,
        "fused_triton_prefill_active": True,
        "acceleration_report": accel_report.to_dict(),
        "perplexity": exa_ppl,
        "ppl_delta_vs_fp16": round(exa_ppl - fp16_ppl, 4),
        "logit_cosine_vs_fp16": exa_cos,
        "last_token_top1_match_fp16": exa_top1_match,
        "cudagraph_exact_token_match": cg_exact_token_match,
        "eager": exa_eager_stats,
        "cudagraph": exa_cg_stats,
        "sample_output": exa_text[:320],
    }
    print(
        f"  EXAFORGE INT4| VRAM={exa_vram_mb:7.1f} MB ({accel_report.replaced_layers} layers) | "
        f"PPL={exa_ppl:6.3f} (cos={exa_cos:.5f}) | "
        f"TTFT(CG)={exa_cg_stats['ttft_ms']:6.2f} ms | "
        f"Eager={exa_eager_stats['decode_tok_per_sec']:6.1f} tok/s | "
        f"CG={exa_cg_stats['decode_tok_per_sec']:6.1f} tok/s (active={exa_cg_stats['cudagraph_active']}, exact={cg_exact_token_match})",
        flush=True,
    )

    del exa_model, exa_eager_runner, exa_cg_runner
    _free_gpu()

    # ------------------------------------------------------------------
    # 3. Baseline: HuggingFace bitsandbytes 4-bit NF4
    # ------------------------------------------------------------------
    if not args.skip_bnb:
        print("\n[3/4] Benchmarking HuggingFace bitsandbytes 4-bit NF4...", flush=True)
        try:
            from transformers import BitsAndBytesConfig

            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            bnb_model = AutoModelForCausalLM.from_pretrained(
                args.model,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                attn_implementation="sdpa",
            ).eval()
            bnb_vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
            bnb_ppl, bnb_last_logits = measure_perplexity_and_logits(bnb_model, corpus_ids)
            bnb_cos = round(
                float(
                    F.cosine_similarity(bnb_last_logits.flatten(), fp16_last_logits.flatten(), dim=0).item()
                ),
                6,
            )

            bnb_runner = ExaforgeStaticDecodeRunner(
                bnb_model, max_cache_len=max_cache_len, batch_size=args.batch_size, use_cudagraph=False
            )
            _, bnb_eager_stats = _run_trials(bnb_runner, prompt_ids, args.max_new_tokens, args.trials)

            bnb_cg_runner = ExaforgeStaticDecodeRunner(
                bnb_model, max_cache_len=max_cache_len, batch_size=args.batch_size, use_cudagraph=True
            )
            bnb_cg_runner.capture_decode_graph()
            _, bnb_cg_stats = _run_trials(bnb_cg_runner, prompt_ids, args.max_new_tokens, args.trials)

            results["hf_bitsandbytes_nf4"] = {
                "available": True,
                "vram_mb": bnb_vram_mb,
                "perplexity": bnb_ppl,
                "ppl_delta_vs_fp16": round(bnb_ppl - fp16_ppl, 4),
                "logit_cosine_vs_fp16": bnb_cos,
                "eager": bnb_eager_stats,
                "cudagraph": bnb_cg_stats,
            }
            print(
                f"  bnb NF4      | VRAM={bnb_vram_mb:7.1f} MB | PPL={bnb_ppl:6.3f} (cos={bnb_cos:.5f}) | "
                f"TTFT(CG)={bnb_cg_stats['ttft_ms']:6.2f} ms | "
                f"Eager={bnb_eager_stats['decode_tok_per_sec']:6.1f} tok/s | "
                f"CG={bnb_cg_stats['decode_tok_per_sec']:6.1f} tok/s (active={bnb_cg_stats['cudagraph_active']})",
                flush=True,
            )
            del bnb_model, bnb_runner, bnb_cg_runner
            _free_gpu()
        except Exception as exc:
            results["hf_bitsandbytes_nf4"] = {"available": False, "error": repr(exc)}
            print(f"  bnb NF4 skipped: {exc}", flush=True)

    # ------------------------------------------------------------------
    # 4. Baseline: HuggingFace torchao INT4 (tile_packed_to_4d, BF16)
    # ------------------------------------------------------------------
    if not args.skip_torchao:
        print("\n[4/4] Benchmarking HuggingFace torchao INT4 (tile_packed_to_4d)...", flush=True)
        try:
            from torchao.quantization import Int4WeightOnlyConfig, quantize_

            ao_model = (
                AutoModelForCausalLM.from_pretrained(
                    args.model,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                )
                .to("cuda")
                .eval()
            )
            quantize_(
                ao_model,
                Int4WeightOnlyConfig(group_size=args.group_size, int4_packing_format="tile_packed_to_4d"),
                filter_fn=torchao_skip_lm_head_filter,
            )
            _free_gpu()
            _stabilize_gpu_clocks()
            ao_vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 1)
            ao_ppl, ao_last_logits = measure_perplexity_and_logits(ao_model, corpus_ids)
            ao_cos = round(
                float(
                    F.cosine_similarity(ao_last_logits.flatten(), fp16_last_logits.flatten(), dim=0).item()
                ),
                6,
            )

            ao_runner = ExaforgeStaticDecodeRunner(
                ao_model, max_cache_len=max_cache_len, batch_size=args.batch_size, use_cudagraph=False
            )
            _, ao_eager_stats = _run_trials(ao_runner, prompt_ids, args.max_new_tokens, args.trials)

            ao_cg_runner = ExaforgeStaticDecodeRunner(
                ao_model, max_cache_len=max_cache_len, batch_size=args.batch_size, use_cudagraph=True
            )
            ao_cg_runner.capture_decode_graph()
            _, ao_cg_stats = _run_trials(ao_cg_runner, prompt_ids, args.max_new_tokens, args.trials)

            results["hf_torchao_int4"] = {
                "available": True,
                "vram_mb": ao_vram_mb,
                "compute_dtype": "bfloat16",
                "lm_head_excluded": True,
                "perplexity": ao_ppl,
                "ppl_delta_vs_fp16": round(ao_ppl - fp16_ppl, 4),
                "logit_cosine_vs_fp16": ao_cos,
                "eager": ao_eager_stats,
                "cudagraph": ao_cg_stats,
            }
            print(
                f"  torchao INT4 | VRAM={ao_vram_mb:7.1f} MB | PPL={ao_ppl:6.3f} (cos={ao_cos:.5f}) | "
                f"TTFT(CG)={ao_cg_stats['ttft_ms']:6.2f} ms | "
                f"Eager={ao_eager_stats['decode_tok_per_sec']:6.1f} tok/s | "
                f"CG={ao_cg_stats['decode_tok_per_sec']:6.1f} tok/s (active={ao_cg_stats['cudagraph_active']})",
                flush=True,
            )
            del ao_model, ao_runner, ao_cg_runner
            _free_gpu()
        except Exception as exc:
            results["hf_torchao_int4"] = {"available": False, "error": repr(exc)}
            print(f"  torchao INT4 skipped: {exc}", flush=True)

    # Summary speedups of EXAFORGE+CG vs every baseline
    exa_cg_tps = results["exaforge_int4"]["cudagraph"]["decode_tok_per_sec"]
    speedups: dict[str, float] = {
        "vs_hf_fp16_eager": round(
            exa_cg_tps / max(results["hf_fp16"]["eager"]["decode_tok_per_sec"], 1e-6), 3
        ),
        "vs_hf_fp16_cudagraph": round(
            exa_cg_tps / max(results["hf_fp16"]["cudagraph"]["decode_tok_per_sec"], 1e-6), 3
        ),
    }
    if results.get("hf_bitsandbytes_nf4", {}).get("available"):
        speedups["vs_bnb_nf4_eager"] = round(
            exa_cg_tps / max(results["hf_bitsandbytes_nf4"]["eager"]["decode_tok_per_sec"], 1e-6), 3
        )
        speedups["vs_bnb_nf4_cudagraph"] = round(
            exa_cg_tps / max(results["hf_bitsandbytes_nf4"]["cudagraph"]["decode_tok_per_sec"], 1e-6), 3
        )
    if results.get("hf_torchao_int4", {}).get("available"):
        speedups["vs_torchao_int4_eager"] = round(
            exa_cg_tps / max(results["hf_torchao_int4"]["eager"]["decode_tok_per_sec"], 1e-6), 3
        )
        speedups["vs_torchao_int4_cudagraph"] = round(
            exa_cg_tps / max(results["hf_torchao_int4"]["cudagraph"]["decode_tok_per_sec"], 1e-6), 3
        )

    k3_eval = evaluate_k3_prefill(results, prompt_tokens=actual_prompt_tokens)

    payload = {
        "schema_version": "exaforge_hf_real_llm_v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": provenance["git_commit"],
        "provenance": provenance,
        "model_id": args.model,
        "gpu_name": gpu_name,
        "compute_capability": cc,
        "prompt_tokens": actual_prompt_tokens,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "trials": args.trials,
        "group_size": args.group_size,
        "fused_triton_prefill_active": True,
        "exaforge_cg_speedups": speedups,
        "kill_criteria_eval": {"K3_prefill": k3_eval},
        "backends": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 106)
    print(f"REAL LLM SUMMARY ({args.model} on {gpu_name}): EXAFORGE+CG = {exa_cg_tps:.1f} tok/s")
    print(f"  Speedups: {speedups}")
    print(f"  K3 (Prefill >=512t): {k3_eval['status']} -> {k3_eval}")
    print(f"  EXAFORGE Sample: {exa_text[:220]!r}")
    print(f"  Saved to: {out_path}")
    print("=" * 106)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
