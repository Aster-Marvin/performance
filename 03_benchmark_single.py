#!/usr/bin/env python3
"""
03_benchmark_single.py
Single-sequence latency benchmark for M50 + Qwen2.5-7B
Measures TTFT, TPOT, Prefill/Decode throughput across input/output length combinations.

Usage:
    python3 03_benchmark_single.py --url http://127.0.0.1:8080 \
        --prompts prompts/benchmark_prompts.json \
        --output results/single.json
"""

import argparse
import json
import time
import statistics
import requests
from typing import Dict, List, Optional
from prompt_generator import load_prompts


def get_model_info(url: str) -> dict:
    """Fetch model info from llama-server /props endpoint."""
    try:
        r = requests.get(f"{url}/props", timeout=10)
        r.raise_for_status()
        props = r.json()
        model_name = props.get("model_alias", "unknown")
        n_ctx = props.get("default_generation_settings", {}).get("n_ctx", 0)
        total_slots = props.get("total_slots", 1)
        return {
            "model_name": model_name,
            "n_ctx": n_ctx,
            "total_slots": total_slots,
        }
    except Exception as e:
        return {"model_name": "unknown", "error": str(e)}


def warmup(url: str, prompt: str, n_predict: int = 10, count: int = 2):
    """Send warmup requests to stabilize temperature and caches."""
    print(f"  Warming up with {count} requests...")
    for i in range(count):
        try:
            requests.post(
                f"{url}/completion",
                json={
                    "prompt": prompt,
                    "n_predict": n_predict,
                    "temperature": 0.0,
                    "stream": False,
                },
                timeout=300,
            )
        except Exception as e:
            print(f"    Warmup {i+1} warning: {e}")
    time.sleep(1)


def measure_single_stream(url: str, prompt: str, n_predict: int) -> Dict:
    """
    Measure a single request using streaming API for precise TTFT.
    Returns dict with timing metrics.
    """
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "stream": True,
    }
    
    t_start = time.perf_counter()
    t_first = None
    t_last = None
    token_count = 0
    
    try:
        resp = requests.post(
            f"{url}/completion",
            json=payload,
            stream=True,
            timeout=300,
        )
        resp.raise_for_status()
        
        for line in resp.iter_lines():
            if not line:
                continue
            line_str = line.decode("utf-8")
            # llama.cpp SSE format: data: {...}
            if line_str.startswith("data: "):
                data = line_str[6:]
                if data.strip() == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                
                if chunk.get("stop", False):
                    t_last = time.perf_counter()
                    token_count += 1
                    break
                
                if "content" in chunk:
                    if t_first is None:
                        t_first = time.perf_counter()
                    token_count += 1
                    t_last = time.perf_counter()
        
        if t_first is None:
            t_first = t_start
        if t_last is None:
            t_last = time.perf_counter()
            
    except Exception as e:
        return {"error": str(e)}
    
    ttft = t_first - t_start
    total_time = t_last - t_start
    decode_time = t_last - t_first if t_first else 0
    
    # Metrics
    result = {
        "ttft_ms": round(ttft * 1000, 3),
        "total_time_ms": round(total_time * 1000, 3),
        "decode_time_ms": round(decode_time * 1000, 3),
        "tokens_generated": token_count,
    }
    
    # Only compute TPOT if we have enough tokens
    if token_count > 1 and decode_time > 0:
        result["tpot_ms"] = round((decode_time / (token_count - 1)) * 1000, 3)
        result["decode_tps"] = round((token_count - 1) / decode_time, 2)
    else:
        result["tpot_ms"] = None
        result["decode_tps"] = None
    
    return result


def run_benchmark_series(
    url: str,
    prompts_cfg: Dict,
    test_matrix: List[Dict],
    warmup_prompt_key: str = "medium",
    per_test_warmup: int = 2,  # 每个test case前的warmup次数
) -> List[Dict]:
    """
    Run a series of single-sequence tests defined by test_matrix.
    Each entry: {"key": "short", "runs": 10, "desc": "..."}
    """
    results = []
    
    # Global warmup (old)
    if warmup_prompt_key in prompts_cfg:
        warmup_prompt = prompts_cfg[warmup_prompt_key]["prompt"]
        warmup(url, warmup_prompt, n_predict=10, count=2)
    
    total_tests = len(test_matrix)
    for idx, test in enumerate(test_matrix, 1):
        key = test["key"]
        runs = test.get("runs", 10)
        desc = test.get("desc", key)
        
        if key not in prompts_cfg:
            print(f"[{idx}/{total_tests}] SKIP: prompt key '{key}' not found")
            continue
        
        cfg = prompts_cfg[key]
        prompt = cfg["prompt"]
        target_in = cfg.get("input_tokens", 0)
        target_out = cfg.get("output_tokens", 10)
        
        print(f"\n[{idx}/{total_tests}] {desc}")
        print(f"  Input ~{target_in} tokens, Output {target_out} tokens, Runs={runs}")
        
        # Per-test warmup: 消除该配置下的冷启动异常值 (Issue #1)
        if per_test_warmup > 0:
            print(f"  Per-test warmup ({per_test_warmup} runs, discarded)...")
            for _ in range(per_test_warmup):
                measure_single_stream(url, prompt, target_out)  # 丢弃结果
            time.sleep(0.5)  # 让slot稳定
        
        measurements = []
        for r in range(runs):
            m = measure_single_stream(url, prompt, target_out)
            if "error" in m:
                print(f"    Run {r+1}: ERROR {m['error']}")
                continue
            measurements.append(m)
            if runs <= 20:
                print(f"    Run {r+1}: TTFT={m['ttft_ms']}ms", end="")
                if m.get("tpot_ms"):
                    print(f", TPOT={m['tpot_ms']}ms, Decode={m['decode_tps']}t/s")
                else:
                    print(f", (short output, TPOT N/A)")
        
        if not measurements:
            print(f"  -> All runs failed for {key}")
            continue
        
        # Aggregate statistics - 使用Median为主，排除异常值影响 (Issue #2)
        ttft_vals = sorted([m["ttft_ms"] for m in measurements])
        
        # Trimmed mean: 去掉最高和最低的20% (至少去掉1个)
        trim_count = max(1, int(len(ttft_vals) * 0.2)) if len(ttft_vals) >= 5 else 0
        if trim_count > 0:
            ttft_trimmed = ttft_vals[trim_count:-trim_count]
        else:
            ttft_trimmed = ttft_vals
        
        agg = {
            "test_id": key,
            "description": desc,
            "target_input_tokens": target_in,
            "target_output_tokens": target_out,
            "runs": len(measurements),
            "ttft_ms": {
                "mean": round(statistics.mean(ttft_vals), 3),
                "median": round(statistics.median(ttft_vals), 3),
                "trimmed_mean": round(statistics.mean(ttft_trimmed), 3) if ttft_trimmed else round(statistics.median(ttft_vals), 3),
                "min": round(min(ttft_vals), 3),
                "max": round(max(ttft_vals), 3),
                "stdev": round(statistics.stdev(ttft_vals), 3) if len(ttft_vals) > 1 else 0,
            },
            # 使用trimmed_mean计算prefill_tps更准确
            "prefill_tps": round(target_in / (statistics.mean(ttft_trimmed) / 1000), 2) if ttft_trimmed else 0,
            "raw_measurements": measurements,
        }
        
        tpot_vals = [m["tpot_ms"] for m in measurements if m.get("tpot_ms")]
        if tpot_vals:
            tpot_sorted = sorted(tpot_vals)
            tpot_trimmed = tpot_sorted[trim_count:-trim_count] if trim_count > 0 else tpot_sorted
            agg["tpot_ms"] = {
                "mean": round(statistics.mean(tpot_vals), 3),
                "median": round(statistics.median(tpot_vals), 3),
                "trimmed_mean": round(statistics.mean(tpot_trimmed), 3) if tpot_trimmed else round(statistics.median(tpot_vals), 3),
                "min": round(min(tpot_vals), 3),
                "max": round(max(tpot_vals), 3),
                "stdev": round(statistics.stdev(tpot_vals), 3) if len(tpot_vals) > 1 else 0,
            }
            decode_vals = [m["decode_tps"] for m in measurements if m.get("decode_tps")]
            agg["decode_tps"] = round(statistics.mean(decode_vals), 2)
        else:
            agg["tpot_ms"] = None
            agg["decode_tps"] = None
        
        results.append(agg)
        # 显示Median而非Mean，更准确反映典型性能
        print(f"  -> Aggregate: TTFT median={agg['ttft_ms']['median']}ms (trimmed_mean={agg['ttft_ms']['trimmed_mean']}ms), Prefill={agg['prefill_tps']}t/s", end="")
        if agg.get("tpot_ms"):
            print(f", TPOT median={agg['tpot_ms']['median']}ms, Decode={agg['decode_tps']}t/s")
        else:
            print("")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Single-sequence benchmark for M50")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server URL")
    parser.add_argument("--prompts", default="prompts/benchmark_prompts.json", help="Prompts JSON")
    parser.add_argument("--output", default="results/single.json", help="Output JSON")
    parser.add_argument("--warmup-only", action="store_true", help="Only run warmup")
    args = parser.parse_args()
    
    # Load prompts
    print("Loading prompts...")
    try:
        prompts_cfg = load_prompts(args.prompts)
    except Exception as e:
        print(f"Failed to load prompts from {args.prompts}: {e}")
        print("Generating prompts on the fly...")
        from prompt_generator import save_prompts_for_benchmark
        prompts_cfg = save_prompts_for_benchmark(args.prompts)
    
    if args.warmup_only:
        warmup_prompt = prompts_cfg.get("medium", prompts_cfg.get("short"))["prompt"]
        warmup(args.url, warmup_prompt, 10, 3)
        print("Warmup complete.")
        return
    
    # Define test matrix (matches test_plan.md Section 3.1)
    test_matrix = [
        # TTFT-focused (output=10)
        {"key": "short_t10", "runs": 10, "desc": "S1: 128in/10out TTFT"},
        {"key": "medium_t10", "runs": 10, "desc": "S2: 512in/10out TTFT"},
        {"key": "long_t10", "runs": 10, "desc": "S3: 1024in/10out TTFT"},
        {"key": "xl_t10", "runs": 10, "desc": "S4: 2048in/10out TTFT"},
        # Standard latency (output=128)
        {"key": "short", "runs": 10, "desc": "S5: 128in/128out"},
        {"key": "medium", "runs": 10, "desc": "S6: 512in/128out"},
        {"key": "long", "runs": 10, "desc": "S7: 1024in/128out"},
        {"key": "xl", "runs": 10, "desc": "S8: 2048in/128out"},
        # Long output
        {"key": "medium_out256", "runs": 10, "desc": "S9: 512in/256out"},
        {"key": "short_out512", "runs": 5, "desc": "S10: 128in/512out"},
    ]
    
    print("\n========================================")
    print("  Single-Sequence Benchmark Starting")
    print(f"  Target: {args.url}")
    print("========================================\n")
    
    results = run_benchmark_series(args.url, prompts_cfg, test_matrix)
    
    # Save results
    output = {
        "benchmark": "single_sequence",
        "url": args.url,
        "model": "qwen2.5-7b-q4_k_m",
        "device": "houmo_m50_lq50_24gb",
        "results": results,
    }
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n========================================")
    print(f"  Results saved to {args.output}")
    print("========================================")
    
    # Quick summary table
    print("\nSummary Table:")
    print(f"{'Test':<20} {'Input':>8} {'Output':>8} {'TTFT(ms)':>12} {'Prefill(t/s)':>14} {'TPOT(ms)':>12} {'Decode(t/s)':>12}")
    print("-" * 90)
    for r in results:
        tpot_str = f"{r['tpot_ms']['mean']:.1f}" if r.get("tpot_ms") else "N/A"
        dec_str = f"{r['decode_tps']:.1f}" if r.get("decode_tps") else "N/A"
        print(f"{r['test_id']:<20} {r['target_input_tokens']:>8} {r['target_output_tokens']:>8} "
              f"{r['ttft_ms']['mean']:>12.1f} {r['prefill_tps']:>14.1f} {tpot_str:>12} {dec_str:>12}")


if __name__ == "__main__":
    main()
