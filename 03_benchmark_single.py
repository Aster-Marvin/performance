#!/usr/bin/env python3
"""
03_benchmark_single_v3.py
Single-sequence latency benchmark for M50

Changes from v2:
- Add cooldown between runs for long-output tests (>256 tokens) to prevent thermal throttling
"""

import argparse
import json
import time
import statistics
import requests
from typing import Dict, List
from prompt_generator import load_prompts


# NEW: Configuration for long output detection and cooldown
LONG_OUTPUT_THRESHOLD = 256  # tokens
COOLDOWN_SECONDS = 3.0       # seconds between runs for long output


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


def measure_single_stream(url: str, prompt: str, n_predict: int) -> Dict:
    """Measure a single request using streaming API for precise TTFT."""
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
    
    result = {
        "ttft_ms": round(ttft * 1000, 3),
        "total_time_ms": round(total_time * 1000, 3),
        "decode_time_ms": round(decode_time * 1000, 3),
        "tokens_generated": token_count,
    }
    
    if token_count > 1 and decode_time > 0:
        result["tpot_ms"] = round((decode_time / (token_count - 1)) * 1000, 3)
        result["decode_tps"] = round((token_count - 1) / decode_time, 2)
    else:
        result["tpot_ms"] = None
        result["decode_tps"] = None
    
    return result


def compute_robust_stats(values: List[float], trim_percent: float = 0.2) -> Dict:
    """Compute robust statistics with median and trimmed mean."""
    if not values:
        return {}
    
    n = len(values)
    sorted_vals = sorted(values)
    
    stats = {
        "mean": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "stdev": round(statistics.stdev(values), 3) if n > 1 else 0,
        "count": n,
    }
    
    stats["p50"] = stats["median"]
    stats["p95"] = round(sorted_vals[int(n * 0.95)] if n > 1 else values[0], 3)
    stats["p99"] = round(sorted_vals[int(n * 0.99)] if n > 1 else values[0], 3)
    
    if n >= 5:
        trim_count = max(1, int(n * trim_percent))
        trimmed = sorted_vals[trim_count:-trim_count] if n > 2 * trim_count else sorted_vals
        stats["trimmed_mean_20"] = round(statistics.mean(trimmed), 3)
        stats["trimmed_count"] = len(trimmed)
    else:
        stats["trimmed_mean_20"] = stats["mean"]
        stats["trimmed_count"] = n
    
    return stats


def run_benchmark_series(url: str, prompts_cfg: Dict, test_matrix: List[Dict]) -> List[Dict]:
    """Run benchmark with per-test warmup, robust statistics, and long-output cooldown."""
    results = []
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
        
        # NEW: Detect long output tests requiring cooldown
        is_long_output = target_out > LONG_OUTPUT_THRESHOLD
        cooldown_sec = COOLDOWN_SECONDS if is_long_output else 0.0
        
        print(f"\n[{idx}/{total_tests}] {desc}")
        print(f"  Input ~{target_in} tokens, Output {target_out} tokens, Runs={runs}")
        if is_long_output:
            print(f"  [Long output detected: {cooldown_sec}s cooldown between runs]")
        
        # Per-test warmup
        print(f"  Per-test warmup (2 runs, discarded)...")
        for w in range(2):
            m = measure_single_stream(url, prompt, target_out)
            status = f"    Warmup {w+1}:"
            if "error" not in m:
                status += f" TTFT={m['ttft_ms']:.1f}ms"
                if m.get("tpot_ms"):
                    status += f", TPOT={m['tpot_ms']:.1f}ms"
                status += " (discarded)"
            else:
                status += f" ERROR {m['error']}"
            print(status)
            # NEW: Cooldown after warmup runs for long output
            if is_long_output and w < 1:  # After first warmup, before second
                time.sleep(cooldown_sec)
        
        # Brief pause before actual measurements
        if is_long_output:
            time.sleep(cooldown_sec)
        else:
            time.sleep(0.5)
        
        # Actual measurements
        measurements = []
        for r in range(runs):
            m = measure_single_stream(url, prompt, target_out)
            if "error" in m:
                print(f"    Run {r+1}: ERROR {m['error']}")
                continue
            measurements.append(m)
            if runs <= 20:
                status = f"    Run {r+1}: TTFT={m['ttft_ms']:.1f}ms"
                if m.get("tpot_ms"):
                    status += f", TPOT={m['tpot_ms']:.1f}ms, Decode={m['decode_tps']:.1f}t/s"
                print(status)
            
            # NEW: Cooldown between runs for long output
            if is_long_output and r < runs - 1:
                time.sleep(cooldown_sec)
        
        if not measurements:
            print(f"  -> All runs failed for {key}")
            continue
        
        # Robust statistics
        ttft_vals = [m["ttft_ms"] for m in measurements]
        ttft_stats = compute_robust_stats(ttft_vals, trim_percent=0.2)
        
        median_ttft = ttft_stats["median"]
        prefill_tps = round(target_in / (median_ttft / 1000), 2) if median_ttft > 0 else 0
        
        agg = {
            "test_id": key,
            "description": desc,
            "target_input_tokens": target_in,
            "target_output_tokens": target_out,
            "runs": len(measurements),
            "ttft_ms": ttft_stats,
            "prefill_tps": prefill_tps,
            "raw_measurements": measurements,
        }
        
        # TPOT stats
        tpot_vals = [m["tpot_ms"] for m in measurements if m.get("tpot_ms")]
        if tpot_vals:
            tpot_stats = compute_robust_stats(tpot_vals, trim_percent=0.2)
            agg["tpot_ms"] = tpot_stats
            decode_vals = [m["decode_tps"] for m in measurements if m.get("decode_tps")]
            decode_stats = compute_robust_stats(decode_vals, trim_percent=0.2)
            agg["decode_tps"] = {
                "mean": decode_stats["mean"],
                "median": decode_stats["median"],
                "trimmed_mean_20": decode_stats.get("trimmed_mean_20", decode_stats["mean"]),
            }
        else:
            agg["tpot_ms"] = None
            agg["decode_tps"] = None
        
        results.append(agg)
        
        # Summary
        print(f"  -> Results (robust stats):")
        print(f"      TTFT: median={ttft_stats['median']}ms, trimmed_mean={ttft_stats.get('trimmed_mean_20', ttft_stats['mean'])}ms")
        print(f"      Prefill: {prefill_tps} t/s (median-based)")
        if agg.get("tpot_ms"):
            print(f"      TPOT: median={agg['tpot_ms']['median']}ms, Decode: median={agg['decode_tps']['median']}t/s")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Single-sequence benchmark v3 for M50 (with long-output cooldown)")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server URL")
    parser.add_argument("--prompts", default="prompts/benchmark_prompts.json", help="Prompts JSON")
    parser.add_argument("--output", default="results/single.json", help="Output JSON")
    # NEW: Optional cooldown override
    parser.add_argument("--long-output-threshold", type=int, default=256, help="Output length threshold for cooldown (default: 256)")
    parser.add_argument("--cooldown-sec", type=float, default=3.0, help="Cooldown seconds between long-output runs (default: 3.0)")
    parser.add_argument("--memory-bw-only", action="store_true", help="Run only memory bandwidth tests (M1-M3)")
    args = parser.parse_args()
    
    # Apply command-line overrides
    global LONG_OUTPUT_THRESHOLD, COOLDOWN_SECONDS
    LONG_OUTPUT_THRESHOLD = args.long_output_threshold
    COOLDOWN_SECONDS = args.cooldown_sec
    
    # Fetch model info
    print("Fetching model info from server...")
    model_info = get_model_info(args.url)
    print(f"  Model: {model_info.get('model_name', 'unknown')}")
    print(f"  n_ctx: {model_info.get('n_ctx', 'unknown')}, slots: {model_info.get('total_slots', 'unknown')}")
    if model_info.get("error"):
        print(f"  Warning: {model_info['error']}")
    print(f"  Long output threshold: {LONG_OUTPUT_THRESHOLD} tokens, Cooldown: {COOLDOWN_SECONDS}s")
    
    # Load prompts
    print("\nLoading prompts...")
    try:
        prompts_cfg = load_prompts(args.prompts)
    except Exception as e:
        print(f"Failed to load prompts from {args.prompts}: {e}")
        from prompt_generator import save_prompts_for_benchmark
        prompts_cfg = save_prompts_for_benchmark(args.prompts)
    
    # Define test matrices
    MEMORY_BW_TESTS = [
        {"key": "minimal_512out", "runs": 5, "desc": "M1: 10in/512out Memory BW"},
        {"key": "minimal_1024out", "runs": 3, "desc": "M2: 10in/1024out Memory BW"},
        {"key": "minimal_2048out", "runs": 3, "desc": "M3: 10in/2048out Memory BW"},
    ]
    
    FULL_TEST_MATRIX = [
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
        # Memory bandwidth tests
        {"key": "minimal_512out", "runs": 5, "desc": "M1: 10in/512out Memory BW"},
        {"key": "minimal_1024out", "runs": 3, "desc": "M2: 10in/1024out Memory BW"},
        {"key": "minimal_2048out", "runs": 3, "desc": "M3: 10in/2048out Memory BW"},
    ]
    
    # Select test matrix based on mode
    test_matrix = MEMORY_BW_TESTS if args.memory_bw_only else FULL_TEST_MATRIX
    
    print("\n========================================")
    print("  Single-Sequence Benchmark v3 Starting")
    print(f"  Target: {args.url}")
    print("========================================\n")
    
    results = run_benchmark_series(args.url, prompts_cfg, test_matrix)
    
    # Save results
    output = {
        "benchmark": "single_sequence_v3",
        "url": args.url,
        "model": model_info.get("model_name", "unknown"),
        "model_props": model_info,
        "device": "houmo_m50_lq50_24gb",
        "cooldown_config": {
            "long_output_threshold": LONG_OUTPUT_THRESHOLD,
            "cooldown_seconds": COOLDOWN_SECONDS,
        },
        "results": results,
    }
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n========================================")
    print(f"  Results saved to {args.output}")
    print("========================================")
    
    # Summary table
    print("\nSummary Table (Median values):")
    print(f"{'Test':<20} {'Input':>8} {'Output':>8} {'TTFT(ms)':>12} {'Prefill(t/s)':>14} {'TPOT(ms)':>12} {'Decode(t/s)':>12}")
    print("-" * 90)
    for r in results:
        ttft_median = r['ttft_ms']['median']
        tpot_str = f"{r['tpot_ms']['median']:.1f}" if r.get("tpot_ms") else "N/A"
        dec_str = f"{r['decode_tps']['median']:.1f}" if r.get("decode_tps") else "N/A"
        print(f"{r['test_id']:<20} {r['target_input_tokens']:>8} {r['target_output_tokens']:>8} "
              f"{ttft_median:>12.1f} {r['prefill_tps']:>14.1f} {tpot_str:>12} {dec_str:>12}")


if __name__ == "__main__":
    main()
