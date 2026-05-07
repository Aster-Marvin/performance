#!/usr/bin/env python3
"""
05_benchmark_context_v2.py
Long-context TTFT benchmark for M50 with server timings

Changes from v1:
- Fetch model info from /props API
- Use non-streaming mode to capture server timings for precise TTFT
- Add per-test warmup and robust statistics (median/trimmed mean)
- Add cooldown between runs for very long context (>16K)
"""

import argparse
import json
import time
import statistics
import requests
from typing import Dict, List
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


def measure_context_with_timings(url: str, prompt: str, n_predict: int = 10) -> Dict:
    """Measure TTFT using non-streaming mode to get server timings."""
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "stream": False,  # NON-STREAMING to get server timings
    }
    
    client_t0 = time.perf_counter()
    
    try:
        resp = requests.post(
            f"{url}/completion",
            json=payload,
            timeout=600,
        )
        resp.raise_for_status()
        client_t1 = time.perf_counter()
        
        data = resp.json()
        timings = data.get('timings', {})
        
        server_prompt_n = timings.get('prompt_n', 0)
        server_prompt_ms = timings.get('prompt_ms', 0)
        client_wall_ms = (client_t1 - client_t0) * 1000
        
        result = {
            "client_wall_ms": round(client_wall_ms, 3),
            "server_prompt_n": server_prompt_n,
            "server_prompt_ms": round(server_prompt_ms, 3),
        }
        
        return result
        
    except Exception as e:
        return {"error": str(e)}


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
    
    if n >= 5:
        trim_count = max(1, int(n * trim_percent))
        trimmed = sorted_vals[trim_count:-trim_count] if n > 2 * trim_count else sorted_vals
        stats["trimmed_mean_20"] = round(statistics.mean(trimmed), 3)
    
    return stats


def run_context_series(url: str, prompts_cfg: Dict, test_matrix: List[Dict]) -> List[Dict]:
    """Run long-context benchmark with server timings."""
    results = []
    total_tests = len(test_matrix)
    VERY_LONG_CONTEXT = 16384
    COOLDOWN_SEC = 5.0
    
    for idx, test in enumerate(test_matrix, 1):
        key = test["key"]
        runs = test.get("runs", 5)
        desc = test.get("desc", key)
        
        if key not in prompts_cfg:
            print(f"[{idx}/{total_tests}] SKIP: key '{key}' not found")
            continue
        
        cfg = prompts_cfg[key]
        prompt = cfg["prompt"]
        target_in = cfg.get("input_tokens", 0)
        
        is_very_long = target_in > VERY_LONG_CONTEXT
        cooldown_sec = COOLDOWN_SEC if is_very_long else 2.0
        
        print(f"\n[{idx}/{total_tests}] {desc}")
        print(f"  Input ~{target_in} tokens, Output 10, Runs={runs}")
        
        # Per-test warmup
        print(f"  Per-test warmup (2 runs, discarded)...")
        for w in range(2):
            m = measure_context_with_timings(url, prompt, 10)
            if "error" not in m:
                print(f"    Warmup {w+1}: Server_TTFT={m.get('server_prompt_ms', 0):.1f}ms")
            time.sleep(cooldown_sec if is_very_long and w < 1 else 0.5)
        
        # Measurements
        measurements = []
        for r in range(runs):
            m = measure_context_with_timings(url, prompt, 10)
            if "error" in m:
                print(f"    Run {r+1}: ERROR {m['error']}")
                continue
            
            # Calculate prefill TPS
            if m.get("server_prompt_ms", 0) > 0:
                m["prefill_tps"] = round(target_in / (m["server_prompt_ms"] / 1000), 2)
            
            measurements.append(m)
            print(f"    Run {r+1}: Server={m['server_prompt_ms']}ms, "
                  f"Client={m['client_wall_ms']}ms, Prefill={m.get('prefill_tps', 0):.0f}t/s")
            
            if r < runs - 1:
                time.sleep(cooldown_sec)
        
        if not measurements:
            continue
        
        # Statistics
        server_ttft_vals = [m.get("server_prompt_ms", 0) for m in measurements]
        client_wall_vals = [m.get("client_wall_ms", 0) for m in measurements]
        prefill_vals = [m.get("prefill_tps", 0) for m in measurements]
        
        agg = {
            "test_id": key,
            "description": desc,
            "target_input_tokens": target_in,
            "runs": len(measurements),
            "server_ttft_ms": compute_robust_stats(server_ttft_vals),
            "client_wall_ms": compute_robust_stats(client_wall_vals),
            "prefill_tps": compute_robust_stats(prefill_vals),
            "raw_measurements": measurements,
        }
        results.append(agg)
        
        print(f"  -> Results: Server_TTFT={agg['server_ttft_ms']['median']:.1f}ms, "
              f"Prefill={agg['prefill_tps']['median']:.0f}t/s")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Long-context benchmark v2 for M50 with server timings")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server URL")
    parser.add_argument("--prompts", default="prompts/benchmark_prompts.json", help="Prompts JSON")
    parser.add_argument("--output", default="results/context_v2.json", help="Output JSON")
    args = parser.parse_args()
    
    print("Fetching model info from server...")
    model_info = get_model_info(args.url)
    print(f"  Model: {model_info.get('model_name', 'unknown')}")
    if model_info.get("error"):
        print(f"  Warning: {model_info['error']}")
    
    try:
        prompts_cfg = load_prompts(args.prompts)
    except Exception:
        from prompt_generator import save_prompts_for_benchmark
        prompts_cfg = save_prompts_for_benchmark(args.prompts)
    
    test_matrix = [
        {"key": "ctx_4k", "runs": 5, "desc": "L1: 4096 context"},
        {"key": "ctx_8k", "runs": 5, "desc": "L2: 8192 context"},
        {"key": "ctx_16k", "runs": 3, "desc": "L3: 16384 context"},
        {"key": "ctx_32k", "runs": 3, "desc": "L4: 32768 context"},
    ]
    
    print("\n========================================")
    print("  Long-Context Benchmark v2 (Server Timings)")
    print("========================================\n")
    
    results = run_context_series(args.url, prompts_cfg, test_matrix)
    
    output = {
        "benchmark": "long_context_v2",
        "url": args.url,
        "model": model_info.get("model_name", "unknown"),
        "model_props": model_info,
        "device": "houmo_m50_lq50_24gb",
        "results": results,
    }
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n========================================")
    print(f"  Results saved to {args.output}")
    print("========================================")
    
    print("\nContext Scaling Summary:")
    print(f"{'Test':<15} {'Context':>10} {'Server_TTFT(ms)':>16} {'Prefill(t/s)':>14}")
    print("-" * 65)
    for r in results:
        print(f"{r['test_id']:<15} {r['target_input_tokens']:>10} "
              f"{r['server_ttft_ms']['median']:>16.1f} {r['prefill_tps']['median']:>14.0f}")


if __name__ == "__main__":
    main()
