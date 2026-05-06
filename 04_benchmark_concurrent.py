#!/usr/bin/env python3
"""
04_benchmark_concurrent.py
Concurrent throughput benchmark for M50 + Qwen2.5-7B
Measures total throughput and latency distribution under concurrent load.

Usage:
    python3 04_benchmark_concurrent.py --url http://127.0.0.1:8080 \
        --prompts prompts/benchmark_prompts.json \
        --output results/concurrent.json
"""

import argparse
import json
import time
import statistics
import requests
import concurrent.futures
from typing import Dict, List
from prompt_generator import load_prompts


def send_request(url: str, prompt: str, n_predict: int, client_id: int = 0) -> Dict:
    """Send a single blocking request and measure timing."""
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "stream": False,
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            f"{url}/completion",
            json=payload,
            timeout=300,
        )
        resp.raise_for_status()
        t1 = time.perf_counter()
        data = resp.json()
        
        # llama.cpp /completion JSON response contains timing info sometimes,
        # but we use wall-clock for consistency.
        generated = data.get("tokens_evaluated", 0)  # or content length estimation
        content = data.get("content", "")
        
        return {
            "client_id": client_id,
            "wall_time_ms": round((t1 - t0) * 1000, 3),
            "success": True,
            "tokens_generated": generated,
            "content_length": len(content),
        }
    except Exception as e:
        t1 = time.perf_counter()
        return {
            "client_id": client_id,
            "wall_time_ms": round((t1 - t0) * 1000, 3),
            "success": False,
            "error": str(e),
        }


def run_concurrent_test(
    url: str,
    prompt: str,
    n_predict: int,
    concurrency: int,
    total_requests: int,
) -> Dict:
    """
    Run concurrent load test.
    Issues total_requests split across concurrency workers.
    """
    print(f"\n  Concurrency={concurrency}, TotalRequests={total_requests}, Output={n_predict}")
    
    wall_start = time.perf_counter()
    results: List[Dict] = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for i in range(total_requests):
            future = executor.submit(send_request, url, prompt, n_predict, i)
            futures.append(future)
        
        for future in concurrent.futures.as_completed(futures):
            try:
                res = future.result()
                results.append(res)
            except Exception as e:
                results.append({"success": False, "error": str(e)})
    
    wall_end = time.perf_counter()
    wall_duration = wall_end - wall_start
    
    # Analyze
    success_results = [r for r in results if r.get("success")]
    fail_count = len(results) - len(success_results)
    
    if not success_results:
        return {
            "concurrency": concurrency,
            "total_requests": total_requests,
            "n_predict": n_predict,
            "success_rate": 0.0,
            "error": "All requests failed",
        }
    
    latencies = [r["wall_time_ms"] for r in success_results]
    total_tokens = sum(r.get("tokens_generated", n_predict) for r in success_results)
    
    # If server didn't return tokens_evaluated, estimate from n_predict
    if total_tokens == 0:
        total_tokens = len(success_results) * n_predict
    
    agg = {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "n_predict": n_predict,
        "success_count": len(success_results),
        "fail_count": fail_count,
        "success_rate": round(len(success_results) / len(results), 4),
        "wall_duration_sec": round(wall_duration, 3),
        "total_tokens_generated": total_tokens,
        "throughput_tps": round(total_tokens / wall_duration, 2),
        "latency_ms": {
            "mean": round(statistics.mean(latencies), 3),
            "median": round(statistics.median(latencies), 3),
            "min": round(min(latencies), 3),
            "max": round(max(latencies), 3),
            "p50": round(statistics.median(latencies), 3),
            "p95": round(sorted(latencies)[int(len(latencies) * 0.95)], 3) if len(latencies) > 1 else latencies[0],
            "p99": round(sorted(latencies)[int(len(latencies) * 0.99)], 3) if len(latencies) > 1 else latencies[0],
            "stdev": round(statistics.stdev(latencies), 3) if len(latencies) > 1 else 0,
        },
        "raw": results,
    }
    
    print(f"    Success: {agg['success_count']}/{total_requests}, "
          f"Throughput: {agg['throughput_tps']} t/s, "
          f"Latency(mean): {agg['latency_ms']['mean']}ms, "
          f"P95: {agg['latency_ms']['p95']}ms")
    return agg


def main():
    parser = argparse.ArgumentParser(description="Concurrent benchmark for M50")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server URL")
    parser.add_argument("--prompts", default="prompts/benchmark_prompts.json", help="Prompts JSON")
    parser.add_argument("--output", default="results/concurrent.json", help="Output JSON")
    args = parser.parse_args()
    
    print("Loading prompts...")
    try:
        prompts_cfg = load_prompts(args.prompts)
    except Exception:
        from prompt_generator import save_prompts_for_benchmark
        prompts_cfg = save_prompts_for_benchmark(args.prompts)
    
    # Test matrix from test_plan.md Section 3.2
    test_scenarios = [
        {"concurrency": 1, "input_key": "medium_t10", "output": 10, "total": 20, "desc": "C1: 1x 512in/10out (TTFT)"},
        {"concurrency": 1, "input_key": "medium", "output": 128, "total": 20, "desc": "C2: 1x 512in/128out"},
        {"concurrency": 2, "input_key": "medium", "output": 128, "total": 20, "desc": "C3: 2x 512in/128out"},
        {"concurrency": 4, "input_key": "medium", "output": 128, "total": 20, "desc": "C4: 4x 512in/128out"},
        {"concurrency": 8, "input_key": "medium", "output": 128, "total": 20, "desc": "C5: 8x 512in/128out"},
        {"concurrency": 4, "input_key": "medium_t10", "output": 10, "total": 40, "desc": "C6: 4x 512in/10out (high freq)"},
    ]
    
    print("\n========================================")
    print("  Concurrent Benchmark Starting")
    print(f"  Target: {args.url}")
    print("========================================\n")
    
    all_results = []
    for idx, scen in enumerate(test_scenarios, 1):
        print(f"[{idx}/{len(test_scenarios)}] {scen['desc']}")
        prompt = prompts_cfg[scen["input_key"]]["prompt"]
        result = run_concurrent_test(
            args.url, prompt, scen["output"],
            scen["concurrency"], scen["total"]
        )
        result["scenario_id"] = f"C{idx}"
        result["description"] = scen["desc"]
        result["input_tokens"] = prompts_cfg[scen["input_key"]]["input_tokens"]
        all_results.append(result)
        
        # Brief cooldown between tests
        time.sleep(2)
    
    output = {
        "benchmark": "concurrent",
        "url": args.url,
        "model": "qwen2.5-7b-q4_k_m",
        "device": "houmo_m50_lq50_24gb",
        "results": all_results,
    }
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n========================================")
    print(f"  Results saved to {args.output}")
    print("========================================")
    
    print("\nThroughput Summary:")
    print(f"{'Scenario':<25} {'Conc':>5} {'Out':>5} {'Succ%':>7} {'Thruput(t/s)':>14} {'LatMean(ms)':>13} {'LatP95(ms)':>12}")
    print("-" * 90)
    for r in all_results:
        print(f"{r['scenario_id']:<25} {r['concurrency']:>5} {r['n_predict']:>5} "
              f"{r['success_rate']*100:>6.1f}% {r['throughput_tps']:>14.1f} "
              f"{r['latency_ms']['mean']:>13.1f} {r['latency_ms']['p95']:>12.1f}")


if __name__ == "__main__":
    main()
