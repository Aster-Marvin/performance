#!/usr/bin/env python3
"""
04_benchmark_concurrent_v3.py
Concurrent throughput benchmark for M50

Changes from v2:
- Capture both client E2E timings AND server-side timings from response
- Compare wall-clock vs server-reported metrics to quantify HTTP overhead
"""

import argparse
import json
import time
import statistics
import requests
import concurrent.futures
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


def send_request_with_dual_timings(url: str, prompt: str, n_predict: int, client_id: int = 0) -> Dict:
    """
    Send request and capture BOTH client E2E and server timings.
    Uses non-streaming mode to get complete server timings.
    """
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "stream": False,  # NON-STREAMING to get complete timings
    }
    
    # Client-side start time (includes HTTP overhead)
    client_t0 = time.perf_counter()
    
    try:
        resp = requests.post(
            f"{url}/completion",
            json=payload,
            timeout=300,
        )
        resp.raise_for_status()
        
        # Client-side end time (after receiving full response)
        client_t1 = time.perf_counter()
        
        data = resp.json()
        content = data.get("content", "")
        
        # Extract server-side timings from response
        timings = data.get('timings', {})
        
        # Server-side metrics (pure compute, no HTTP overhead)
        server_prompt_n = timings.get('prompt_n', 0)        # Input tokens processed
        server_prompt_ms = timings.get('prompt_ms', 0)      # TTFT (server-side)
        server_predicted_n = timings.get('predicted_n', 0)  # Output tokens generated
        server_predicted_ms = timings.get('predicted_ms', 0) # Decode time
        
        # Fallback: estimate from content if timings missing
        if server_prompt_n == 0:
            server_prompt_n = len(prompt) // 4  # rough estimate
        if server_predicted_n == 0 and content:
            server_predicted_n = max(len(content) // 4, n_predict)
        
        # Calculate derived metrics
        client_wall_ms = (client_t1 - client_t0) * 1000
        http_overhead_ms = client_wall_ms - server_prompt_ms - server_predicted_ms if server_prompt_ms > 0 else 0
        
        # Server-side throughput calculations
        server_prefill_tps = (server_prompt_n / server_prompt_ms * 1000) if server_prompt_ms > 0 else 0
        server_decode_tps = ((server_predicted_n - 1) / server_predicted_ms * 1000) if server_predicted_ms > 0 and server_predicted_n > 1 else 0
        
        return {
            "client_id": client_id,
            "success": True,
            # Client E2E metrics (includes HTTP/network overhead)
            "client_wall_ms": round(client_wall_ms, 3),
            # Server pure compute metrics
            "server_prompt_n": server_prompt_n,
            "server_prompt_ms": round(server_prompt_ms, 3),
            "server_predicted_n": server_predicted_n,
            "server_predicted_ms": round(server_predicted_ms, 3),
            # Derived comparison metrics
            "http_overhead_ms": round(http_overhead_ms, 3),
            "http_overhead_pct": round(http_overhead_ms / client_wall_ms * 100, 1) if client_wall_ms > 0 else 0,
            # Throughput calculations
            "server_prefill_tps": round(server_prefill_tps, 2),
            "server_decode_tps": round(server_decode_tps, 2),
            "content_length": len(content),
        }
    except Exception as e:
        client_t1 = time.perf_counter()
        return {
            "client_id": client_id,
            "success": False,
            "client_wall_ms": round((client_t1 - client_t0) * 1000, 3),
            "error": str(e),
        }


def run_concurrent_test(
    url: str,
    prompt: str,
    n_predict: int,
    concurrency: int,
    total_requests: int,
    do_warmup: bool = True,
) -> Dict:
    """Run concurrent load test with dual timing capture."""
    print(f"\n  Concurrency={concurrency}, TotalRequests={total_requests}, Output={n_predict}")
    
    # Concurrent warmup
    if do_warmup and concurrency > 1:
        print(f"  Warming up with {concurrency} concurrent requests...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(send_request_with_dual_timings, url, prompt, n_predict, i)
                for i in range(concurrency)
            ]
            concurrent.futures.wait(futures)
        time.sleep(1)
        print(f"  Warmup complete, starting formal test...")
    
    wall_start = time.perf_counter()
    results: List[Dict] = []
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = []
        for i in range(total_requests):
            future = executor.submit(send_request_with_dual_timings, url, prompt, n_predict, i)
            futures.append(future)
        
        for future in concurrent.futures.as_completed(futures):
            try:
                res = future.result()
                results.append(res)
            except Exception as e:
                results.append({"success": False, "error": str(e)})
    
    wall_end = time.perf_counter()
    wall_duration = wall_end - wall_start
    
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
    
    # Aggregate client E2E latencies
    client_latencies = [r["client_wall_ms"] for r in success_results]
    
    # Aggregate server-side metrics
    server_ttft_vals = [r["server_prompt_ms"] for r in success_results]
    server_decode_vals = [r["server_decode_tps"] for r in success_results if r.get("server_decode_tps", 0) > 0]
    http_overhead_vals = [r["http_overhead_ms"] for r in success_results]
    
    # Total tokens (prefer server-reported count)
    total_tokens = sum(r.get("server_predicted_n", n_predict) for r in success_results)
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
        # Client E2E latency stats
        "client_latency_ms": {
            "mean": round(statistics.mean(client_latencies), 3),
            "median": round(statistics.median(client_latencies), 3),
            "min": round(min(client_latencies), 3),
            "max": round(max(client_latencies), 3),
            "p95": round(sorted(client_latencies)[int(len(client_latencies) * 0.95)], 3) if len(client_latencies) > 1 else client_latencies[0],
        },
        # Server-side pure compute stats
        "server_ttft_ms": {
            "mean": round(statistics.mean(server_ttft_vals), 3),
            "median": round(statistics.median(server_ttft_vals), 3),
            "min": round(min(server_ttft_vals), 3),
            "max": round(max(server_ttft_vals), 3),
        },
        # HTTP overhead analysis
        "http_overhead_ms": {
            "mean": round(statistics.mean(http_overhead_vals), 3),
            "median": round(statistics.median(http_overhead_vals), 3),
        },
        # Server throughput stats
        "server_decode_tps": {
            "mean": round(statistics.mean(server_decode_vals), 2) if server_decode_vals else 0,
            "median": round(statistics.median(server_decode_vals), 2) if server_decode_vals else 0,
        },
        "raw": results,
    }
    
    # Print dual-timing summary
    print(f"    Success: {agg['success_count']}/{total_requests}")
    print(f"    Client E2E: mean={agg['client_latency_ms']['mean']}ms, p95={agg['client_latency_ms']['p95']}ms")
    print(f"    Server TTFT: mean={agg['server_ttft_ms']['mean']}ms (pure compute)")
    print(f"    HTTP Overhead: mean={agg['http_overhead_ms']['mean']}ms ({agg['http_overhead_ms']['mean']/agg['client_latency_ms']['mean']*100:.1f}%)")
    print(f"    Decode TPS: mean={agg['server_decode_tps']['mean']}t/s")
    print(f"    Total Throughput: {agg['throughput_tps']} t/s")
    
    return agg


def main():
    parser = argparse.ArgumentParser(description="Concurrent benchmark v3 for M50 (dual timing)")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server URL")
    parser.add_argument("--prompts", default="prompts/benchmark_prompts.json", help="Prompts JSON")
    parser.add_argument("--output", default="results/concurrent_v3.json", help="Output JSON")
    parser.add_argument("--no-warmup", action="store_true", help="Skip concurrent warmup")
    args = parser.parse_args()
    
    # Fetch model info
    print("Fetching model info from server...")
    model_info = get_model_info(args.url)
    print(f"  Model: {model_info.get('model_name', 'unknown')}")
    print(f"  n_ctx: {model_info.get('n_ctx', 'unknown')}, slots: {model_info.get('total_slots', 'unknown')}")
    if model_info.get("error"):
        print(f"  Warning: {model_info['error']}")
    
    print("\nLoading prompts...")
    try:
        prompts_cfg = load_prompts(args.prompts)
    except Exception:
        from prompt_generator import save_prompts_for_benchmark
        prompts_cfg = save_prompts_for_benchmark(args.prompts)
    
    # Test matrix
    test_scenarios = [
        {"concurrency": 1, "input_key": "medium_t10", "output": 10, "total": 20, "desc": "C1: 1x 512in/10out (TTFT)"},
        {"concurrency": 1, "input_key": "medium", "output": 128, "total": 20, "desc": "C2: 1x 512in/128out"},
        {"concurrency": 2, "input_key": "medium", "output": 128, "total": 20, "desc": "C3: 2x 512in/128out"},
        {"concurrency": 4, "input_key": "medium", "output": 128, "total": 20, "desc": "C4: 4x 512in/128out"},
        {"concurrency": 8, "input_key": "medium", "output": 128, "total": 20, "desc": "C5: 8x 512in/128out"},
        {"concurrency": 4, "input_key": "medium_t10", "output": 10, "total": 40, "desc": "C6: 4x 512in/10out (high freq)"},
    ]
    
    print("\n========================================")
    print("  Concurrent Benchmark v3 Starting")
    print("  [Dual Timing: Client E2E + Server Compute]")
    print(f"  Target: {args.url}")
    print("========================================\n")
    
    all_results = []
    for idx, scen in enumerate(test_scenarios, 1):
        print(f"[{idx}/{len(test_scenarios)}] {scen['desc']}")
        prompt = prompts_cfg[scen["input_key"]]["prompt"]
        result = run_concurrent_test(
            args.url, prompt, scen["output"],
            scen["concurrency"], scen["total"],
            do_warmup=not args.no_warmup
        )
        result["scenario_id"] = f"C{idx}"
        result["description"] = scen["desc"]
        result["input_tokens"] = prompts_cfg[scen["input_key"]]["input_tokens"]
        all_results.append(result)
        time.sleep(2)
    
    output = {
        "benchmark": "concurrent_v3_dual_timing",
        "url": args.url,
        "model": model_info.get("model_name", "unknown"),
        "model_props": model_info,
        "device": "houmo_m50_lq50_24gb",
        "results": all_results,
    }
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n========================================")
    print(f"  Results saved to {args.output}")
    print("========================================")
    
    # Summary table with dual timings
    print("\nDual-Timing Summary (Client E2E | Server Compute):")
    print(f"{'Scenario':<25} {'Conc':>4} {'Client(ms)':>12} {'Server(ms)':>12} {'Overhead':>10} {'Decode(t/s)':>12}")
    print("-" * 90)
    for r in all_results:
        if r.get('client_latency_ms'):
            client_mean = r['client_latency_ms']['mean']
            server_mean = r['server_ttft_ms']['mean']
            overhead_pct = (client_mean - server_mean) / client_mean * 100 if client_mean > 0 else 0
            decode_tps = r.get('server_decode_tps', {}).get('mean', 0)
            print(f"{r['scenario_id']:<25} {r['concurrency']:>4} "
                  f"{client_mean:>12.1f} {server_mean:>12.1f} "
                  f"{overhead_pct:>9.1f}% {decode_tps:>12.1f}")


if __name__ == "__main__":
    main()
