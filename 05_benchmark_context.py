#!/usr/bin/env python3
"""
05_benchmark_context.py
Long-context TTFT benchmark for M50 + Qwen2.5-7B
Measures how TTFT scales with context length up to 32K.
All tests use output=10 to isolate prefill cost.

Usage:
    python3 05_benchmark_context.py --url http://127.0.0.1:8080 \
        --prompts prompts/benchmark_prompts.json \
        --output results/context.json
"""

import argparse
import json
import time
import statistics
import requests
from typing import Dict, List
from prompt_generator import load_prompts


def measure_context_ttft(url: str, prompt: str, n_predict: int = 10) -> Dict:
    """Measure TTFT for a given long prompt with short output."""
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "stream": True,
    }
    
    t_start = time.perf_counter()
    t_first = None
    
    try:
        resp = requests.post(
            f"{url}/completion",
            json=payload,
            stream=True,
            timeout=600,  # longer timeout for huge prefill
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
                    break
                if "content" in chunk and t_first is None:
                    t_first = time.perf_counter()
                    break  # We only need TTFT for this test
        
        if t_first is None:
            t_first = time.perf_counter()
            
    except Exception as e:
        return {"error": str(e)}
    
    ttft = t_first - t_start
    return {
        "ttft_ms": round(ttft * 1000, 3),
        "prefill_tps": None,  # computed later with token estimate
    }


def run_context_series(url: str, prompts_cfg: Dict, test_matrix: List[Dict]) -> List[Dict]:
    results = []
    
    print("Warming up with medium context...")
    if "medium" in prompts_cfg:
        try:
            measure_context_ttft(url, prompts_cfg["medium"]["prompt"], 10)
            time.sleep(1)
            measure_context_ttft(url, prompts_cfg["medium"]["prompt"], 10)
            time.sleep(1)
        except Exception as e:
            print(f"  Warmup warning: {e}")
    
    total = len(test_matrix)
    for idx, test in enumerate(test_matrix, 1):
        key = test["key"]
        runs = test.get("runs", 5)
        desc = test.get("desc", key)
        
        if key not in prompts_cfg:
            print(f"[{idx}/{total}] SKIP: key '{key}' not found")
            continue
        
        cfg = prompts_cfg[key]
        prompt = cfg["prompt"]
        target_in = cfg.get("input_tokens", 0)
        
        print(f"\n[{idx}/{total}] {desc}")
        print(f"  Input ~{target_in} tokens, Output 10, Runs={runs}")
        
        measurements = []
        for r in range(runs):
            m = measure_context_ttft(url, prompt, 10)
            if "error" in m:
                print(f"    Run {r+1}: ERROR {m['error']}")
                continue
            # Estimate prefill throughput
            m["prefill_tps"] = round(target_in / (m["ttft_ms"] / 1000), 2)
            measurements.append(m)
            print(f"    Run {r+1}: TTFT={m['ttft_ms']}ms, Prefill={m['prefill_tps']}t/s")
            
            # Cooldown between long-context runs to let caches settle
            time.sleep(2)
        
        if not measurements:
            print(f"  -> All runs failed for {key}")
            continue
        
        ttft_vals = [m["ttft_ms"] for m in measurements]
        prefill_vals = [m["prefill_tps"] for m in measurements]
        
        agg = {
            "test_id": key,
            "description": desc,
            "target_input_tokens": target_in,
            "runs": len(measurements),
            "ttft_ms": {
                "mean": round(statistics.mean(ttft_vals), 3),
                "median": round(statistics.median(ttft_vals), 3),
                "min": round(min(ttft_vals), 3),
                "max": round(max(ttft_vals), 3),
                "stdev": round(statistics.stdev(ttft_vals), 3) if len(ttft_vals) > 1 else 0,
            },
            "prefill_tps": {
                "mean": round(statistics.mean(prefill_vals), 2),
                "median": round(statistics.median(prefill_vals), 2),
                "min": round(min(prefill_vals), 2),
                "max": round(max(prefill_vals), 2),
            },
            "raw_measurements": measurements,
        }
        results.append(agg)
        print(f"  -> Aggregate: TTFT mean={agg['ttft_ms']['mean']}ms, Prefill={agg['prefill_tps']['mean']}t/s")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Long-context benchmark for M50")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server URL")
    parser.add_argument("--prompts", default="prompts/benchmark_prompts.json", help="Prompts JSON")
    parser.add_argument("--output", default="results/context.json", help="Output JSON")
    args = parser.parse_args()
    
    print("Loading prompts...")
    try:
        prompts_cfg = load_prompts(args.prompts)
    except Exception:
        from prompt_generator import save_prompts_for_benchmark
        prompts_cfg = save_prompts_for_benchmark(args.prompts)
    
    # Test matrix from test_plan.md Section 3.3
    test_matrix = [
        {"key": "ctx_4k", "runs": 5, "desc": "L1: 4096 context"},
        {"key": "ctx_8k", "runs": 5, "desc": "L2: 8192 context"},
        {"key": "ctx_16k", "runs": 3, "desc": "L3: 16384 context"},
        {"key": "ctx_32k", "runs": 3, "desc": "L4: 32768 context"},
    ]
    
    print("\n========================================")
    print("  Long-Context Benchmark Starting")
    print(f"  Target: {args.url}")
    print("========================================\n")
    
    results = run_context_series(args.url, prompts_cfg, test_matrix)
    
    output = {
        "benchmark": "long_context",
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
    
    print("\nContext Scaling Summary:")
    print(f"{'Test':<15} {'Context':>10} {'TTFT(ms)':>12} {'Prefill(t/s)':>14}")
    print("-" * 60)
    for r in results:
        print(f"{r['test_id']:<15} {r['target_input_tokens']:>10} {r['ttft_ms']['mean']:>12.1f} {r['prefill_tps']['mean']:>14.1f}")


if __name__ == "__main__":
    main()
