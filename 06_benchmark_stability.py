#!/usr/bin/env python3
"""
06_benchmark_stability.py
Stability and Power Efficiency benchmark for M50.

T1: 1 hour, medium load (512in/128out, 2s interval)
T2: 4 hours, full load (4 concurrency, 512in/10out, no interval)
"""

import argparse
import json
import time
import statistics
import requests
import threading
import subprocess
import re
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional
from prompt_generator import load_prompts


class HWMonitor:
    def __init__(self, interval: float = 5.0):
        self.interval = interval
        self.history = []
        self.stop_event = threading.Event()
        self.lock = threading.Lock()

    def _parse_smi_output(self, output: str) -> Dict:
        data = {}
        # Simple regex matching for key metrics
        patterns = {
            "ipu_load": r"IPU_Load\s+:\s+([\d.]+)\s*%",
            "ipu_util": r"Average_Util\s+:\s+([\d.]+)\s*%",
            "mem_free": r"DDR_Memory_Free\s+:\s+([\d.]+)MB",
            "temp_core0": r"Core0\s+:\s+([\d.]+)\s*C",
            "temp_core1": r"Core1\s+:\s+([\d.]+)\s*C",
            "temp_ddr_max": r"DDR\d\s+:\s+([\d.]+)\s*C", # Will find all, we take max
            "power": r"Board_Power\s+:\s+([\d.]+)\s*W"
        }
        
        for key, pattern in patterns.items():
            if key == "temp_ddr_max":
                matches = re.findall(pattern, output)
                if matches:
                    data[key] = max(float(m) for m in matches)
            else:
                match = re.search(pattern, output)
                if match:
                    data[key] = float(match.group(1))
        
        data["timestamp"] = time.time()
        return data

    def monitor_loop(self):
        while not self.stop_event.is_set():
            try:
                res = subprocess.run(["hm_smi", "-a"], capture_output=True, text=True, timeout=5)
                if res.returncode == 0:
                    metrics = self._parse_smi_output(res.stdout)
                    with self.lock:
                        self.history.append(metrics)
            except Exception as e:
                print(f"[Monitor Error] {e}")
            
            time.sleep(self.interval)

    def start(self):
        self.thread = threading.Thread(target=self.monitor_loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2)

    def get_summary(self) -> Dict:
        with self.lock:
            if not self.history:
                return {}
            
            powers = [h["power"] for h in self.history if "power" in h]
            temps = [max(h.get("temp_core0", 0), h.get("temp_core1", 0)) for h in self.history]
            mem_frees = [h["mem_free"] for h in self.history if "mem_free" in h]
            
            return {
                "power_avg_w": round(statistics.mean(powers), 2) if powers else 0,
                "power_max_w": round(max(powers), 2) if powers else 0,
                "temp_max_c": round(max(temps), 1) if temps else 0,
                "mem_free_min_mb": round(min(mem_frees), 2) if mem_frees else 0,
                "sample_count": len(self.history)
            }


def send_request(url: str, prompt: str, n_predict: int) -> Dict:
    payload = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": 0.0,
        "stream": False,
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(f"{url}/completion", json=payload, timeout=300)
        resp.raise_for_status()
        t1 = time.perf_counter()
        data = resp.json()
        timings = data.get('timings', {})
        
        return {
            "success": True,
            "wall_ms": (t1 - t0) * 1000,
            "tokens": timings.get('predicted_n', n_predict),
            "ttft_ms": timings.get('prompt_ms', 0),
            "decode_ms": timings.get('predicted_ms', 0),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def run_stability_test(args, prompt, n_predict, mode_name):
    duration = args.duration
    concurrency = args.concurrency
    interval = args.interval
    
    print(f"\n>>> Starting Stability Test {mode_name}")
    print(f"    Duration: {duration}s, Concurrency: {concurrency}, Interval: {interval}s")
    
    monitor = HWMonitor(interval=5.0)
    monitor.start()
    
    start_time = time.time()
    end_time = start_time + duration
    
    results = []
    
    def worker():
        while time.time() < end_time:
            res = send_request(args.url, prompt, n_predict)
            results.append(res)
            if interval > 0:
                time.sleep(interval)

    if concurrency == 1:
        worker()
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            for _ in range(concurrency):
                executor.submit(worker)
            
            # Keep main thread alive to print progress
            while time.time() < end_time:
                elapsed = time.time() - start_time
                percent = min(100.0, (elapsed / duration) * 100)
                success_count = sum(1 for r in results if r.get("success"))
                print(f"\r    Progress: {percent:.1f}% | Success: {success_count} | Elapsed: {int(elapsed)}s", end="")
                time.sleep(10)
    
    print("\n>>> Test Complete. Gathering results...")
    monitor.stop()
    
    hw_summary = monitor.get_summary()
    success_results = [r for r in results if r.get("success")]
    
    total_tokens = sum(r["tokens"] for r in success_results)
    actual_duration = time.time() - start_time
    
    tps = total_tokens / actual_duration if actual_duration > 0 else 0
    ttfts = [r["ttft_ms"] for r in success_results if r["ttft_ms"] > 0]
    
    report = {
        "mode": mode_name,
        "concurrency": concurrency,
        "target_duration_sec": duration,
        "actual_duration_sec": round(actual_duration, 2),
        "total_requests": len(results),
        "success_count": len(success_results),
        "success_rate": round(len(success_results) / len(results), 4) if results else 0,
        "total_tokens": total_tokens,
        "throughput_tps": round(tps, 2),
        "avg_ttft_ms": round(statistics.mean(ttfts), 2) if ttfts else 0,
        "hw_metrics": hw_summary,
        "perf_per_watt": round(tps / hw_summary["power_avg_w"], 3) if hw_summary.get("power_avg_w") else 0
    }
    
    return report

def main():
    parser = argparse.ArgumentParser(description="M50 Stability Benchmark")
    parser.add_argument("--url", default="http://127.0.0.1:8080", help="Server URL")
    parser.add_argument("--mode", choices=["T1", "T2", "both"], default="both", help="T1 (1h med) or T2 (4h full)")
    parser.add_argument("--output", default="results/stability.json", help="Output file")
    parser.add_argument("--prompts", default="prompts/benchmark_prompts.json", help="Prompts JSON")
    parser.add_argument("--duration", type=int, help="Override duration (sec)")
    args = parser.parse_args()

    try:
        prompts_cfg = load_prompts(args.prompts)
    except Exception:
        from prompt_generator import save_prompts_for_benchmark
        prompts_cfg = save_prompts_for_benchmark(args.prompts)
    
    final_results = []
    
    # Define scenarios
    scenarios = []
    if args.mode in ["T1", "both"]:
        scenarios.append({
            "id": "T1",
            "duration": args.duration or 3600,
            "concurrency": 1,
            "input_key": "medium",
            "output": 128,
            "interval": 2.0
        })
    
    if args.mode in ["T2", "both"]:
        scenarios.append({
            "id": "T2",
            "duration": args.duration or 14400,
            "concurrency": 4,
            "input_key": "medium_t10",
            "output": 10,
            "interval": 0.0
        })

    for s in scenarios:
        # Update args with scenario values for the helper function
        args.duration = s["duration"]
        args.concurrency = s["concurrency"]
        args.interval = s["interval"]
        
        prompt = prompts_cfg[s["input_key"]]["prompt"]
        report = run_stability_test(args, prompt, s["output"], s["id"])
        final_results.append(report)
        
        print(f"\n--- {s['id']} Result ---")
        print(f"TPS: {report['throughput_tps']}")
        print(f"Avg Power: {report['hw_metrics']['power_avg_w']} W")
        print(f"Max Temp: {report['hw_metrics']['temp_max_c']} C")
        print(f"Perf/Watt: {report['perf_per_watt']}")
        
        if s != scenarios[-1]:
            print("\nCooling down for 60s...")
            time.sleep(60)

    with open(args.output, "w") as f:
        json.dump({"benchmark": "stability_v1", "results": final_results}, f, indent=2)

if __name__ == "__main__":
    main()
