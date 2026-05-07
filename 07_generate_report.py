#!/usr/bin/env python3
"""
07_generate_report.py
Generates a comprehensive performance report in Markdown format for M50 + Qwen2.5-7B.
Aggregates results from single, concurrent, context, and stability benchmarks.
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

def load_json(path: str) -> Optional[Dict]:
    """Safely load JSON from a file."""
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None

def format_val(val, fmt=".2f", suffix=""):
    """Format a value with a suffix, handling None."""
    if val is None:
        return "N/A"
    try:
        return f"{float(val):{fmt}}{suffix}"
    except (ValueError, TypeError):
        return str(val)

def get_stats(stats_dict, key='median'):
    """Extract a specific statistic from a stats dictionary."""
    if not isinstance(stats_dict, dict):
        return None
    return stats_dict.get(key)

def generate_single_latency_table(data: Dict) -> str:
    """Generate table for Single Sequence Latency (S1-S10)."""
    if not data or "results" not in data:
        return "No single sequence latency data available.\n"
    
    header = "| 测试ID | 输入 | 输出 | TTFT (ms) | Prefill (t/s) | TPOT (ms) | Decode (t/s) |\n"
    separator = "|--------|------|------|-----------|---------------|-----------|--------------|\n"
    rows = []
    
    # Filter for S1-S10
    s_results = []
    for r in data["results"]:
        tid = r.get("test_id", "")
        desc = r.get("description", "")
        # Extract SX from description if it starts with "SX:"
        if desc.startswith("S") and ":" in desc:
            prefix = desc.split(":")[0].strip()
            if prefix[1:].isdigit():
                r["_display_id"] = prefix
                s_results.append(r)
        elif tid.startswith("S"):
            r["_display_id"] = tid
            s_results.append(r)

    # Sort by test_id numeric part if possible
    try:
        s_results.sort(key=lambda x: int(x["_display_id"][1:]) if x["_display_id"][1:].isdigit() else 0)
    except:
        pass

    for r in s_results:
        tid = r.get("_display_id", "N/A")
        target_in = r.get("target_input_tokens", 0)
        target_out = r.get("target_output_tokens", 0)
        
        # Handle streaming vs non_streaming
        if r.get("mode") == "non_streaming":
            ttft = get_stats(r.get("server_ttft_ms"), "median")
            tpot = get_stats(r.get("server_tpot_ms"), "median")
            decode_tps = get_stats(r.get("server_decode_tps"), "median")
        else:
            ttft = get_stats(r.get("ttft_ms"), "median")
            tpot = get_stats(r.get("tpot_ms"), "median")
            decode_tps = get_stats(r.get("decode_tps"), "median")
        
        prefill_tps = r.get("prefill_tps")
        
        row = f"| {tid} | {target_in} | {target_out} | {format_val(ttft, '.1f')} | {format_val(prefill_tps, '.1f')} | {format_val(tpot, '.1f')} | {format_val(decode_tps, '.1f')} |"
        rows.append(row)
    
    return header + separator + "\n".join(rows) + "\n"

def generate_memory_bw_table(data: Dict) -> str:
    """Generate table for Memory Bandwidth (M1-M3)."""
    if not data or "results" not in data:
        return "No memory bandwidth data available.\n"
    
    header = "| 测试ID | 输入 | 输出 | TPOT (ms) | Decode (t/s) | 备注 |\n"
    separator = "|--------|------|------|-----------|--------------|------|\n"
    rows = []
    
    m_results = [r for r in data["results"] if r.get("test_id", "").startswith("M") or "Memory BW" in r.get("description", "")]
    
    for r in m_results:
        tid = r.get("test_id", "N/A")
        # Map back to M IDs if needed (benchmark script might use 'minimal_512out')
        if "M1" in r.get("description", ""): tid = "M1"
        elif "M2" in r.get("description", ""): tid = "M2"
        elif "M3" in r.get("description", ""): tid = "M3"

        target_in = r.get("target_input_tokens", 0)
        target_out = r.get("target_output_tokens", 0)
        
        if r.get("mode") == "non_streaming":
            tpot = get_stats(r.get("server_tpot_ms"), "median")
            decode_tps = get_stats(r.get("server_decode_tps"), "median")
        else:
            tpot = get_stats(r.get("tpot_ms"), "median")
            decode_tps = get_stats(r.get("decode_tps"), "median")
            
        row = f"| {tid} | {target_in} | {target_out} | {format_val(tpot, '.1f')} | {format_val(decode_tps, '.1f')} | 纯解码访存测试 |"
        rows.append(row)
        
    return header + separator + "\n".join(rows) + "\n"

def generate_concurrent_table(data: Dict) -> str:
    """Generate table for Concurrent Throughput (C1-C6)."""
    if not data or "results" not in data:
        return "No concurrent throughput data available.\n"
    
    header = "| 测试ID | 并发数 | 输入 | 输出 | 成功率 | 总吞吐 (TPS) | 平均TTFT (ms) |\n"
    separator = "|--------|--------|------|------|--------|--------------|---------------|\n"
    rows = []
    
    results = data["results"]
    for r in results:
        tid = r.get("scenario_id", "N/A")
        conc = r.get("concurrency", 0)
        tin = r.get("input_tokens", 0)
        tout = r.get("n_predict", 0)
        sr = r.get("success_rate", 0) * 100
        tps = r.get("throughput_tps", 0)
        ttft = get_stats(r.get("server_ttft_ms"), "mean") # Using mean for concurrent
        
        row = f"| {tid} | {conc} | {tin} | {tout} | {sr:.1f}% | {format_val(tps, '.1f')} | {format_val(ttft, '.1f')} |"
        rows.append(row)
        
    return header + separator + "\n".join(rows) + "\n"

def generate_context_table(data: Dict) -> str:
    """Generate table for Long Context (L1-L4)."""
    if not data or "results" not in data:
        return "No long context data available.\n"
    
    header = "| 测试ID | 上下文长度 | 输出 | TTFT (ms) | Prefill (t/s) |\n"
    separator = "|--------|------------|------|-----------|---------------|\n"
    rows = []
    
    results = data["results"]
    for idx, r in enumerate(results, 1):
        tid = f"L{idx}"
        ctx = r.get("target_input_tokens", 0)
        tout = 10
        ttft = get_stats(r.get("server_ttft_ms"), "median")
        prefill = get_stats(r.get("prefill_tps"), "median")
        
        row = f"| {tid} | {ctx} | {tout} | {format_val(ttft, '.1f')} | {format_val(prefill, '.1f')} |"
        rows.append(row)
        
    return header + separator + "\n".join(rows) + "\n"

def generate_stability_table(data: Dict) -> str:
    """Generate table for Stability and Efficiency (T1-T2)."""
    if not data or "results" not in data:
        return "No stability data available.\n"
    
    header = "| 测试ID | 持续时间 | 模式 | 成功率 | 平均TPS | 平均功耗 (W) | 最高温度 (C) | 能效比 (TPS/W) |\n"
    separator = "|--------|----------|------|--------|---------|--------------|--------------|----------------|\n"
    rows = []
    
    results = data["results"]
    for r in results:
        tid = r.get("mode", "N/A")
        dur = r.get("actual_duration_sec", 0)
        mode_desc = "中等负载" if tid == "T1" else "满载"
        sr = r.get("success_rate", 0) * 100
        tps = r.get("throughput_tps", 0)
        hw = r.get("hw_metrics", {})
        pwr = hw.get("power_avg_w", 0)
        temp = hw.get("temp_max_c", 0)
        eff = r.get("perf_per_watt", 0)
        
        # Duration format H:M:S
        h = int(dur // 3600)
        m = int((dur % 3600) // 60)
        s = int(dur % 60)
        dur_str = f"{h}h{m}m{s}s" if h > 0 else f"{m}m{s}s"

        row = f"| {tid} | {dur_str} | {mode_desc} | {sr:.1f}% | {format_val(tps, '.2f')} | {format_val(pwr, '.1f')} | {format_val(temp, '.1f')} | {format_val(eff, '.3f')} |"
        rows.append(row)
        
    return header + separator + "\n".join(rows) + "\n"

def main():
    parser = argparse.ArgumentParser(description="Generate M50 Performance Report")
    parser.add_argument("--single", help="Path to single.json")
    parser.add_argument("--concurrent", help="Path to concurrent.json")
    parser.add_argument("--context", help="Path to context.json")
    parser.add_argument("--monitor", help="Path to stability.json")
    parser.add_argument("--output", default="report_m50_qwen2.5_7b.md", help="Output report file")
    args = parser.parse_args()

    single_data = load_json(args.single)
    concurrent_data = load_json(args.concurrent)
    context_data = load_json(args.context)
    stability_data = load_json(args.monitor)

    model_name = "Qwen2.5-7B-Instruct (GGUF Q4_K_M)"
    if single_data and "model" in single_data:
        model_name = single_data["model"]
    
    report = f"# 后摩M50 + {model_name} 性能测试报告\n\n"
    report += f"**测试时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    report += f"**测试设备**: 后摩M50 LQ50-24GB\n\n"

    report += "## 一、测试目标\n\n"
    report += f"基于{model_name}模型，在M50 LQ50-24GB单卡上建立标准化性能基线，覆盖延迟、吞吐、并发、长上下文、稳定性及能效六大维度。\n\n"

    report += "## 二、测试环境\n\n"
    report += "### 2.1 硬件\n"
    report += "- **主机**: Octeon cn10x 8 Core @ 2500MHz, 16GB DDR平台\n"
    report += "- **加速卡**: 后摩M50 LQ50-24GB (24GB DDR, 2 Core @ 1400MHz)\n"
    report += "- **PCIe**: 16.0 GT/s x 4lane\n\n"
    report += "### 2.2 软件\n"
    report += "- **驱动**: HMSW V1.2.0 / Driver V1.2.0\n"
    report += "- **固件**: V1.1.1\n"
    report += "- **推理引擎**: llama-server (支持M50后端)\n"
    report += "- **Python环境**: Python 3.8+ (requests, numpy, statistics)\n\n"

    report += "## 三、关键指标定义\n\n"
    report += "- **TTFT (Time To First Token)**: 首字延迟，从发送请求到接收到第一个token的时间。\n"
    report += "- **TPOT (Time Per Output Token)**: 生成阶段每个token的平均耗时。\n"
    report += "- **Prefill TPS**: 预填充吞吐量 (Input Tokens / TTFT)。\n"
    report += "- **Decode TPS**: 解码吞吐量 ((Output Tokens - 1) / Generation Time)。\n"
    report += "- **Total TPS**: 系统总吞吐量 (Total Tokens / Wall Clock Time)。\n"
    report += "- **能效比 (Perf/Watt)**: 每瓦功耗产生的吞吐量 (TPS / Power)。\n\n"

    report += "## 四、单序列延迟基线\n\n"
    report += generate_single_latency_table(single_data)
    report += "\n"

    report += "## 五、访存带宽测试 (纯解码阶段)\n\n"
    report += generate_memory_bw_table(single_data)
    report += "\n"

    report += "## 六、并发吞吐基线\n\n"
    report += generate_concurrent_table(concurrent_data)
    report += "\n"

    report += "## 七、长上下文基线\n\n"
    report += generate_context_table(context_data)
    report += "\n"

    report += "## 八、稳定性与能效基线\n\n"
    report += generate_stability_table(stability_data)
    report += "\n"

    report += "## 九、结论\n\n"
    report += "- **延迟表现**: 观察各输入长度下的TTFT，评估预填充效率。\n"
    report += "- **吞吐能力**: 通过并发测试确定M50的最佳运行负载区间。\n"
    report += "- **上下文扩展**: 评估KV Cache增长对性能的影响。\n"
    report += "- **稳定性**: 在长时运行下，功耗与温度是否维持在安全阈值内。\n"

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"Report generated successfully: {args.output}")

if __name__ == "__main__":
    main()
