#!/usr/bin/env python3
"""
Prompt Generator for M50 Benchmark
Generates prompts with approximately target token lengths.
"""

import argparse
import json

# Base corpus for generating natural-ish text
# Each entry is roughly estimated for token count in Qwen2.5 (BPE tokenizer)
_CORPUS_SENTENCES = [
    "人工智能正在改变我们的生活方式，从自动驾驶到智能助手，技术的进步无处不在。",
    "大语言模型通过海量数据训练，能够理解和生成人类语言，展现出惊人的推理能力。",
    "存算一体架构将计算和存储紧密结合，有效解决了传统冯诺依曼架构的内存墙问题。",
    "边缘计算设备需要在低功耗条件下提供高效的推理能力，这对芯片设计提出了新的挑战。",
    "量化技术通过降低模型权重精度，显著减少了显存占用和计算量，同时尽量保持模型精度。",
    "后摩智能开发的存算一体芯片，专为神经网络推理优化，在能效比方面具有显著优势。",
    "性能评估是部署AI系统的重要环节，需要综合考虑延迟、吞吐量、并发能力和资源利用率。",
    "Llama.cpp是一个高效的大模型推理框架，支持多种硬件后端和量化格式，广泛应用于边缘部署。",
]

def approximate_tokens_chinese(text: str) -> int:
    """Rough estimation: Chinese ~1.3 chars/token, ASCII ~4 chars/token, mixed avg ~2.5"""
    # Simple heuristic for Qwen BPE
    total = 0
    for ch in text:
        if ord(ch) < 128:
            total += 0.25  # English/punctuation
        else:
            total += 0.75  # Chinese
    return int(total)

def generate_prompt(target_tokens: int, seed_text: str = None) -> str:
    """
    Generate a prompt with approximately target_tokens length.
    Uses corpus sentences repeated to reach target.
    """
    if seed_text:
        base = seed_text
    else:
        # Cycle through corpus to build text
        parts = []
        idx = 0
        current_approx = 0
        while current_approx < target_tokens:
            sent = _CORPUS_SENTENCES[idx % len(_CORPUS_SENTENCES)]
            parts.append(sent)
            current_approx += approximate_tokens_chinese(sent)
            idx += 1
        base = " ".join(parts)
    
    # Fine-tune by adding filler words if slightly short
    # Qwen2.5 uses BPE: common words are single tokens
    filler = " model"
    while approximate_tokens_chinese(base) < target_tokens:
        base += filler
    
    return base.strip()

def generate_prompt_exact(target_tokens: int, tokenizer_name: str = None) -> str:
    """
    If transformers is available, use AutoTokenizer for exact token counting.
    Falls back to approximation.
    """
    try:
        from transformers import AutoTokenizer
        if tokenizer_name is None:
            tokenizer_name = "Qwen/Qwen2.5-7B-Instruct"
        tok = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)
        
        # Build prompt iteratively using corpus
        parts = []
        idx = 0
        text = ""
        while True:
            sent = _CORPUS_SENTENCES[idx % len(_CORPUS_SENTENCES)]
            candidate = text + (" " if text else "") + sent
            cnt = len(tok.encode(candidate, add_special_tokens=False))
            if cnt >= target_tokens:
                # If overshoot slightly, trim by character
                if cnt > target_tokens + 5:
                    # Try to cut down
                    for cut in range(len(sent), 0, -1):
                        candidate = text + (" " if text else "") + sent[:cut]
                        if len(tok.encode(candidate, add_special_tokens=False)) >= target_tokens:
                            text = candidate
                            break
                else:
                    text = candidate
                break
            text = candidate
            idx += 1
        return text
    except Exception:
        return generate_prompt(target_tokens)

def save_prompts_for_benchmark(output_file: str = "prompts/benchmark_prompts.json"):
    """Pre-generate and save prompts for all benchmark configurations."""
    configs = {
        "short_t10": {"input_tokens": 128, "output_tokens": 10, "desc": "Short input, TTFT focused"},
        "medium_t10": {"input_tokens": 512, "output_tokens": 10, "desc": "Medium input, TTFT focused"},
        "long_t10": {"input_tokens": 1024, "output_tokens": 10, "desc": "Long input, TTFT focused"},
        "xl_t10": {"input_tokens": 2048, "output_tokens": 10, "desc": "XL input, TTFT focused"},
        "short": {"input_tokens": 128, "output_tokens": 128, "desc": "Short standard"},
        "medium": {"input_tokens": 512, "output_tokens": 128, "desc": "Medium standard"},
        "long": {"input_tokens": 1024, "output_tokens": 128, "desc": "Long standard"},
        "xl": {"input_tokens": 2048, "output_tokens": 128, "desc": "XL standard"},
        "medium_out256": {"input_tokens": 512, "output_tokens": 256, "desc": "Medium long output"},
        "short_out512": {"input_tokens": 128, "output_tokens": 512, "desc": "Short very long output"},
        "ctx_4k": {"input_tokens": 4096, "output_tokens": 10, "desc": "4K context TTFT"},
        "ctx_8k": {"input_tokens": 8192, "output_tokens": 10, "desc": "8K context TTFT"},
        "ctx_16k": {"input_tokens": 16384, "output_tokens": 10, "desc": "16K context TTFT"},
        "ctx_32k": {"input_tokens": 32768, "output_tokens": 10, "desc": "32K context TTFT"},
        # Memory bandwidth tests (minimal input + long output for pure decoding)
        "minimal_512out": {"input_tokens": 10, "output_tokens": 512, "desc": "Memory BW: 10in/512out"},
        "minimal_1024out": {"input_tokens": 10, "output_tokens": 1024, "desc": "Memory BW: 10in/1024out"},
        "minimal_2048out": {"input_tokens": 10, "output_tokens": 2048, "desc": "Memory BW: 10in/2048out"},
    }
    
    results = {}
    print("Generating prompts...")
    for key, cfg in configs.items():
        prompt = generate_prompt_exact(cfg["input_tokens"])
        approx = approximate_tokens_chinese(prompt)
        results[key] = {
            **cfg,
            "prompt": prompt,
            "approx_tokens": approx,
        }
        print(f"  {key}: target={cfg['input_tokens']}, approx={approx} chars/tokens")
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to {output_file}")
    return results

def load_prompts(input_file: str = "prompts/benchmark_prompts.json") -> dict:
    with open(input_file, "r", encoding="utf-8") as f:
        return json.load(f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate benchmark prompts")
    parser.add_argument("--output", default="prompts/benchmark_prompts.json", help="Output JSON path")
    parser.add_argument("--target", type=int, default=0, help="Generate single prompt with N tokens")
    args = parser.parse_args()
    
    if args.target > 0:
        prompt = generate_prompt_exact(args.target)
        print(f"Generated prompt (~{args.target} tokens):")
        print(prompt[:200] + "..." if len(prompt) > 200 else prompt)
        print(f"Total length: {len(prompt)} chars")
    else:
        save_prompts_for_benchmark(args.output)
