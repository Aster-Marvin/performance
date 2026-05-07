English  |  [简体中文](./README.md) 

# M50 Performance Benchmark Suite

This repository provides a standardized benchmarking suite for the **Houmo M50** accelerator using the **Qwen3** model. It covers six dimensions: Latency, Throughput, Concurrency, Long Context, Stability, and Energy Efficiency.

---

## 📋 Requirements

### Hardware
- **Host**: Octeon cn10x (or similar), 16GB+ RAM.
- **Accelerator**: Houmo M50 LQ50-24GB.
- **PCIe**: Gen4 x4 (16.0 GT/s).

### Software
- **Driver/Firmware**: HMSW V1.2.0 / Driver V1.2.0 / Firmware V1.1.1.
- **Inference Engine**: `llama-server` (compiled with M50 support).
- **Python**: 3.8+ with `requests`, `numpy`, `statistics`.

---

## 🚀 Getting Started

### 1. Environment Check
Ensure the M50 card is detected and the driver is working properly.
```bash
# Check card status
hm_smi
```

### 2. Start Inference Server
In a dedicated terminal window, start the `llama-server`.
```bash
./llama-server -m /path/to/HiModel_xh2_qwen3-2507_30b_a3b_256_32k_b1_1chip_2cores_v1.0.0_20260210.gguf \
  --port 8080 \
  -c 32768
```

### 3. Run Benchmarks
Run the following scripts in order to collect performance data.

```bash
cd performance

# A. Single Sequence Latency
python3 03_benchmark_single.py --url http://localhost:8080 --output results/single.json

# B. Concurrent Throughput
python3 04_benchmark_concurrent.py --url http://localhost:8080 --output results/concurrent.json

# C. Long Context
python3 05_benchmark_context.py --url http://localhost:8080 --output results/context.json

# D. Stability Test (Requires 1h+)
bash 06_stability_test.sh --url http://localhost:8080 --duration 3600
```

### 4. Generate Report
Aggregate all test results into a Markdown report.
```bash
python3 07_generate_report.py \
  --single results/single.json \
  --concurrent results/concurrent.json \
  --context results/context.json \
  --monitor results/stability.json \
  --output report_m50_qwen3.md
```

---

## ⚠️ Precautions

- **Warmup**: Always run 2-3 requests before actual testing to avoid "cold start" bias.
- **Thermal Stability**: Allow the device to idle for 5 minutes before starting benchmarks to ensure a consistent thermal baseline.
- **Context Limit**: Do not change the `-c` parameter of `llama-server` during a test suite run, as it affects KV Cache allocation.
- **Isolation**: Ensure no other heavy tasks are running on the host or M50 during testing.

---

## 📊 Key Metrics

| Metric | Description |
| :--- | :--- |
| **TTFT** | Time To First Token. Latency from sending request to receiving the first token. |
| **TPOT** | Time Per Output Token. Average time taken for each token during the generation phase. |
| **Prefill TPS** | Tokens processed per second during the prefill phase. |
| **Decode TPS** | Tokens generated per second during the decoding phase. |
| **Perf/Watt** | Performance per Watt. Throughput generated per watt of power consumption. |

---

**Note**: For detailed test matrices and methodology, please refer to [test_plan.md](./test_plan.md).
