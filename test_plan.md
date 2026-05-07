# 后摩M50 + Qwen2.5-7B 性能测试基线方案

## 一、测试目标

基于Qwen2.5-7B-Instruct模型，在M50 LQ50-24GB单卡上建立标准化性能基线，覆盖延迟、吞吐、并发、长上下文、稳定性及能效六大维度。

## 二、环境要求

### 硬件
- 主机：Octeon cn10x 8 Core @ 2500MHz, 16GB DDR平台
- 加速卡：后摩M50 LQ50-24GB (24GB DDR, 2 Core @ 1400MHz)
- PCIe：16.0 GT/s x 4lane

### 软件
- 驱动：HMSW V1.2.0 / Driver V1.2.0
- 固件：V1.1.1
- llama-server：已编译并支持M50后端
- Python：>= 3.8 (requests, numpy, statistics)

### 模型
- 名称：Qwen2.5-7B-Instruct
- 格式：GGUF Q4_K_M
- 模型文件：建议通过 `./bin/model-cli query` 确认并下载官方适配版本

## 三、测试基线矩阵

### 3.1 单序列延迟基线

| 测试ID | 输入长度(tokens) | 输出长度(tokens) | 测试次数 | 目标指标 | 备注 |
|--------|-----------------|-----------------|---------|---------|------|
| S1 | 128 | 10 | 10 | TTFT | **短输出，纯TTFT测量** |
| S2 | 512 | 10 | 10 | TTFT | **短输出，纯TTFT测量** |
| S3 | 1024 | 10 | 10 | TTFT | **短输出，纯TTFT测量** |
| S4 | 2048 | 10 | 10 | TTFT | **短输出，纯TTFT测量** |
| S5 | 128 | 128 | 10 | TTFT, TPOT, Total | 标准延迟测试 |
| S6 | 512 | 128 | 10 | TTFT, TPOT, Total | 标准延迟测试 |
| S7 | 1024 | 128 | 10 | TTFT, TPOT, Total | 标准延迟测试 |
| S8 | 2048 | 128 | 10 | TTFT, TPOT, Total | 标准延迟测试 |
| S9 | 512 | 256 | 10 | TTFT, TPOT, Total | 长输出延迟测试 |
| S10 | 128 | 512 | 5 | TTFT, TPOT, Total | 长输出延迟测试 |

> **说明**：输出长度=10的用例专门用于隔离测量TTFT。因为解码阶段只有9个token间隔，TPOT误差相对较大，不作为TPOT基准，仅用于验证短输出下TTFT的稳定性。

### 3.1.2 访存带宽测试（纯解码阶段）

使用极短输入（约10 tokens）配合长输出来隔离测量**纯解码阶段**性能，最大化访存带宽压力占比，排除Prefill阶段干扰。

| 测试ID | 输入长度(tokens) | 输出长度(tokens) | 测试次数 | 目标指标 | 备注 |
|--------|-----------------|-----------------|---------|---------|------|
| M1 | 10 | 512 | 5 | TPOT, Decode TPS | 纯解码，访存带宽测试 |
| M2 | 10 | 1024 | 3 | TPOT, Decode TPS | 纯解码，访存带宽测试 |
| M3 | 10 | 2048 | 3 | TPOT, Decode TPS | 纯解码，访存带宽测试 |

> **说明**：输入长度=10可忽略Prefill开销（约10ms），TTFT≈0，测量结果基本等同于纯Decode阶段性能。长输出（512-2048 tokens）确保访存带宽成为瓶颈。

### 3.2 并发吞吐基线

使用llama-server多槽位(--slots)或并发客户端进行测试。

| 测试ID | 并发数 | 每请求输入 | 每请求输出 | 总请求数 | 目标指标 |
|--------|--------|-----------|-----------|---------|---------|
| C1 | 1 | 512 | 10 | 20 | 总吞吐, TTFT | 纯并发TTFT |
| C2 | 1 | 512 | 128 | 20 | 总吞吐, 延迟 | 基线 |
| C3 | 2 | 512 | 128 | 20 | 总吞吐, 延迟 | |
| C4 | 4 | 512 | 128 | 20 | 总吞吐, 延迟 | |
| C5 | 8 | 512 | 128 | 20 | 总吞吐, 延迟 | |
| C6 | 4 | 512 | 10 | 40 | 总吞吐, TTFT | 高并发短输出 |

### 3.3 长上下文基线

| 测试ID | 上下文长度 | 输出长度 | 目标指标 |
|--------|-----------|---------|---------|
| L1 | 4096 | 10 | TTFT, 显存占用 |
| L2 | 8192 | 10 | TTFT, 显存占用 |
| L3 | 16384 | 10 | TTFT, 显存占用 |
| L4 | 32768 | 10 | TTFT, 显存占用 |

> **说明**：长上下文测试统一使用输出长度=10，以最大化预填充负载占比，突出上下文扩展对TTFT的影响。

### 3.4 稳定性与能效基线

| 测试ID | 持续时间 | 负载模式 | 目标指标 |
|--------|---------|---------|---------|
| T1 | 1小时 | 持续中等负载(512in/128out, 间隔2s) | 性能衰减, 温度, 功耗 |
| T2 | 4小时 | 持续满载(并发4, 512in/10out, 无间隔) | 性能衰减, OOM, 输出质量 |

## 四、测试步骤总览

### Step 1: 环境检查与准备
```bash
bash 01_check_env.sh
```
- 检查M50卡状态
- 检查模型文件存在性
- 检查hm_smi可用性
- 检查llama-server端口占用

### Step 2: 启动llama-server与监控
```bash
# 终端1: 启动监控
bash 02_monitor_m50.sh

# 终端2: 启动llama-server (根据实际路径调整)
./llama-server -m /path/to/qwen2.5-7b-q4_k_m.gguf \
  -c 32768 \
  --host 127.0.0.1 --port 8080 \

# 或使用后摩model-cli启动 (如果支持server模式)
# ./bin/model-cli run ...
```

### Step 3: 单序列基准测试
```bash
cd performance
python3 03_benchmark_single.py --url http://127.0.0.1:8080 \
  --output results/single.json
```

### Step 4: 并发吞吐测试
```bash
python3 04_benchmark_concurrent.py --url http://127.0.0.1:8080 \
  --output results/concurrent.json
```

### Step 5: 长上下文测试
```bash
python3 05_benchmark_context.py --url http://127.0.0.1:8080 \
  --model-name qwen2.5-7b \
  --output results/context.json
```

### Step 6: 稳定性测试
```bash
# 先停止前面的server，以监控模式启动
bash 06_stability_test.sh --url http://127.0.0.1:8080 --duration 3600
```

### Step 7: 生成报告
```bash
python3 07_generate_report.py \
  --single results/single.json \
  --concurrent results/concurrent.json \
  --context results/context.json \
  --monitor results/stability.json \
  --output report_m50_qwen2.5_7b.md
```

## 五、关键指标定义

### TTFT (Time To First Token)
从发送请求到接收到第一个token的时间。对于流式API，即首条SSE数据的到达时间。

### TPOT (Time Per Output Token)
生成阶段每个token的平均耗时。计算公式：
```
TPOT = (T_last_token - T_first_token) / (N_output_tokens - 1)
```
当输出长度=10时，分母为9，TPOT仅作参考，不作为精确基准。

### Prefill Throughput
```
Prefill_TPS = N_input_tokens / TTFT
```

### Decode Throughput
```
Decode_TPS = (N_output_tokens - 1) / (T_last - T_first)
```

### 总吞吐量 (并发场景)
```
Total_TPS = 所有请求生成的总token数 /  wall_clock_time
```

### 能效比
```
Perf/Watt = Decode_TPS / Average_Power_W
```

## 六、注意事项

1. **预热(Warmup)**: 每次测试前先运行2-3次请求预热，排除冷启动影响
2. **温度稳定**: 正式测试前建议让设备空载5分钟，确保温度基线稳定
3. **日志隔离**: 每次测试使用独立日志文件，避免覆盖
4. **模型一致性**: 确保所有测试使用同一GGUF文件，避免量化版本差异
5. **服务器参数**: llama-server启动后不要修改 `-c` (上下文长度) 参数，否则需重启
