[English](./README.en.md)  |  简体中文 

# M50 性能测试基线套件

本项目提供了一套针对**后摩 M50** 加速卡和 **Qwen3** 模型的标准化性能测试套件，涵盖延迟、吞吐、并发、长上下文、稳定性及能效六大维度。

---

## 📋 环境要求

### 硬件
- **主机**: Octeon cn10x (或同类平台), 16GB+ 内存。
- **加速卡**: 后摩 M50 LQ50-24GB。
- **PCIe**: Gen4 x4 (16.0 GT/s)。

### 软件
- **驱动/固件**: HMSW V1.2.0 / Driver V1.2.0 / Firmware V1.1.1。
- **推理引擎**: `llama-server` (支持 M50 后端)。
- **Python 环境**: Python 3.8+，需安装 `requests`, `numpy`, `statistics`。

---

## 🚀 快速上手

### 1. 环境检查
确保 M50 卡已被识别且驱动工作正常。
```bash
# 检查加速卡状态
hm_smi
```

### 2. 启动推理服务端
在一个独立的终端窗口中启动 `llama-server`。
```bash
./llama-server -m /path/to/HiModel_xh2_qwen3-2507_30b_a3b_256_32k_b1_1chip_2cores_v1.0.0_20260210.gguf \
  --port 8080 \
  -c 32768
```

### 3. 执行测试脚本
按顺序执行以下脚本以采集性能数据。

```bash
cd performance

# A. 单序列延迟基准
python3 03_benchmark_single.py --url http://localhost:8080 --output results/single.json

# B. 并发吞吐基准
python3 04_benchmark_concurrent.py --url http://localhost:8080 --output results/concurrent.json

# C. 长上下文基准
python3 05_benchmark_context.py --url http://localhost:8080 --output results/context.json

# D. 稳定性测试 (需运行 1 小时以上)
bash 06_stability_test.sh --url http://localhost:8080 --duration 3600
```

### 4. 生成报告
将所有测试结果汇总为一份 Markdown 报告。
```bash
python3 07_generate_report.py \
  --single results/single.json \
  --concurrent results/concurrent.json \
  --context results/context.json \
  --monitor results/stability.json \
  --output report_m50_qwen3.md
```

---

## ⚠️ 注意事项

- **预热 (Warmup)**: 每次测试前请运行 2-3 次请求进行预热，以排除冷启动的影响。
- **温度稳定**: 正式测试前建议让设备空载 5 分钟，确保在一个稳定的温度基线上开始。
- **上下文限制**: 测试期间请勿修改 `llama-server` 的 `-c` 参数，否则由于 KV Cache 重新分配需重启服务器。
- **环境隔离**: 确保测试期间主机或 M50 上没有运行其他高负载任务。

---

## 📊 关键指标定义

| 指标 | 描述 |
| :--- | :--- |
| **TTFT** | 首字延迟 (Time To First Token)，从发送请求到接收到第一个 token 的时间。 |
| **TPOT** | 单 token 耗时 (Time Per Output Token)，生成阶段每个 token 的平均耗时。 |
| **Prefill TPS** | 预填充吞吐量，即每秒处理的输入 token 数。 |
| **Decode TPS** | 解码吞吐量，即每秒生成的输出 token 数。 |
| **Perf/Watt** | 能效比，即每瓦功耗产生的吞吐量 (TPS/W)。 |

---

**备注**: 详细的测试矩阵和方法论请参考 [test_plan.md](./test_plan.md)。
