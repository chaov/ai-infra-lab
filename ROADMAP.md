# 30 天 AI 计算基础设施研究路线

预计每日 3–4 小时。第一阶段目标不是掌握所有源码，而是能够追踪端到端调用链、解释设计权衡并独立复现实验。

## 每日安排

| Day | 专题 | 验收产出 |
| --- | --- | --- |
| 01 | Transformer、Attention、Prefill / Decode、KV Cache | 课程、计算器、作业 |
| 02 | GPU 架构：SM、Warp、Tensor Core、内存层次 | 硬件映射图 |
| 03 | FLOPS、带宽、Roofline、TTFT / TPOT | 性能模型与计算练习 |
| 04 | llama.cpp 项目结构、编译与运行 | CPU baseline |
| 05 | GGUF 与模型加载 | 文件格式与权重加载调用链 |
| 06 | ggml Tensor 与计算图 | Tensor / Graph 结构图 |
| 07 | Backend、CPU、CUDA | 后端选择与调度分析 |
| 08 | Quantization | 不同量化模型的大小与速度对比 |
| 09 | llama-server | HTTP 请求到 llama_decode 的链路 |
| 10 | llama.cpp 性能研究 | 线程、offload 与 profiling 报告 |
| 11 | vLLM V1 整体架构 | 组件与进程关系图 |
| 12 | API Server、Engine Core、Worker | 请求生命周期 |
| 13 | Scheduler | Token budget 调度流程 |
| 14 | KV Cache Manager、PagedAttention | Block 分配和回收图 |
| 15 | Continuous Batching | 并发吞吐实验 |
| 16 | Prefix Caching、Chunked Prefill | 长短请求对比 |
| 17 | Async Scheduling、Preemption | 资源竞争与抢占分析 |
| 18 | TP、PP、DP | 分布式推理方案与限制 |
| 19 | vLLM Benchmark 与 Profiling | 压测报告 |
| 20 | Triton 编程模型 | Vector Add |
| 21 | GPU 并行、内存访问 | Fused Softmax |
| 22 | Tiled MatMul | 矩阵乘法实现 |
| 23 | Layout、Coalescing | Tile 与访存实验 |
| 24 | Kernel Fusion | RMSNorm 或 LayerNorm |
| 25 | Fused Attention | Attention 算子研究 |
| 26 | 编译器 IR、PTX、Profiling | 编译与性能分析 |
| 27 | 统一 Benchmark 环境 | 可复现测试脚本 |
| 28 | llama.cpp 与 vLLM 对比 | 同等条件的性能数据 |
| 29 | Triton 算子优化 | 正确性和性能对比 |
| 30 | 综合总结 | 端到端研究报告 |

## 环境策略

- Day 1–3：本地 Python 和理论，无需 GPU。
- Day 4–10：本地 CPU 优先，GPU offload 视实验需要。
- Day 11–26：按需使用云 GPU；源码与理论研究在本地完成。多 GPU 实验若资源不足，保留设计分析并标明未实测。
- Day 27–30：按需 GPU，记录并尽量统一硬件、模型、精度、请求负载。

## 每日节奏（约 210 分钟）

理论 45 分钟、源码或计算分析 90 分钟、实验 60 分钟、复盘 15 分钟。Day 1 可按讲义中的五个模块学习。

## 最终验收

能够从 API 请求追踪到模型执行与 GPU kernel，解释 KV Cache、调度和内存带宽的关系，完成小型代码修改，并以可复现数据说明性能权衡。
