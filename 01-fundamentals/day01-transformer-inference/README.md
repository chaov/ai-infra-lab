# Day 01：从 Transformer 推理到 KV Cache

> AI Infra Lab · 基础理论 · 2026-12-14  
> 学习时间：约 3.5 小时；环境：Python 3，CPU 即可。  
> 状态：课程资料已整理，个人学习与实验待验收。

## 学习目标

理解 Decoder-only Transformer 的计算路径，能够推导 Attention 与 KV Cache 的张量形状及内存开销，解释 Prefill 和 Decode 的性能差异，并将这些原理映射到 llama.cpp、vLLM、Triton 的研究问题。

| 模块 | 时间 |
| --- | ---: |
| Transformer | 30 分钟 |
| Attention | 45 分钟 |
| Prefill 与 Decode | 45 分钟 |
| KV Cache | 45 分钟 |
| 实验与自测 | 45 分钟 |

## 1. Transformer 推理的基本数据流

自回归语言模型根据已有 Token 预测下一 Token 的概率分布。Tokenizer 将文本映射为离散 Token ID；Token 不必等于一个字或单词。Embedding 将 ID 转成向量，重复的 Transformer Block 处理上下文，最终 LM Head 将隐藏向量投影到词表 logits，采样策略（greedy、temperature、top-p 等）产生下一 Token。

以下为类似 Llama 的 pre-norm Decoder-only Block 的简化流程，不代表所有模型的具体实现。

```mermaid
flowchart TD
    A[输入文本] --> B[Tokenizer / Token IDs]
    B --> C[Embedding]
    C --> D[Transformer Blocks × L]
    subgraph Block[单层 Transformer]
        X[Hidden states] --> N[RMSNorm]
        N --> AT[Self-Attention / QKV]
        X --> R1[Residual add]
        AT --> R1
        R1 --> N2[RMSNorm]
        N2 --> F[FFN / MLP]
        R1 --> R2[Residual add]
        F --> R2
    end
    D --> E[Final Norm / LM Head]
    E --> G[Logits / Sampling]
    G --> H[下一 Token]
```

主要计算包括 Q/K/V 投影、Attention、输出投影及 FFN（例如 SwiGLU）；RMSNorm 和残差连接帮助维持表示。RoPE 等位置编码方案为 Attention 引入位置信息。LM Head 输出的是 logits，并非直接输出概率。

从基础设施角度看，每一层都涉及权重读取、激活计算、张量布局、算子执行及缓存管理。优化对象不仅是矩阵乘法，也包括数据搬运、调度与 kernel launch。

## 2. Attention 的数学与张量形状

Q（Query）表示查询，K（Key）用于匹配，V（Value）是被加权聚合的信息。对于输入隐藏状态 $X$：

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V$$

单个 Attention Head 的核心公式：

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V$$

其中 $M$ 是 causal mask：允许位置为 0，未来位置为负无穷。Softmax 沿 Key 序列维度归一化。缩放因子避免点积随维度增长而过大。

假设单 Head，忽略 batch，序列长度为 4，Head Dimension 为 128，则：

| 张量 | 形状 | 含义 |
| --- | --- | --- |
| Q | [4, 128] | 四个查询 |
| K | [4, 128] | 四个 Key |
| V | [4, 128] | 四个 Value |
| QK^T | [4, 4] | 匹配分数 |
| Attention Output | [4, 128] | 加权后的表示 |

Causal Mask（行是查询位置，列是 Key 位置）：

```text
      K1 K2 K3 K4
Q1     1  0  0  0
Q2     1  1  0  0
Q3     1  1  1  0
Q4     1  1  1  1
1 = 可访问；0 = 屏蔽（实际加性 mask 为 -inf）
```

Prefill 时虽然不能关注未来位置，但同一层所有输入位置的计算可以并行。上述分数矩阵是数学表达，不意味着优化后的 Attention kernel 必须把完整矩阵写入显存。

### MHA、MQA、GQA

| 结构 | KV Head 数 | 含义 |
| --- | --- | --- |
| MHA | 等于 Query Head 数 | 每个 Q Head 使用独立 KV Head |
| GQA | 介于 1 与 Q Head 数之间 | 一组 Q Head 共享一个 KV Head |
| MQA | 1 | 所有 Q Head 共享 KV |

例如 32 个 Q Heads、8 个 KV Heads 的 GQA，每 4 个 Q Heads 共享一组 KV。相比 32 个 KV Heads 的 MHA，在其他参数相同的情况下，逻辑 KV Cache 容量减少到四分之一。实际速度提升取决于 kernel 和硬件。

## 3. Prefill 与 Decode

以输入 A B C D、输出 E F G 为例。标准自回归推理首先处理完整 Prompt，并从最后一个位置的 logits 采样出第一个输出 E。下一轮 Decode 输入 E，利用历史 KV 预测 F；再输入 F 预测 G。

```mermaid
sequenceDiagram
    participant U as Request
    participant M as Model
    participant C as KV Cache
    U->>M: Prompt A B C D
    M->>C: 保存 A B C D 的各层 KV
    M-->>U: 首个输出 E
    U->>M: Decode input E
    C-->>M: 历史 A B C D KV
    M->>C: 追加 E 的 KV
    M-->>U: 输出 F
    U->>M: Decode input F
    C-->>M: 历史 A B C D E KV
    M->>C: 追加 F 的 KV
    M-->>U: 输出 G
```

图中的 Request 代表请求生命周期，实际模型服务内部会自动反馈新 Token，不需要用户逐次发起请求。

| 维度 | Prefill | Decode |
| --- | --- | --- |
| 本轮处理 | 多个 Prompt Token（也可分块） | 普通自回归每请求一个新 Token |
| 并行 | 同一层多个位置 | 多请求可批处理，单请求生成有依赖 |
| 投影/FFN | 较大的矩阵乘法 | 小 batch 时接近矩阵向量乘法 |
| Attention | 输入位置间因果注意力 | 新 Query 访问历史及当前 KV |
| 常见瓶颈 | 长 Prompt 时计算、访存或 kernel 效率 | 低 batch 时常受权重与 KV 读取带宽限制 |
| 指标 | TTFT | TPOT / inter-token latency |

对于全局 Attention，Prefill 的注意力计算随序列长度近似二次增长；单步 Decode 的注意力计算随当前上下文长度近似线性增长。MLP、投影等计算仍与模型尺寸和本轮 Token 数相关。是否 compute-bound 或 memory-bound 必须结合硬件、batch、序列长度和实现测量。

TTFT：从请求提交到首个输出 Token 的时间，可能包括排队、网络和分词。TPOT：若有 N > 1 个输出 Token，常用 (最后一个 Token 到达时间 - 第一个 Token 到达时间)/(N-1)。例如 TTFT 500 ms、TPOT 20 ms，则单请求后续平均生成速率约 50 tokens/s，不等于服务的总吞吐量。总吞吐量需统计所有请求在测量窗口内的 Token 数。

## 4. KV Cache 为什么重要

在因果 Attention 中，历史位置的 K、V 不依赖未来 Token。在模型、位置、上下文等条件不变时，可以缓存每层历史 K/V，避免后续重复执行历史 Token 的投影和整个历史前向计算。新 Token 仍需计算自己的 Q/K/V、读取历史 KV 并完成 Attention 和 FFN。

KV Cache 保存的是 K 和 V，而不是历史 Attention Score、完整 Hidden States 或文本。对于标准全局 Attention，逻辑缓存随历史 Token 数线性增长。

### 4.1 容量推导

假设所有层的 K/V Head 数、维度、数据类型一致，每条序列缓存 S 个 Token，无共享前缀，则每层 K 或 V 张量的逻辑形状为 [B, S, Hkv, Dh]（实际物理布局可能不同）。两份张量乘以层数与元素字节数：

$$M_{KV}=2\times L\times B\times S\times H_{kv}\times D_h\times b$$

| 符号 | 含义 |
| --- | --- |
| L | 缓存 K/V 的层数 |
| B | 独立序列数 |
| S | 每条序列实际已缓存的 Token 数 |
| Hkv | KV Heads |
| Dh | Head Dimension |
| b | 单元素字节数 |

BF16/FP16 为 2 Bytes，FP32 为 4 Bytes，FP8/INT8 的原始元素为 1 Byte。量化元数据、对齐、块填充另计。不同长度的独立请求应以各序列长度之和替代 B×S。滑动窗口、MLA、混合模型、前缀共享与多 GPU 切分需要另外分析。

### 4.2 示例

L=32、B=1、S=8192、Hkv=8、Dh=128、BF16=2 Bytes。

每 Token 每序列：

$$2\times32\times8\times128\times2=131072\text{ Bytes}=128\text{ KiB}$$

8192 个 Token：

$$131072\times8192=1073741824\text{ Bytes}=1\text{ GiB}$$

1 GiB = 2^30 Bytes，约 1.074 GB（十进制）。8 条相同长度的独立序列需要 8 GiB 逻辑 KV 容量，未包含其他显存开销。

总显存预算近似为：

$$M_{GPU}=M_{weights}+M_{KV}+M_{activations}+M_{workspace}+M_{runtime}$$

具体峰值取决于生命周期、内存池、分配策略和实现。模型的权重量化并不自动意味着 KV Cache 也量化。

### 4.3 PagedAttention 与内存管理

并发请求长度变化频繁，按最大上下文为每个请求预留连续空间容易浪费。vLLM 的 PagedAttention 思路将 KV 划分为固定 Token 数的块，通过 block table 将逻辑块映射到物理块，允许非连续分配，并支持按需分配和回收（具体实现随版本变化）。

```text
请求 A 逻辑块: 0  1  2
映射物理块:    4  1  7
请求 B 逻辑块: 0  1
映射物理块:    3  8

物理块池: [空][A1][空][B0][A0][空][空][A2][B1]
```

分页管理降低预留浪费和外部碎片，但末尾块仍可能有内部碎片；块表和管理也有开销。KV Cache Manager 管理块与生命周期，Scheduler 负责调度请求和 Token budget，Attention backend 根据布局访问缓存。三者相关但不是同一个模块。

## 5. 动手实验：容量计算器

无需安装第三方库或租用 GPU。在当前目录执行：

```bash
python kv_cache_calculator.py
python -m unittest -v test_kv_cache_calculator
python kv_cache_calculator.py --batch-size 8
python kv_cache_calculator.py --seq-length 16384
python kv_cache_calculator.py --num-kv-heads 32
python kv_cache_calculator.py --bytes-per-element 1
```

默认输出应为 1.000 GiB / 1.074 GB。四组参数实验请独立改变一个变量，填入 [results.md](results.md)。计算器仅估算逻辑 KV 容量，不分配实际张量，也不测量 GPU 显存或推理性能。

## 6. 与三个开源项目的关系

| 项目 | 后续研究问题 |
| --- | --- |
| llama.cpp | 如何表达 Tensor/Graph、管理权重和 KV、分派 CPU/CUDA/Metal 算子？ |
| vLLM | 如何用 Scheduler 与 KV Cache Manager 支持高并发、分页分配、前缀共享和抢占？ |
| Triton | 如何将 Attention、Softmax、MatMul 等映射到 tile、warp 与 GPU 内存层次？ |

三个项目并非强制上下游依赖；实际 backend 与 kernel 取决于项目版本、硬件和配置。

## 7. 复盘与延伸阅读

- [个人笔记](notes.md)
- [自测与开放题](exercises.md)
- [实验结果记录](results.md)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- [PagedAttention / vLLM 论文](https://arxiv.org/abs/2309.06180)
- [FlashAttention 论文](https://arxiv.org/abs/2205.14135)

本课程为 AI 辅助整理的学习材料，公式与流程采用标准 Decoder-only 全局 Attention 的简化假设；具体源码和性能结论在后续版本固定与实验中验证。下一课：GPU 架构与内存层次。
