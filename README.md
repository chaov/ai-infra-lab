# AI Infra Lab | 深入 AI 计算基础设施

面向 LLM 推理系统与 GPU 计算的开放学习、源码研究和可复现实验仓库。以 30 天为第一阶段，沿着模型计算、推理运行时、服务调度、GPU 算子四个层次建立知识体系。

## 学习入口

- [30 天研究路线](ROADMAP.md)
- [学习进度](PROGRESS.md)
- [Day 01：Transformer 推理、Prefill / Decode 与 KV Cache](01-fundamentals/day01-transformer-inference/README.md)
- [基础理论](01-fundamentals/README.md)
- [llama.cpp 研究](02-llama.cpp/README.md)
- [vLLM 研究](03-vllm/README.md)
- [Triton 研究](04-triton/README.md)
- [综合实战](05-capstone/README.md)
- [知识库](knowledge-base/README.md)
- [归档与实验规范](CONTRIBUTING.md)

## 研究对象

| 项目 | 研究重点 |
| --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF、量化、ggml 计算图、异构后端 |
| [vLLM](https://github.com/vllm-project/vllm) | 请求调度、KV Cache、Continuous Batching、分布式推理 |
| [Triton](https://github.com/triton-lang/triton) | GPU Kernel、Tile、Layout、编译器与性能优化 |

Triton 在本仓库指 GPU 编程语言及编译器，不是 NVIDIA Triton Inference Server。三个项目的关系是研究层次上的关联，并非 llama.cpp 必须依赖 Triton。

## 快速开始

```bash
git clone https://github.com/chaov/ai-infra-lab.git
cd ai-infra-lab
python 01-fundamentals/day01-transformer-inference/kv_cache_calculator.py
```

Day 1 仅需 Python 3，无需 GPU 或第三方库。后续使用本地 CPU 与按需云 GPU 完成实验。

## 研究原则

理论 → 源码 → 实验 → 证据 → 复盘。记录上游版本、实验环境、参数与原始结果；区分预期结果和实测结果。课程资料由 AI 辅助整理，个人理解、实际实验与结论需独立验证。当前为持续建设中的学习仓库，不代表所有计划内容已经完成。

公开仓库不存放模型权重、访问凭据、私人数据或未经授权的第三方内容。上游项目遵循其各自许可证。
