# 研究归档规范

## 文件组织

每日课程用 README.md；notes.md 保存个人理解、疑问和复盘；exercises.md 保存题目及待补充的答案；实验代码和结果分别存放。专题目录下按 architecture、source-analysis、experiments、benchmarks 等职责组织。

## 源码研究模板

- 上游项目 / 仓库 URL / commit SHA（使用 git rev-parse HEAD）
- 研究问题与背景
- 核心文件、函数、数据结构及带 commit 的源码链接
- 调用链或 Mermaid 图
- 设计权衡与证据
- 未验证的假设与后续问题

上游仓库可独立克隆至本地 upstream/，不要将完整第三方源码复制到本仓库。引用短代码时标明出处及许可证。

## 实验报告模板

- 问题、假设、基线和变量
- 日期、OS、CPU、GPU 型号和显存、驱动、CUDA、Python、PyTorch 与项目版本
- 模型标识、权重精度、KV 精度、输入输出长度、并发数与启动参数
- 复现命令、预热、重复次数、正确性检查
- 原始结果（CSV / JSON）、统计口径、图表
- 结论、误差和局限；明确区分预期与实测

不提交大模型权重、大型 profiler trace 或私人数据。小型匿名化 CSV / JSON 结果可以提交。

## Git 工作流

开始工作前执行 git pull --ff-only；提交前执行 git status、git diff、git diff --cached，确认不含密钥、Token、主机凭据或个人信息；优先明确指定文件进行 git add，再 commit 和 push。

提交示例：docs: complete day01 notes；feat: add triton softmax；bench: record vllm throughput。

云实例释放前确认重要成果已同步。公开仓库的 Git 历史可长期保留，.gitignore 不能保护已跟踪的文件；若凭据泄露，应立即撤销或轮换。不要把真实密钥作为示例。

AI 辅助内容应核查；未经实际执行的实验不得标为已完成。
