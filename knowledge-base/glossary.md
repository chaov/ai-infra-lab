# 术语表

| 术语 | 定义 |
| --- | --- |
| Token | Tokenizer 产生的离散模型输入单位 |
| Logits | 模型输出的未归一化词表分数 |
| Prefill | 对输入上下文进行前向计算并建立缓存 |
| Decode | 利用历史上下文自回归生成后续 Token |
| KV Cache | 各层历史 K/V 缓存 |
| MHA / GQA / MQA | 不同 Query 与 KV Head 共享结构 |
| PagedAttention | 通过分块映射访问非连续 KV 缓存的设计 |
| Scheduler | 决定请求及 Token 何时获得执行资源 |
| TTFT | 请求到第一个输出 Token 的时间 |
| TPOT | 首 Token 后平均每个输出 Token 的时间 |
| Throughput | 单位时间内完成的 Token 或请求数量，必须标注口径 |
