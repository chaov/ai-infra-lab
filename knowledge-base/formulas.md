# 常用公式

## Day 01

标准 uniform 全局 Attention：

$$A=\operatorname{softmax}(QK^T/\sqrt{d_k}+M)V$$

逻辑 KV Cache（无前缀共享，同长序列，K/V 同形状同精度）：

$$M_{KV}=2LB S H_{kv}D_h b$$

不同长度时，以各序列缓存长度之和替代 B×S。GiB = Bytes / 2^30；GB = Bytes / 10^9。

TPOT（N>1）：(最后 Token 时间 − 首 Token 时间)/(N−1)。单请求后续平均生成速度约为 1/TPOT（TPOT 单位为秒）。服务总吞吐量为测量窗口内全部输出 Token 数 / 窗口时长。
