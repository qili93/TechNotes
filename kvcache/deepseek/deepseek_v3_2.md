# DeepSeek-V3.2(671B-A37B)：MLA + DSA w/ Top2048

<!-- 优先级：官方部署 deepseek-ai 仓含 FlashMLA / DeepGEMM 等 > 推理部署引擎 vLLM / SGLang > HuggingFace 模型源码 model.py -->
 
> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

## 一、KV 缓存容量 (Bytes)

Attention 部分的缓存容量包含 Main KV 和 Indexer K，随序列长度线性增加 (无常量)

| 序列长度         | 常量 | 变量 Main KV (FP8) | 变量 Idx K (FP8) | 总量        |
| ---------------- | ---- | ------------------ | ---------------- | ----------- |
| 单层/token       | 0    | seq×656 B          | seq×132 B        | seq×788 B   |
| 整模型61层/token | 0    | seq×40016 B        | seq×8052 B       | seq×48068 B |
| KV序列 8K        | 0    | 0.328 GB           | 0.066 GB         | 0.394 GB    |
| KV序列 32K       | 0    | 1.311 GB           | 0.264 GB         | 1.575 GB    |
| KV序列 128K      | 0    | 5.245 GB           | 1.055 GB         | 6.300 GB    |

### 1.1 Main KV 缓存 (MLA FP8)

> 注：这里以 deepseek-ai/FlashMLA 的 V3.2 部署实现为基准（656 B/token），vLLM/SGLang 中存在其他规格实现路径。

```python
# Main KV 缓存 (MLA) = 656 Bytes/token
K = [b, tokens, 1, qk_rope(64)] = 128 # BF16 位置编码需高精
V = [b, tokens, 1, kv_lora(512)] = 528 # FP8 E4M3 = 512 + 4×4
# 注：kv_lora(512) FP8 每 128 共享一个 FP32 的 scale factor 4x4 Bytes

# 合计
Main KV = 128 + 528 = 656 B/token
```

### 1.2 Indexer K 缓存 (DSA FP8)

```python
K_idx = [b, tokens, 1, idx_dim(128)] = 132 # FP8 E4M3 = 128 + 4
# 注：128 FP8 元素共享一个 FP32 的 scale factor = 1x4 Bytes

Indexer K = 132 B/token
```

### 1.3 整模型 Global KV Cache

Main KV 和 Indexer K 合并计算

```python
# 单层 Main KV + Indexer K
656 + 132 = 788 B/token
# 61 层合计
61 Layers x 788 B/token = 48068 B/token

############ 随序列长度线性增加 ############
# 8K
8K = 8192 * 48068 Bytes = 0.393773056 GB
# 32K
32K = 32768 * 48068 Bytes = 1.575092224 GB
# 128K
128K = 131072 * 48068 Bytes = 6.300368896 GB
```

Main KV 和 Indexer K 独立计算

```python
# Main KV
61 Layers x 656 B/token = 40016 B/token
############ 随序列长度线性增加 ############
# 8K
8K = 8192 * 40016 Bytes = 0.327811072 GB
# 32K
32K = 32768 * 40016 Bytes = 1.311244288 GB
# 128K
128K = 131072 * 40016 Bytes = 5.244977152 GB

# Indexer K
61 Layers x 132 B/token = 8052 B/token
############ 随序列长度线性增加 ############
# 8K
8K = 8192 * 8052 Bytes = 0.065961984 GB
# 32K
32K = 32768 * 8052 Bytes = 0.263847936 GB
# 128K
128K = 131072 * 8052 Bytes = 1.055391744 GB

# Main KV + Indexer K (与合并计算一致)
40016 + 8052 = 48068 B/token
```

## 二、KV 访存量 (Bytes)

这里访存量包含 Main KV 和 Indexer K，Main KV 固定 Top2048 不随序列增加，Indexer K 随序列增长。

| 序列长度                | 常量 Main KV (Top2048) | 变量 Indexer K (全量 Seq) | 总量                  |
| ----------------------- | ---------------------- | ------------------------- | --------------------- |
| 单层/token              | 1.343488 MB            | seq×132 B                 | 1.343 MB + seq×132 B  |
| 整模型61层/token        | 0.082 GB               | seq×8052 B                | 0.082 GB + seq×8052 B |
| 整模型61层: KV序列 8K   | 0.082 GB               | 0.066 GB                  | 0.148 GB              |
| 整模型61层: KV序列 32K  | 0.082 GB               | 0.264 GB                  | 0.346 GB              |
| 整模型61层: KV序列 128K | 0.082 GB               | 1.055 GB                  | 1.137 GB              |

```python
############ 常量部分：Main KV 只读 TopK = 2048 #############
# 单层 Main KV
Main KV = 2048 * 656 = 1343488 B # 固定 2048，不随序列增加
# 61 层合计
61 Layers x 1343488 B = 81952768 B = 0.082 GB

############ 变量部分：Indexer K 全量 Seq 扫描 #############
# 单层 132 B/token，61 层合计
61 Layers x 132 B/token = 8052 B/token
# 8K
8K = 8192 * 8052 Bytes = 0.065961984 GB
# 32K
32K = 32768 * 8052 Bytes = 0.263847936 GB
# 128K
128K = 131072 * 8052 Bytes = 1.055391744 GB

############ 总量 = 常量 + 变量 #############
# 8K
8K = 81952768 + 65961984 Bytes = 0.147914752 GB
# 32K
32K = 81952768 + 263847936 Bytes = 0.345800704 GB
# 128K
128K = 81952768 + 1055391744 Bytes = 1.137344512 GB
```

## 三、Decoder 访存量和计算量

MLA Decoder 部分采用 [MQA 矩阵吸收形态](https://github.com/CalvinXKY/InfraTech/blob/main/models/deepseek_v3_2/DSA_MQA.jpg):

> 注：MLA kv_b_proj 吸收权重在 DeepGEMM 中是 FP8，在 vLLM/SGLang 中是 BF16，以下计算部分以 DeepGEMM FP8 为准。

### 3.1 激活权重访存分解

| #   | 模块 (执行序)                  | 激活参数 | 精度 (DeepSeek 官方部署口径) | 权重访存/token (batch=1) |
| --- | ------------------------------ | -------- | ---------------------------- | ------------------------ |
| 1   | Embedding (只读 1 行)          | —        | BF16                         | 14 KB                    |
| 2   | Input/Post RMSNorm (+final)    | 0.001 B  | BF16                         | 1.763 MB                 |
| 3a  | MLA q_a_proj (61 层)           | 0.672 B  | FP8                          | 0.6716 GB                |
| 3b  | MLA kv_a_proj_with_mqa (61 层) | 0.252 B  | FP8                          | 0.2519 GB                |
| 3c  | MLA q_a/kv_a_layernorm (61 层) | 0.000 B  | BF16                         | 0.250 MB                 |
| 3d  | MLA q_b_proj (61 层)           | 2.303 B  | FP8                          | 2.3027 GB                |
| 3e  | MLA kv_b_proj 吸收权重 (61 层) | 1.023 B  | FP8 block-wise (DeepGEMM)    | 1.0234 GB                |
| 3f  | MLA o_proj (61 层)             | 7.164 B  | FP8                          | 7.1639 GB                |
| 3g  | MLA FP8 block scale (61 层)    | —        | FP32                         | 2.793 MB                 |
| 3   | **MLA 小计 (61 层)**           | 11.414 B |                              | **11.4165 GB**           |
| 4a  | Indexer wq_b (61 层)           | 0.768 B  | FP8                          | 0.7676 GB                |
| 4b  | Indexer wq_b FP8 scale (61 层) | —        | FP32                         | 0.187 MB                 |
| 4c  | Indexer wk (61 层)             | 0.056 B  | FP8                          | 0.0560 GB                |
| 4d  | Indexer wk FP8 scale (61 层)   | —        | FP32                         | 0.014 MB                 |
| 4e  | Indexer weights_proj (61 层)   | 0.028 B  | BF16                         | 0.0560 GB                |
| 4f  | Indexer k_norm (61 层)         | 0.000 B  | FP32                         | 0.062 MB                 |
| 4   | **Indexer 小计 (61 层)**       | 0.852 B  |                              | **0.8798 GB**            |
| 5   | MoE Router gate (58 层)        | 0.106 B  | BF16 (+ FP32 bias)           | 0.213 GB                 |
| 6   | MLP (Dense 3 层)               | 1.189 B  | FP8                          | 1.1894 GB                |
| 7   | MoE 路由专家 (58 层 x top8)    | 20.435 B | FP8                          | 20.440 GB                |
| 8   | MoE 共享专家 (58 层 x 1)       | 2.554 B  | FP8                          | 2.555 GB                 |
| 9   | lm_head                        | 0.927 B  | BF16                         | 1.853 GB                 |
|     | 合计                           | 37.477 B |                              | **≈ 38.548 GB**          |

```python
############ 1) Embedding: checkpoint BF16 #############
# 每 token 只读 1 行 BF16
Embedding = 7168 x 2 = 14 KB

############ 2) Input/Post-Attention RMSNorm + final norm #############
# vLLM/SGLang 部署 downcast 到 BF16（kernel 内 upcast 到 FP32 计算）
61 Layers x (7168 + 7168) x 2 + 7168 (final) x 2 = 1.763 MB

############ 3) MLA (61 层) #############
# 3a) q_a_proj (FP8)
61 Layers x (1536 x 7168) x 1 = 0.671613 GB
61 Layers x (1536/128)*(7168/128) x 4 = 0.164 MB # scale
# 3b) kv_a_proj_with_mqa (FP8)
61 Layers x (576 x 7168) x 1 = 0.251855 GB
61 Layers x ceil(576/128)*(7168/128) x 4 = 0.068 MB # scale
# 3c) q_a_layernorm + kv_a_layernorm (BF16)
61 x (1536 + 512) x 2 = 0.250 MB
# 3d) q_b_proj (FP8)
61 Layers x (24576 x 1536) x 1 = 2.302673 GB
61 Layers x (24576/128)*(1536/128) x 4 = 0.562 MB # scale
# 3e) kv_b_proj 吸收权重: 官方部署保持 FP8 block-wise，用 DeepGEMM FP8 bmm
61 Layers x (128 x 256 x 512) x 1 = 1.023410 GB
61 Layers x (128*256/128)*(512/128) x 4 = 0.250 MB # scale
# 3f) o_proj (FP8)
61 Layers x (16384 x 7168) x 1 = 7.163871 GB
61 Layers x (16384/128)*(7168/128) x 4 = 1.749 MB # scale
# 小计
0.671613 + 0.000164 + 0.251855 + 0.000068 + 0.000250 + 2.302673 + 0.000562 + 1.023410 + 0.000250 + 7.163871 + 0.001749 = 11.416465 GB

############ 4) Indexer (61 层) #############
# wq_b (FP8)
61 Layers x (8192 x 1536) x 1 = 0.767558 GB
61 Layers x (8192/128)*(1536/128) x 4 = 0.187 MB # scale
# wk (FP8)
61 Layers x (7168 x 128) x 1 = 0.055968 GB
61 Layers x (7168/128)*(128/128) x 4 = 0.014 MB # scale
# weights_proj (BF16): 对 top-k 离散选择敏感的 gate 类投影，精度保留 BF16
61 Layers x (7168 x 64) x 2 = 0.055968 GB
# k_norm: LayerNorm (FP32) 高精减少误差，避免 top-k 翻转
61 x 128 x 2 x 4 = 0.062 MB
# 小计
0.767558 + 0.000187 + 0.055968 + 0.000014 + 0.055968 + 0.000062 = 0.879757 GB

############ 5) MoE Router gate (58 层) #############
# Gate weight BF16 + e_score_correction_bias (FP32)
58 Layers x (256 x 7168 x 2 + 256 x 4) = 0.213 GB

############ 6) MLP (Dense 3 层) #############
# gate_up_proj + down_proj (FP8)
3 Layers x (2 x 7168x18432 + 18432x7168) x 1 = 1.189 GB
3 Layers x (7168/128)*(18432/128) x 3 x 4 = 0.290304 MB # scale

############ 7) MoE 专家 (58 层: 路由 top8 + 共享 1) #############
# DeepGEMM FP8 block-wise (w13/w2)
58 Layers x (8 + 1) x 3 x (7168 x 2048) x 1 = 22.989 GB
58 Layers x (8 + 1) x 3 x (7168/128)*(2048/128) x 4 = 5.612544 MB

############ 8) lm_head #############
# BF16 in vLLM / SGLang
129280 x 7168 x 2 = 1.853 GB

############ 总量 (batch=1) #############
0.000014 + 0.001763 + 11.416465 + 0.879757 + 0.212920 + 1.189375 + 22.994593 + 1.853358 = 38.548 GB
```

### 3.2 Batch 摊薄与 KV 访存对比

权重访存按均匀路由口径拆分：每个 token 激活 top8 路由专家，均匀路由下单步命中的路由专家并集 = `min(B x top8, 256)`——B ≤ 32 时各 token 的专家互不重叠，之后饱和到全部 256 个，每个专家权重每步只读一次；共享专家（每层 1 份）和非专家权重由 B 个 token 共享，按 `1/B` 摊薄。表中路由专家权重与其余权重分列，KV 按第二节的单 token 访存量单列（不摊薄）：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV 8K    | KV 32K   | KV 128K  | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | -------- | -------- | -------- | ------------- | --------- |
| 1     | 8             | 20.440 GB      | 18.109 GB          | 0.148 GB | 0.346 GB | 1.137 GB | 97.1%         | 39.686 GB |
| 8     | 64            | 20.440 GB      | 2.264 GB           | 0.148 GB | 0.346 GB | 1.137 GB | 95.2%         | 23.841 GB |
| 32    | 256           | 20.440 GB      | 0.566 GB           | 0.148 GB | 0.346 GB | 1.137 GB | 94.9%         | 22.143 GB |
| 64    | 256           | 10.220 GB      | 0.283 GB           | 0.148 GB | 0.346 GB | 1.137 GB | 90.2%         | 11.640 GB |
| 128   | 256           | 5.110 GB       | 0.141 GB           | 0.148 GB | 0.346 GB | 1.137 GB | 82.2%         | 6.389 GB  |
| 256   | 256           | 2.555 GB       | 0.071 GB           | 0.148 GB | 0.346 GB | 1.137 GB | 69.8%         | 3.763 GB  |

```python
############ 均匀路由：单步命中的路由专家并集 #############
# 单槽专家 (58 层 x 1 个专家) = w13/w2 权重 + DeepGEMM FP8 block scale
58 x 3 x (7168 x 2048) x 1 + 58 x 3 x (7168/128)*(2048/128) x 4 = 2.554955 GB

# 路由专家: B 个 token 各激活 top8，均匀路由下并集 = min(B x top8, 256) 个
# 饱和前 (B x top8 <= 256，即 B <= 32): 各 token 专家互不重叠，每 token 8 份
# 饱和后 (B > 32): 并集固定 256 个，每 token 按 256 / B 份摊薄
命中专家 = min(B x 8, 256)
路由专家/token = min(B x 8, 256) x 2.554955 / B
B=1   -> 8 x 2.554955 = 20.440 GB
B=8   -> 64 x 2.554955 / 8 = 20.440 GB
B=32  -> 256 x 2.554955 / 32 = 20.440 GB
B=64  -> 256 x 2.554955 / 64 = 10.220 GB
B=128 -> 256 x 2.554955 / 128 = 5.110 GB
B=256 -> 256 x 2.554955 / 256 = 2.555 GB

############ 除路由专家外的权重/token (按 1/B 摊薄) #############
# 共享专家: 每层 1 份，整个 batch 共享
共享专家/token = 2.554955 / B
# 非专家权重: Embedding / Norm / MLA / Indexer / Router / Dense MLP / lm_head
非专家/token = 15.554 / B
# 合计
除路由专家外权重/token = (2.554955 + 15.554) / B = 18.109 / B
B=1   = 18.109 GB
B=8   = 2.264 GB
B=32  = 0.566 GB
B=64  = 0.283 GB
B=128 = 0.141 GB
B=256 = 0.071 GB

############ 第二节 KV 访存 (每 token 独立，不摊薄) #############
KV 8K   = 0.148 GB
KV 32K  = 0.346 GB
KV 128K = 1.137 GB

############ 总和@128K = 路由专家 + 除路由外权重 + KV 128K #############
# 按未取整值相加后保留 3 位小数
B=1   -> 39.686 GB
B=8   -> 23.841 GB
B=32  -> 22.143 GB
B=64  -> 11.640 GB
B=128 -> 6.389 GB
B=256 -> 3.763 GB
```

### 3.3 Decoder 计算量 (FLOPs)

> 对齐 DeepSeek 论文，计算量以 BF16 为基准，BF16 是 1.0, FP8 是 0.5，FP4 是 0.25

GEMM 和 MLA 固定 Top2048 不随序列增加，Indexer 随序列增长。

**每 token 常量权重计算量 **

| #   | 模块 (执行序)                  | 激活参数 | 精度            | GFlops/token |
| --- | ------------------------------ | -------- | --------------- | ------------ |
| 1a  | MLA q_a_proj (61 层)           | 0.672 B  | FP8             | 0.672        |
| 1b  | MLA kv_a_proj_with_mqa (61 层) | 0.252 B  | FP8             | 0.252        |
| 1c  | MLA q_b_proj (61 层)           | 2.303 B  | FP8             | 2.303        |
| 1d  | MLA kv_b_proj 吸收 bmm (61 层) | 1.023 B  | FP8 block-wise  | 1.023        |
| 1e  | MLA o_proj (61 层)             | 7.164 B  | FP8             | 7.164        |
| 1   | **MLA 小计 (61 层)**           | 11.414 B |                 | **11.414**   |
| 3a  | Indexer wq_b (61 层)           | 0.768 B  | FP8             | 0.768        |
| 3b  | Indexer wk (61 层)             | 0.056 B  | FP8             | 0.056        |
| 3c  | Indexer weights_proj (61 层)   | 0.028 B  | BF16            | 0.056        |
| 3   | **Indexer 小计 (61 层)**       | 0.852 B  |                 | **0.880**    |
| 5   | MLP (Dense 3 层)               | 1.189 B  | FP8             | 1.189        |
| 6a  | MoE Router gate (58 层)        | 0.106 B  | BF16            | 0.213        |
| 6b  | MoE 路由专家 (58 层 x top8)    | 20.435 B | FP8             | 20.435       |
| 6c  | MoE 共享专家 (58 层 x 1)       | 2.554 B  | FP8             | 2.554        |
| 6   | **MoE 小计 (58 层)**           | 23.095 B |                 | **23.202**   |
| 7   | lm_head                        | 0.927 B  | BF16            | 1.853        |
|     | 合计                           | 37.477 B |                 | **38.538**   |

**每 token 总量（按序列长度，三列互不重叠）**

| 序列长度 (每 token) | 常量权重 (1+3+5+6+7) | MLA Attn (2, Top2048 常量) | Indexer 打分 (4, 变量) | 总量                             |
| ------------------- | -------------------- | ------------------------ | --------------------- | -------------------------------- |
| 通式                | 38.538 GFlops        | 34.796 GFlops            | seq×499712 FLOPs      | 73.334 GFlops + seq×499712 FLOPs |
| 4K                  | 38.538 GFlops        | 34.796 GFlops            | 2.047 GFlops          | 75.381 GFlops                    |
| 16K                 | 38.538 GFlops        | 34.796 GFlops            | 8.187 GFlops          | 81.521 GFlops                    |
| 64K                 | 38.538 GFlops        | 34.796 GFlops            | 32.749 GFlops         | 106.083 GFlops                   |
| 256K                | 38.538 GFlops        | 34.796 GFlops            | 130.997 GFlops        | 204.331 GFlops                   |
| 1024K               | 38.538 GFlops        | 34.796 GFlops            | 523.986 GFlops        | 597.320 GFlops                   |

**与 DeepSeek-V4.1 Tech Report Figure 2 对齐**

| 序列长度 | 3.3 计算 (GFlops/token) | Figure 2 读数 (GFlops/token) | 误差 (读数 − 计算) |
| -------- | ----------------------- | ---------------------------- | ------------------ |
| 4K       | 75.381                  | 76.7                         | +1.32 G (+1.75%)   |
| 16K      | 81.521                  | 82.9                         | +1.38 G (+1.69%)   |
| 64K      | 106.083                 | 107.5                        | +1.42 G (+1.34%)   |
| 256K     | 204.331                 | 206.2                        | +1.87 G (+0.91%)   |
| 1024K    | 597.320                 | 590.4                        | −6.92 G (−1.16%)   |

> Figure 2 读数由官方 Tech Report 内嵌图数字化得到（`DeepSeek_V41_Tech_Report.pdf`），对数轴上 1 px ≈ 1.1%，误差在读数精度内。

```python
############ 1) 常量部分：MLA 权重 GEMM 计算 #############
# 1a) q_a_proj (FP8)
61 Layers x (1536 x 7168) x 2 x FP8(0.5) = 0.672 GFlops
# 1b) kv_a_proj_with_mqa (FP8)
61 Layers x (576 x 7168) x 2 x FP8(0.5) = 0.252 GFlops
# 1c) q_b_proj (FP8)
61 Layers x (24576 x 1536) x 2 x FP8(0.5) = 2.303 GFlops
# 1d) kv_b_proj 吸收权重: 官方部署保持 FP8 block-wise，用 DeepGEMM FP8 bmm
61 Layers x 128 x 128 x 512 x 2 x FP8(0.5) = 0.512 GFlops # q_nope @ W_UK^T
61 Layers x 128 x 512 x 128 x 2 x FP8(0.5) = 0.512 GFlops # x @ W_UV
0.512 + 0.512 = 1.023 GFlops # bmm 合计
# 1e) o_proj (FP8)
61 Layers x (16384 x 7168) x 2 x FP8(0.5) = 7.164 GFlops
# MLA 权重 GEMM 小计（含吸收 bmm）
0.672 + 0.252 + 2.303 + 1.023 + 7.164 = 11.414 GFlops

############ 2) 常量部分：MLA Attn (Top2048) #############
# Q@K.T = Q [b, Hq(128), seq_q, kv_lora(512)+qk_rope(64)] @ K [b, topk(2048), kv_lora(512)+qk_rope(64)].T = P [b, Hq(128), seq_q, topk(2048)]
# P@V   = P [b, Hq(128), seq_q, topk(2048)] @ V [b, topk(2048), kv_lora(512)] = O [b, Hq(128), seq_q, kv_lora(512)]
# 注：FlashMLA 的 FP8 KV 反量化到 BF16 后做 MMA；BF16 是 1.0
61 Layers x Hq(128) x seq_q(1) x topk(2048) x (512+64+512) x 2 x BF16(1) = 34.796 GFlops

############ 3) 常量部分：Indexer 权重 GEMM 计算 #############
# 3a) Indexer wq_b (FP8)
61 Layers x (8192 x 1536) x 2 x FP8(0.5) = 0.768 GFlops
# 3b) Indexer wk (FP8)
61 Layers x (7168 x 128) x 2 x FP8(0.5) = 0.056 GFlops
# 3c) Indexer weights_proj (BF16)
61 Layers x (7168 x 64) x 2 x BF16(1) = 0.056 GFlops
# Indexer 小计
0.768 + 0.056 + 0.056 = 0.880 GFlops

############ 4) 变量部分：Indexer 打分 (全量 Seq) #############
# logits = q_idx [b, idx_head(64), seq_q, idx_dim(128)] @ k_idx [b, seq_k, idx_dim(128)].T
# 注：计算和存储格式都是 FP8，计算量随序列增长
61 Layers x idx_head(64) x seq_q(1) x seq_k x idx_dim(128) x 2 x FP8(0.5) = 499712 FLOPs/token
# 4K
4K = 4096 * 499712 FLOPs = 2.047 GFlops
# 16K
16K = 16384 * 499712 FLOPs = 8.187 GFlops
# 64K
64K = 65536 * 499712 FLOPs = 32.749 GFlops
# 256K
256K = 262144 * 499712 FLOPs = 130.997 GFlops
# 1024K
1024K = 1048576 * 499712 FLOPs = 523.986 GFlops

############ 5) 常量部分：MLP 权重 GEMM 计算 #############
# Dense MLP (FP8)
3 Layers x (2 x 7168x18432 + 18432x7168) x 2 x FP8(0.5) = 1.189 GFlops

############ 6) 常量部分：MoE 权重 GEMM 计算 #############
# 6a) MoE Router gate (BF16)
58 Layers x (256 x 7168) x 2 x BF16(1) = 0.213 GFlops
# 6b) MoE 路由专家 (每 token top8, FP8)
58 Layers x 8 x 3 x (7168 x 2048) x 2 x FP8(0.5) = 20.435 GFlops
# 6c) MoE 共享专家 (58 层 x 1, FP8)
58 Layers x 1 x 3 x (7168 x 2048) x 2 x FP8(0.5) = 2.554 GFlops
# MoE 小计
0.213 + 20.435 + 2.554 = 23.202 GFlops

############ 7) 常量部分：lm_head #############
# lm_head (BF16)
129280 x 7168 x 2 x BF16(1) = 1.853 GFlops

############ 8) 总量 #############
# 常量权重合计
11.414 + 0.880 + 1.189 + 23.202 + 1.853 = 38.538 GFlops
# 4K
4K = 38.538 + 34.796 + 2.047 = 75.381 GFlops
# 16K
16K = 38.538 + 34.796 + 8.187 = 81.521 GFlops
# 64K
64K = 38.538 + 34.796 + 32.749 = 106.083 GFlops
# 256K
256K = 38.538 + 34.796 + 130.997 = 204.331 GFlops
# 1024K
1024K = 38.538 + 34.796 + 523.986 = 597.320 GFlops
```

> 注：Embedding 为查表、RMSNorm / k_norm 为逐元素，均不计 GEMM；FP8 block scale 只影响访存，不计 FLOPs。合计 37.477 B 与 3.1 的激活参数合计一致。

## 四、Prefill 访存量和计算量

MLA Prefill 部分采用 [MHA 非吸收形态](https://github.com/CalvinXKY/InfraTech/blob/main/models/deepseek_v3_2/DSA_MHA.jpg)

> 因果掩码：Indexer 只算下三角 ≈ seq²/2；FlashMLA sparse prefill 每 query 只算 top-k=2048，前 2048 个位置按 `min(2048, pos)` 计。平均 key 数：4K 1,536.25（75.01%）、16K 1,920.06（93.75%）、64K 2,016.02（98.44%）、256K 2,040.00（99.61%）、1024K 2,046.00（99.90%）。

### 4.1 激活权重访存（按 S 摊薄）

权重集合与 3.1 相同，单步把全部专家权重与非专家权重读一遍。4K 及以上 `S x top8 ≥ 256`，均匀路由下 256 个路由专家全部命中（每个专家权重每步只读一次），再加上 58 层共享专家与非专家权重：

```python
# 路由专家: 256 个专家并集，单槽 = 58 层 x 3 x (7168 x 2048) FP8 + scale = 2.554955 GB
256 x 2.554955 = 654.068 GB/step
# 共享专家 + 非专家权重 (同 3.1 / 3.2)
2.554955 + 15.554 = 18.109 GB/step
# 权重/step
654.068 + 18.109 = 672.177 GB/step
```

| S     | 命中路由专家 | 路由专家/step | 其余权重/step | 权重/step | 权重/token |
| ----- | ------------ | ------------- | ------------- | --------- | ---------- |
| 4K    | 256          | 654.068 GB    | 18.109 GB     | 672.177 GB | 0.164 GB   |
| 16K   | 256          | 654.068 GB    | 18.109 GB     | 672.177 GB | 0.041 GB   |
| 64K   | 256          | 654.068 GB    | 18.109 GB     | 672.177 GB | 0.010 GB   |
| 256K  | 256          | 654.068 GB    | 18.109 GB     | 672.177 GB | 0.0026 GB  |
| 1024K | 256          | 654.068 GB    | 18.109 GB     | 672.177 GB | 0.00064 GB |

### 4.2 KV 访存（写 + 读）

每个 token 的 KV 访存分三部分，互不重叠：

- KVCache 写：Main KV 656 B + Indexer K 132 B，共 `788 B/层 x 61 层 = 48,068 B/token`。
- MLA 读（Top-k）：每 query 读平均 key 数个 656 B 的 Main KV `avg_keys x 656B x 61 = avg_keys x 40016 B`。
- Indexer 读：每 query 读因果前缀的 Indexer K，61 层合计 `(S + 1) / 2 x 132B x 61 ≈ S / 2 x 8,052 B`。

| S     | 平均 keys | MLA 读/token | Indexer 读/token | KV 写/token | 合计/token   | 单步合计                 |
| ----- | --------- | ------------ | ---------------- | ----------- | ------------ | ------------------------ |
| 4K    | 1,536.25  | 61.475 MB    | 16.495 MB        | 0.048 MB    | 78.017 MB    | 0.320 TB                 |
| 16K   | 1,920.06  | 76.833 MB    | 65.966 MB        | 0.048 MB    | 142.847 MB   | 2.340 TB                 |
| 64K   | 2,016.02  | 80.673 MB    | 263.852 MB       | 0.048 MB    | 344.573 MB   | 22.582 TB                |
| 256K  | 2,040.00  | 81.633 MB    | 1,055.396 MB     | 0.048 MB    | 1,137.077 MB | 298.078 TB               |
| 1024K | 2,046.00  | 81.873 MB    | 4,221.571 MB     | 0.048 MB    | 4,303.492 MB | 4,512.538 TB (≈ 4.51 PB) |

> 单步合计 = 合计/token × S ÷ 1e6，

```python
# MLA 平均 key 数 (因果 + Top2048 截断)
avg_keys = (2048 x 2049 / 2 + (S - 2048) x 2048) / S    # S >= 2048
# 4K:    1536.25 (75.01%)
# 16K:   1920.06 (93.75%)
# 64K:   2016.02 (98.44%)
# 256K:  2040.00 (99.61%)
# 1024K: 2046.00 (99.90%)

# KV 写
61 x (656 + 132) = 48068 B/token = 0.048 MB/token
# MLA 读
avg_keys x 656 x 61 = avg_keys x 40016 B
# Indexer 读 (因果前缀平均 S/2)
(S + 1) / 2 x 132 x 61 = (S + 1) / 2 x 8052 B
```

**每 token 权重 / KV 对比**

| S     | 权重/token | KV/token    | 权重占比 |
| ----- | ---------- | ----------- | -------- |
| 4K    | 0.164 GB   | 0.078 GB    | 67.8%    |
| 16K   | 0.041 GB   | 0.143 GB    | 22.3%    |
| 64K   | 0.010 GB   | 0.345 GB    | 2.9%     |
| 256K  | 0.0026 GB  | 1.137 GB    | 0.2%     |
| 1024K | 0.00064 GB | 4.303 GB    | 0.01%    |

> 权重/token = 672.177 ÷ S（4.1 的单步权重按 S 摊薄）；KV/token = 4.2 首表 `合计/token` 从 MB 换算成 GB（÷ 1000）；权重占比 = 权重/token ÷ (权重/token + KV/token)。
> prefill 在 4K→16K 之间就从权重主导转为 KV 主导：权重每步只读一遍、按 S 摊薄，而 KV 读随因果前缀线性增长；到 1024K 时权重占比已可忽略。

### 4.3 Prefill 计算量 (FLOPs)

计算量按 3.3 的模块拆解，三项互不重叠（kv_b_proj 已并入 GEMM）：

- 激活权重 GEMM：38.538 GFlops/token x S
- MLA-Attn：10.234 GFlops/token（Top2048）x S x f，这里 f = avg_keys / 2048。
- Indexer：499712 FLOPs/(token·token) x S²/2。

**每 token 激活权重 GEMM 拆解（同 3.3，含 kv_b_proj）**

| #         | 模块                              | GFlops/token |
| --------- | --------------------------------- | ------------ |
| 1a-1c, 1e | MLA 投影 GEMM                     | 10.391       |
| 3a-3c     | Indexer 权重 GEMM                 | 0.880        |
| 5         | Dense MLP (3 层)                  | 1.189        |
| 6a-6c     | MoE (Router + 路由专家 + 共享专家) | 23.202       |
| 7         | lm_head                           | 1.853        |
|           | **权重 GEMM 小计**                | **37.515**   |
| 1d        | kv_b_proj (MHA 展开)              | 1.023        |
|           | **合计**                          | **38.538**   |

| S     | 激活权重 GEMM (含 kv_b) | MLA QK/PV (MHA)  | Indexer 打分      | 总量                                  |
| ----- | ----------------------- | ---------------- | ----------------- | ------------------------------------- |
| 4K    | 157.852 TFlops          | 31.444 TFlops    | 4.192 TFlops      | 193.488 TFlops                        |
| 16K   | 631.407 TFlops          | 157.201 TFlops   | 67.070 TFlops     | 855.678 TFlops                        |
| 64K   | 2,525.626 TFlops        | 660.227 TFlops   | 1,073.123 TFlops  | 4,258.977 TFlops                      |
| 256K  | 10,102.505 TFlops       | 2,672.334 TFlops | 17,169.974 TFlops | 29,944.813 TFlops                     |
| 1024K | 40,410.022 TFlops       | 10,720.759 TFlops | 274,719.577 TFlops | 325,850.358 TFlops (≈ 325.9 PFlops)  |

```python
############ 线性部分：激活权重 GEMM (FP8 + BF16, 含 kv_b_proj) #############
# 37.515 GFlops/token = MLA 投影 10.391 + Indexer 0.880 + Dense MLP 1.189 + MoE 23.202 + lm_head 1.853
# kv_b_proj (MHA 展开, FP8): 61 x 2 x 512 x 32768 x FP8(0.5) = 1.023 GFlops/token
# GEMM 合计 = 37.515 + 1.023 = 38.538 GFlops/token
# 4K
4K = 4096 * 38.538e9 FLOPs = 157.852 TFlops
# 16K
16K = 16384 * 38.538e9 FLOPs = 631.407 TFlops
# 64K
64K = 65536 * 38.538e9 FLOPs = 2525.626 TFlops
# 256K
256K = 262144 * 38.538e9 FLOPs = 10102.505 TFlops
# 1024K
1024K = 1048576 * 38.538e9 FLOPs = 40410.022 TFlops

############ 线性部分：MLA QK/PV (MHA 非吸收, BF16, Top2048 因果平均) #############
# QK: 61 x Hq(128) x seq_q x avg_keys x (128+64) x 2 x BF16(1) = 6.140 GFlops/token @2048
# PV: 61 x Hq(128) x seq_q x avg_keys x v_head(128) x 2 x BF16(1) = 4.094 GFlops/token @2048
# 合计 10.234 GFlops/token @2048，按 f = avg_keys / 2048 缩放
# 4K:   10.234 * 4096 * 0.750122 = 31.444 TFlops
# 16K:  10.234 * 16384 * 0.937531 = 157.201 TFlops
# 64K:  10.234 * 65536 * 0.984383 = 660.227 TFlops
# 256K: 10.234 * 262144 * 0.996096 = 2672.334 TFlops
# 1024K: 10.234 * 1048576 * 0.999024 = 10720.759 TFlops

############ 平方部分：Indexer 打分 (FP8, 因果下三角 ≈ seq²/2) #############
# logits = q_idx [b, idx_head(64), seq_q, idx_dim(128)] @ k_idx [b, seq_k, idx_dim(128)].T
# 61 Layers x idx_head(64) x seq_q x seq_k x idx_dim(128) x 2 x FP8(0.5) = 499712 FLOPs/(token·token)
# 4K
4K = 499712 * 4096² / 2 FLOPs = 4.192 TFlops
# 16K
16K = 499712 * 16384² / 2 FLOPs = 67.070 TFlops
# 64K
64K = 499712 * 65536² / 2 FLOPs = 1073.123 TFlops
# 256K
256K = 499712 * 262144² / 2 FLOPs = 17169.974 TFlops
# 1024K
1024K = 499712 * 1048576² / 2 FLOPs = 274719.577 TFlops

############ 总量 = GEMM + MLA QK/PV + Indexer #############
# 4K
4K = 157.852 + 31.444 + 4.192 = 193.488 TFlops
# 16K
16K = 631.407 + 157.201 + 67.070 = 855.678 TFlops
# 64K
64K = 2525.626 + 660.227 + 1073.123 ≈ 4258.977 TFlops
# 256K
256K = 10102.505 + 2672.334 + 17169.974 = 29944.813 TFlops
# 1024K
1024K = 40410.022 + 10720.759 + 274719.577 = 325850.358 TFlops ≈ 325.9 PFlops
```

> 注：推理 prefill 通常只对最后一个 token 算 lm_head（1.853 GFlops/token），本表与 3.3 口径一致按每 token 计；若只算最后一个 token，可省 `1.853 x (S - 1)` GFlops（4K 约 3.9%，1024K 约 0.6%）。
> 若 kv_b_proj 用 BF16（非 FP8 权重副本），kv_b GEMM 为 2.047 GFlops/token，总量为 197.68 / 872.46 / 4326.09 / 30213.25 / 326924.10 TFlops；FP8 为 1.023，总量 193.49 / 855.68 / 4258.98 / 29944.81 / 325850.36。
> 口径对比：若改用吸收形态 prefill（decode-style 的 W_UK/W_UV 吸收 + bmm），常量计算量为 37.515 GEMM + 34.796 QK/PV + 1.023 bmm = 73.334 GFlops/token；MHA 形态为 38.538 GEMM（含 kv_b）+ 10.234 QK/PV = 48.772 GFlops/token，省约 33%。序列越长 Indexer 占比越高，总量差距会收窄。
> 实现口径：官方 `model.py` 的 `linear()` 在权重为 FP8 时走 `act_quant + fp8_gemm`（DeepGEMM）；vLLM prefill 在 `_compute_prefill_context` 调用 `self.kv_b_proj(kv_c_normed)`（FP8 block-wise ColumnParallelLinear），decode 才 `split_kv_b_proj` 出 W_UK/W_UV 做吸收；SGLang `forward_mha.py` 同样直接调用 `self.kv_b_proj(kv_a)`（输入转 BF16，由 FP8 quant method 完成 GEMM）。三者 prefill 都是 FP8 GEMM，FLOPs 相同，差别只在输入 cast / 量化 layout。
> vLLM 的 `use_fp8_prefill` 路径会把 Q/K/V 转 FP8，MHA QK/PV 可再减半到 5.117 GFlops/token（4K 总量约 177.8 TFlops）；本表按 BF16 计。
> FlashMLA 口径：`flash_mla_sparse_fwd` 的 sparse prefill 是吸收 MQA 形态（V3.2: q/kv 均为 bf16，d_qk=576、d_v=512、h_kv=1），不做 per-head 展开；它和本表的 MHA 非吸收形态不是同一个 kernel。FlashMLA 的 FP8 只用于 KV cache 存储（decode），kernel 会先把 FP8 KV 反量化成 BF16 再做 QK/PV MMA（`README.md:129`），所以 QK/PV 计算量按 BF16 计；MHA 非吸收形态对应 vLLM/SGLang 的 `kv_b_proj` + 标准 attention 路径。
> 参考口径（非部署）：`model.py` eager prefill 是 MHA 展开 + full causal seq²（先算全量 scores 再 top-k mask），128K 约 52,067 TFlops（QK/PV 42,924.93 + Indexer 4,292.49 + GEMM 4,849.66）。它只用于理解模型语义，不是部署的 sparse prefill 路径。

> 口径说明：以上均为 61 层主模型，不含 MTP (`layers.61`)；若部署开启 MTP，KV 和权重各加 1 层。`IndexCache`（跨层 top-k 复用）不是 V3.2 模型结构，官方 `model.py` 每层独立计算 top-k；它是 vLLM/SGLang 的 opt-in 优化，默认关闭，不计入本表。

### 参考

- 模型卡片 https://sebastianraschka.com/llm-architecture-gallery/#card-deepseek-v3-2
- 模型结构https://github.com/CalvinXKY/InfraTech/blob/main/models/deepseek_v3_2/deepseek_v3_2_architecture.jpg
- 模型参数 https://huggingface.co/deepseek-ai/DeepSeek-V3.2/raw/main/config.json
- MLA 量化精度 https://github.com/flashinfer-ai/flashinfer/issues/2426
