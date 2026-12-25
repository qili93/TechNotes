# DeepSeek-V3.2(671B-A37B)：MLA + DSA w/ Top2048

<!-- 优先级：官方部署 deepseek-ai 仓含 FlashMLA / DeepGEMM 等 > 推理部署引擎 vLLM / SGLang > HuggingFace 模型源码 model.py -->

> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

> 结构参数取自 `deepseek-ai/DeepSeek-V3.2`（本地 `models/DeepSeek-V3.2-FP8/config.json`），权重名称与量化格式由 `model.safetensors.index.json`（92,425 个张量）与 `inference/model.py` 实证。

模型不含 MTP 共计 61 层：`3 Dense + 58 MoE (256 路由专家 top8 + 1 共享专家)`，全 61 层均配备 `MLA + Lightning Indexer (DSA, Top-2048)`，每层独立缓存完整 KV，无序列压缩与跨层复用。

> 口径范围：主模型 61 层；不含 1 层 MTP (`layers.61`，静态增量权重 `11.732 GB`，结构及开启后的等效访存/算力变化见 1.2)。

## 一、部署精度（DeepGEMM / FlashMLA 官方部署口径）

本文权重、激活、KV 缓存与计算量以 DeepSeek 官方生产部署（**DeepGEMM FP8 + FlashMLA**）为基准：全模型线性层与 MoE 专家均为 **FP8 E4M3 W8A8**（`128×128` 块 scale，激活动态 `1×128`）；Main KV **656 B/token**（512 FP8 NoPE + 4×FP32 scale + 64×BF16 RoPE）、Indexer K **132 B/token**（128 FP8 + 1×FP32 scale）；Attention QK/PV **BF16**（decode 读 FP8 缓存反量化，prefill 读 BF16 1152 B/token）。

### 1.1 精度总表

| 组件 | 权重 | 激活 | 计算（系数） | 依据 |
| ---- | ---- | ---- | ------------ | ---- |
| MLA q_a / kv_a / q_b / o_proj (61 层) | FP8 E4M3 (`128×128` 块 scale) | FP8 E4M3 (`1×128` 动态) | FP8×FP8 (`0.5`) | `config.json:45-54` (`weight_block_size=[128,128]`, `scale_fmt=ue8m0`)；`inference/model.py` |
| MLA kv_b_proj (61 层, 展开/吸收) | FP8 E4M3 (`128×128` 块 scale) | FP8 E4M3 | FP8×FP8 (`0.5`) | 官方 DeepGEMM FP8 bmm / prefill FP8 GEMM（vLLM/SGLang decode 吸收路径常转 BF16） |
| MLA Attention QK / PV | Q BF16；decode 读 656 B FP8 缓存，prefill 读 BF16 1152 B | — | BF16×BF16→FP32 (`1.0`) | FlashMLA (`README.md:129` 反量化到 BF16 做 MMA) |
| Indexer wq_b / wk (61 层) | FP8 E4M3 (`128×128` 块 scale) | FP8 E4M3 | FP8×FP8 (`0.5`) | `inference/model.py:345-395` |
| Indexer 打分 q_idx / k_idx (61 层) | k_idx FP8 (`132 B/token`) | q_idx FP8 | FP8×FP8 (`0.5`) | `fp8_index` / DeepGEMM MQA Logits (`128 FP8 + 4B FP32 scale`) |
| Indexer weights_proj (61 层) | BF16 | BF16 / FP32 | BF16 (`1.0`) | `inference/model.py:356`（对 top-k 离散选择敏感，保留 BF16） |
| Dense MLP (3 层) | FP8 E4M3 (`128×128` 块 scale) | FP8 E4M3 | FP8×FP8 (`0.5`) | `inference/model.py:482-510` |
| MoE Router gate (58 层) | BF16 (+ FP32 bias) | BF16 / FP32 | BF16 (`1.0`) | `inference/model.py:534-568` |
| MoE 路由专家 (58 层 × 256, top8) & 共享专家 (×1) | FP8 E4M3 (`128×128` 块 scale) | FP8 E4M3 | FP8×FP8 (`0.5`) | DeepGEMM FP8 block-wise Grouped GEMM |
| embed / lm_head | BF16 | BF16 | BF16 (`1.0`) | 官方 checkpoint |

> **SM90 vs SM100 运行时 Scale 布局差异**：V3.2 主力部署在 Hopper (SM90)，DeepGEMM 保持 `128×128` FP32 块 scale（全模型激活 scale 仅 `8.897 MB`）；若部署在 Blackwell (SM100)，DeepGEMM `layout.hpp:44-50` 会将 `128×128` 块 scale 沿 N 维广播为 `1×128` packed UE8M0（激活 scale 增至 `284.492 MB`，batch=1 权重总访存由 `38.548 GB` 增至 `38.824 GB`，差 `+0.276 GB`）。本文主表按 **SM90 DeepGEMM** 计，SM100 差异见 4.1 备注。

### 1.2 MTP 结构与开启后变化（1 层自回归 `layers.61`）

- **层结构与静态权重**（`model.layers.61.*`、`vllm/model_executor/models/deepseek_mtp.py`）：
  - 输入融合：`enorm(embed(tok))` 与 `hnorm(prev_hidden)` 拼接为 `14336` 维，经 **`eh_proj [7168, 14336]` BF16**（`205.52 MB`，无 FP8 scale）投影回 `7168` 维；
  - Transformer 块：与主干 L3–60 完全同构的 **1 层 MLA + DSA(Top-2048) + MoE(256E top-8 + 1 Shared)**；
  - 输出头：`shared_head.norm` 后复用主干 `lm_head`（`embed_tokens` 与 `shared_head.head` 运行时与主干共享，不重复占显存）；
  - 静态额外权重合计 **`11.732 GB`**（256 路由专家 `11.277 GB` + `eh_proj 205.52 MB` + MLA `187.15 MB` + 共享专家 `44.05 MB` + Idx `14.42 MB` + Gate/Norm `3.81 MB`；按 1024 进制折合 `10.93 GiB`）。
- **KV 容量与 Prefill 变化**：
  - Global KV 容量增加 **`+788 B/token`**（`+656 B` Main + `+132 B` Idx，`48,068 → 48,856 B/token`，`+1.64%`；128K 容量 `6.300 → 6.404 GB`）。
  - Prefill 需同步多跑 1 层 `layers.61` 以预热其 KV 缓存：权重 `+11.732 GB/step`，KV 与计算量均增 `+1.64%`。
- **Decode 开启后每有效接受 token 变化（@128K，按 `÷ AL` 摊薄）**：
  - 单步 Draft 串行开销：`B=1` 权重 `2.661 GB`（含复用 `lm_head 1.853 GB` + top-8 `352.4 MB`），`B=64` 摊薄至 `0.212 GB/seq`；单步算力 `4.305 GFlops`（GEMM `2.660 G` + MLA `0.570 G` + Idx `1.074 G`）。
  - 验证阶段主干并行跑 `q_ver = 1 + k` token：Indexer K 全量缓存被 `q_ver` 个 query 共享读 1 次，Sparse Main KV 读介于 `1×`（L2 复用下界）与 `q_ver×`（无重叠上界）之间。

| 投机模式（128K 序列） | 验证长度 `q_ver` / 接受长 `AL` | B=1 等效权重/tok | B=64 等效权重/tok | 等效 KV 访存/tok | 等效算力/tok |
| --------------------- | ------------------------------ | ---------------- | ----------------- | ---------------- | ------------ |
| **关闭 MTP（本文主表基线）** | 1 / 1.00 | 38.548 GB | 10.503 GB | 1.137 GB | 138.83 G |
| **MTP-1 标准（k=1）** | 2 / ≈1.80 | **34.249 GB (-11.2%)** | **5.953 GB (-43.3%)** | **0.642–0.688 GB (-43.5%)** | 156.65 G (+12.8%) |
| **MTP-3 复用（k=3）** | 4 / ≈2.60 | 41.480 GB (+7.6%) | **4.284 GB (-59.2%)** | **0.459–0.554 GB (-59.6%)** | 218.55 G (+57.4%) |

> 注：`B=1` 下 `MTP-3` 权重反增 `+7.6%` 是因为 `q_ver=4` 使路由专家命中数从 8 扩散至 32（抵消 `÷ AL` 摊薄）；生产并发 `B≥32` 专家已饱和后，MTP 以 `+13%~+57%` 富余算力换取 **`-43%~-59%`** 权重与 KV 带宽节省。

## 二、KV 缓存容量 (Bytes)

Attention 部分的缓存容量包含 Main KV 和 Indexer K，随序列长度线性增加 (无常量 Local SWA 窗口)。

| 序列长度 | 常量 | 变量 Main KV (FP8) | 变量 Idx K (FP8) | 总量 |
| ---------------- | ---- | ------------------ | ---------------- | ----------- |
| 单层/token | 0 | seq×656 B | seq×132 B | seq×788 B |
| 整模型 61 层/token | 0 | seq×40,016 B | seq×8,052 B | seq×48,068 B |
| KV序列 8K | 0 | 0.328 GB | 0.066 GB | 0.394 GB |
| KV序列 32K | 0 | 1.311 GB | 0.264 GB | 1.575 GB |
| KV序列 128K | 0 | 5.245 GB | 1.055 GB | 6.300 GB |

### 2.1 Main KV 缓存 (MLA FP8)

> 注：以 `deepseek-ai/FlashMLA` 的 V3.2 部署实现为基准（656 B/token），vLLM/SGLang 中亦支持 BF16 (`1152 B`) 等路径。

```python
# Main KV 缓存 (MLA) = 656 Bytes/token
K_pe = [b, tokens, 1, qk_rope(64)] = 128 B  # BF16 位置编码保留高精度
KV_c = [b, tokens, 1, kv_lora(512)] = 528 B # FP8 E4M3 = 512 B + 4 × 4 B FP32 scale (每 128 维 1 个)

# 合计
Main KV = 128 + 528 = 656 B/token
```

### 2.2 Indexer K 缓存 (DSA FP8)

```python
K_idx = [b, tokens, 1, idx_dim(128)] = 132 B # FP8 E4M3 = 128 B + 1 × 4 B FP32 scale
Indexer K = 132 B/token
```

### 2.3 整模型 Global KV Cache

```python
# 单层 Main KV + Indexer K = 656 + 132 = 788 B/token
# 61 层合计 = 61 × 788 = 48,068 B/token (Main 40,016 B + Indexer 8,052 B)
8K   =   8,192 × 48,068 B = 0.393773 GB  (Main 0.328 GB + Idx 0.066 GB)
32K  =  32,768 × 48,068 B = 1.575092 GB  (Main 1.311 GB + Idx 0.264 GB)
128K = 131,072 × 48,068 B = 6.300369 GB  (Main 5.245 GB + Idx 1.055 GB)
```

## 三、KV 访存量 (Bytes)

Decoder 每步 (`seq_q = 1`) 的 KV 访存：Main KV 固定读 `min(seq, 2048)`（seq ≥ 2K 后为常量 0.082 GB），Indexer K 全量扫描 `seq`（变量）。

| 序列长度 | 常量 Main KV (Top2048) | 变量 Indexer K (全量 Seq) | 总量 |
| ----------------------- | ---------------------- | ------------------------- | --------------------- |
| 单层/token | 1.343 MB | seq×132 B | 1.343 MB + seq×132 B |
| 整模型 61 层/token | 0.082 GB | seq×8,052 B | 0.082 GB + seq×8,052 B |
| 整模型 61 层: KV序列 8K | 0.082 GB | 0.066 GB | 0.148 GB |
| 整模型 61 层: KV序列 32K | 0.082 GB | 0.264 GB | 0.346 GB |
| 整模型 61 层: KV序列 128K | 0.082 GB | 1.055 GB | 1.137 GB |

```python
############ 常量部分：Main KV 只读 TopK = 2048 #############
61 Layers × 2048 × 656 B = 81,952,768 B = 0.081953 GB

############ 变量部分：Indexer K 全量 Seq 扫描 #############
61 Layers × seq × 132 B = seq × 8,052 B
8K   = 0.065962 GB
32K  = 0.263848 GB
128K = 1.055392 GB

############ 总量 = 常量 + 变量 #############
8K   = 0.081953 + 0.065962 = 0.147915 GB
32K  = 0.081953 + 0.263848 = 0.345801 GB
128K = 0.081953 + 1.055392 = 1.137345 GB
```

## 四、Decoder 访存量和计算量

MLA Decoder 部分采用 **MQA 矩阵吸收形态**：`W_UK` 吸收进 `q_nope`、`W_UV` 吸收进 Attention 输出，KV 缓存只存压缩后的 `512 + 64` 维 latent，不展开 128 个头的 K/V。

> 注：MLA `kv_b_proj` 吸收权重在 DeepGEMM 官方部署中保持 FP8 block-wise，在 vLLM/SGLang 中常转为 BF16；以下按 DeepGEMM FP8 计。

### 4.1 激活权重访存分解

| # | 模块 (执行序) | 激活参数 | 精度 (DeepGEMM SM90) | 权重访存/token (batch=1) |
| --- | ------------------------------ | -------- | ---------------------------- | ------------------------ |
| 1 | Embedding (只读 1 行) | — | BF16 | 14.336 KB |
| 2 | Input/Post RMSNorm (+final) | 0.001 B | BF16 | 1.763 MB |
| 3a | MLA q_a_proj (61 层) | 0.672 B | FP8 | 0.6716 GB |
| 3b | MLA kv_a_proj_with_mqa (61 层) | 0.252 B | FP8 | 0.2519 GB |
| 3c | MLA q_a/kv_a_layernorm (61 层) | 0.0001 B | BF16 | 0.250 MB |
| 3d | MLA q_b_proj (61 层) | 2.303 B | FP8 | 2.3027 GB |
| 3e | MLA kv_b_proj 吸收权重 (61 层) | 1.023 B | FP8 block-wise (DeepGEMM) | 1.0234 GB |
| 3f | MLA o_proj (61 层) | 7.164 B | FP8 | 7.1639 GB |
| 3g | MLA FP8 128×128 scale (61 层) | — | FP32 (SM90) | 2.793 MB |
| 3 | **MLA 小计 (61 层)** | 11.414 B | | **11.4165 GB** |
| 4a | Indexer wq_b (61 层) | 0.768 B | FP8 | 0.7676 GB |
| 4b | Indexer wq_b FP8 scale (61 层) | — | FP32 (SM90) | 0.187 MB |
| 4c | Indexer wk (61 层) | 0.056 B | FP8 | 0.0560 GB |
| 4d | Indexer wk FP8 scale (61 层) | — | FP32 (SM90) | 0.014 MB |
| 4e | Indexer weights_proj (61 层) | 0.028 B | BF16 | 0.0560 GB |
| 4f | Indexer k_norm (61 层) | — | FP32 | 0.062 MB |
| 4 | **Indexer 小计 (61 层)** | 0.852 B | | **0.8798 GB** |
| 5 | MoE Router gate (58 层) | 0.106 B | BF16 (+ FP32 bias) | 0.2129 GB |
| 6 | MLP (Dense 3 层) | 1.189 B | FP8 | 1.1894 GB |
| 7 | MoE 路由专家 (58 层 × top8) | 20.435 B | FP8 | 20.4396 GB |
| 8 | MoE 共享专家 (58 层 × 1) | 2.554 B | FP8 | 2.5550 GB |
| 9 | lm_head | 0.927 B | BF16 | 1.8534 GB |
| | 合计 | 37.477 B | | **≈ 38.548 GB** |

> 对照（SM100 Blackwell 运行时 `1×128` packed UE8M0 scale）：FP8 scale 合计从 `8.897 MB` 增至 `284.492 MB`（`+275.6 MB`），batch=1 总权重访存为 `38.824 GB`。

```python
############ 1) Embedding & 2) RMSNorm #############
Embedding = 7168 × 2 = 14.336 KB
RMSNorm   = 61 × (7168 + 7168) × 2 + 7168 × 2 = 1.763 MB

############ 3) MLA (61 层) #############
q_a_proj:          61 × (1536 × 7168)  × 1 + 0.164 MB = 0.671777 GB
kv_a_proj_with_mqa:61 × (576 × 7168)   × 1 + 0.068 MB = 0.251923 GB
q_a/kv_a norm:     61 × (1536 + 512)   × 2            = 0.000250 GB
q_b_proj:          61 × (24576 × 1536) × 1 + 0.562 MB = 2.303235 GB
kv_b_proj (吸收):  61 × (128×256×512)  × 1 + 0.250 MB = 1.023660 GB
o_proj:            61 × (16384 × 7168) × 1 + 1.749 MB = 7.165620 GB
MLA 小计 = 11.416465 GB

############ 4) Indexer (61 层) #############
wq_b:         61 × (8192 × 1536) × 1 + 0.187 MB = 0.767745 GB
wk:           61 × (7168 × 128)  × 1 + 0.014 MB = 0.055982 GB
weights_proj: 61 × (7168 × 64)   × 2            = 0.055968 GB
k_norm:       61 × 128 × 2 × 4                  = 0.000062 GB
Indexer 小计 = 0.879757 GB

############ 5) Router, 6) Dense MLP, 7-8) MoE, 9) lm_head #############
Router gate: 58 × (256 × 7168 × 2 + 256 × 4)                     = 0.212920 GB
Dense MLP:   3 × 3 × (7168 × 18432) × 1 + 0.290 MB               = 1.189375 GB
MoE 单槽:    58 × 3 × (7168 × 2048) × 1 + 0.624 MB               = 2.554955 GB
MoE 路由×8:  8 × 2.554955                                        = 20.439638 GB
MoE 共享×1:  1 × 2.554955                                        = 2.554955 GB
lm_head:     129280 × 7168 × 2                                   = 1.853358 GB

############ 总量 (batch=1, SM90) #############
Total = 38.548246 GB
```

### 4.2 Batch 摊薄与 KV 访存对比

均匀路由下单步命中的路由专家并集 = `min(B × 8, 256)`，在 `B = 32` 时饱和全部 256 个专家；其余权重 (`18.109 GB`) 按 `1/B` 摊薄，KV 按第三节单 token 访存量独立累加：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV 8K | KV 32K | KV 128K | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | -------- | -------- | -------- | ------------- | --------- |
| 1 | 8 | 20.440 GB | 18.109 GB | 0.148 GB | 0.346 GB | 1.137 GB | 97.1% | 39.686 GB |
| 8 | 64 | 20.440 GB | 2.264 GB | 0.148 GB | 0.346 GB | 1.137 GB | 95.2% | 23.841 GB |
| 32 | 256 | 20.440 GB | 0.566 GB | 0.148 GB | 0.346 GB | 1.137 GB | 94.9% | 22.143 GB |
| 64 | 256 | 10.220 GB | 0.283 GB | 0.148 GB | 0.346 GB | 1.137 GB | 90.2% | 11.640 GB |
| 128 | 256 | 5.110 GB | 0.141 GB | 0.148 GB | 0.346 GB | 1.137 GB | 82.2% | 6.389 GB |
| 256 | 256 | 2.555 GB | 0.071 GB | 0.148 GB | 0.346 GB | 1.137 GB | 69.8% | 3.763 GB |

### 4.3 Decoder 计算量 (FLOPs)

> 实际硬件吞吐口径（相对 BF16 = 1.0）：`FP8 = 0.5`，`BF16 = 1.0`。

**每 token 常量权重计算量**

| # | 模块 (执行序) | 激活参数 | 精度 | 计算公式 | GFlops/token |
| --- | ------------------------------ | -------- | -------------- | ------------------------------------------------------------------------ | ------------ |
| 1a | MLA q_a_proj (61 层) | 0.672 B | FP8 (0.5) | 61 × 1536 × 7168 × 2 × 0.5 | 0.672 |
| 1b | MLA kv_a_proj_with_mqa (61 层) | 0.252 B | FP8 (0.5) | 61 × 576 × 7168 × 2 × 0.5 | 0.252 |
| 1c | MLA q_b_proj (61 层) | 2.303 B | FP8 (0.5) | 61 × 24576 × 1536 × 2 × 0.5 | 2.303 |
| 1d | MLA kv_b_proj 吸收 bmm (61 层) | 1.023 B | FP8 (0.5) | 61 × 128 × 256 × 512 × 2 × 0.5 (`W_UK` + `W_UV`) | 1.023 |
| 1e | MLA o_proj (61 层) | 7.164 B | FP8 (0.5) | 61 × 16384 × 7168 × 2 × 0.5 | 7.164 |
| 1 | **MLA 小计 (61 层)** | 11.414 B | | 1a + 1b + 1c + 1d + 1e | **11.414** |
| 3a | Indexer wq_b (61 层) | 0.768 B | FP8 (0.5) | 61 × 8192 × 1536 × 2 × 0.5 | 0.768 |
| 3b | Indexer wk (61 层) | 0.056 B | FP8 (0.5) | 61 × 7168 × 128 × 2 × 0.5 | 0.056 |
| 3c | Indexer weights_proj (61 层) | 0.028 B | BF16 (1.0) | 61 × 7168 × 64 × 2 × 1 | 0.056 |
| 3 | **Indexer 小计 (61 层)** | 0.852 B | | 3a + 3b + 3c | **0.880** |
| 5 | MLP (Dense 3 层) | 1.189 B | FP8 (0.5) | 3 × 3 × 7168 × 18432 × 2 × 0.5 | 1.189 |
| 6a | MoE Router gate (58 层) | 0.106 B | BF16 (1.0) | 58 × 256 × 7168 × 2 × 1 | 0.213 |
| 6b | MoE 路由专家 (58 层 × top8) | 20.435 B | FP8 (0.5) | 58 × 8 × 3 × 7168 × 2048 × 2 × 0.5 | 20.435 |
| 6c | MoE 共享专家 (58 层 × 1) | 2.554 B | FP8 (0.5) | 58 × 1 × 3 × 7168 × 2048 × 2 × 0.5 | 2.554 |
| 6 | **MoE 小计 (58 层)** | 23.095 B | | 6a + 6b + 6c | **23.202** |
| 7 | lm_head | 0.927 B | BF16 (1.0) | 129280 × 7168 × 2 × 1 | 1.853 |
| | 合计 | 37.477 B | | 1 + 3 + 5 + 6 + 7 (未取整相加) | **38.537** |

**每 token 总量（按序列长度，三列互不重叠）**

| 序列长度 (每 token) | 常量权重 GEMM | MLA Attn (Top2048, BF16) | Indexer 打分 (FP8 变量) | 总量 |
| ------------------- | ------------- | ------------------------ | ----------------------- | -------------------------------- |
| 通式 (seq ≥ 2K) | 38.537 GFlops | 34.796 GFlops | seq×499,712 FLOPs | 73.333 GFlops + seq×499,712 FLOPs |
| 4K | 38.537 GFlops | 34.796 GFlops | 2.047 GFlops | 75.380 GFlops |
| 16K | 38.537 GFlops | 34.796 GFlops | 8.187 GFlops | 81.520 GFlops |
| 64K | 38.537 GFlops | 34.796 GFlops | 32.749 GFlops | 106.082 GFlops |
| 128K | 38.537 GFlops | 34.796 GFlops | 65.498 GFlops | 138.831 GFlops |
| 256K | 38.537 GFlops | 34.796 GFlops | 130.997 GFlops | 204.330 GFlops |
| 1024K | 38.537 GFlops | 34.796 GFlops | 523.986 GFlops | 597.319 GFlops |

**与 DeepSeek-V4.1 Tech Report Figure 2 对齐**

| 序列长度 | 4.3 计算 (GFlops/token) | Figure 2 读数 (GFlops/token) | 误差 (读数 − 计算) |
| -------- | ----------------------- | ---------------------------- | ------------------ |
| 4K | 75.380 | 76.7 | +1.32 G (+1.75%) |
| 16K | 81.520 | 82.9 | +1.38 G (+1.69%) |
| 64K | 106.082 | 107.5 | +1.42 G (+1.34%) |
| 256K | 204.330 | 206.2 | +1.87 G (+0.92%) |
| 1024K | 597.319 | 590.4 | −6.92 G (−1.16%) |

```python
############ 常量权重 GEMM = 38.537393 GFlops #############
############ MLA Attn (MQA 吸收, Top2048, BF16) #############
61 Layers × Hq(128) × topk(2048) × (512 + 64 + 512) × 2 × BF16(1) = 34.795946 GFlops
############ Indexer 打分 (FP8, 全量 Seq) #############
61 Layers × idx_head(64) × seq_k × idx_dim(128) × 2 × FP8(0.5) = seq_k × 499,712 FLOPs
```

## 五、Prefill 访存量和计算量

MLA Prefill 在 vLLM/SGLang 中采用 **MHA 非吸收形态**（`kv_b_proj` 展开 K/V，计算量省约 33%），在 FlashMLA (`flash_mla_sparse_fwd`) 中采用 **MQA 吸收形态（BF16 KV `1152 B/token`）**；因果掩码下 Indexer 算下三角 `≈ S²/2`，Top-2048 前 2048 位置按 `min(2048, pos)` 计：平均 key 数 4K `1,536.25`、16K `1,920.06`、64K `2,016.02`、128K `2,032.01`、256K `2,040.00`、1024K `2,046.00`。

### 5.1 激活权重访存（按 S 摊薄）

单步命中全部 256 个路由专家（`256 × 2.554955 = 654.068 GB`）+ 其余权重 `18.109 GB` = **`672.177 GB/step`**：

| S | 命中路由专家 | 路由专家/step | 其余权重/step | 权重/step | 权重/token |
| ----- | ------------ | ------------- | ------------- | ---------- | ---------- |
| 4K | 256 | 654.068 GB | 18.109 GB | 672.177 GB | 0.164 GB |
| 16K | 256 | 654.068 GB | 18.109 GB | 672.177 GB | 0.041 GB |
| 64K | 256 | 654.068 GB | 18.109 GB | 672.177 GB | 0.010 GB |
| 128K | 256 | 654.068 GB | 18.109 GB | 672.177 GB | 0.0051 GB |
| 256K | 256 | 654.068 GB | 18.109 GB | 672.177 GB | 0.0026 GB |
| 1024K | 256 | 654.068 GB | 18.109 GB | 672.177 GB | 0.00064 GB |

### 5.2 KV 访存（写 + 读，FlashMLA BF16 Prefill 实跑口径）

> **与 Decode 访存格式差异**：FlashMLA Sparse Prefill（`flash_mla_sparse_fwd`）直接读取 **BF16 KV（`576 × 2 = 1152 B/token`）**，而非 decode 侧就地反量化的 `656 B` FP8 缓存。

- **KV 写/准备**：KVCache 持久化写 `61 × (656 + 132) = 48,068 B/token` + 当步 BF16 KV 缓冲写 `61 × 1152 = 70,272 B/token` = `118,340 B/token` (`0.118 MB/token`)。
- **MLA 读（Top-2048, BF16 1152 B/token）**：`avg_keys × 1152 × 61 = avg_keys × 70,272 B/token`。
- **Indexer 读（FP8 132 B/token）**：`(S + 1) / 2 × 132 × 61 = (S + 1) / 2 × 8,052 B/token`。

| S | 平均 keys | MLA 读/token (BF16) | Indexer 读/token (FP8) | KV 写/准备/token | 合计/token | 单步合计 |
| ----- | --------- | ------------------- | ---------------------- | ---------------- | ------------ | ------------------------ |
| 4K | 1,536.25 | 107.955 MB | 16.495 MB | 0.118 MB | 124.568 MB | 0.510 TB |
| 16K | 1,920.06 | 134.927 MB | 65.966 MB | 0.118 MB | 201.011 MB | 3.293 TB |
| 64K | 2,016.02 | 141.669 MB | 263.852 MB | 0.118 MB | 405.640 MB | 26.584 TB |
| 128K | 2,032.01 | 142.793 MB | 527.700 MB | 0.118 MB | 670.611 MB | 87.898 TB |
| 256K | 2,040.00 | 143.355 MB | 1,055.396 MB | 0.118 MB | 1,198.869 MB | 314.276 TB |
| 1024K | 2,046.00 | 143.777 MB | 4,221.571 MB | 0.118 MB | 4,365.466 MB | 4,577.523 TB (≈ 4.58 PB) |

> 对照（按量化存储位宽 `656 B` 估算的理论下界）：4K `78.017 MB/tok` (`0.320 TB`)、128K `609.061 MB/tok` (`79.831 TB`)、1024K `4,303.492 MB/tok` (`4,512.538 TB`)。短序列（4K）因 MLA 读占主体，BF16 Prefill 比存储下界高 60%；长序列（≥128K）因 Indexer FP8 读占主导，两者差距收敛至 10% 以内。

**每 token 权重 / KV 对比**

| S | 权重/token | KV/token | 权重占比 |
| ----- | ---------- | -------- | -------- |
| 4K | 0.164 GB | 0.125 GB | 56.8% |
| 16K | 0.041 GB | 0.201 GB | 17.0% |
| 64K | 0.010 GB | 0.406 GB | 2.5% |
| 128K | 0.0051 GB | 0.671 GB | 0.8% |
| 256K | 0.0026 GB | 1.199 GB | 0.2% |
| 1024K | 0.00064 GB | 4.365 GB | 0.01% |

### 5.3 Prefill 计算量 (FLOPs)

与推理部署对齐（仅对末尾 **1 个 token** 执行 `lm_head`，`0.0019 TFlops`），三项互不重叠：

- 激活权重 GEMM（含 `kv_b_proj` 展开）：`36.684 GFlops/token × S + 0.0019 TFlops`
- MLA QK/PV（MHA 非吸收, BF16）：`10.234 GFlops/token × S × (avg_keys / 2048)`
- Indexer 打分（FP8, 因果下三角）：`499,712 FLOPs/token² × S² / 2`

| S | 激活权重 GEMM (含 kv_b) | MLA QK/PV (MHA) | Indexer 打分 | 总量 (MHA) | 对照：FlashMLA 吸收态 MQA |
| ----- | ----------------------- | ----------------- | ------------------ | ----------------------------------- | ------------------------- |
| 4K | 150.259 TFlops | 31.444 TFlops | 4.192 TFlops | **185.895 TFlops** | 261.361 TFlops |
| 16K | 601.030 TFlops | 157.201 TFlops | 67.070 TFlops | **825.301 TFlops** | 1,202.583 TFlops |
| 64K | 2,404.114 TFlops | 660.227 TFlops | 1,073.123 TFlops | **4,137.465 TFlops** | 5,722.011 TFlops |
| 128K | 4,808.226 TFlops | 1,330.930 TFlops | 4,292.493 TFlops | **10,431.649 TFlops** | 13,625.880 TFlops |
| 256K | 9,616.451 TFlops | 2,672.334 TFlops | 17,169.974 TFlops | **29,458.758 TFlops** | 35,872.359 TFlops |
| 1024K | 38,465.798 TFlops | 10,720.759 TFlops | 274,719.577 TFlops | **323,906.134 TFlops** (≈ 323.9 P) | 349,635.955 TFlops |

```python
# 1) 激活权重 GEMM (不含 lm_head = 38.537393 - 1.853358 = 36.684035 GFlops/token, 含 kv_b_proj 1.023 G)
GEMM = 36.684035 GFlops/token × S + 0.001853 TFlops (末尾 1 token lm_head)
# 2) MLA QK/PV (MHA 非吸收, BF16): 61 × 128 × avg_keys × (128+64+128) × 2 = 10.234102 GFlops/tok @2048
MLA_MHA = 10.234102 GFlops/token × S × (avg_keys / 2048)
# 对照 FlashMLA MQA 吸收态: 61 × 128 × avg_keys × (512+64+512) × 2 = 34.795946 GFlops/tok @2048
MLA_MQA = 34.795946 GFlops/token × S × (avg_keys / 2048)
# 3) Indexer 打分 (FP8, 因果下三角)
Idx = 499,712 × S² / 2
```

> 注：若开启 `prompt_logprobs` 对全序列 `S` 个 token 算 `lm_head`，额外增加 `1.853 × (S - 1)` GFlops（4K +7.59 T、128K +242.92 T、1024K +1,943.39 T）。
> 若 `kv_b_proj` 用 BF16（非 FP8），每 token 多 `1.023 GFlops`；vLLM 的 `use_fp8_prefill` 路径可将 MHA QK/PV 减半至 `5.117 GFlops/token`。
> `IndexCache`（跨层 top-k 复用）是 vLLM/SGLang 的 opt-in 近似优化，非 V3.2 模型结构，默认关闭不计入本表。

## 六、Kernel 实现

- **Attention (FlashMLA / vLLM / SGLang)**：Decode 走 `flash_mla_with_kvcache`（MQA 吸收态，读 `656 B` FP8 缓存反量化为 BF16 tile，QK/PV MMA 全程 BF16→FP32）；Prefill 在 vLLM/SGLang 走 `kv_b_proj` 展开 + MHA Sparse Attention（省 33% 算力），在 FlashMLA 走 `flash_mla_sparse_fwd`（MQA 吸收态，读 BF16 `1152 B/tok`）。
- **MoE & Dense GEMM (DeepGEMM)**：全 61 层线性投影、3 层 Dense MLP、58 层 MoE 专家及 `kv_b_proj` 吸收 bmm 均支持 FP8 `128×128` 分块量化 GEMM（SM90 保持 FP32 `128×128` scale，SM100 广播为 `1×128` packed UE8M0）。
- **Indexer (DeepGEMM MQA Logits)**：`fp8_index` / `fp8_paged_mqa_logits` 对 64 个 FP8 head (`idx_dim = 128`) 扫描全量历史 `k_idx` (`132 B/tok`)，输出 FP32 scores 后取 Top-2048。

## 参考

- 模型卡片 https://sebastianraschka.com/llm-architecture-gallery/#card-deepseek-v3-2
- 模型结构 https://github.com/CalvinXKY/InfraTech/blob/main/models/deepseek_v3_2/deepseek_v3_2_architecture.jpg
- 模型参数 https://huggingface.co/deepseek-ai/DeepSeek-V3.2/raw/main/config.json ；本地 `models/DeepSeek-V3.2-FP8/{config.json,inference/model.py}`
- MLA 量化精度 https://github.com/flashinfer-ai/flashinfer/issues/2426
- 同系列分析 `deepseek_v4_0_flash.md`、`deepseek_v4_0_pro.md`、`deepseek_v4_1_flash.md`
