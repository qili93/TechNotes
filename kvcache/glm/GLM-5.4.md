# GLM-5.4(754B Loop Transformer：78L→106L 执行 + Dual-Bank KV · Native MXFP8)

> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

> 部署精度以 **NVIDIA Blackwell (B200 / B300 / GB200 / GB300, SM100)** 官方主推部署方案为准，硬件吞吐按 SM100 实际 Tensor Core 比例折算（`NVFP4 W4A4 = 0.25`、`FP8 / MXFP8 W8A8 = 0.5`、`BF16 = 1.0`）；与本地 `repos/models/` 原始 checkpoint 及其他量化方案的差异见 **1.3 节**，kernel 实现见 **第六节**。

GLM 系列首个 **Loop Transformer** 原生多模态旗舰（`GlmLoopForConditionalGeneration`, 磁盘物理 **78 层** = `3 Dense + 75 MoE`, `256E top-8 + 1 Shared`, `IndexShare 21 Full + 57 Shared`, `max_position_embeddings=1,048,576`）：执行路径划分为 **`26 Prelude (L0–25) + 28×2 Loop (L26–53 循环 2 次) + 24 Coda (L54–77)` = 106 个有效执行层**，以 78 层静态显存撬动 106 层推理深度（官方对标 2T–3T 级模型能力）。

> 本地官方快照 `repos/models/GLM-5.4-MXFP8`（282 分片，118,980 个张量，`total_size = 780.221 GB`，0.013% 校验误差）为 **Blackwell 原生 OCP MXFP8 (`1×32` UE8M0)**，磁盘即 SM100 运行时格式，**零 scale 广播重排**！

> **Loop Transformer 两大核心工程机制**：① **Gated Progressive Update (`loop_region_gate_1_0/1_1`, BF16 保护)** 抑制跨循环残差幅值爆炸（Pass 1 谨慎建全局表征，Pass 2 放开精细修正）；② **Dual-Bank KV 缓存**——Pass 2 **完全复用 Pass 1 的 Prefix Bank KV 与 Top-2048 稀疏索引（零额外全局 KV、零额外 Indexer 扫描）**，仅维护独立 **`loop_swa_window = 128`** 的轻量 Window Bank（`1.262 MB/req`），通过单次 Joint Softmax 联合注意 `2,048 + 128 = 2,176` 个 key。

> Blackwell 主 KV 采用 vLLM 官方推荐的 **`nvfp4_ds_mla`（`352 B/token`）**，128K 总 KV 仅 **`3.963 GB`**（较 GLM-5.3 `fp8_ds_mla` 再省 **-44.0%**），1M 上下文仅 **`31.697 GB`**！口径范围：主模型 78 物理层（106 执行层）文本主干；不含 1 层 MTP (`L78`, 见 1.2 节) 与 24 层视觉编码器 (`0.60 B` 参数, BF16)。

## 一、部署精度（Blackwell SM100 口径）

官方 `zai-org/GLM-5.4`（`repos/models/GLM-5.4-MXFP8`）是 GLM 系列首款采用 **OCP MXFP8 (`quant_method=mxfp8, weight_block_size=[1,32], scale_fmt=ue8m0`)** 发布的旗舰模型：全部 59,044 个主干与 MTP 线性权重（78+1 层 MLA、21+1 层 Full Indexer `wk`/`wq_b`、3 层 Dense MLP、75+1 层 MoE 专家）直接按 **SM100 `tcgen05` 原生 `1×32` UE8M0 块格式**存储（`1.03125 B/param`），加载无需像 `128×128` 那样重排或 32× 广播；893 个敏感模块（`embed_tokens`、`lm_head`、Norm、Router gate、`weights_proj`、`loop_damp_gates`/`loop_region_gate_*`、视觉编码器）保持 BF16。KV 缓存配 vLLM Blackwell 默认 **`--kv-cache-dtype nvfp4_ds_mla`（`352 B/token`）**。

### 1.1 精度总表

| 组件 | 权重 | 激活 | 计算 | 依据 |
| ---- | ---- | ---- | ---- | ---- |
| MoE 路由 + 共享专家 (75 物理 / 103 执行层) & Dense MLP (L0–2) | OCP MXFP8 E4M3 + 原生 `1×32` UE8M0 (`1.03125 B/p`) | MXFP8 动态 (`1×32`) | FP8×FP8 (0.5) | `GLM-5.4-MXFP8/config.json` (`weight_block_size=[1,32], scale_fmt=ue8m0`) |
| MLA `q_a`/`q_b`/`kv_a`/`kv_b`/`o_proj` (78 物理 / 106 执行层) & Indexer `wk`/`wq_b` (21 层) | OCP MXFP8 E4M3 + 原生 `1×32` UE8M0 | MXFP8 动态 (`1×32`) | FP8×FP8 (0.5) | `GLM-5.4-MXFP8/index.json` 59,044 个带 `weight_scale_inv` 线性张量 |
| Main KV 缓存 (78L Prefix Bank + 28L Window Bank `w=128`) | **`nvfp4_ds_mla` (`352 B/tok`)**：256B FP4 NoPE + 64B FP8 RoPE + 32B FP8 scale | — | BF16×BF16→FP32 (1.0) | vLLM Blackwell GLM-5.4 配方 (`--attention-backend FLASHINFER_MLA_SPARSE --kv-cache-dtype nvfp4_ds_mla`) |
| Indexer K 缓存 (DSA, 仅 21 Full 层，Pass 2 跳过) | FP8 E4M3 (`132 B/tok`) | FP8 `q_idx` | FP8×FP8 (0.5) | IndexShare 21 Full 层 + Pass 2 零 Indexer 复用 |
| `loop_region_gate_1_0/1_1` (`loop_damp_gates`) / Router / `embed` / `lm_head` / `visual.*` | BF16 (`gate` 输出 FP32 logits) | BF16 / FP32 | BF16 (1.0) | `GLM-5.4-MXFP8/config.json` 893 个 `modules_to_not_convert` 保护循环残差门控 |

### 1.2 MTP 投机解码部署与开关前后对比

GLM-5.4 内置 1 层原生 MXFP8 MTP 层（`model.language_model.layers.78`，处于循环体外，**仅执行 1 次不参与 28 层循环**），含完整 MLA + Full Indexer + 256E+1 MoE + `eh_proj`，支持 `index_share_for_mtp_iteration=true`；同时生态已支持外置 **`GLM-5.4-DFlash2`** 块扩散草稿（实测 `AL ≈ 5.0–6.4`）。

**结构与权重**

| 项 | 值 |
| ---- | ---- |
| 草稿层 | 1 层（`layers.78`，非循环）：MXFP8 MLA + MXFP8 Full Indexer + MXFP8 256E+1 MoE + BF16 `eh_proj` |
| 静态权重规模 | **`10.339 GB`**（原生 MXFP8 `1×32` UE8M0；占主干 768.6 GB 的 `+1.35%`） |
| 单步草稿访存 (B=1) | **`2.588 GB`**（含共享 BF16 `lm_head` `1.903 GB`；仅单层远轻于 106 执行层主干！） |
| KV 缓存增量 | 每 token **`+484 B`**（`352 B` `nvfp4_ds_mla` + `132 B` Idx，占主干 **`+1.60%`**，128K 增 `+0.063 GB`） |
| 参考接受长度 `AL` | 原生 MTP 参考同系黄金分布：K=1 `1.85` / K=3 **`3.00`** / K=5 **`3.60`**（外置 DFlash2 可达 `5.0–6.4`） |

**开启 MTP 后的显存、KV 与等效每接受 token 变化（@128K，按 `÷ AL` 摊薄）**

- **静态显存与 KV 增量**：额外加载 1 层 MTP 权重 **`+10.339 GB`**（占主干静态权重的 `+1.35%`）；MTP 自带 1 层完整 MLA + Full Indexer KV 缓存，每 token 增加 **`+484 B`**（**`+1.60%`**，128K 序列增加 `+0.063 GB`）。
- **Prefill 影响**：Prefill 阶段对尾部 token 跑 1 次 MTP 层构建隐藏状态与 KV 缓存（单层权重与算力约占主干的 `~1.3%`；仅尾 token 跑草稿头则 `<0.1%`）。
- **Decode 单步草稿与等效变化**：单步草稿权重访存 **`2.588 GB`**（含共享 `lm_head`）、算力 **`3.39 GFlops`**（@128K）；开启 `index_share_for_mtp_iteration=true` 后，多步草稿（`K=3/5`）仅第 0 步全量扫描 MTP Indexer K，其余 `K-1` 步复用该 Top-2048 索引，大幅压缩草稿 KV 流量。`AL` 参考 SemiAnalysis InferenceX SPEED-Bench (`coding`, `thinking_on`) 实测黄金分布：

| 投机模式（128K 序列） | 草稿 `K` / 验证 `q_ver` / 接受 `AL` | B=1 等效权重/tok | B=64 等效权重/tok | 等效 KV 访存/tok | 等效算力/tok |
| --------------------- | ----------------------------------- | ---------------- | ----------------- | ---------------- | ------------ |
| **关闭 MTP（本文主表基线）** | 0 / 1 / 1.00 | 57.263 GB | 16.432 GB | 441.01 MB | 97.60 G |
| **MTP-1 (Balanced)** | 1 / 2 / **1.85** | **49.691 GB (-13.2%)** | **8.986 GB (-45.3%)** | **248.1–290.1 MB (-43.7%~-34.2%)** | 107.35 G (+10.0%) |
| **MTP-3 (Standard)** | 3 / 4 / **3.00** | **53.753 GB (-6.1%)** | **5.669 GB (-65.5%)** | **153.5–231.2 MB (-65.2%~-47.6%)** | 133.17 G (+36.4%) |
| **MTP-5 (Low-Latency)** | 5 / 6 / **3.60** | **64.052 GB (+11.9%)** | **4.830 GB (-70.6%)** | **128.3–236.2 MB (-70.9%~-46.4%)** | 166.78 G (+70.9%) |

> **Loop Transformer 与 MTP 是天作之合**：由于主干执行 106 层（权重访存 `57.26 GB @B=1`、`16.43 GB @B=64`），而 MTP 草稿层不循环（仅 1 层 `2.59 GB`），开启 MTP-5 在 `B=64` 下可将等效权重访存猛砍 **-70.6%**（`16.43 → 4.83 GB/tok`），等效 KV 访存砍 **-46%~-71%**！

### 1.3 多精度口径与备选方案对比

不同量化精度与 KV 缓存布局在 Blackwell SM100 上的总量对比（统一按 SM100 实际硬件吞吐、运行时 scale 布局、Prefill 末尾 1 token `lm_head` 统计）：

| 口径 | 静态主干权重 | 权重访存/tok (B=1) | 权重访存/tok (B=64) | Decoder 算力 @128K | Prefill 算力 @128K | Global KV/tok |
| ---- | ------------ | ------------------ | ------------------- | ------------------ | ------------------ | ------------- |
| **Official MXFP8 (`1×32`) + `nvfp4_ds_mla` (本文 Blackwell)** | 768.57 GB | **57.263 GB** | **16.432 GB** | **97.60 G** | **9,657.06 T** | 30,228 B |
| Official MXFP8 (`1×32`) + `fp8_ds_mla` (656 B) | 768.57 GB | 57.263 GB | 16.432 GB | 97.60 G | 9,657.06 T | 53,940 B |
| 社区 NVFP4 (`RadixArk/GLM-5.4-NVFP4`) + `nvfp4_ds_mla` | 440.82 GB | 58.651 GB | 9.391 GB | 98.47 G | 9,770.79 T | 30,228 B |
| 对照：未量化 BF16 + BF16 KV | 1,486.75 GB | 108.950 GB | 32.845 GB | 150.96 G | 16,650.71 T | 92,628 B |

> GLM-5.4 的核心架构跃迁一目了然：在**完全不增加物理参数（78 物理层）**的前提下，通过 Loop Pass 2 换取 **+35.9% 有效层深（78 → 106 层）**，代价是 Decode/Prefill 权重读取与算力增加 ~33%–37%；而凭借 **Dual-Bank KV（Pass 2 零全局 KV、零 Indexer）+ `nvfp4_ds_mla`（352 B）**，128K KV 容量反降 **-44.0%**（`3.963 GB`），128K Decode KV 访存甚至比 GLM-5.3 更低（`441.0 vs 468.1 MB`）！

## 二、KV 缓存容量 (Bytes)

Attention 缓存包含 **Global Prefix Bank**（78 个物理层的 Main KV + 21 个 Full Indexer 层的 Indexer K，随序列长度线性增长）与 **Local Window Bank**（Loop Pass 2 中 28 个循环层独占的 `loop_swa_window = 128` 滑动窗口，固定 **`1.262 MB/请求`** 与序列长度无关）。

| 序列长度 | 常量 Window Bank (Pass 2) | 变量 Main KV (Prefix 78L) | 变量 Idx K (21 Full 层) | 总量 |
| -------- | ------------------------- | ------------------------- | ----------------------- | ---- |
| 每 token | 1.262 MB | seq × 27,456 B | seq × 2,772 B | 1.262 MB + seq × 30,228 B |
| KV序列 8K | 1.262 MB | 0.225 GB | 0.023 GB | **0.249 GB** |
| KV序列 32K | 1.262 MB | 0.900 GB | 0.091 GB | **0.992 GB** |
| KV序列 128K | 1.262 MB | 3.599 GB | 0.363 GB | **3.963 GB** |
| KV序列 1024K | 1.262 MB | 28.790 GB | 2.907 GB | **31.698 GB** |

### 2.1 Main KV 缓存 (MLA) = 352 Bytes/token × 78 物理层

- **`nvfp4_ds_mla`（`352 B/token`）**（Blackwell SM100 / vLLM 推荐）：`256 B`（512 维 FP4 E2M1 NoPE，2 元素打包 1 字节）+ `64 B`（64 维 FP8 E4M3 无缩放 RoPE）+ `32 B`（32 个 FP8 E4M3 NoPE 块 scale，每 16 通道 1 个），与 DeepSeek-V4.1-Flash 的 FP4 MLA KV 布局一脉相承。
- **Pass 2 零全局 KV 冗余**：仅 78 个物理层在 Prefix Bank 存储全长上下文（1M 序列仅 `31.70 GB`）；Pass 2 的 28 个循环层只写独立 `128`-token Window Bank（恒定 `1.262 MB/req`）。

### 2.2 Indexer K 缓存 (DSA, 21 Full 层) = 132 Bytes/token

- `[seq, 1, 128]` FP8 E4M3 + 4 B FP32 scale = `132 B/token`；仅 21 个 Full 层（Prelude 8 层 `0,1,2,6,10,14,18,22` + Loop Pass 1 7 层 `26,30,34,38,42,46,50` + Coda 6 层 `54,58,62,66,70,74`）存储与扫描，**Loop Pass 2 完全跳过 Indexer，零存储、零扫描**！

### 2.3 整模型 Global KV Cache Per Token（MLA + Indexer）

```shell
# 1) Main KV (MLA, 78 物理层)
78 Layers × 352 B/token = 27,456 Bytes/token
# 2) Indexer K (DSA, 21 Full 层, FP8)
21 Layers × 132 B/token = 2,772 Bytes/token
# 合计
27,456 + 2,772 = 30,228 Bytes/token
```

### 2.4 整模型 Local Window Bank（Pass 2, `loop_swa_window = 128`）

Loop Transformer 的 Pass 2（第 2 次执行中间 28 层 L26–L53）不复制全长 Prefix KV，而是复用 Pass 1 的全局稀疏 Prefix Bank + Top-2048 索引，同时为当前循环状态维护一个独立的 **128-token 局部滑动窗口 KV 环形缓冲**：

```shell
# Loop Pass 2 Window Bank (28 循环层 × 128 窗口 × 352 B/token)
28 Layers × 128 tokens × 352 B/token = 1,261,568 Bytes = 1.262 MB/req
# 对照：fp8_ds_mla (656B) 为 2.351 MB/req；BF16 (1152B) 为 4.129 MB/req
```

## 三、Decode KV 访存量 (Bytes)

Decoder 每步 (`seq_q=1`) 经历 **106 次层执行**：78 个物理层各读取 Prefix Bank Top-2048，Loop Pass 2 的 28 个循环层联合读取 Prefix Bank Top-2048 + Window Bank 128（共 `2,176` 条，**不重跑 Indexer**）；Indexer K 仅 21 个 Full 层在 Pass 1 中全量扫描。

| 序列长度 | 常量 Main KV (Top2048+SWA128) | 变量 Idx K (全量扫描) | 总量 |
| -------- | ------------------------------------------ | --------------------- | ---- |
| 每 token (seq ≥ 2K) | 77.677 MB | seq × 2,772 B | 77.677 MB + seq × 2,772 B |
| KV序列 8K | 77.677 MB | 22.708 MB | **100.385 MB** |
| KV序列 32K | 77.677 MB | 90.833 MB | **168.509 MB** |
| KV序列 128K | 77.677 MB | 363.332 MB | **441.008 MB** |
| KV序列 1024K | 77.677 MB | 2.907 GB | **2.984 GB** |

```python
# Main KV Prefix Bank (78 物理层 + 28 Pass 2 复用 = 106 执行层) × Top2048 × 352B
Main_Prefix = 106 × 2048 × 352 B = 76.414976 MB
# Main KV Window Bank (28 Pass 2 层 × 128 窗口 × 352B)
Main_Window = 28 × 128 × 352 B = 1.261568 MB
# Main KV 常量合计 = 77.676544 MB
# Indexer K (21 Full 层 × seq × 132B, Pass 2 跳过 Indexer)
8K    Total = 77.677 + 22.708 = 100.385 MB (0.100 GB)
32K   Total = 77.677 + 90.833 = 168.509 MB (0.169 GB)
128K  Total = 77.677 + 363.332 = 441.008 MB (0.441 GB)
1024K Total = 77.677 + 2906.653 = 2984.329 MB (2.984 GB)
```

## 四、Decoder 访存量和计算量

### 4.1 激活权重访存分解

> **物理 78 层 vs 执行 106 层 HBM 访存说明**：GLM-5.4 磁盘/显存常驻仅 78 个物理层（`768.57 GB` 主干，原生 OCP MXFP8 `1×32` UE8M0 = `1.03125 B/param`）；但 Pass 1 跨过 28 个中间 MoE 层（~14.4 GB 激活权重）远超 Blackwell 126 MB L2 Cache，因此 Pass 2 再次执行 L26–L53 时需从 HBM 重新读取权重（`+14.36 GB` @B=1），单 token 总有效执行参数达 **`54.48 B`**、HBM 读取 **`57.263 GB`**。

| # | 模块 (执行序) | 激活参数 | 精度 (Blackwell 运行时) | 权重访存/token (batch=1) |
| --- | ------------- | -------- | ----------------------- | ------------------------ |
| 1 | Embedding (只读 1 行) | — | BF16 | 12.288 KB |
| 2 | Input/Post RMSNorm (+final) | 0.001 B | BF16 | 2.617 MB |
| 3a | MLA q_a_proj (106 执行层 (78 物理 + 28 Loop)) | 1.334 B | MXFP8 E4M3 (原生 1×32 UE8M0) | 1.375 GB |
| 3b | MLA kv_a_proj_with_mqa (106 执行层 (78 物理 + 28 Loop)) | 0.375 B | MXFP8 E4M3 (原生 1×32 UE8M0) | 0.387 GB |
| 3c | MLA q_b_proj (106 执行层 (78 物理 + 28 Loop)) | 3.557 B | MXFP8 E4M3 (原生 1×32 UE8M0) | 3.668 GB |
| 3d | MLA kv_b_proj 吸收态 (106 执行层 (78 物理 + 28 Loop)) | 1.556 B | MXFP8 E4M3 (原生 1×32 UE8M0) | 1.605 GB |
| 3e | MLA o_proj (106 执行层 (78 物理 + 28 Loop)) | 10.670 B | MXFP8 E4M3 (原生 1×32 UE8M0) | 11.004 GB |
| 3 | **MLA 小计 (106 执行层 (78 物理 + 28 Loop))** | 17.492 B | | **18.039 GB** |
| 4 | Indexer (21 Full 层, wq_b+wk+weights_proj) | 0.197 B | MXFP8 (wk/wq_b) + BF16 (weights_proj) | 0.207 GB |
| 5 | Dense MLP (L0–L2, 3 层) | 0.679 B | MXFP8 E4M3 (原生 1×32 UE8M0) | 0.701 GB |
| 6 | MoE Router gate (103 执行层 (75 物理 + 28 Loop)) | 0.162 B | BF16 (+FP32 bias) | 0.324 GB |
| 7 | MoE 路由专家 (103 执行层 (75 物理 + 28 Loop) × top8) | 31.105 B | MXFP8 E4M3 (原生 1×32 UE8M0) | **32.077 GB** |
| 8 | MoE 共享专家 (103 执行层 (75 物理 + 28 Loop) × 1) | 3.888 B | MXFP8 E4M3 (原生 1×32 UE8M0) | 4.010 GB |
| 9 | lm_head (`154880 × 6144`) | 0.952 B | BF16 | 1.903 GB |
| | **合计（静态主干 768.57 GB）** | **54.475 B** | | **≈ 57.263 GB** |

### 4.2 Batch 摊薄与 KV 访存对比

均匀路由下单步命中路由专家并集 = `min(B × 8, 256)`，在 `B = 32` 时饱和全部 256 个专家；其余非路由权重 (`25.186 GB`) 按 `1/B` 摊薄，KV 按第三节单 token 访存量独立累加：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV 8K | KV 32K | KV 128K | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | ----- | ------ | ------- | ------------- | --------- |
| 1 | 8 | 32.077 GB | 25.186 GB | 0.100 GB | 0.169 GB | 0.441 GB | 99.2% | **57.704 GB** |
| 8 | 64 | 32.077 GB | 3.148 GB | 0.100 GB | 0.169 GB | 0.441 GB | 98.8% | **35.666 GB** |
| 32 | 256 | 32.077 GB | 0.787 GB | 0.100 GB | 0.169 GB | 0.441 GB | 98.7% | **33.305 GB** |
| 64 | 256 | 16.038 GB | 0.394 GB | 0.100 GB | 0.169 GB | 0.441 GB | 97.4% | **16.873 GB** |
| 128 | 256 | 8.019 GB | 0.197 GB | 0.100 GB | 0.169 GB | 0.441 GB | 94.9% | **8.657 GB** |
| 256 | 256 | 4.010 GB | 0.098 GB | 0.100 GB | 0.169 GB | 0.441 GB | 90.3% | **4.549 GB** |

### 4.3 Decoder 计算量 (FLOPs)

> Blackwell SM100 实际硬件吞吐口径（相对 BF16 = 1.0）：`NVFP4 W4A4 = 0.25`，`FP8 / MXFP8 W8A8 = 0.5`，`BF16 = 1.0`。

**每 token 常量权重计算量**

| # | 模块 (执行序) | 激活参数 | 精度 | GFlops/token |
| --- | ------------- | -------- | ---- | ------------ |
| 1 | MLA 线性投影 (106 执行层 (78 物理 + 28 Loop): q_a+q_b+kv_a+kv_b+o) | 17.492 B | MXFP8 (0.5) | 17.492 |
| 2 | Indexer 线性投影 (21 Full 层: wq_b+wk+weights_proj) | 0.197 B | MXFP8 (0.5) + BF16 | 0.201 |
| 3 | Dense MLP (L0–L2, 3 层) | 0.679 B | MXFP8 (0.5) | 0.679 |
| 4a | MoE Router gate (103 执行层 (75 物理 + 28 Loop)) | 0.162 B | BF16 (1.0) | 0.324 |
| 4b | MoE 路由专家 (103 执行层 (75 物理 + 28 Loop) × top8) | 31.105 B | MXFP8 (0.5) | **31.105** |
| 4c | MoE 共享专家 (103 执行层 (75 物理 + 28 Loop) × 1) | 3.888 B | MXFP8 (0.5) | 3.888 |
| 5 | lm_head (`154880 × 6144`) | 0.952 B | BF16 (1.0) | 1.903 |
| | **常量 GEMM 合计** | **54.475 B** | | **55.593** |

**每 token 总量（按序列长度，三列互不重叠）**

| 序列长度 (每 token) | 常量权重 GEMM | MLA Attn (BF16 吸收态) | Indexer 打分 (FP8 变量) | 总量 |
| ------------------- | ------------- | ---------------------- | ----------------------- | ---- |
| 通式 (seq ≥ 2K) | 55.593 GFlops | 30.732 GFlops | seq × 86,016 FLOPs | 86.324 G + seq × 86,016 |
| 4K | 55.593 GFlops | 30.732 GFlops | 0.352 GFlops | **86.677 GFlops** |
| 16K | 55.593 GFlops | 30.732 GFlops | 1.409 GFlops | **87.734 GFlops** |
| 64K | 55.593 GFlops | 30.732 GFlops | 5.637 GFlops | **91.962 GFlops** |
| 128K | 55.593 GFlops | 30.732 GFlops | 11.274 GFlops | **97.599 GFlops** |
| 256K | 55.593 GFlops | 30.732 GFlops | 22.549 GFlops | **108.873 GFlops** |
| 1024K | 55.593 GFlops | 30.732 GFlops | 90.194 GFlops | **176.519 GFlops** |

```python
# 1) 常量激活权重 GEMM = 55.592747 GFlops
# 2) MLA Attn (MQA 吸收, BF16): 78×2048 + 28×(2048+128) 联合 Dual-Bank
(78×2048 + 28×2176) × Hq(64) × (512+64+512) × 2 × BF16(1.0) = 30.731665 GFlops
# 3) Indexer 打分 (FP8, 仅 21 Full 层, 全量 Seq)
21 × idx_h(32) × seq_k × idx_d(128) × 2 × FP8(0.5) = seq_k × 86,016 FLOPs
```

## 五、Prefill 访存量和计算量

MLA Prefill 在 vLLM / SGLang 中采用 **MHA 非吸收形态**（`kv_b_proj` 展开每头 K/V = `256+256=512` 维，较吸收态 `1088` 维省 53% 算力）；因果掩码下 Indexer 仅算下三角 `S(S+1)/2`，Top-2048 精确平均 key 数为 4K `1,536.25`、16K `1,920.06`、64K `2,016.02`、128K `2,032.01`、256K `2,040.00`、1024K `2,046.00`。

### 5.1 激活权重访存（按 S 摊薄）

单步命中全部 256 个路由专家（`1026.464 GB`）+ 其余非路由权重（`25.186 GB`）= **`1051.650 GB/step`**（含 28 循环层 Pass 2 二次读出）：

| S | 命中路由专家 | 路由专家/step | 其余权重/step | 权重/step | 权重/token |
| ----- | ------------ | ------------- | ------------- | --------- | ---------- |
| 4K | 256 | 1026.464 GB | 25.186 GB | 1051.650 GB | 0.2568 GB |
| 16K | 256 | 1026.464 GB | 25.186 GB | 1051.650 GB | 0.0642 GB |
| 64K | 256 | 1026.464 GB | 25.186 GB | 1051.650 GB | 0.0160 GB |
| 128K | 256 | 1026.464 GB | 25.186 GB | 1051.650 GB | 0.0080 GB |
| 256K | 256 | 1026.464 GB | 25.186 GB | 1051.650 GB | 0.0040 GB |
| 1024K | 256 | 1026.464 GB | 25.186 GB | 1051.650 GB | 0.0010 GB |

### 5.2 KV 访存（写 + 读，Blackwell FlashMLA BF16 Prefill 实跑口径）

> **与 Decode 格式差异**：SM100 FlashMLA Sparse Prefill（`flash_mla_sparse_fwd`）读取 **BF16 KV (`1152 B/token`)** 并同时回写量化持久缓存 (`352 B/token`)；下方同时给出按量化存储位宽 (`352 B/token`) 直接读写的理论下界对照。

| S | 平均 keys | MLA 读/tok (BF16) | Indexer 读/tok (FP8) | KV 写/准备/tok | 合计/token | 单步合计 | 权重占比 |
| ----- | --------- | ----------------- | -------------------- | -------------- | ---------- | -------- | -------- |
| 4K | 1,536.25 | 191.659 MB | 5.678 MB | 0.162 MB | **197.500 MB** | **0.809 TB** | 56.52% |
| 16K | 1,920.06 | 238.575 MB | 22.710 MB | 0.162 MB | **261.447 MB** | **4.284 TB** | 19.71% |
| 64K | 2,016.02 | 250.304 MB | 90.834 MB | 0.162 MB | **341.301 MB** | **22.367 TB** | 4.49% |
| 128K | 2,032.01 | 252.259 MB | 181.667 MB | 0.162 MB | **434.089 MB** | **56.897 TB** | 1.81% |
| 256K | 2,040.00 | 253.237 MB | 363.333 MB | 0.162 MB | **616.732 MB** | **161.673 TB** | 0.65% |
| 1024K | 2,046.00 | 253.970 MB | 1453.328 MB | 0.162 MB | **1707.460 MB** | **1,790.401 TB (≈ 1.79 PB)** | 0.06% |

> 对照（按量化存储位宽 `352 B/tok` 直接读写理论下界）：4K `64.281 MB/tok` (`0.263 TB`)、128K `258.786 MB/tok` (`33.920 TB`)、1024K `1530.970 MB/tok` (`1605.338 TB`)。

### 5.3 Prefill 计算量 (FLOPs)

与线上推理对齐，仅对末尾 **1 个 token** 执行 `lm_head`（`0.0019 TFlops`），三项互不重叠：

| S | 激活权重 GEMM | MLA QK/PV (MHA 展开) | Indexer 打分 (FP8) | 总量 (MHA 推荐) | 对照：MQA 吸收态 |
| ----- | ------------- | -------------------- | ------------------ | --------------- | ---------------- |
| 4K | 219.914 TFlops | 44.660 TFlops | 0.722 TFlops | **265.296 TFlops** | 315.538 TFlops |
| 16K | 879.652 TFlops | 222.368 TFlops | 11.546 TFlops | **1,113.566 TFlops** | 1,363.730 TFlops |
| 64K | 3,518.602 TFlops | 933.203 TFlops | 184.721 TFlops | **4,636.526 TFlops** | 5,686.379 TFlops |
| 128K | 7,037.203 TFlops | 1,880.982 TFlops | 738.877 TFlops | **9,657.062 TFlops** | 11,773.166 TFlops |
| 256K | 14,074.404 TFlops | 3,776.540 TFlops | 2,955.499 TFlops | **20,806.442 TFlops** | 25,055.049 TFlops |
| 1024K | 56,297.609 TFlops | 15,149.888 TFlops | 47,287.841 TFlops | **118,735.338 TFlops (≈ 118.7 P)** | 135,778.962 TFlops (≈ 135.8 P) |

> 若开启 `prompt_logprobs` 对全序列 `S` 个 token 执行 `lm_head`，额外增加 `1.903 × (S - 1)` GFlops（128K `+249.46 TFlops`）。

## 六、Kernel 实现（Blackwell SM100）

- **Native OCP MXFP8 (`tcgen05` SM100)**：59,044 个线性权重直接按 `1×32` UE8M0 布局送入 Blackwell `tcgen05` MXFP8 MMA，零加载期 scale 广播开销，吞吐为 BF16 的 2×。
- **Dual-Bank Sparse MLA (`FLASHINFER_MLA_SPARSE` + `nvfp4_ds_mla`)**：vLLM Blackwell 默认 `--attention-backend FLASHINFER_MLA_SPARSE --kv-cache-dtype nvfp4_ds_mla`，Pass 2 在单次 Joint Softmax 内同步读 Prefix Bank Top-2048（复用 Pass 1 索引）与 Window Bank 128。
- **Sparse Indexer TopK (`flashinfer_gvr2`)**：vLLM GLM-5.4 配方指定 `--kernel-config '{"sparse_indexer_topk_backend":"flashinfer_gvr2"}'` 加速 21 个 Full 层的长序列 Top-2048 筛选。
- **Gated Progressive Update (`loop_region_gate_1_0/1_1`)**：全程保留 BF16/FP32 精度逐 token 调节两次循环残差注入步长，避免深层循环范数发散。

## 参考

- 本地模型快照：`repos/models/GLM-5.4-MXFP8/{config.json,model.safetensors.index.json,README.md}` & `repos/models/QUANTIZATION_ANALYSIS.md`
- GLM-5.4 官方博客与模型卡：https://z.ai/blog/glm-5.4 ；https://huggingface.co/zai-org/GLM-5.4
- 部署配方：vLLM (`recipes.vllm.ai/zai-org/GLM-5.4`)、SGLang (`cookbook.sglang.io/autoregressive/GLM/GLM-5.4`)、Transformers (`glm_loop.md`)、TokenSpeed (`lightseek.org/tokenspeed/recipes/models#glm-5-4`)
- GLM-5 技术报告：https://arxiv.org/abs/2602.15763 ；IndexShare：https://arxiv.org/abs/2603.12201
- 同系列分析：`GLM-5.1.md`、`GLM-5.2.md`、`GLM-5.3.md`、`GLM-5.3-Flash.md`
