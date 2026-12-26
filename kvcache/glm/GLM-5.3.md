# GLM-5.3(744B-A40B：MLA + DSA w/ IndexShare(21 Full) · Official FP8 SM100)

> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

> 部署精度以 **NVIDIA Blackwell (B200 / B300 / GB200 / GB300, SM100)** 官方主推部署方案为准，硬件吞吐按 SM100 实际 Tensor Core 比例折算（`NVFP4 W4A4 = 0.25`、`FP8 / MXFP8 W8A8 = 0.5`、`BF16 = 1.0`）；与本地 `repos/models/` 原始 checkpoint 及其他量化方案的差异见 **1.3 节**，kernel 实现见 **第六节**。

模型不含 MTP 共计 **78 层**（`3 Dense + 75 MoE`, `256E top-8 + 1 Shared`, `IndexShare 21 Full + 57 Shared`, `max_position_embeddings=1,048,576`），与 GLM-5.2 同底座架构，**首次原生发布官方 FP8 (`128×128` block-wise) 量化权重**（`zai-org/GLM-5.3`）。

> 本地官方快照 `repos/models/GLM-5.3-FP8`（118,629 个张量，`total_size = 755.617 GB`，0.0000% 校验误差）在 **NVIDIA Blackwell (B200 / B300 / GB300)** 上是 SGLang / TokenSpeed 官方默认主推版本（NVFP4 标注为 Experimental）；加载至 SM100 时 DeepGEMM 将 `128×128` FP32 scale 广播为 **`1×128` packed UE8M0**（`1.0078125 B/param`）。

> 主 KV 缓存按 Blackwell 推荐采用 **`fp8_ds_mla`（`656 B/token`）**，1.3 节同时给出 `RadixArk/GLM-5.3-NVFP4` 与 `zai-org/GLM-5.3-BF16`（BF16 KV）完整对比。

## 一、部署精度（Blackwell SM100 口径）

官方 `zai-org/GLM-5.3`（`repos/models/GLM-5.3-FP8`）对全部主干及 MTP 线性层（78 层 MLA、21+1 层 Indexer `wk`/`wq_b`、3 层 Dense MLP、75+1 层 MoE 路由与共享专家，共 59,044 个线性张量）采用 **FP8 E4M3 `128×128` 分块量化 + 动态激活 (W8A8)**，仅排除 541 个敏感/小算子模块（`embed_tokens`、`lm_head`、全部 Norm、MoE Router gate、`indexer.weights_proj`、MTP `eh_proj`）。在 Blackwell SM100 上运行时 scale 广播为 `1×128` UE8M0（访存开销 `+0.78%`），硬件吞吐为 BF16 的 2×（`0.5`）。

### 1.1 精度总表

| 组件 | 权重 | 激活 | 计算 | 依据 |
| ---- | ---- | ---- | ---- | ---- |
| MoE 路由 + 共享专家 (75 层 × 256E+1) & Dense MLP (L0–2) | FP8 E4M3 (ckpt `128×128` → SM100 `1×128` UE8M0) | FP8 动态 | FP8×FP8 (0.5) | `GLM-5.3-FP8/index.json` 59,044 张量全覆盖；DeepGEMM SM100 `layout.hpp` |
| MLA `q_a`/`q_b`/`kv_a`/`kv_b`/`o_proj` (78 层) & Indexer `wk`/`wq_b` (21 层) | FP8 E4M3 (SM100 `1×128` UE8M0) | FP8 动态 | FP8×FP8 (0.5) | `GLM-5.3-FP8/index.json`（区别于 GLM-5.2 NVFP4 的 BF16 `self_attn`） |
| Main KV 缓存 (MLA, 78 层) | `fp8_ds_mla` (`656 B/tok`: 512 FP8 + 16 scale + 128 BF16 RoPE) | — | BF16×BF16→FP32 (1.0) | Blackwell FlashMLA / vLLM / SGLang 压缩 MLA KV（1M 上下文 56.56 GB） |
| Indexer K 缓存 (DSA, 21 Full 层) | FP8 E4M3 (`132 B/tok`) | FP8 `q_idx` | FP8×FP8 (0.5) | IndexShare 仅 21 Full 层存/扫 |
| MoE Router gate / `indexer.weights_proj` / `embed` / `lm_head` / MTP `eh_proj` | BF16 (`gate` 输出 FP32 logits) | BF16 / FP32 | BF16 (1.0) | `GLM-5.3-FP8/config.json` 541 个 `modules_to_not_convert` |

### 1.2 MTP 投机解码部署与开关前后对比

GLM-5.3 的 MTP 层（`layers.78`）随主干一并量化为 **FP8 `128×128`**（静态权重仅 `10.107 GB`，仅为 GLM-5.2 NVFP4 中 BF16 MTP 的一半！），同样开启 `index_share_for_mtp_iteration=true`。SGLang Blackwell 配方在 Low-Latency 启用 `EAGLE 5/1/6`，在 High-Throughput 启用 `EAGLE 1/1/2`（也支持外置 `incoai/GLM-5.3-DFlash2` 块扩散草稿）。

**结构与权重**

| 项 | 值 |
| ---- | ---- |
| 草稿层 | 1 层（`layers.78`）：FP8 MLA + FP8 Full Indexer (`wk`/`wq_b`) + FP8 256E+1 MoE + BF16 `eh_proj` |
| 静态权重规模 | **`10.107 GB`**（SM100 `1×128` UE8M0 运行时布局） |
| 单步草稿访存 (B=1) | **`2.576 GB`**（含共享 BF16 `lm_head` `1.903 GB`） |
| KV 缓存增量 | 每 token **`+788 B`**（占主干 Global KV **`+1.46%`**，128K 增 `+0.103 GB`） |
| 实测接受长度 `AL` | InferenceX SPEED-Bench (`glm-5.3-nvfp4`, B300 SGLang MTP, coding `thinking_on`)：K=1 **`1.84`** / K=3 **`2.94`** / K=5 **`3.48`** |

**开启 MTP 后的显存、KV 与等效每接受 token 变化（@128K，按 `÷ AL` 摊薄）**

- **静态显存与 KV 增量**：额外加载 1 层 MTP 权重 **`+10.107 GB`**（占主干静态权重的 `+1.35%`）；MTP 自带 1 层完整 MLA + Full Indexer KV 缓存，每 token 增加 **`+788 B`**（**`+1.46%`**，128K 序列增加 `+0.103 GB`）。
- **Prefill 影响**：Prefill 阶段对尾部 token 跑 1 次 MTP 层构建隐藏状态与 KV 缓存（单层权重与算力约占主干的 `~1.3%`；仅尾 token 跑草稿头则 `<0.1%`）。
- **Decode 单步草稿与等效变化**：单步草稿权重访存 **`2.576 GB`**（含共享 `lm_head`）、算力 **`3.39 GFlops`**（@128K）；开启 `index_share_for_mtp_iteration=true` 后，多步草稿（`K=3/5`）仅第 0 步全量扫描 MTP Indexer K，其余 `K-1` 步复用该 Top-2048 索引，大幅压缩草稿 KV 流量。`AL` 参考 SemiAnalysis InferenceX SPEED-Bench (`coding`, `thinking_on`) 实测黄金分布：

| 投机模式（128K 序列） | 草稿 `K` / 验证 `q_ver` / 接受 `AL` | B=1 等效权重/tok | B=64 等效权重/tok | 等效 KV 访存/tok | 等效算力/tok |
| --------------------- | ----------------------------------- | ---------------- | ----------------- | ---------------- | ------------ |
| **关闭 MTP（本文主表基线）** | 0 / 1 / 1.00 | 41.680 GB | 11.708 GB | 468.12 MB | 74.89 G |
| **MTP-1 (Balanced/HT)** | 1 / 2 / **1.84** | **36.458 GB (-12.5%)** | **6.465 GB (-44.8%)** | **264.5–321.5 MB (-43.5%~-31.3%)** | 83.25 G (+11.2%) |
| **MTP-3 (Standard)** | 3 / 4 / **2.94** | **40.097 GB (-3.8%)** | **4.174 GB (-64.4%)** | **166.5–273.4 MB (-64.4%~-41.6%)** | 104.99 G (+40.2%) |
| **MTP-5 (Low-Latency)** | 5 / 6 / **3.48** | **48.474 GB (+16.3%)** | **3.634 GB (-69.0%)** | **141.4–292.0 MB (-69.8%~-37.6%)** | 133.38 G (+78.1%) |

> 注意 `B=1` 极限单并发下开启 `MTP-5`（验证 6 token 命中 48 专家）会导致等效权重小幅上升 `+16.3%`（因为全 FP8 主干中路由专家占比高），而 **`MTP-1/3` 在 B=1 仍降权重**，且在真实多并发 `B=64` 下 `MTP-5` 可将等效权重访存猛降 **-69.0%**（`11.71 → 3.63 GB/tok`）！

### 1.3 多精度口径与备选方案对比

不同量化精度与 KV 缓存布局在 Blackwell SM100 上的总量对比（统一按 SM100 实际硬件吞吐、运行时 scale 布局、Prefill 末尾 1 token `lm_head` 统计）：

| 口径 | 静态主干权重 | 权重访存/tok (B=1) | 权重访存/tok (B=64) | Decoder 算力 @128K | Prefill 算力 @128K | Global KV/tok |
| ---- | ------------ | ------------------ | ------------------- | ------------------ | ------------------ | ------------- |
| **Official FP8 (SM100 `1×128`) + `fp8_ds_mla` (本文 Blackwell)** | 751.20 GB | **41.680 GB** | **11.708 GB** | **74.89 G** | **7,273.54 T** | 53,940 B |
| Blackwell NVFP4 (`RadixArk/GLM-5.3-NVFP4`) + `fp8_ds_mla` | 440.82 GB | 43.970 GB | 6.858 GB | 75.90 G | 7,405.07 T | 53,940 B |
| BF16 (`zai-org/GLM-5.3-BF16`) + BF16 KV | 1,486.75 GB | 80.596 GB | 23.934 GB | 114.12 G | 12,414.72 T | 92,628 B |

> GLM-5.3 官方全线性 FP8 在 `B=1`（`41.68 GB`）与 128K 算力（`74.89 G` / `7,273.5 T`）上均小幅优于仅量化 MoE 的 NVFP4，但在高并发 `B=64` 与显存容量受限场景（如 4× GB300）下，实验性 NVFP4 可将静态显存压缩 41%、B=64 权重访存降至 `6.86 GB/tok`。

## 二、KV 缓存容量 (Bytes)

Attention 缓存全部为 Global KV（78 层 Main KV + 21 个 Full Indexer 层 Indexer K），无固定 Local State，随序列长度线性增长。

| 序列长度 | Main KV (78 层, 656 B) | Idx K (21 Full 层, 132 B) | 总量 |
| -------- | ------------------------------ | ------------------------------ | ---- |
| 每 token | 51,168 B | 2,772 B | **53,940 B** |
| KV序列 8K | 0.419 GB | 0.023 GB | **0.442 GB** |
| KV序列 32K | 1.677 GB | 0.091 GB | **1.768 GB** |
| KV序列 128K | 6.707 GB | 0.363 GB | **7.070 GB** |
| KV序列 1024K | 53.654 GB | 2.907 GB | **56.560 GB** |

### 2.1 Main KV 缓存 (MLA) = 656 Bytes/token × 78 物理层

- `fp8_ds_mla`（`656 B/token`）：`512 B` FP8 NoPE + `16 B` FP32 scale + `128 B` BF16 RoPE（128K 总 KV `7.070 GB`，1M 总 KV `56.560 GB`）。
- 对照：vLLM 默认 BF16 KV 为 `1,152 B/token`（128K `12.141 GB`，1M `97.127 GB`）。

### 2.2 Indexer K 缓存 (DSA, 21 Full 层) = 132 Bytes/token

- `[seq, 1, 128]` FP8 E4M3 + 4 B FP32 scale = `132 B/token`，仅 21 个 Full 层存储与扫描。

### 2.3 整模型 Global KV Cache Per Token（MLA + Indexer）

```shell
# 1) Main KV (MLA, 78 物理层)
78 Layers × 656 B/token = 51,168 Bytes/token
# 2) Indexer K (DSA, 21 Full 层, FP8)
21 Layers × 132 B/token = 2,772 Bytes/token
# 合计
51,168 + 2,772 = 53,940 Bytes/token
```

## 三、Decode KV 访存量 (Bytes)

Decoder 每步 (`seq_q=1`) 的 KV 访存：全部 78 层 Main KV 仅按稀疏索引读取 Top-2048（常量），21 个 Full Indexer 层对 Indexer K 执行全量序列扫描（变量）。

| 序列长度 | 常量 Main KV (Top2048) | 变量 Idx K (全量扫描) | 总量 |
| -------- | ------------------------------------------ | --------------------- | ---- |
| 每 token (seq ≥ 2K) | 104.792 MB | seq × 2,772 B | 104.792 MB + seq × 2,772 B |
| KV序列 8K | 104.792 MB | 22.708 MB | **127.500 MB** |
| KV序列 32K | 104.792 MB | 90.833 MB | **195.625 MB** |
| KV序列 128K | 104.792 MB | 363.332 MB | **468.124 MB** |
| KV序列 1024K | 104.792 MB | 2.907 GB | **3.011 GB** |

```python
# Main KV (MLA, 78 层 × Top2048 × 656B)
Main_KV = 78 × 2048 × 656 B = 104.792064 MB
# Indexer K (21 Full 层 × seq × 132B, Pass 2 跳过 Indexer)
8K    Total = 104.792 + 22.708 = 127.500 MB (0.128 GB)
32K   Total = 104.792 + 90.833 = 195.625 MB (0.196 GB)
128K  Total = 104.792 + 363.332 = 468.124 MB (0.468 GB)
1024K Total = 104.792 + 2906.653 = 3011.445 MB (3.011 GB)
```

## 四、Decoder 访存量和计算量

### 4.1 激活权重访存分解

> Blackwell SM100 DeepGEMM 运行时布局：`GLM-5.3-FP8` 磁盘 `128×128` FP32 scale（`+0.024%`）加载时广播为 `1×128` packed UE8M0（`1.0078125 B/param`，`+0.78%`），运行时静态主干 `751.20 GB`（磁盘含 MTP `755.62 GB`）。

| # | 模块 (执行序) | 激活参数 | 精度 (Blackwell 运行时) | 权重访存/token (batch=1) |
| --- | ------------- | -------- | ----------------------- | ------------------------ |
| 1 | Embedding (只读 1 行) | — | BF16 | 12.288 KB |
| 2 | Input/Post RMSNorm (+final) | 0.001 B | BF16 | 1.929 MB |
| 3a | MLA q_a_proj (78 层) | 0.981 B | FP8 E4M3 (+ SM100 1×128 UE8M0) | 0.989 GB |
| 3b | MLA kv_a_proj_with_mqa (78 层) | 0.276 B | FP8 E4M3 (+ SM100 1×128 UE8M0) | 0.278 GB |
| 3c | MLA q_b_proj (78 层) | 2.617 B | FP8 E4M3 (+ SM100 1×128 UE8M0) | 2.638 GB |
| 3d | MLA kv_b_proj 吸收态 (78 层) | 1.145 B | FP8 E4M3 (+ SM100 1×128 UE8M0) | 1.154 GB |
| 3e | MLA o_proj (78 层) | 7.852 B | FP8 E4M3 (+ SM100 1×128 UE8M0) | 7.913 GB |
| 3 | **MLA 小计 (78 层)** | 12.872 B | | **12.972 GB** |
| 4 | Indexer (21 Full 层, wq_b+wk+weights_proj) | 0.197 B | FP8 (wk/wq_b) + BF16 (weights_proj) | 0.202 GB |
| 5 | Dense MLP (L0–L2, 3 层) | 0.679 B | FP8 E4M3 (+ SM100 1×128 UE8M0) | 0.685 GB |
| 6 | MoE Router gate (75 层) | 0.118 B | BF16 (+FP32 bias) | 0.236 GB |
| 7 | MoE 路由专家 (75 层 × top8) | 22.649 B | FP8 E4M3 (+ SM100 1×128 UE8M0) | **22.826 GB** |
| 8 | MoE 共享专家 (75 层 × 1) | 2.831 B | FP8 E4M3 (+ SM100 1×128 UE8M0) | 2.853 GB |
| 9 | lm_head (`154880 × 6144`) | 0.952 B | BF16 | 1.903 GB |
| | **合计（静态主干 751.20 GB）** | **40.298 B** | | **≈ 41.680 GB** |

### 4.2 Batch 摊薄与 KV 访存对比

均匀路由下单步命中路由专家并集 = `min(B × 8, 256)`，在 `B = 32` 时饱和全部 256 个专家；其余非路由权重 (`18.854 GB`) 按 `1/B` 摊薄，KV 按第三节单 token 访存量独立累加：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV 8K | KV 32K | KV 128K | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | ----- | ------ | ------- | ------------- | --------- |
| 1 | 8 | 22.826 GB | 18.854 GB | 0.128 GB | 0.196 GB | 0.468 GB | 98.9% | **42.148 GB** |
| 8 | 64 | 22.826 GB | 2.357 GB | 0.128 GB | 0.196 GB | 0.468 GB | 98.2% | **25.651 GB** |
| 32 | 256 | 22.826 GB | 0.589 GB | 0.128 GB | 0.196 GB | 0.468 GB | 98.0% | **23.884 GB** |
| 64 | 256 | 11.413 GB | 0.295 GB | 0.128 GB | 0.196 GB | 0.468 GB | 96.2% | **12.176 GB** |
| 128 | 256 | 5.707 GB | 0.147 GB | 0.128 GB | 0.196 GB | 0.468 GB | 92.6% | **6.322 GB** |
| 256 | 256 | 2.853 GB | 0.074 GB | 0.128 GB | 0.196 GB | 0.468 GB | 86.2% | **3.395 GB** |

### 4.3 Decoder 计算量 (FLOPs)

> Blackwell SM100 实际硬件吞吐口径（相对 BF16 = 1.0）：`NVFP4 W4A4 = 0.25`，`FP8 / MXFP8 W8A8 = 0.5`，`BF16 = 1.0`。

**每 token 常量权重计算量**

| # | 模块 (执行序) | 激活参数 | 精度 | GFlops/token |
| --- | ------------- | -------- | ---- | ------------ |
| 1 | MLA 线性投影 (78 层: q_a+q_b+kv_a+kv_b+o) | 12.872 B | FP8 (0.5) | 12.872 |
| 2 | Indexer 线性投影 (21 Full 层: wq_b+wk+weights_proj) | 0.197 B | FP8 (0.5) + BF16 | 0.201 |
| 3 | Dense MLP (L0–L2, 3 层) | 0.679 B | FP8 (0.5) | 0.679 |
| 4a | MoE Router gate (75 层) | 0.118 B | BF16 (1.0) | 0.236 |
| 4b | MoE 路由专家 (75 层 × top8) | 22.649 B | FP8 (0.5) | **22.649** |
| 4c | MoE 共享专家 (75 层 × 1) | 2.831 B | FP8 (0.5) | 2.831 |
| 5 | lm_head (`154880 × 6144`) | 0.952 B | BF16 (1.0) | 1.903 |
| | **常量 GEMM 合计** | **40.298 B** | | **41.371** |

**每 token 总量（按序列长度，三列互不重叠）**

| 序列长度 (每 token) | 常量权重 GEMM | MLA Attn (BF16 吸收态) | Indexer 打分 (FP8 变量) | 总量 |
| ------------------- | ------------- | ---------------------- | ----------------------- | ---- |
| 通式 (seq ≥ 2K) | 41.371 GFlops | 22.247 GFlops | seq × 86,016 FLOPs | 63.618 G + seq × 86,016 |
| 4K | 41.371 GFlops | 22.247 GFlops | 0.352 GFlops | **63.970 GFlops** |
| 16K | 41.371 GFlops | 22.247 GFlops | 1.409 GFlops | **65.027 GFlops** |
| 64K | 41.371 GFlops | 22.247 GFlops | 5.637 GFlops | **69.255 GFlops** |
| 128K | 41.371 GFlops | 22.247 GFlops | 11.274 GFlops | **74.892 GFlops** |
| 256K | 41.371 GFlops | 22.247 GFlops | 22.549 GFlops | **86.167 GFlops** |
| 1024K | 41.371 GFlops | 22.247 GFlops | 90.194 GFlops | **153.812 GFlops** |

```python
# 1) 常量激活权重 GEMM = 41.371435 GFlops
# 2) MLA Attn (MQA 吸收, Top2048, BF16)
78 × Hq(64) × 2048 × (512+64+512) × 2 × BF16(1.0) = 22.246588 GFlops
# 3) Indexer 打分 (FP8, 仅 21 Full 层, 全量 Seq)
21 × idx_h(32) × seq_k × idx_d(128) × 2 × FP8(0.5) = seq_k × 86,016 FLOPs
```

## 五、Prefill 访存量和计算量

MLA Prefill 在 vLLM / SGLang 中采用 **MHA 非吸收形态**（`kv_b_proj` 展开每头 K/V = `256+256=512` 维，较吸收态 `1088` 维省 53% 算力）；因果掩码下 Indexer 仅算下三角 `S(S+1)/2`，Top-2048 精确平均 key 数为 4K `1,536.25`、16K `1,920.06`、64K `2,016.02`、128K `2,032.01`、256K `2,040.00`、1024K `2,046.00`。

### 5.1 激活权重访存（按 S 摊薄）

单步命中全部 256 个路由专家（`730.438 GB`）+ 其余非路由权重（`18.854 GB`）= **`749.292 GB/step`**：

| S | 命中路由专家 | 路由专家/step | 其余权重/step | 权重/step | 权重/token |
| ----- | ------------ | ------------- | ------------- | --------- | ---------- |
| 4K | 256 | 730.438 GB | 18.854 GB | 749.292 GB | 0.1829 GB |
| 16K | 256 | 730.438 GB | 18.854 GB | 749.292 GB | 0.0457 GB |
| 64K | 256 | 730.438 GB | 18.854 GB | 749.292 GB | 0.0114 GB |
| 128K | 256 | 730.438 GB | 18.854 GB | 749.292 GB | 0.0057 GB |
| 256K | 256 | 730.438 GB | 18.854 GB | 749.292 GB | 0.0029 GB |
| 1024K | 256 | 730.438 GB | 18.854 GB | 749.292 GB | 0.0007 GB |

### 5.2 KV 访存（写 + 读，Blackwell FlashMLA BF16 Prefill 实跑口径）

> **与 Decode 格式差异**：SM100 FlashMLA Sparse Prefill（`flash_mla_sparse_fwd`）读取 **BF16 KV (`1152 B/token`)** 并同时回写量化持久缓存 (`656 B/token`)；下方同时给出按量化存储位宽 (`656 B/token`) 直接读写的理论下界对照。

| S | 平均 keys | MLA 读/tok (BF16) | Indexer 读/tok (FP8) | KV 写/准备/tok | 合计/token | 单步合计 | 权重占比 |
| ----- | --------- | ----------------- | -------------------- | -------------- | ---------- | -------- | -------- |
| 4K | 1,536.25 | 138.041 MB | 5.678 MB | 0.144 MB | **143.864 MB** | **0.589 TB** | 55.98% |
| 16K | 1,920.06 | 172.529 MB | 22.710 MB | 0.144 MB | **195.383 MB** | **3.201 TB** | 18.97% |
| 64K | 2,016.02 | 181.151 MB | 90.834 MB | 0.144 MB | **272.129 MB** | **17.834 TB** | 4.03% |
| 128K | 2,032.01 | 182.588 MB | 181.667 MB | 0.144 MB | **364.399 MB** | **47.763 TB** | 1.54% |
| 256K | 2,040.00 | 183.307 MB | 363.333 MB | 0.144 MB | **546.783 MB** | **143.336 TB** | 0.52% |
| 1024K | 2,046.00 | 183.845 MB | 1453.328 MB | 0.144 MB | **1637.317 MB** | **1,716.851 TB (≈ 1.72 PB)** | 0.04% |

> 对照（按量化存储位宽 `656 B/tok` 直接读写理论下界）：4K `84.339 MB/tok` (`0.345 TB`)、128K `285.695 MB/tok` (`37.447 TB`)、1024K `1558.071 MB/tok` (`1633.756 TB`)。

### 5.3 Prefill 计算量 (FLOPs)

与线上推理对齐，仅对末尾 **1 个 token** 执行 `lm_head`（`0.0019 TFlops`），三项互不重叠：

| S | 激活权重 GEMM | MLA QK/PV (MHA 展开) | Indexer 打分 (FP8) | 总量 (MHA 推荐) | 对照：MQA 吸收态 |
| ----- | ------------- | -------------------- | ------------------ | --------------- | ---------------- |
| 4K | 161.664 TFlops | 32.166 TFlops | 0.722 TFlops | **194.552 TFlops** | 230.738 TFlops |
| 16K | 646.650 TFlops | 160.809 TFlops | 11.546 TFlops | **819.004 TFlops** | 999.914 TFlops |
| 64K | 2,586.594 TFlops | 675.380 TFlops | 184.721 TFlops | **3,446.695 TFlops** | 4,206.498 TFlops |
| 128K | 5,173.187 TFlops | 1,361.476 TFlops | 738.877 TFlops | **7,273.540 TFlops** | 8,805.200 TFlops |
| 256K | 10,346.372 TFlops | 2,733.666 TFlops | 2,955.499 TFlops | **16,035.537 TFlops** | 19,110.911 TFlops |
| 1024K | 41,385.482 TFlops | 10,966.809 TFlops | 47,287.841 TFlops | **99,640.132 TFlops** | 111,977.793 TFlops (≈ 112.0 P) |

> 若开启 `prompt_logprobs` 对全序列 `S` 个 token 执行 `lm_head`，额外增加 `1.903 × (S - 1)` GFlops（128K `+249.46 TFlops`）。

## 六、Kernel 实现（Blackwell SM100）

- **FP8 GEMM & MoE (DeepGEMM / FlashInfer SM100)**：59,044 个线性张量全部支持 SM100 `FP8×FP8` (`1×128` UE8M0) 高吞吐 GEMM；High-Throughput 配方配合 `--attn-dp-size 8 --moe-a2a-backend deepep` 实现 DP-Attention + DeepEP 零冗余通信。
- **Sparse MLA & IndexShare (FlashMLA / SGLang)**：21 Full 层执行 `fp8_paged_mqa_logits` + `sgl-kernel` Top-2048，57 Shared 层复用索引；Decode 读 `656 B` `fp8_ds_mla` 反量化至 BF16 MMA。
- **Speculative Decoding**：原生 `L78` FP8 MTP（EAGLE 5/1/6 或 1/1/2）与外置块扩散 `DFlash2` (`--speculative-algorithm DFLASH`) 双轨支持。

## 参考

- 本地模型快照：`repos/models/GLM-5.3-FP8/{config.json,model.safetensors.index.json}` & `repos/models/QUANTIZATION_ANALYSIS.md`
- SGLang Blackwell 配方：`repos/inference/sglang/docs/cookbook/autoregressive/GLM/GLM-5.3.mdx` & `glm-5.3.jsx`
- TokenSpeed 配方：`repos/inference/tokenspeed/docs/recipes/glm-5-3.md`
- InferenceX 黄金接受长度：`repos/benchmarks/InferenceX/inferencex-e2e/infx/golden_al_distribution/glm-5.3-nvfp4__mtp__native__default-default.yaml`
- 同系列分析：`GLM-5.1.md`、`GLM-5.2.md`、`GLM-5.3-Flash.md`、`GLM-5.4.md`
