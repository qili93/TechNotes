# GLM-5.2(744B-A40B：MLA + DSA w/ IndexShare(21 Full) · Blackwell NVFP4)

> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

> 部署精度以 **NVIDIA Blackwell (B200 / B300 / GB200 / GB300, SM100)** 官方主推部署方案为准，硬件吞吐按 SM100 实际 Tensor Core 比例折算（`NVFP4 W4A4 = 0.25`、`FP8 / MXFP8 W8A8 = 0.5`、`BF16 = 1.0`）；与本地 `repos/models/` 原始 checkpoint 及其他量化方案的差异见 **1.3 节**，kernel 实现见 **第六节**。

模型不含 MTP 共计 **78 层**（`3 Dense + 75 MoE`, `256E top-8 + 1 Shared`, `max_position_embeddings=1,048,576`, `rope_theta=8M`），引入 **IndexShare（每 4 层共享 Top-2048 索引）**：仅 **21 个 Full 层**（`L0,1,2, 6,10,14,...,74`）建 Indexer 与 K 缓存，其余 **57 个 Shared 层**直接复用前驱 Full 层的 Top-2048 索引。

> 本地官方快照 `repos/models/GLM-5.2-BF16` 为 BF16（`1,506.660 GB`，59,585 张量，0 scale）；在 **NVIDIA Blackwell (B200 / B300 / GB300)** 上，SGLang 与 vLLM 均有完整验证的 **`nvidia/GLM-5.2-NVFP4`**（`--quantization modelopt_fp4`，B200/B300 TP8，GB300 TP4）主推配方，本文以此为主口径，1.3 节对比 `zai-org/GLM-5.2-FP8` 与原始 BF16。

> 对比 GLM-5.1：IndexShare 将 Indexer K 容量与扫描算力/流量同步削减至 **21/78（-73.1%）**，使 128K Decode KV 访存从 `1.454 GB` 骤降至 **`0.468 GB`（-67.8%）**，128K Decode 算力从 `107.6 G` 降至 **`75.9 G`（-29.4%）**，并首次原生支持 1M 上下文。

## 一、部署精度（Blackwell SM100 口径）

Blackwell 上 `nvidia/GLM-5.2-NVFP4` 采用 NVIDIA ModelOpt 混合精度 NVFP4（W4A4）：75 层 MoE 专家（路由+共享）量化为 NVFP4 E2M1 + per-16 FP8 scale（`0.5625 B/param`，SM100 MMA `0.25`），`self_attn.*`（MLA + 21 层 Indexer）、L0–L2 Dense MLP、Router、`embed_tokens`、`lm_head` 与 `L78` MTP 保留 BF16，总权重约 **`460.7 GB`**（主干 `440.82 GB` + MTP `19.91 GB`，与 HuggingFace 官方标注 `~459–465 GB` 误差 `<1%`），主 KV 采用 Blackwell `fp8_ds_mla`（`656 B/token`）。

### 1.1 精度总表

| 组件 | 权重 | 激活 | 计算 | 依据 |
| ---- | ---- | ---- | ---- | ---- |
| MoE 路由专家 + 共享专家 (75 层 × 256E+1) | NVFP4 E2M1 + per-16 FP8 scale (0.5625 B/p) | NVFP4 动态 (W4A4) | FP4×FP4 (0.25) | `nvidia/GLM-5.2-NVFP4`；SGLang `test_glm52_nvfp4.py` (`--moe-runner-backend flashinfer_trtllm`) |
| MLA `self_attn.*` (78 层) & DSA Indexer (21 Full 层) | BF16 (ModelOpt `exclude_modules`) | BF16 | BF16 (1.0) | HuggingFace `nvidia/GLM-5.2-NVFP4` 明确排除 `self_attn.*` 保护 1M 长上下文精度 |
| Dense MLP (L0–L2, 3 层) | BF16 (早期层排除) | BF16 | BF16 (1.0) | ModelOpt `exclude_modules` 保护边界层 |
| Main KV 缓存 (MLA, 78 层) | `fp8_ds_mla` (`656 B/tok`: 512 FP8 + 16 scale + 128 BF16 RoPE) | — | BF16×BF16→FP32 (1.0) | Blackwell FlashMLA / vLLM 压缩 MLA 缓存（1M 上下文仅 56.56 GB vs BF16 97.13 GB） |
| Indexer K 缓存 (DSA, 仅 21 Full 层) | FP8 E4M3 (`132 B/tok`) | FP8 `q_idx` | FP8×FP8 (0.5) | IndexShare：`index_topk_freq=4, offset=3`，57 个 Shared 层零存储/零扫描 |
| MoE Router gate / `embed` / `lm_head` / MTP `L78` | BF16 (`gate` 输出 FP32 logits) | BF16 / FP32 | BF16 (1.0) | `config.json` `moe_router_dtype=float32` + ModelOpt 排除清单 |

### 1.2 MTP 投机解码部署与开关前后对比

GLM-5.2 内置 1 层原生 MTP 层（`model.layers.78`）并首次引入 **`index_share_for_mtp_iteration=true`**：在多步草稿（如 SGLang Blackwell Low-Latency `EAGLE 5/1/6` 或 NVFP4 Balanced `2/1/3`）中，仅第 0 步全量扫描 MTP 的 Full Indexer，其余步复用该 Top-2048 索引。

**结构与权重**

| 项 | 值 |
| ---- | ---- |
| 草稿层 | 1 层（`layers.78`）：Full Indexer MLA + 256E top-8 + 1 Shared MoE + `eh_proj` (`12288→6144`) + 3×Norm |
| 静态权重规模 | **`19.906 GB`**（NVFP4 方案中 `L78` 保持 BF16；FP8 版为 `10.11 GB`） |
| 单步草稿访存 (B=1) | **`3.086 GB`**（含共享 `lm_head` `1.903 GB`） |
| KV 缓存增量 | 每 token **`+788 B`**（占主干 Global KV **`+1.46%`**，128K 增 `+0.103 GB`） |
| 实测接受长度 `AL` | InferenceX SPEED-Bench (`glm-5.2-fp8`, B300 vLLM MTP, coding `thinking_on`)：K=1 **`1.84`** / K=2 **`2.50`** / K=3 **`2.99`** / K=5 **`3.61`** |

**开启 MTP 后的显存、KV 与等效每接受 token 变化（@128K，按 `÷ AL` 摊薄）**

- **静态显存与 KV 增量**：额外加载 1 层 MTP 权重 **`+19.906 GB`**（占主干静态权重的 `+4.52%`）；MTP 自带 1 层完整 MLA + Full Indexer KV 缓存，每 token 增加 **`+788 B`**（**`+1.46%`**，128K 序列增加 `+0.103 GB`）。
- **Prefill 影响**：Prefill 阶段对尾部 token 跑 1 次 MTP 层构建隐藏状态与 KV 缓存（单层权重与算力约占主干的 `~1.3%`；仅尾 token 跑草稿头则 `<0.1%`）。
- **Decode 单步草稿与等效变化**：单步草稿权重访存 **`3.086 GB`**（含共享 `lm_head`）、算力 **`3.91 GFlops`**（@128K）；开启 `index_share_for_mtp_iteration=true` 后，多步草稿（`K=3/5`）仅第 0 步全量扫描 MTP Indexer K，其余 `K-1` 步复用该 Top-2048 索引，大幅压缩草稿 KV 流量。`AL` 参考 SemiAnalysis InferenceX SPEED-Bench (`coding`, `thinking_on`) 实测黄金分布：

| 投机模式（128K 序列） | 草稿 `K` / 验证 `q_ver` / 接受 `AL` | B=1 等效权重/tok | B=64 等效权重/tok | 等效 KV 访存/tok | 等效算力/tok |
| --------------------- | ----------------------------------- | ---------------- | ----------------- | ---------------- | ------------ |
| **关闭 MTP（本文主表基线）** | 0 / 1 / 1.00 | 43.970 GB | 6.858 GB | 468.12 MB | 75.90 G |
| **MTP-1 (Balanced)** | 1 / 2 / **1.84** | **32.498 GB (-26.1%)** | **3.912 GB (-43.0%)** | **264.5–321.5 MB (-43.5%~-31.3%)** | 84.62 G (+11.5%) |
| **MTP-2 (NVFP4 Balanced)** | 2 / 3 / **2.50** | **30.249 GB (-31.2%)** | **3.016 GB (-56.0%)** | **195.2–279.1 MB (-58.3%~-40.4%)** | 93.99 G (+23.8%) |
| **MTP-3 (Standard)** | 3 / 4 / **2.99** | **30.584 GB (-30.4%)** | **2.636 GB (-61.6%)** | **163.7–268.8 MB (-65.0%~-42.6%)** | 105.09 G (+38.5%) |
| **MTP-5 (Low-Latency)** | 5 / 6 / **3.61** | **34.099 GB (-22.4%)** | **2.372 GB (-65.4%)** | **136.3–281.5 MB (-70.9%~-39.9%)** | 130.96 G (+72.6%) |

> SGLang Blackwell NVFP4 配方在 Balanced 并发下选 `MTP 2/1/3`（B=1 权重降 **-31.2%**、B=64 降 **-56.0%**、算力仅增 `+23.8%`），在 Low-Latency 下选 `MTP 5/1/6`（B=64 权重降 **-65.4%**、KV 降 **-40%~-71%**）。

### 1.3 多精度口径与备选方案对比

不同量化精度与 KV 缓存布局在 Blackwell SM100 上的总量对比（统一按 SM100 实际硬件吞吐、运行时 scale 布局、Prefill 末尾 1 token `lm_head` 统计）：

| 口径 | 静态主干权重 | 权重访存/tok (B=1) | 权重访存/tok (B=64) | Decoder 算力 @128K | Prefill 算力 @128K | Global KV/tok |
| ---- | ------------ | ------------------ | ------------------- | ------------------ | ------------------ | ------------- |
| **Blackwell NVFP4 (`nvidia/GLM-5.2-NVFP4`) + `fp8_ds_mla` (本文)** | 440.82 GB | **43.970 GB** | **6.858 GB** | **75.90 G** | **7,405.07 T** | 53,940 B |
| Blackwell FP8 (`zai-org/GLM-5.2-FP8`, SM100 `1×128`) + `fp8_ds_mla` | 751.20 GB | 41.680 GB | 11.708 GB | 74.89 G | 7,273.54 T | 53,940 B |
| 官方 BF16 (`repos/models/GLM-5.2-BF16`) + BF16 KV | 1,486.75 GB | 80.596 GB | 23.934 GB | 114.12 G | 12,414.72 T | 92,628 B |

> 与 GLM-5.1 一致，`nvidia/GLM-5.2-NVFP4` 在大并发 `B=64` 下权重访存较 FP8 降 **-41.4%**（`6.86 vs 11.71 GB/tok`），且单机 4× GB300（TP4）即可承载全部权重与超大 KV 池；在 `B=1` 极限低延迟下则因 BF16 `self_attn` 略高于全 FP8，需配合 MTP-2/3/5 摊薄 BF16 注意力开销。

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

- `fp8_ds_mla`（`656 B/token`）：`512 B` FP8 NoPE + `16 B` FP32 scale + `128 B` BF16 RoPE。
- 1M 上下文（`1,048,576` tokens）总 KV 仅 **`56.560 GB`**（对比 BF16 KV 的 `97.127 GB` 节省 **41.8%**）。

### 2.2 Indexer K 缓存 (DSA, 21 Full 层) = 132 Bytes/token

- `[seq, 1, 128]` FP8 E4M3 + 4 B FP32 scale = `132 B/token`；经 IndexShare（`index_topk_freq=4, offset=3`）仅 **21 个 Full 层**（`0,1,2,6,10,...,74`）持有 Indexer 权重与 K 缓存，57 个 Shared 层零存储、零扫描。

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

> Blackwell `nvidia/GLM-5.2-NVFP4` (`modelopt_fp4`)：75 层 MoE 专家（路由+共享）为 NVFP4 (`0.5625 B/param`)；MLA `self_attn`（78 层）、21 层 Indexer、L0–2 Dense、Router 与 `lm_head` 保持 BF16 (`2 B/param`)。

| # | 模块 (执行序) | 激活参数 | 精度 (Blackwell 运行时) | 权重访存/token (batch=1) |
| --- | ------------- | -------- | ----------------------- | ------------------------ |
| 1 | Embedding (只读 1 行) | — | BF16 | 12.288 KB |
| 2 | Input/Post RMSNorm (+final) | 0.001 B | BF16 | 1.929 MB |
| 3a | MLA q_a_proj (78 层) | 0.981 B | BF16 (ModelOpt 排除) | 1.963 GB |
| 3b | MLA kv_a_proj_with_mqa (78 层) | 0.276 B | BF16 (ModelOpt 排除) | 0.552 GB |
| 3c | MLA q_b_proj (78 层) | 2.617 B | BF16 (ModelOpt 排除) | 5.234 GB |
| 3d | MLA kv_b_proj 吸收态 (78 层) | 1.145 B | BF16 (ModelOpt 排除) | 2.290 GB |
| 3e | MLA o_proj (78 层) | 7.852 B | BF16 (ModelOpt 排除) | 15.703 GB |
| 3 | **MLA 小计 (78 层)** | 12.872 B | | **25.743 GB** |
| 4 | Indexer (21 Full 层, wq_b+wk+weights_proj) | 0.197 B | BF16 (ModelOpt 排除) | 0.394 GB |
| 5 | Dense MLP (L0–L2, 3 层) | 0.679 B | BF16 (L0–2 排除) | 1.359 GB |
| 6 | MoE Router gate (75 层) | 0.118 B | BF16 (+FP32 bias) | 0.236 GB |
| 7 | MoE 路由专家 (75 层 × top8) | 22.649 B | NVFP4 (E2M1 + per-16 FP8 scale, 0.5625 B/p) | **12.740 GB** |
| 8 | MoE 共享专家 (75 层 × 1) | 2.831 B | NVFP4 (E2M1 + per-16 FP8 scale, 0.5625 B/p) | 1.593 GB |
| 9 | lm_head (`154880 × 6144`) | 0.952 B | BF16 | 1.903 GB |
| | **合计（静态主干 440.82 GB）** | **40.298 B** | | **≈ 43.970 GB** |

### 4.2 Batch 摊薄与 KV 访存对比

均匀路由下单步命中路由专家并集 = `min(B × 8, 256)`，在 `B = 32` 时饱和全部 256 个专家；其余非路由权重 (`31.230 GB`) 按 `1/B` 摊薄，KV 按第三节单 token 访存量独立累加：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV 8K | KV 32K | KV 128K | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | ----- | ------ | ------- | ------------- | --------- |
| 1 | 8 | 12.740 GB | 31.230 GB | 0.128 GB | 0.196 GB | 0.468 GB | 98.9% | **44.438 GB** |
| 8 | 64 | 12.740 GB | 3.904 GB | 0.128 GB | 0.196 GB | 0.468 GB | 97.3% | **17.112 GB** |
| 32 | 256 | 12.740 GB | 0.976 GB | 0.128 GB | 0.196 GB | 0.468 GB | 96.7% | **14.184 GB** |
| 64 | 256 | 6.370 GB | 0.488 GB | 0.128 GB | 0.196 GB | 0.468 GB | 93.6% | **7.326 GB** |
| 128 | 256 | 3.185 GB | 0.244 GB | 0.128 GB | 0.196 GB | 0.468 GB | 88.0% | **3.897 GB** |
| 256 | 256 | 1.593 GB | 0.122 GB | 0.128 GB | 0.196 GB | 0.468 GB | 78.6% | **2.183 GB** |

### 4.3 Decoder 计算量 (FLOPs)

> Blackwell SM100 实际硬件吞吐口径（相对 BF16 = 1.0）：`NVFP4 W4A4 = 0.25`，`FP8 / MXFP8 W8A8 = 0.5`，`BF16 = 1.0`。

**每 token 常量权重计算量**

| # | 模块 (执行序) | 激活参数 | 精度 | GFlops/token |
| --- | ------------- | -------- | ---- | ------------ |
| 1 | MLA 线性投影 (78 层: q_a+q_b+kv_a+kv_b+o) | 12.872 B | BF16 (1.0) | 25.743 |
| 2 | Indexer 线性投影 (21 Full 层: wq_b+wk+weights_proj) | 0.197 B | BF16 (1.0) + BF16 | 0.394 |
| 3 | Dense MLP (L0–L2, 3 层) | 0.679 B | BF16 (1.0) | 1.359 |
| 4a | MoE Router gate (75 层) | 0.118 B | BF16 (1.0) | 0.236 |
| 4b | MoE 路由专家 (75 层 × top8) | 22.649 B | NVFP4 (0.25) | **11.325** |
| 4c | MoE 共享专家 (75 层 × 1) | 2.831 B | NVFP4 (0.25) | 1.416 |
| 5 | lm_head (`154880 × 6144`) | 0.952 B | BF16 (1.0) | 1.903 |
| | **常量 GEMM 合计** | **40.298 B** | | **42.375** |

**每 token 总量（按序列长度，三列互不重叠）**

| 序列长度 (每 token) | 常量权重 GEMM | MLA Attn (BF16 吸收态) | Indexer 打分 (FP8 变量) | 总量 |
| ------------------- | ------------- | ---------------------- | ----------------------- | ---- |
| 通式 (seq ≥ 2K) | 42.375 GFlops | 22.247 GFlops | seq × 86,016 FLOPs | 64.622 G + seq × 86,016 |
| 4K | 42.375 GFlops | 22.247 GFlops | 0.352 GFlops | **64.974 GFlops** |
| 16K | 42.375 GFlops | 22.247 GFlops | 1.409 GFlops | **66.031 GFlops** |
| 64K | 42.375 GFlops | 22.247 GFlops | 5.637 GFlops | **70.259 GFlops** |
| 128K | 42.375 GFlops | 22.247 GFlops | 11.274 GFlops | **75.896 GFlops** |
| 256K | 42.375 GFlops | 22.247 GFlops | 22.549 GFlops | **87.170 GFlops** |
| 1024K | 42.375 GFlops | 22.247 GFlops | 90.194 GFlops | **154.816 GFlops** |

```python
# 1) 常量激活权重 GEMM = 42.374922 GFlops
# 2) MLA Attn (MQA 吸收, Top2048, BF16)
78 × Hq(64) × 2048 × (512+64+512) × 2 × BF16(1.0) = 22.246588 GFlops
# 3) Indexer 打分 (FP8, 仅 21 Full 层, 全量 Seq)
21 × idx_h(32) × seq_k × idx_d(128) × 2 × FP8(0.5) = seq_k × 86,016 FLOPs
```

## 五、Prefill 访存量和计算量

MLA Prefill 在 vLLM / SGLang 中采用 **MHA 非吸收形态**（`kv_b_proj` 展开每头 K/V = `256+256=512` 维，较吸收态 `1088` 维省 53% 算力）；因果掩码下 Indexer 仅算下三角 `S(S+1)/2`，Top-2048 精确平均 key 数为 4K `1,536.25`、16K `1,920.06`、64K `2,016.02`、128K `2,032.01`、256K `2,040.00`、1024K `2,046.00`。

### 5.1 激活权重访存（按 S 摊薄）

单步命中全部 256 个路由专家（`407.686 GB`）+ 其余非路由权重（`31.230 GB`）= **`438.916 GB/step`**：

| S | 命中路由专家 | 路由专家/step | 其余权重/step | 权重/step | 权重/token |
| ----- | ------------ | ------------- | ------------- | --------- | ---------- |
| 4K | 256 | 407.686 GB | 31.230 GB | 438.916 GB | 0.1072 GB |
| 16K | 256 | 407.686 GB | 31.230 GB | 438.916 GB | 0.0268 GB |
| 64K | 256 | 407.686 GB | 31.230 GB | 438.916 GB | 0.0067 GB |
| 128K | 256 | 407.686 GB | 31.230 GB | 438.916 GB | 0.0033 GB |
| 256K | 256 | 407.686 GB | 31.230 GB | 438.916 GB | 0.0017 GB |
| 1024K | 256 | 407.686 GB | 31.230 GB | 438.916 GB | 0.0004 GB |

### 5.2 KV 访存（写 + 读，Blackwell FlashMLA BF16 Prefill 实跑口径）

> **与 Decode 格式差异**：SM100 FlashMLA Sparse Prefill（`flash_mla_sparse_fwd`）读取 **BF16 KV (`1152 B/token`)** 并同时回写量化持久缓存 (`656 B/token`)；下方同时给出按量化存储位宽 (`656 B/token`) 直接读写的理论下界对照。

| S | 平均 keys | MLA 读/tok (BF16) | Indexer 读/tok (FP8) | KV 写/准备/tok | 合计/token | 单步合计 | 权重占比 |
| ----- | --------- | ----------------- | -------------------- | -------------- | ---------- | -------- | -------- |
| 4K | 1,536.25 | 138.041 MB | 5.678 MB | 0.144 MB | **143.864 MB** | **0.589 TB** | 42.69% |
| 16K | 1,920.06 | 172.529 MB | 22.710 MB | 0.144 MB | **195.383 MB** | **3.201 TB** | 12.06% |
| 64K | 2,016.02 | 181.151 MB | 90.834 MB | 0.144 MB | **272.129 MB** | **17.834 TB** | 2.40% |
| 128K | 2,032.01 | 182.588 MB | 181.667 MB | 0.144 MB | **364.399 MB** | **47.763 TB** | 0.91% |
| 256K | 2,040.00 | 183.307 MB | 363.333 MB | 0.144 MB | **546.783 MB** | **143.336 TB** | 0.31% |
| 1024K | 2,046.00 | 183.845 MB | 1453.328 MB | 0.144 MB | **1637.317 MB** | **1,716.851 TB (≈ 1.72 PB)** | 0.03% |

> 对照（按量化存储位宽 `656 B/tok` 直接读写理论下界）：4K `84.339 MB/tok` (`0.345 TB`)、128K `285.695 MB/tok` (`37.447 TB`)、1024K `1558.071 MB/tok` (`1633.756 TB`)。

### 5.3 Prefill 计算量 (FLOPs)

与线上推理对齐，仅对末尾 **1 个 token** 执行 `lm_head`（`0.0019 TFlops`），三项互不重叠：

| S | 激活权重 GEMM | MLA QK/PV (MHA 展开) | Indexer 打分 (FP8) | 总量 (MHA 推荐) | 对照：MQA 吸收态 |
| ----- | ------------- | -------------------- | ------------------ | --------------- | ---------------- |
| 4K | 165.774 TFlops | 32.166 TFlops | 0.722 TFlops | **198.662 TFlops** | 234.849 TFlops |
| 16K | 663.091 TFlops | 160.809 TFlops | 11.546 TFlops | **835.446 TFlops** | 1,016.355 TFlops |
| 64K | 2,652.359 TFlops | 675.380 TFlops | 184.721 TFlops | **3,512.460 TFlops** | 4,272.263 TFlops |
| 128K | 5,304.716 TFlops | 1,361.476 TFlops | 738.877 TFlops | **7,405.069 TFlops** | 8,936.729 TFlops |
| 256K | 10,609.430 TFlops | 2,733.666 TFlops | 2,955.499 TFlops | **16,298.595 TFlops** | 19,373.969 TFlops |
| 1024K | 42,437.715 TFlops | 10,966.809 TFlops | 47,287.841 TFlops | **100,692.365 TFlops (≈ 100.7 P)** | 113,030.025 TFlops (≈ 113.0 P) |

> 若开启 `prompt_logprobs` 对全序列 `S` 个 token 执行 `lm_head`，额外增加 `1.903 × (S - 1)` GFlops（128K `+249.46 TFlops`）。

## 六、Kernel 实现（Blackwell SM100）

- **MoE NVFP4 (`flashinfer_trtllm`)**：GB300/B300 CI 实测（`test_glm52_nvfp4.py`）默认 `--quantization modelopt_fp4 --moe-runner-backend flashinfer_trtllm`，跑 SM100 原生 FP4×FP4 MMA。
- **IndexShare Sparse MLA**：21 个 Full 层跑 `fp8_paged_mqa_logits` + `sgl-kernel` Top-2048，将 `topk_indices` 广播给后继 3 个 Shared 层复用；78 层各自执行 FlashMLA 稀疏注意力。
- **MTP Index Reuse (`index_share_for_mtp_iteration=true`)**：SGLang EAGLE 5/1/6 与 2/1/3 路径在草稿步间复用 `L78` Indexer 的 Top-2048 索引，消除重复全量扫描。

## 参考

- 本地模型快照：`repos/models/GLM-5.2-BF16/{config.json,model.safetensors.index.json}` & `repos/models/QUANTIZATION_ANALYSIS.md`
- SGLang Blackwell 配方与测试：`repos/inference/sglang/docs/cookbook/autoregressive/GLM/GLM-5.2.mdx`、`test_glm52_nvfp4.py`
- InferenceX 黄金接受长度：`repos/benchmarks/InferenceX/inferencex-e2e/infx/golden_al_distribution/glm-5.2-fp8__mtp__native__default-default.yaml`
- IndexShare 论文：https://arxiv.org/abs/2603.12201 ；GLM-5 技术报告：https://arxiv.org/abs/2602.15763
- 同系列分析：`GLM-5.1.md`、`GLM-5.3.md`、`GLM-5.3-Flash.md`、`GLM-5.4.md`
