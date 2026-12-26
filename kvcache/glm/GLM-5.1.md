# GLM-5.1(744B-A40B：MLA + Full DSA w/ Top2048 · Blackwell NVFP4)

> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

> 部署精度以 **NVIDIA Blackwell (B200 / B300 / GB200 / GB300, SM100)** 官方主推部署方案为准，硬件吞吐按 SM100 实际 Tensor Core 比例折算（`NVFP4 W4A4 = 0.25`、`FP8 / MXFP8 W8A8 = 0.5`、`BF16 = 1.0`）；与本地 `repos/models/` 原始 checkpoint 及其他量化方案的差异见 **1.3 节**，kernel 实现见 **第六节**。

模型不含 MTP 共计 **78 层**（`3 Dense + 75 MoE`, `256E top-8 + 1 Shared`, `D=6144, Hq=64, q_lora=2048, kv_lora=512`），全部 78 层均配备 **Full DSA Indexer**（无 IndexShare，`index_topk=2048`, `max_position_embeddings=202,752`）。

> 本地官方快照 `repos/models/GLM-5.1-BF16` 为全量 BF16（`1,507.728 GB`，59,870 张量，0 scale）；在 **NVIDIA Blackwell (B300 / GB300)** 上，SGLang 官方唯一主推路径为 **`nvidia/GLM-5.1-NVFP4`**（`--quantization modelopt_fp4`，B300 TP8 / GB300 TP4），本文主口径据此校准，1.3 节并列给出官方 BF16 与 FP8 对比。

> 口径范围：主模型 78 层文本主干；不含 1 层 MTP (`layers.78`，见 1.2 节)。

## 一、部署精度（Blackwell SM100 口径）

Blackwell 上 `nvidia/GLM-5.1-NVFP4` 采用 NVIDIA ModelOpt **选择性混合精度 NVFP4 (W4A4)**：将占总参数 97.9% 的 75 层 MoE 专家权重（256 路由 + 1 共享）压至 **NVFP4 E2M1 + per-16 FP8 E4M3 scale（`0.5625 B/param`，SM100 原生 FP4×FP4 MMA = 4× BF16 吞吐）**，同时将数值敏感的 `self_attn.*`（MLA + DSA Indexer）、前 3 层 Dense MLP、MoE Router、`embed_tokens`、`lm_head` 与 MTP 层保留为 **BF16**，整机权重从 `1.51 TB` 压降至 **`~461.8 GB`**（主干 `441.89 GB` + MTP `19.91 GB`），配合 **`fp8_ds_mla`（`656 B/token`）** 主 KV 缓存部署。

### 1.1 精度总表

| 组件 | 权重 | 激活 | 计算 | 依据 |
| ---- | ---- | ---- | ---- | ---- |
| MoE 路由专家 + 共享专家 (75 层 × 256E+1) | NVFP4 E2M1 + per-16 FP8 scale (0.5625 B/p) | NVFP4 动态 (W4A4) | FP4×FP4 (0.25) | `nvidia/GLM-5.1-NVFP4` (`modelopt_fp4`)；SGLang `glm-51-deployment.jsx` B300/GB300 主推 |
| MLA `self_attn.*` & DSA Indexer (78 层) | BF16 (ModelOpt `exclude_modules`) | BF16 | BF16 (1.0) | NVIDIA ModelOpt 排除敏感注意力投影与长上下文 Indexer，防精度坍塌 |
| Dense MLP (L0–L2, 3 层) | BF16 (早期层排除) | BF16 | BF16 (1.0) | ModelOpt `exclude_modules` 保护输入边界层 (`model.layers.0*–2*`) |
| Main KV 缓存 (MLA, 78 层) | `fp8_ds_mla` (`656 B/tok`: 512 FP8 + 16 scale + 128 BF16 RoPE) | — | BF16×BF16→FP32 (1.0) | Blackwell FlashMLA / vLLM / SGLang 压缩 MLA KV 布局（对比 BF16 `1152 B` 省 43%） |
| Indexer K 缓存 (DSA, 全 78 层) | FP8 E4M3 (`132 B/tok`: 128 FP8 + 4 FP32 scale) | FP8 `q_idx` | FP8×FP8 (0.5) | vLLM/SGLang DSA Indexer K 恒为 FP8 V3.2 布局 (`indexer.py`) |
| MoE Router gate / `embed` / `lm_head` / MTP `L78` | BF16 (`gate` 输出 FP32 logits) | BF16 / FP32 | BF16 (1.0) | `config.json` + ModelOpt `exclude_modules` |

### 1.2 MTP 投机解码部署与开关前后对比

GLM-5.1 原生内置 1 层 MTP 草稿层（`model.layers.78`），含完整 MLA + Full Indexer + 256E+1 MoE + `eh_proj`；SGLang Blackwell 配方默认启用 `EAGLE 3/1/4`（`K=3, q_ver=4`）。注意 GLM-5.1 尚未引入 `index_share_for_mtp_iteration`，多步草稿每步均独立扫描 MTP Indexer。

**结构与权重**

| 项 | 值 |
| ---- | ---- |
| 草稿层 | 1 层（`layers.78`）：Full Indexer MLA + 256E top-8 + 1 Shared MoE + `eh_proj` (`12288→6144`) + `enorm`/`hnorm`/`shared_head.norm` |
| 静态权重规模 | **`19.906 GB`**（NVFP4 方案中 `L78` 保持 BF16；若转 FP8 为 `10.11 GB`） |
| 单步草稿访存 (B=1) | **`3.086 GB`**（含共享 `lm_head` `1.903 GB` + 8 路由 + 1 共享 + MLA + Idx） |
| KV 缓存增量 | 每 token **`+788 B`**（`656 B` Main + `132 B` Idx，占主干 **`+1.28%`**，128K 增 `+0.103 GB`） |
| 参考接受长度 `AL` | 对标同族 GLM-5.2 SPEED-Bench 黄金分布：K=1 `1.84` / K=3 **`2.99`**（Blackwell 默认）/ K=5 `3.61` |

**开启 MTP 后的显存、KV 与等效每接受 token 变化（@128K，按 `÷ AL` 摊薄）**

- **静态显存与 KV 增量**：额外加载 1 层 MTP 权重 **`+19.906 GB`**（占主干静态权重的 `+4.50%`）；MTP 自带 1 层完整 MLA + Full Indexer KV 缓存，每 token 增加 **`+788 B`**（**`+1.28%`**，128K 序列增加 `+0.103 GB`）。
- **Prefill 影响**：Prefill 阶段对尾部 token 跑 1 次 MTP 层构建隐藏状态与 KV 缓存（单层权重与算力约占主干的 `~1.3%`；仅尾 token 跑草稿头则 `<0.1%`）。
- **Decode 单步草稿与等效变化**：单步草稿权重访存 **`3.086 GB`**（含共享 `lm_head`）、算力 **`3.91 GFlops`**（@128K）；GLM-5.1 未启用 `index_share_for_mtp_iteration`，多步草稿（`K` 步）每步均独立扫描 MTP Indexer K。`AL` 参考 SemiAnalysis InferenceX SPEED-Bench (`coding`, `thinking_on`) 实测黄金分布：

| 投机模式（128K 序列） | 草稿 `K` / 验证 `q_ver` / 接受 `AL` | B=1 等效权重/tok | B=64 等效权重/tok | 等效 KV 访存/tok | 等效算力/tok |
| --------------------- | ----------------------------------- | ---------------- | ----------------- | ---------------- | ------------ |
| **关闭 MTP（本文主表基线）** | 0 / 1 / 1.00 | 45.038 GB | 6.875 GB | 1454.31 MB | 107.57 G |
| **MTP-1 (Balanced)** | 1 / 2 / **1.84** | **33.078 GB (-26.6%)** | **3.921 GB (-43.0%)** | **800.5–857.5 MB (-45.0%~-41.0%)** | 119.04 G (+10.7%) |
| **MTP-3 (Blackwell Default)** | 3 / 4 / **2.99** | **30.942 GB (-31.3%)** | **2.641 GB (-61.6%)** | **505.1–610.2 MB (-65.3%~-58.0%)** | 147.82 G (+37.4%) |
| **MTP-5 (Low-Latency)** | 5 / 6 / **3.61** | **34.395 GB (-23.6%)** | **2.376 GB (-65.4%)** | **428.7–573.8 MB (-70.5%~-60.5%)** | 184.19 G (+71.2%) |

> GLM-5.1 在 NVFP4 下因 `self_attn` 为 BF16，B=1 单步有较高非路由固定访存（`30.71 GB`），开启 MTP-3 验证 4 个 token 可一次性摊薄全部 BF16 注意力权重，使 B=1 等效权重直降 **-31.3%**，B=64 降 **-61.6%**！

### 1.3 多精度口径与备选方案对比

不同量化精度与 KV 缓存布局在 Blackwell SM100 上的总量对比（统一按 SM100 实际硬件吞吐、运行时 scale 布局、Prefill 末尾 1 token `lm_head` 统计）：

| 口径 | 静态主干权重 | 权重访存/tok (B=1) | 权重访存/tok (B=64) | Decoder 算力 @128K | Prefill 算力 @128K | Global KV/tok |
| ---- | ------------ | ------------------ | ------------------- | ------------------ | ------------------ | ------------- |
| **Blackwell NVFP4 (`modelopt_fp4`) + `fp8_ds_mla` (本文)** | 441.89 GB | **45.038 GB** | **6.875 GB** | **107.57 G** | **9,550.63 T** | 61,464 B |
| FP8 (`zai-org/GLM-5.1-FP8`, SM100 `1×128`) + `fp8_ds_mla` | 751.74 GB | 42.230 GB | 11.716 GB | 106.04 G | 9,350.55 T | 61,464 B |
| 官方 BF16 (`repos/models/GLM-5.1-BF16`) + BF16 KV | 1,487.82 GB | 81.664 GB | 23.951 GB | 145.79 G | 14,560.28 T | 100,152 B |

> 对比可见 NVFP4（仅量化 MoE）与全线性 FP8 的经典交叉点：在 `B=1` 时 NVFP4 因 `self_attn` 保持 BF16 权重访存略高于全 FP8（`45.04 vs 42.23 GB`），但整机显存立减 **41.2%**（可上 GB300 TP4），且在 `B=64` 真实并发下 BF16 注意力按 `1/64` 摊薄，NVFP4 权重访存反超 FP8 骤降 **-41.4%**（`6.88 vs 11.73 GB/tok`）！

## 二、KV 缓存容量 (Bytes)

Attention 缓存全部为 Global KV（78 层 Main KV + 78 个 Full Indexer 层 Indexer K），无固定 Local State，随序列长度线性增长。

| 序列长度 | Main KV (78 层, 656 B) | Idx K (78 Full 层, 132 B) | 总量 |
| -------- | ------------------------------ | ------------------------------ | ---- |
| 每 token | 51,168 B | 10,296 B | **61,464 B** |
| KV序列 8K | 0.419 GB | 0.084 GB | **0.504 GB** |
| KV序列 32K | 1.677 GB | 0.337 GB | **2.014 GB** |
| KV序列 128K | 6.707 GB | 1.350 GB | **8.056 GB** |
| KV序列 1024K | 53.654 GB | 10.796 GB | **64.450 GB** |

### 2.1 Main KV 缓存 (MLA) = 656 Bytes/token × 78 物理层

- `fp8_ds_mla` 压缩布局（`656 B/token`）：`512 B` FP8 E4M3 NoPE latent + `16 B`（4×FP32 tile scale，每 128 通道 1 个）+ `128 B` BF16 RoPE（64 维位置编码保持高精）。
- 对照：BF16 主 KV 为 `1,152 B/token`（128K 整模型 KV 增至 `13.127 GB`，比 `fp8_ds_mla` 多 `62.9%`）。

### 2.2 Indexer K 缓存 (DSA, 78 Full 层) = 132 Bytes/token

- `[seq, 1, 128]` FP8 E4M3 + 1 个 FP32 scale = `132 B/token`；GLM-5.1 全 78 层均建独立 Indexer 与 K 缓存，故 128K 下 Indexer 扫描高达 `1.349 GB/step`（占 Decode KV 访存的 **92.8%**，正是 GLM-5.2 引入 IndexShare 的直接动因）。

### 2.3 整模型 Global KV Cache Per Token（MLA + Indexer）

```shell
# 1) Main KV (MLA, 78 物理层)
78 Layers × 656 B/token = 51,168 Bytes/token
# 2) Indexer K (DSA, 78 Full 层, FP8)
78 Layers × 132 B/token = 10,296 Bytes/token
# 合计
51,168 + 10,296 = 61,464 Bytes/token
```

## 三、Decode KV 访存量 (Bytes)

Decoder 每步 (`seq_q=1`) 的 KV 访存：全部 78 层 Main KV 仅按稀疏索引读取 Top-2048（常量），78 个 Full Indexer 层对 Indexer K 执行全量序列扫描（变量）。

| 序列长度 | 常量 Main KV (Top2048) | 变量 Idx K (全量扫描) | 总量 |
| -------- | ------------------------------------------ | --------------------- | ---- |
| 每 token (seq ≥ 2K) | 104.792 MB | seq × 10,296 B | 104.792 MB + seq × 10,296 B |
| KV序列 8K | 104.792 MB | 84.345 MB | **189.137 MB** |
| KV序列 32K | 104.792 MB | 337.379 MB | **442.171 MB** |
| KV序列 128K | 104.792 MB | 1.350 GB | **1.454 GB** |
| KV序列 1024K | 104.792 MB | 10.796 GB | **10.901 GB** |

```python
# Main KV (MLA, 78 层 × Top2048 × 656B)
Main_KV = 78 × 2048 × 656 B = 104.792064 MB
# Indexer K (78 Full 层 × seq × 132B, Pass 2 跳过 Indexer)
8K    Total = 104.792 + 84.345 = 189.137 MB (0.189 GB)
32K   Total = 104.792 + 337.379 = 442.171 MB (0.442 GB)
128K  Total = 104.792 + 1349.517 = 1454.309 MB (1.454 GB)
1024K Total = 104.792 + 10796.138 = 10900.931 MB (10.901 GB)
```

## 四、Decoder 访存量和计算量

### 4.1 激活权重访存分解

> Blackwell `nvidia/GLM-5.1-NVFP4` (`modelopt_fp4`)：75 层 MoE 专家（路由+共享）采用 NVFP4 (`0.5625 B/param`，含 per-16 FP8 E4M3 scale)；MLA `self_attn`、L0–L2 Dense MLP、Indexer、Router 与 `lm_head` 保持 BF16 (`2 B/param`)。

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
| 4 | Indexer (78 Full 层, wq_b+wk+weights_proj) | 0.731 B | BF16 (ModelOpt 排除) | 1.462 GB |
| 5 | Dense MLP (L0–L2, 3 层) | 0.679 B | BF16 (L0–2 排除) | 1.359 GB |
| 6 | MoE Router gate (75 层) | 0.118 B | BF16 (+FP32 bias) | 0.236 GB |
| 7 | MoE 路由专家 (75 层 × top8) | 22.649 B | NVFP4 (E2M1 + per-16 FP8 scale, 0.5625 B/p) | **12.740 GB** |
| 8 | MoE 共享专家 (75 层 × 1) | 2.831 B | NVFP4 (E2M1 + per-16 FP8 scale, 0.5625 B/p) | 1.593 GB |
| 9 | lm_head (`154880 × 6144`) | 0.952 B | BF16 | 1.903 GB |
| | **合计（静态主干 441.89 GB）** | **40.832 B** | | **≈ 45.038 GB** |

### 4.2 Batch 摊薄与 KV 访存对比

均匀路由下单步命中路由专家并集 = `min(B × 8, 256)`，在 `B = 32` 时饱和全部 256 个专家；其余非路由权重 (`32.298 GB`) 按 `1/B` 摊薄，KV 按第三节单 token 访存量独立累加：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV 8K | KV 32K | KV 128K | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | ----- | ------ | ------- | ------------- | --------- |
| 1 | 8 | 12.740 GB | 32.298 GB | 0.189 GB | 0.442 GB | 1.454 GB | 96.9% | **46.493 GB** |
| 8 | 64 | 12.740 GB | 4.037 GB | 0.189 GB | 0.442 GB | 1.454 GB | 92.0% | **18.232 GB** |
| 32 | 256 | 12.740 GB | 1.009 GB | 0.189 GB | 0.442 GB | 1.454 GB | 90.4% | **15.204 GB** |
| 64 | 256 | 6.370 GB | 0.505 GB | 0.189 GB | 0.442 GB | 1.454 GB | 82.5% | **8.329 GB** |
| 128 | 256 | 3.185 GB | 0.252 GB | 0.189 GB | 0.442 GB | 1.454 GB | 70.3% | **4.892 GB** |
| 256 | 256 | 1.593 GB | 0.126 GB | 0.189 GB | 0.442 GB | 1.454 GB | 54.2% | **3.173 GB** |

### 4.3 Decoder 计算量 (FLOPs)

> Blackwell SM100 实际硬件吞吐口径（相对 BF16 = 1.0）：`NVFP4 W4A4 = 0.25`，`FP8 / MXFP8 W8A8 = 0.5`，`BF16 = 1.0`。

**每 token 常量权重计算量**

| # | 模块 (执行序) | 激活参数 | 精度 | GFlops/token |
| --- | ------------- | -------- | ---- | ------------ |
| 1 | MLA 线性投影 (78 层: q_a+q_b+kv_a+kv_b+o) | 12.872 B | BF16 (1.0) | 25.743 |
| 2 | Indexer 线性投影 (78 Full 层: wq_b+wk+weights_proj) | 0.731 B | BF16 (1.0) + BF16 | 1.462 |
| 3 | Dense MLP (L0–L2, 3 层) | 0.679 B | BF16 (1.0) | 1.359 |
| 4a | MoE Router gate (75 层) | 0.118 B | BF16 (1.0) | 0.236 |
| 4b | MoE 路由专家 (75 层 × top8) | 22.649 B | NVFP4 (0.25) | **11.325** |
| 4c | MoE 共享专家 (75 层 × 1) | 2.831 B | NVFP4 (0.25) | 1.416 |
| 5 | lm_head (`154880 × 6144`) | 0.952 B | BF16 (1.0) | 1.903 |
| | **常量 GEMM 合计** | **40.832 B** | | **43.443** |

**每 token 总量（按序列长度，三列互不重叠）**

| 序列长度 (每 token) | 常量权重 GEMM | MLA Attn (BF16 吸收态) | Indexer 打分 (FP8 变量) | 总量 |
| ------------------- | ------------- | ---------------------- | ----------------------- | ---- |
| 通式 (seq ≥ 2K) | 43.443 GFlops | 22.247 GFlops | seq × 319,488 FLOPs | 65.690 G + seq × 319,488 |
| 4K | 43.443 GFlops | 22.247 GFlops | 1.309 GFlops | **66.999 GFlops** |
| 16K | 43.443 GFlops | 22.247 GFlops | 5.234 GFlops | **70.924 GFlops** |
| 64K | 43.443 GFlops | 22.247 GFlops | 20.938 GFlops | **86.628 GFlops** |
| 128K | 43.443 GFlops | 22.247 GFlops | 41.876 GFlops | **107.566 GFlops** |
| 256K | 43.443 GFlops | 22.247 GFlops | 83.752 GFlops | **149.442 GFlops** |
| 1024K | 43.443 GFlops | 22.247 GFlops | 335.007 GFlops | **400.697 GFlops** |

```python
# 1) 常量激活权重 GEMM = 43.443290 GFlops
# 2) MLA Attn (MQA 吸收, Top2048, BF16)
78 × Hq(64) × 2048 × (512+64+512) × 2 × BF16(1.0) = 22.246588 GFlops
# 3) Indexer 打分 (FP8, 仅 78 Full 层, 全量 Seq)
78 × idx_h(32) × seq_k × idx_d(128) × 2 × FP8(0.5) = seq_k × 319,488 FLOPs
```

## 五、Prefill 访存量和计算量

MLA Prefill 在 vLLM / SGLang 中采用 **MHA 非吸收形态**（`kv_b_proj` 展开每头 K/V = `256+256=512` 维，较吸收态 `1088` 维省 53% 算力）；因果掩码下 Indexer 仅算下三角 `S(S+1)/2`，Top-2048 精确平均 key 数为 4K `1,536.25`、16K `1,920.06`、64K `2,016.02`、128K `2,032.01`、256K `2,040.00`、1024K `2,046.00`。

### 5.1 激活权重访存（按 S 摊薄）

单步命中全部 256 个路由专家（`407.686 GB`）+ 其余非路由权重（`32.298 GB`）= **`439.984 GB/step`**：

| S | 命中路由专家 | 路由专家/step | 其余权重/step | 权重/step | 权重/token |
| ----- | ------------ | ------------- | ------------- | --------- | ---------- |
| 4K | 256 | 407.686 GB | 32.298 GB | 439.984 GB | 0.1074 GB |
| 16K | 256 | 407.686 GB | 32.298 GB | 439.984 GB | 0.0269 GB |
| 64K | 256 | 407.686 GB | 32.298 GB | 439.984 GB | 0.0067 GB |
| 128K | 256 | 407.686 GB | 32.298 GB | 439.984 GB | 0.0034 GB |
| 256K | 256 | 407.686 GB | 32.298 GB | 439.984 GB | 0.0017 GB |
| 1024K | 256 | 407.686 GB | 32.298 GB | 439.984 GB | 0.0004 GB |

### 5.2 KV 访存（写 + 读，Blackwell FlashMLA BF16 Prefill 实跑口径）

> **与 Decode 格式差异**：SM100 FlashMLA Sparse Prefill（`flash_mla_sparse_fwd`）读取 **BF16 KV (`1152 B/token`)** 并同时回写量化持久缓存 (`656 B/token`)；下方同时给出按量化存储位宽 (`656 B/token`) 直接读写的理论下界对照。

| S | 平均 keys | MLA 读/tok (BF16) | Indexer 读/tok (FP8) | KV 写/准备/tok | 合计/token | 单步合计 | 权重占比 |
| ----- | --------- | ----------------- | -------------------- | -------------- | ---------- | -------- | -------- |
| 4K | 1,536.25 | 138.041 MB | 21.091 MB | 0.151 MB | **159.284 MB** | **0.652 TB** | 40.28% |
| 16K | 1,920.06 | 172.529 MB | 84.350 MB | 0.151 MB | **257.030 MB** | **4.211 TB** | 9.46% |
| 64K | 2,016.02 | 181.151 MB | 337.384 MB | 0.151 MB | **518.687 MB** | **33.993 TB** | 1.28% |
| 128K | 2,032.01 | 182.588 MB | 674.764 MB | 0.151 MB | **857.503 MB** | **112.395 TB** | 0.39% |
| 256K | 2,040.00 | 183.307 MB | 1349.522 MB | 0.151 MB | **1532.980 MB** | **401.862 TB** | 0.11% |
| 1024K | 2,046.00 | 183.845 MB | 5398.074 MB | 0.151 MB | **5582.071 MB** | **5,853.226 TB (≈ 5.85 PB)** | 0.01% |

> 对照（按量化存储位宽 `656 B/tok` 直接读写理论下界）：4K `99.760 MB/tok` (`0.409 TB`)、128K `778.799 MB/tok` (`102.079 TB`)、1024K `5502.826 MB/tok` (`5770.131 TB`)。

### 5.3 Prefill 计算量 (FLOPs)

与线上推理对齐，仅对末尾 **1 个 token** 执行 `lm_head`（`0.0019 TFlops`），三项互不重叠：

| S | 激活权重 GEMM | MLA QK/PV (MHA 展开) | Indexer 打分 (FP8) | 总量 (MHA 推荐) | 对照：MQA 吸收态 |
| ----- | ------------- | -------------------- | ------------------ | --------------- | ---------------- |
| 4K | 170.150 TFlops | 32.166 TFlops | 2.681 TFlops | **204.997 TFlops** | 241.184 TFlops |
| 16K | 680.595 TFlops | 160.809 TFlops | 42.884 TFlops | **884.288 TFlops** | 1,065.198 TFlops |
| 64K | 2,722.376 TFlops | 675.380 TFlops | 686.106 TFlops | **4,083.861 TFlops** | 4,843.664 TFlops |
| 128K | 5,444.749 TFlops | 1,361.476 TFlops | 2,744.402 TFlops | **9,550.627 TFlops** | 11,082.287 TFlops |
| 256K | 10,889.496 TFlops | 2,733.666 TFlops | 10,977.566 TFlops | **24,600.728 TFlops** | 27,676.103 TFlops |
| 1024K | 43,557.980 TFlops | 10,966.809 TFlops | 175,640.553 TFlops | **230,165.342 TFlops (≈ 230.2 P)** | 242,503.002 TFlops (≈ 242.5 P) |

> 若开启 `prompt_logprobs` 对全序列 `S` 个 token 执行 `lm_head`，额外增加 `1.903 × (S - 1)` GFlops（128K `+249.46 TFlops`）。

## 六、Kernel 实现（Blackwell SM100）

- **MoE NVFP4 GEMM (`flashinfer_trtllm` / CUTLASS SM100)**：75 层 256 选 8 路由专家与共享专家执行 SM100 原生 `FP4×FP4` (`tcgen05` MXF4/NVFP4 MMA，per-16 FP8 scale + per-tensor FP32 scale)，吞吐达 BF16 的 4×。
- **MLA Sparse Attention (FlashMLA / TRT-LLM)**：Decode 走 MQA 吸收态读取 `656 B` `fp8_ds_mla` 就地反量化为 BF16；Prefill 走 MHA 非吸收展开或 `flash_mla_sparse_fwd`（读 BF16 `1152 B`）。
- **DSA Indexer (`sgl-kernel` / DeepGEMM MQA Logits)**：78 层全量执行 32-head FP8 MQA 打分与 `sgl-kernel` Top-2048 选择（SGLang Cookbook 提示其他 topk 后端尚未在 GLM-5.1 全量验证）。

## 参考

- 本地模型快照：`repos/models/GLM-5.1-BF16/{config.json,model.safetensors.index.json}` & `repos/models/QUANTIZATION_ANALYSIS.md`
- SGLang Blackwell NVFP4 配方：`repos/inference/sglang/docs/cookbook/autoregressive/GLM/GLM-5.1.mdx` & `glm-51-deployment.jsx`
- NVIDIA ModelOpt NVFP4 Checkpoint：https://huggingface.co/nvidia/GLM-5.1-NVFP4
- GLM-5 技术报告：https://arxiv.org/abs/2602.15763
- 同系列分析：`GLM-5.2.md`、`GLM-5.3.md`、`GLM-5.3-Flash.md`、`GLM-5.4.md`
