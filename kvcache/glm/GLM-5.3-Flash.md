# GLM-5.3-Flash(320B-A18B)：34 KDA + 11 DSA(MLA-NoPE, kpool=4) + 4-Stream mHC

> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

> 部署精度以 **NVIDIA Blackwell (B200 / B300 / GB200 / GB300, SM100)** 官方主推部署方案（`zai-org/GLM-5.3-Flash` FP8 权重 + TRT-LLM `--kv-cache-dtype fp8_e4m3` + FlashInfer TRT-LLM MoE）为准，硬件吞吐按 SM100 实际 Tensor Core 比例折算（`FP8 W8A8 = 0.5`、`BF16 = 1.0`、`mHC TF32 = 2.0`）。

模型不含 MTP 共计 **45 层**（`3 Dense + 42 MoE`, `288E top-8 + 1 Shared`），注意力为 **34 层 KDA 线性注意力 + 11 层 DSA (MLA-NoPE, 每 4 层 1 个: L3,7,11,...,43)**；全部 45 主干层接入 **4-Stream mHC**（`hc_mult=4, hc_sinkhorn_iters=20`）。

> **源码实证关键发现（推翻全 FP8 假设）**：核查 `repos/models/GLM-5.3-Flash-FP8/model.safetensors.index.json`（76,108 个张量，`total_size = 328.327 GB`，误差仅 `0.017%`）及 `config.json`（`1,509` 个 `modules_to_not_convert`）可知：**全部 34 层 KDA 线性投影（`q/k/v/o/f_a/f_b/g_a/g_b/b_proj`）、全部 11 层 DSA `kv_b_proj` 与 `indexer.wk/wq_b` 均无 `weight_scale_inv`，实际为 BF16**！仅 Dense MLP、MoE 专家（288E+1）及 DSA `q_a/q_b/kv_a/o_proj` 为 FP8 `128×128`。这一混合精度结构使实际 B=1 权重访存（`22.565 GB`）较全 FP8 估算高 34%。

> 口径范围：主模型 45 层文本塔；不含 1 层 MTP (`L45`, 见 1.2 节) 与 24 层视觉编码器 (`0.41 B` 参数, BF16)。

## 一、部署精度（Blackwell SM100 口径）

Blackwell（B200/B300/GB200/GB300）上 SGLang / TokenSpeed 官方默认部署 `zai-org/GLM-5.3-Flash`（FP8 `128×128` → SM100 `1×128` packed UE8M0），配合 `--dsa-prefill-backend trtllm --dsa-decode-backend trtllm --kv-cache-dtype fp8_e4m3 --moe-runner-backend flashinfer_trtllm`。相较 Hopper 的 BF16 KV + TileLang，Blackwell FP8 KV 实现实测约 **1.79× KV Token 容量**（`1.672 GB → 0.933 GB @128K`）且吞吐更高。

### 1.1 精度总表

| 组件 | 权重 | 激活 | 计算 | 依据 |
| ---- | ---- | ---- | ---- | ---- |
| Dense MLP (L0–2) & MoE 路由/共享专家 (42 层 × 288E+1) | FP8 E4M3 (ckpt `128×128` → SM100 `1×128` UE8M0) | FP8 动态 | FP8×FP8 (0.5) | `GLM-5.3-Flash-FP8/index.json` 含 `weight_scale_inv`；SGLang `flashinfer_trtllm` MoE |
| DSA MLA `q_a` / `q_b` / `kv_a` / `o_proj` (11 层) | FP8 E4M3 (SM100 `1×128` UE8M0) | FP8 动态 | FP8×FP8 (0.5) | `GLM-5.3-Flash-FP8/index.json`（仅 4 个 DSA 线性层带 scale） |
| **KDA 全部线性投影 (34 层)** (`q/k/v/o/f_a/f_b/g_a/g_b/b`) | **BF16 (未量化)** | BF16 | BF16 (1.0) | `config.json` 1,509 排除模块 + `glm5_next.py:678` (`The checkpoint keeps these projections BF16`) |
| **DSA `kv_b_proj` & Indexer `wk`/`wq_b`/`weights_proj` (11 层)** | **BF16 (未量化)** | BF16 | BF16 (1.0) | `GLM-5.3-Flash-FP8/index.json` 无 `weight_scale_inv` |
| DSA Main KV 缓存 (11 层, NoPE `qk_rope=0`) | Raw FP8 E4M3 (`512 B/tok`, TRT-LLM 默认) | — | BF16 / FP8 (1.0 折算) | SGLang `glm-5.3-flash.jsx` (`--dsa-*-backend trtllm --kv-cache-dtype fp8_e4m3`)；`dsa_backend.py:552` |
| DSA Indexer K 缓存 (11 层, `kpool=4`) | FP8 E4M3 (`132 B/池 ÷ 4 = 33 B/tok`) | FP8 `q_idx` | FP8×FP8 (0.5) | `Glm5NextIndexerCache` (`tokens_per_state=4`, 选 512 池 = 2048 tok) |
| KDA Local State (34 层, 固定每请求) | Recurrent **FP32** + Conv1d **BF16** | FP32 状态更新 | BF16/FP32 | `glm5_next.py` & `zrt-sim/test_glm53_kvcache_memory.py` (`4,341,760 B/层`) |
| 4-Stream mHC (`hc_attn_fn` / `hc_ffn_fn`, 45 层) | FP32 (`[16384, 24]`) | FP32 | TF32 Tensor Core (2.0) | `glm5_next.py:1106-1120`；SM100 TF32 吞吐 = 0.5× BF16 |
| MoE Router gate / `embed_tokens` / `lm_head` | BF16 (`gate` 输出 FP32 logits) | BF16 / FP32 | BF16 (1.0) | `config.json` `moe_router_dtype=float32` |

### 1.2 MTP 投机解码部署与开关前后对比

checkpoint 自带 1 层原生 MTP 层（`model.language_model.layers.45`，SGLang 以 `--speculative-algorithm EAGLE` 加载），**不含 4-Stream mHC**，采用 **DSA MLA-NoPE (`kpool=4`) + 288E+1 MoE**，且开启 `index_share_for_mtp_iteration=true`。Blackwell Low-Latency 配方默认启用 `MTP 5/1/6`。

**结构与权重**

| 项 | 值 |
| ---- | ---- |
| 草稿层 | 1 层（`layers.45`）：DSA MLA-NoPE (`kpool=4, topk=2048`) + 288E top-8 + 1 Shared MoE + `eh_proj` (`8192→4096`)；**无 mHC** |
| 静态权重规模 | **`7.548 GB`**（SM100 `1×128` UE8M0 运行时布局：FP8 MoE 288E+1 + FP8 DSA 4 投影 + BF16 `kv_b`/`indexer`/`eh_proj`） |
| 单步草稿访存 (B=1) | **`1.715 GB`**（含共享 `lm_head` `1.269 GB` + 8 路由 + 1 共享 + DSA） |
| KV 缓存增量 | 每 token **`+545 B`**（`512 B` Main + `33 B` kpool=4 Indexer，占主干 Global KV **`+9.09%`**；128K 增 `+0.071 GB`） |
| Indexer 共享优化 | `index_share_for_mtp_iteration=true`：5 步草稿仅第 0 步全量扫描 MTP Indexer 池，其余 4 步复用 Top-512 池索引 |
| 实测接受长度 `AL` | InferenceX SPEED-Bench (`glm-5.3-flash`, B300 vLLM MTP, coding `reasoning_effort=max`)：K=1 **`1.86`** / K=3 **`3.00`** / K=5 **`3.60`** |

**开启 MTP 后的等效每接受 token 变化（@128K，按 `÷ AL` 摊薄）**

| 投机模式（128K 序列） | 草稿 `K` / 验证 `q_ver` / 接受 `AL` | B=1 等效权重/tok | B=64 等效权重/tok | 等效 KV 访存/tok | 等效算力/tok |
| --------------------- | ----------------------------------- | ---------------- | ----------------- | ---------------- | ------------ |
| **关闭 MTP（本文主表基线）** | 0 / 1 / 1.00 | 22.565 GB | 5.013 GB | 206.73 MB | 27.11 G |
| **MTP-1 (Balanced)** | 1 / 2 / **1.86** | **17.635 GB (-21.8%)** | **2.769 GB (-44.8%)** | **114.0–120.2 MB (-44.8%~-41.8%)** | 30.28 G (+11.7%) |
| **MTP-3 (Standard)** | 3 / 4 / **3.00** | **17.759 GB (-21.3%)** | **1.809 GB (-63.9%)** | **71.4–82.9 MB (-65.5%~-59.9%)** | 38.17 G (+40.8%) |
| **MTP-5 (Blackwell Low-Latency)** | 5 / 6 / **3.60** | **20.486 GB (-9.2%)** | **1.584 GB (-68.4%)** | **60.1–76.1 MB (-70.9%~-63.2%)** | 47.97 G (+77.0%) |

> **GLM-5.3-Flash 开启 MTP 的独特优势**：验证步的 34 层 KDA 状态通过融合 verify kernel（`SGLANG_OPT_FUSED_KDA_VERIFY`）只需读写 1 次 `147.62 MB` 即可验证全部 `q_ver` 个草稿 token，因此 MTP-5 将 128K 等效 KV+状态访存压低 **63%–71%**，大并发权重访存骤降 **68.4%**！

### 1.3 多精度口径与备选方案对比

| 口径 | 静态主干权重 | 权重访存/tok (B=1) | 权重访存/tok (B=64) | Decoder 算力 @128K | Prefill 算力 @128K | 128K 总 KV+State |
| ---- | ------------ | ------------------ | ------------------- | ------------------ | ------------------ | ---------------- |
| **Official FP8 + TRT-LLM Raw FP8 KV (本文 Blackwell)** | 322.10 GB | **22.565 GB** | **5.013 GB** | **27.11 G** | **3,099.42 T** | **0.933 GB** |
| Official FP8 + FlashMLA `V32_NO_ROPE` FP8 KV (528 B) | 322.10 GB | 22.565 GB | 5.013 GB | 27.11 G | 3,099.42 T | 0.956 GB |
| Official FP8 + BF16 KV (1024 B, Hopper/TileLang) | 322.10 GB | 22.565 GB | 5.013 GB | 27.11 G | 3,099.42 T | 1.672 GB |
| Blackwell NVFP4 MoE (`nvidia/GLM-5.3-Flash-NVFP4`) + FP8 KV | 186.07 GB | 18.329 GB | 2.888 GB | 22.35 G | 2,476.00 T | 0.933 GB |

> `1.672 GB (BF16 KV) / 0.933 GB (TRT-LLM FP8 KV) = 1.79×`，与 SGLang Cookbook 在 GB300 上实测注释 *"about 1.8x the KV token capacity"* 精确吻合。若在 Blackwell 切换至 `nvidia/GLM-5.3-Flash-NVFP4`（MoE 专家量化至 NVFP4 W4A4），静态主干进一步降至 `186.1 GB`（单张 B300/GB300 级显存接近可装），B=64 权重访存再降 42.4% 至 `2.89 GB/tok`。

## 二、KV 缓存容量 (Bytes)

缓存由 **Global KV**（仅 11 个 DSA 层的 Main KV + `kpool=4` Indexer K，随序列线性增长）与 **KDA Local State**（34 个线性注意力层的固定递推状态 + Conv1d 状态，恒定 **`147.620 MB/请求`**）两部分构成。

| 序列长度 | 常量 KDA State (34L) | 变量 Main KV (11L, 512 B) | 变量 Idx K (11L, kpool=4) | 总量 |
| -------- | -------------------- | ------------------------- | ------------------------- | ---- |
| 每 token | 147.620 MB | seq × 5,632 B | seq × 363 B | 147.620 MB + seq × 5,995 B |
| KV序列 8K | 147.620 MB | 0.046 GB | 0.003 GB | **0.197 GB** |
| KV序列 32K | 147.620 MB | 0.185 GB | 0.012 GB | **0.344 GB** |
| KV序列 128K | 147.620 MB | 0.738 GB | 0.048 GB | **0.933 GB** |
| KV序列 1024K | 147.620 MB | 5.906 GB | 0.381 GB | **6.434 GB** |

### 2.1 Main KV 缓存 (DSA MLA-NoPE, 11 层) = 512 Bytes/token

- `mla_use_nope=True` 且 `qk_rope_head_dim=0`，完全取消 64 维 RoPE 段；Blackwell SGLang 默认 `--dsa-*-backend trtllm --kv-cache-dtype fp8_e4m3` 采用 Raw FP8 E4M3 布局（`512 × 1 B = 512 B/token`，无 tile scale，见 `dsa_backend.py:552`）。
- 对照：FlashMLA `V32_NO_ROPE` 分块布局为 `512 FP8 + 16 B (4×FP32 scale) = 528 B/token`；BF16 布局为 `1,024 B/token`。

### 2.2 Indexer K 缓存 (kpool=4 压缩, 11 层) = 33 Bytes/token

- 每 4 个 token 经 `index_kpool_compress_ape/gate` 池化为 1 个 FP8 条目（`128 FP8 + 4 B FP32 scale = 132 B/池`），折合 **`33 B/token`**；Top-2048 在池粒度选 `512` 池（另加 `22.5 KB/请求` 的 in-progress tail 缓冲）。

### 2.3 整模型 Global KV Cache Per Token（DSA + Indexer）

```shell
# 1) Main KV (11 DSA 层, Raw FP8 NoPE)
11 Layers × 512 B/token = 5,632 Bytes/token
# 2) Indexer K (11 DSA 层, FP8, kpool=4)
11 Layers × (132 B/pool ÷ 4) = 363 Bytes/token
# 合计
5,632 + 363 = 5,995 Bytes/token   (1M 上下文仅 6.286 GB Global KV + 0.148 GB KDA = 6.434 GB)
```

### 2.4 整模型 Local State (KDA 34 层，与序列长度无关)

```shell
# Recurrent state (FP32): 34 × 64 heads × 128 × 128 × 4B = 142.606336 MB
# Conv1d state (BF16, k=4): 34 × (3 × 64 × 128) × (4-1) × 2B = 5.013504 MB
# 合计: 147.619840 MB/req (TP 切分时按 1/TP 分摊到各卡)
```

## 三、Decode KV 访存量 (Bytes)

Decoder 每步读取 11 层 DSA Main KV Top-2048（常量 `11.534 MB`）+ 34 层 KDA State（常量 `147.620 MB`，注：写回再计 1 次则为 `295.24 MB`）+ 11 层 kpool=4 Indexer 全量池扫描（变量 `seq × 363 B`）。

| 序列长度 | 常量 DSA Main (Top2048) | 常量 KDA State (34L 读) | 变量 Idx K (kpool=4) | 总量 |
| -------- | ----------------------- | ----------------------- | -------------------- | ---- |
| 每 token (seq ≥ 2K) | 11.534 MB | 147.620 MB | seq × 363 B | 159.154 MB + seq × 363 B |
| KV序列 8K | 11.534 MB | 147.620 MB | 2.974 MB | **162.128 MB** |
| KV序列 32K | 11.534 MB | 147.620 MB | 11.895 MB | **171.049 MB** |
| KV序列 128K | 11.534 MB | 147.620 MB | 47.579 MB | **206.733 MB** |
| KV序列 1024K | 11.534 MB | 147.620 MB | 380.633 MB | **539.787 MB** |

## 四、Decoder 访存量和计算量

### 4.1 激活权重访存分解

> **运行时精度实证**：FP8 模块（Dense MLP、MoE 专家、DSA 4 个线性层）按 SM100 DeepGEMM `1×128` UE8M0 scale（`1.0078125 B/param`）计；**34 层 KDA 线性层、`11` 层 DSA `kv_b_proj` 与 Indexer 全部保持 BF16**（`2 B/param`），合计 BF16/FP32 非量化权重占单步激活访存的 **`50.5%`**（`11.40 GB / 22.57 GB`）。

| # | 模块 (执行序) | 激活参数 | 精度 (Blackwell 运行时) | 权重访存/token (batch=1) |
| --- | ------------- | -------- | ----------------------- | ------------------------ |
| 1 | Embedding (只读 1 行) + RMSNorms | 0.0004 B | BF16 | 0.799 MB |
| 2 | **KDA 线性投影 (34 层)** (`q/k/v/o/f/g/b` + FP32 conv/dt) | 4.644 B | **BF16 + FP32 (未量化)** | **9.373 GB** |
| 3a | DSA MLA `q_a`/`q_b`/`kv_a`/`o_proj` (11 层) | 1.321 B | FP8 E4M3 (+ SM100 `1×128`) | 1.116 GB |
| 3b | **DSA MLA `kv_b_proj` (11 层)** | 0.185 B | **BF16 (未量化)** | 0.369 GB |
| 3c | **DSA Indexer `wk`/`wq_b`/`weights_proj` (11 层)** | 0.076 B | **BF16 (未量化)** | 0.153 GB |
| 4 | 4-Stream mHC (`hc_attn_fn`/`hc_ffn_fn`, 45 层) | 0.035 B | FP32 | 0.142 GB |
| 5 | Dense MLP (L0–2, 3 层) | 0.453 B | FP8 E4M3 (+ SM100 `1×128`) | 0.457 GB |
| 6 | MoE Router gate (42 层) | 0.050 B | BF16 (+FP32 bias) | 0.099 GB |
| 7 | MoE 路由专家 (42 层 × top8) | 8.456 B | FP8 E4M3 (+ SM100 `1×128`) | **8.522 GB** |
| 8 | MoE 共享专家 (42 层 × 1) | 1.057 B | FP8 E4M3 (+ SM100 `1×128`) | 1.065 GB |
| 9 | lm_head (`154880 × 4096`) | 0.634 B | BF16 | 1.269 GB |
| | **合计（静态主干 322.10 GB）** | **16.733 B** | | **≈ 22.565 GB** |

### 4.2 Batch 摊薄与 KV 访存对比

均匀路由下单步命中路由专家并集 = `min(B × 8, 288)`，在 `B = 36` 时饱和全部 288 个专家；其余非路由权重（`14.043 GB`，其中 BF16 KDA 占 `9.37 GB`）按 `1/B` 摊薄：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV+KDA 8K | KV+KDA 32K | KV+KDA 128K | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | --------- | ---------- | ----------- | ------------- | --------- |
| 1 | 8 | 8.522 GB | 14.043 GB | 0.162 GB | 0.171 GB | 0.207 GB | 99.1% | **22.771 GB** |
| 8 | 64 | 8.522 GB | 1.755 GB | 0.162 GB | 0.171 GB | 0.207 GB | 98.0% | **10.484 GB** |
| 32 | 256 | 8.522 GB | 0.439 GB | 0.162 GB | 0.171 GB | 0.207 GB | 97.7% | **9.167 GB** |
| 64 | 288 | 4.793 GB | 0.219 GB | 0.162 GB | 0.171 GB | 0.207 GB | 96.0% | **5.220 GB** |
| 128 | 288 | 2.397 GB | 0.110 GB | 0.162 GB | 0.171 GB | 0.207 GB | 92.4% | **2.713 GB** |
| 256 | 288 | 1.198 GB | 0.055 GB | 0.162 GB | 0.171 GB | 0.207 GB | 85.8% | **1.460 GB** |

### 4.3 Decoder 计算量 (FLOPs)

> Blackwell SM100 实际硬件吞吐口径（相对 BF16 = 1.0）：`FP8 = 0.5`，`BF16 = 1.0`，`mHC TF32 = 2.0`。

| # | 模块 (执行序) | 激活参数 | 精度 | GFlops/token |
| --- | ------------- | -------- | ---- | ------------ |
| 1 | KDA 线性投影 (34 层) | 4.644 B | BF16 (1.0) | **9.359** |
| 2 | DSA 投影 (`q_a/q_b/kv_a/o` FP8 + `kv_b` BF16 + Idx BF16) | 1.582 B | FP8 (0.5) + BF16 (1.0) | 1.629 |
| 3 | 4-Stream mHC (45 层) | 0.035 B | TF32 (2.0) | 0.142 |
| 4 | Dense MLP (3 层) + MoE (8E+1S FP8 + Gate BF16) | 10.015 B | FP8 (0.5) + BF16 (1.0) | 10.065 |
| 5 | lm_head (`154880 × 4096`) | 0.634 B | BF16 (1.0) | 1.269 |
| | **常量权重 GEMM 合计** | **16.733 B** | | **22.463** |

| 序列长度 (每 token) | 常量权重 GEMM | DSA MLA-NoPE (BF16) | KDA 递推 (34L) | DSA Idx (FP8, kpool=4) | 总量 |
| ------------------- | ------------- | ------------------- | -------------- | ---------------------- | ---- |
| 通式 (seq ≥ 2K) | 22.463 GFlops | 2.953 GFlops | 0.214 GFlops | seq × 11,264 FLOPs | 25.630 G + seq × 11,264 |
| 4K | 22.463 GFlops | 2.953 GFlops | 0.214 GFlops | 0.046 GFlops | **25.676 GFlops** |
| 16K | 22.463 GFlops | 2.953 GFlops | 0.214 GFlops | 0.185 GFlops | **25.814 GFlops** |
| 64K | 22.463 GFlops | 2.953 GFlops | 0.214 GFlops | 0.738 GFlops | **26.368 GFlops** |
| 128K | 22.463 GFlops | 2.953 GFlops | 0.214 GFlops | 1.476 GFlops | **27.106 GFlops** |
| 256K | 22.463 GFlops | 2.953 GFlops | 0.214 GFlops | 2.953 GFlops | **28.582 GFlops** |
| 1024K | 22.463 GFlops | 2.953 GFlops | 0.214 GFlops | 11.811 GFlops | **37.441 GFlops** |

## 五、Prefill 访存量和计算量

34 层 KDA 采用 Chunkwise 并行算法（chunk size `C=64`，`0.250 GFlops/token`）；11 层 DSA MLA-NoPE 采用 MHA 非吸收展开（`256+256=512` 维/头）+ TRT-LLM FP8 Sparse Attention（直接读写 `512 B/tok` Raw FP8 KV，免 BF16 暂存）。

### 5.1 激活权重访存（按 S 摊薄）

单步命中全部 288 个路由专家（`306.784 GB`）+ 非路由权重（`14.043 GB`）= **`320.827 GB/step`**。

| S | 权重/step | 权重/token | KV+KDA 访存/token | KV+KDA 单步合计 | 权重占比 |
| ----- | --------- | ---------- | ----------------- | --------------- | -------- |
| 4K | 320.827 GB | 0.0783 GB | **11.708 MB** | **0.048 TB** | 87.00% |
| 16K | 320.827 GB | 0.0196 GB | **16.100 MB** | **0.264 TB** | 54.88% |
| 64K | 320.827 GB | 0.0049 GB | **25.562 MB** | **1.675 TB** | 16.07% |
| 128K | 320.827 GB | 0.0024 GB | **37.547 MB** | **4.921 TB** | 6.12% |
| 256K | 320.827 GB | 0.0012 GB | **61.381 MB** | **16.091 TB** | 1.95% |
| 1024K | 320.827 GB | 0.0003 GB | **204.152 MB** | **214.069 TB** | 0.15% |

### 5.2 Prefill 计算量 (FLOPs)

仅末尾 1 个 token 执行 `lm_head`（`0.0013 TFlops`）：

| S | 激活权重 GEMM | DSA MLA (MHA) | KDA Chunkwise (34L) | DSA Idx (kpool=4) | 总量 (MHA 推荐) | 对照：MQA 吸收态 |
| ----- | ------------- | ------------- | ------------------- | ----------------- | --------------- | ---------------- |
| 4K | 86.812 TFlops | 4.536 TFlops | 1.022 TFlops | 0.095 TFlops | **92.465 TFlops** | 97.001 TFlops |
| 16K | 347.245 TFlops | 22.678 TFlops | 4.089 TFlops | 1.512 TFlops | **375.524 TFlops** | 398.202 TFlops |
| 64K | 1,388.977 TFlops | 95.246 TFlops | 16.355 TFlops | 24.190 TFlops | **1,524.767 TFlops** | 1,620.013 TFlops |
| 128K | 2,777.952 TFlops | 192.003 TFlops | 32.710 TFlops | 96.758 TFlops | **3,099.423 TFlops** | 3,291.426 TFlops |
| 256K | 5,555.902 TFlops | 385.517 TFlops | 65.421 TFlops | 387.030 TFlops | **6,393.870 TFlops** | 6,779.387 TFlops |
| 1024K | 22,223.605 TFlops | 1,546.601 TFlops | 261.684 TFlops | 6,192.455 TFlops | **30,224.346 TFlops** | 31,770.947 TFlops |

## 六、Kernel 实现（Blackwell SM100）

- **DSA Sparse Attention (`trtllm` FP8 KV)**：Blackwell B200/B300/GB200/GB300 默认 `--dsa-prefill-backend trtllm --dsa-decode-backend trtllm --kv-cache-dtype fp8_e4m3`，直接读写 `512 B/tok` Raw FP8 NoPE KV，容量较 BF16 提升 1.79×；另有 FlashMLA `V32_NO_ROPE` (`528 B/tok`) 与 TileLang 路径。
- **KDA Linear Attention (`FlashKDA` / `kda_fused_decode`)**：Decode 走 SM100 TMA 融合 KDA decode kernel（在 B200/B300 上支持至任意 decode batch，`glm5_next.py:880`），单次读写 FP32 递推状态；Verify 步走融合 KDA verify kernel；Prefill 走 chunkwise `C=64` 矩阵化更新。
- **MoE GEMM (`flashinfer_trtllm`)**：Blackwell 默认 `--moe-runner-backend flashinfer_trtllm` 执行 288 选 8 路由专家 FP8/NVFP4 GEMM + 共享专家融合；4-Stream mHC 在小 batch 下融合 `apply_mhc_post_pre_boundary`。
- **DSA kpool=4 Indexer**：通过 `index_kpool_compress` 将每 4 个 token 池化为 1 个 FP8 条目，在池粒度跑 `fp8_paged_mqa_logits` 选 Top-512 池并始终拼入尾部 raw tail slots。

## 参考

- 本地模型快照：`repos/models/GLM-5.3-Flash-FP8/{config.json,model.safetensors.index.json}` & `repos/models/QUANTIZATION_ANALYSIS.md`
- SGLang Blackwell 配方与源码：`repos/inference/sglang/docs/cookbook/autoregressive/GLM/GLM-5.3-Flash.mdx`、`glm5_next.py`、`dsa_backend.py`
- InferenceX 黄金接受长度：`repos/benchmarks/InferenceX/inferencex-e2e/infx/golden_al_distribution/glm-5.3-flash__mtp__native__default-default.yaml`
- GLM-5 技术报告：https://arxiv.org/abs/2602.15763 ；GLM-5.3-Flash 博客：https://z.ai/blog/glm-5.3-flash
- 同系列分析：`GLM-5.1.md`、`GLM-5.2.md`、`GLM-5.3.md`、`GLM-5.4.md`
