# DeepSeek-V4-Flash(284B-A13B)：CSA + HCA w/ Top512

<!-- 优先级：官方发布与推理部署 (vLLM / SGLang + DeepGEMM MegaMoE + FlashMLA) > 官方 inference/ 参考实现 (model.py + kernel.py) -->

> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

> 结构参数与权重格式取自 `deepseek-ai/DeepSeek-V4-Flash-0731`（本地 `models/DeepSeek-V4-Flash-0731-FP8/{config.json,model.safetensors.index.json,inference/model.py}`）：72,317 个张量，`total_size` 166,878,536,440 B（166.879 GB，含 3 层 DSpark MTP）。

模型不含 MTP 共计 43 层：`2 SWA(w=128) + 21 CSA(m=4)/SWA(w=128) + 20 HCA(m=128)/SWA(w=128)`（L0–1 为纯 SWA，L2–42 交替 CSA 与 HCA；全 43 层均为 MoE + 4-stream Hyper-Connections，前 3 层 L0–2 为 Hash 路由）。

> 口径范围：主模型 43 层；不含 3 层 MTP/DSpark（`mtp.0`–`mtp.2`，权重约 `10.86 GB`，见 1.2）。与 V4.1-Flash 不同，V4.0 **无 CED 跨层 KV 复用**、**无 Engram 哈希表**、**无 YoCo Bounded Replay**（Prefill 全部 43 层跑全序列 S）。

## 一、部署精度（官方 SM100 / DeepGEMM MegaMoE + FlashMLA 口径）

官方推荐部署（`DeepSeek-V4-Flash-0731/README.md`，4×GB300 vLLM/SGLang：`--kv-cache-dtype fp8 --moe-backend deep_gemm_mega_moe --attention-config '{"use_fp4_indexer_cache": true}'`）：路由专家 **MXFP4 权重 × FP8 激活 (W4A8)**（SM100 `MXF8F6F4` 吞吐等价 FP8 = 0.5× BF16）；dense 线性层 **FP8 E4M3 W8A8**（checkpoint 存 `128×128` UE8M0 scale，SM100 运行时广播为 **`1×128` packed UE8M0**）；Main/SWA KV **584 B/token**（448 FP8 + 64×BF16 RoPE + 8 UE8M0）；Indexer K **MXFP4 68 B/token**（`FP4×FP4 MXF4` = 0.25）；Attention QK/PV **BF16**（decode 反量化 584 B，prefill 读 BF16 1024 B）。

### 1.1 精度总表

| 组件 | 权重（运行时） | 激活 / 输入 | 计算 MMA（系数） | 依据 |
| ---- | -------------- | ----------- | ---------------- | ---- |
| 路由专家 w1/w2/w3 (43 层 × 256, top6) | MXFP4 E2M1 + `1×32` UE8M0 | FP8 E4M3 | FP8×FP4 (`MXF8F6F4`, `0.5`) | `config.json:7` (`expert_dtype="fp4"`)；`vllm/.../quant_config.py`；`deep_gemm_mega_moe` |
| 共享专家 (每层 1 份) | FP8 E4M3 (ckpt `128×128` → 运行时 `1×128` UE8M0) | FP8 E4M3 | FP8×FP8 (`0.5`) | `inference/model.py:557`；DeepGEMM `layout.hpp:44-50` |
| attn wq_a / wq_b / wkv / wo_a / wo_b、idx.wq_b | FP8 E4M3 (ckpt `128×128` → 运行时 `1×128` UE8M0) | FP8 E4M3 | FP8×FP8 (`0.5`) | `safetensors.index.json`（均含 `.scale`）；SGLang/vLLM FP8 分组 `wo_a` |
| Attention QK / PV (CSA / HCA / SWA) | Q BF16；decode 读 584 B，prefill 读 BF16 1024 B | — | BF16×BF16→FP32 (`1.0`) | `vllm/.../attention.py:854`；`sglang/.../sparse_prefill_utils.py:44` |
| Indexer 打分 q_idx / k_idx (21 层 CSA) | k_idx MXFP4 (`68 B/token`) | q_idx MXFP4 | FP4×FP4 (`MXF4`, `0.25`) | `README.md:114` (`use_fp4_indexer_cache: true`)；`inference/model.py:376` (`fp4_act_quant`) |
| Main Compressor (41 层) & Idx Compressor (21 层) | BF16 (`wkv`/`wgate`, CSA overlap `coff=2`) + FP32 `ape` | BF16 / FP32 池化 | BF16 (`1.0`) | `inference/model.py:258-345`（CSA m=4 双向重叠 `coff=2` → `[1024, D]`/`[256, D]`） |
| Indexer weights_proj (21 层) & MoE Router gate (43 层) | BF16 (+ FP32 bias / L0–2 `tid2eid` int32) | BF16 / FP32 | BF16 (`1.0`) | `inference/model.py:360, 486-515`（前 3 层 Hash 路由） |
| Hyper-Connections hc_attn_fn / hc_ffn_fn (43 层) + hc_head_fn | FP32 (`[24, 16384]`) | FP32 | TF32 Tensor Core (`2.0`) | `inference/model.py:582-605`；SM100 `mega_mhc` (`SM100_MMA_TF32_TS`) |
| embed / lm_head | BF16 | BF16 | BF16 (`1.0`) | 官方 checkpoint |

### 1.2 MTP / DSpark 结构与开启后变化（3 层半自回归并行草稿）

- **层结构与静态权重**（`mtp.0`–`mtp.2`、`vllm/models/deepseek_v4/nvidia/dspark.py`）：
  - **Context KV 注入（随主干前向执行 `update_main_cache`）**：拼接主干末 3 层隐状态（L40/41/42，`[T, 12288]`）→ `main_proj [4096, 12288]` FP8 + `main_norm` → `main_kv_proj [3×512, 4096]` FP8 → 写入 3 层草稿 SWA Cache（`584 B/token, w=128`）；
  - **并行草稿主干（1 次前向并行跑整块 `K` token）**：输入 `[golden_tok, noise_id×(K-1)]` 经共享 `embed_tokens` 扩展为 4-stream mHC，一次性通过 **3 层 DSpark Block**（Non-Causal SWA `w=128` + 256E top-6 MXFP4 MoE + 1 Shared FP8 + mHC）→ `hc_head_fn [4, 16384]` FP32 → `post_norm` → 共享 `lm_head` 批量算出 `K` 个位置的 `base_logits`；
  - **轻量串行采样头（×`K` 步）**：每步查 `markov_w1 [129280, 256]` 并乘 `markov_w2 [129280, 256]` BF16（`66.2 MB/步`）注入低秩转移偏置，同步经 `confidence_head [1, 4352]` 预测接受率；
  - **静态额外权重合计 `10.866 GB`**（3 层 256E MXFP4 `10.268 GB` + 3 层 Attn `323.4 MB` + Markov `132.4 MB` + 3 层 Shared `76.1 MB` + `main_proj 50.7 MB` + HC/Gate/Norm `16.0 MB`；不重复计共享 Embed/LM-Head）。
- **KV 容量与 Prefill 变化**：
  - **Global KV 增量为 `0 B`（0%）**，仅增加 3 层 Local SWA **`+224.256 KB`**（`w=128`；含 16 回滚槽为 `+252.288 KB`）。
  - Prefill 仅对尾部 128 窗执行 `update_main_cache`（`0.0566 G/tok × 128 = 0.007 TFlops`，占总算力 `<0.001%`；即便全序列执行也仅 `+0.3%`）。
- **Decode 开启后每有效接受 token 变化（@128K，按 `÷ AL` 摊薄）**：
  - 草稿单 token 算力 `2.043 GFlops`（Attn `0.321` + MoE `0.535` + SWA `0.052` + LM-Head `1.059` + Markov `0.066`），仅读 `224 KB` SWA（完全不碰 128K Global KV 与 Indexer），且共享 `lm_head` 每轮仅批量读 1 次。

| 投机模式（128K 序列） | 草稿 `K` / 验证 `q_ver` / 接受 `AL` | B=1 等效权重/tok | B=64 等效权重/tok | 等效 KV 访存/tok | 等效算力/tok |
| --------------------- | ----------------------------------- | ---------------- | ----------------- | ---------------- | ------------ |
| **关闭 DSpark（本文主表基线）** | 0 / 1 / 1.00 | 11.263 GB | 2.422 GB | 68.25 MB | 21.89 G |
| **DSpark-5（block=5）** | 5 / 6 / ≈3.50（参考） | **9.021 GB (-19.9%)** | **0.746 GB (-69.2%)** | **19.56–28.53 MB (-71.3%~-58.2%)** | 40.54 G (+85.2%) |
| **DSpark-7（官方 vLLM 配方）** | 7 / 8 / ≈3.75（参考） | **10.423 GB (-7.5%)** | **0.697 GB (-71.2%)** | **18.26–29.98 MB (-73.2%~-56.1%)** | 50.63 G (+131.3%) |

> 注：KV 访存区间下界为验证期 `q_ver` 个 query 共享 HCA/Idx/SWA 及 L2 复用 CSA Top-512，上界为 CSA Top-512 按 `q_ver×` 无重叠读计。官方 vLLM 默认 `--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'`；正文二至五节为主干单步口径，不含草稿。

### 1.3 与 FP8 Indexer / 论文理论口径对照

| 口径（128K 序列） | Global KV / tok | 权重访存/tok (B=1) | Decoder 算力 @128K | Prefill 算力 @128K |
| ----------------- | --------------- | ------------------ | ------------------ | ------------------ |
| **官方 SM100 部署（本文，FP4 Idx + W4A8=0.5）** | **3514.25 B** | **11.263 GB** | **21.888 GFlops** | **2367.970 TFlops** |
| 论文权重位宽折算（FP4 Idx + MoE=0.25） | 3514.25 B | 11.263 GB | 18.641 GFlops | 1942.459 TFlops |
| FP8 Indexer 回退（132 B Idx + W4A8=0.5） | 3850.25 B | 11.263 GB | 24.707 GFlops | 2552.688 TFlops |

## 二、KV 缓存容量 (Bytes)

Attention 缓存包含 Global KV（21 层 CSA `m=4` + 20 层 HCA `m=128` + 21 层 CSA Indexer K）和 Local KV（全 43 层 SWA 固定窗口 `128`）。

| 序列长度 | 常量 SWA 窗口 (FP8) | 变量 Main KV (FP8) | 变量 Idx K (FP4) | 总量 |
| ---------------- | ------------------- | ------------------ | ---------------- | ----------- |
| 每 token | 3.214 MB | seq×3,157.25 B | seq×357 B | 3.214 MB + seq×3,514.25 B |
| KV序列 8K | 3.214 MB | 25.864 MB | 2.925 MB | 32.003 MB |
| KV序列 32K | 3.214 MB | 103.457 MB | 11.698 MB | 118.369 MB |
| KV序列 128K | 3.214 MB | 413.827 MB | 46.793 MB | 463.834 MB |

```shell
# Main KV / SWA KV (584 B/token): 448 B FP8 NoPE + 64×2 B BF16 RoPE + 8 B UE8M0 scale (每 64 维 1 个)
# Indexer K (MXFP4, 68 B/token): 64 B packed E2M1 + 4 B UE8M0 scale (每 32 维 1 个) [FP8 回退为 132 B]

# 1) Global KV Cache / token (对齐 V4.1 论文 Figure 1b = 3514 B/tok)
CSA Main KV:  21 Layers × 584 B ÷   4 = 3,066.00 B/token
HCA Main KV:  20 Layers × 584 B ÷ 128 =    91.25 B/token
CSA Idx K:    21 Layers ×  68 B ÷   4 =   357.00 B/token   # [FP8 132 B 时为 693 B/tok，合计 3850.25 B]
Global 合计:  3066 + 91.25 + 357      = 3,514.25 B/token

# 2) Local KV Cache (SWA window = 128，V4.0 需持久化缓存)
SWA Local:    43 Layers × 128 × 584 B = 3.214336 MB        # 含 16 回滚槽 (144) 时为 3.616 MB
```

## 三、KV 访存量 (Bytes)

Decoder 每步 (`seq_q = 1`)：CSA Main KV 固定读 Top-512（常量），SWA 读固定窗口 128（常量），HCA Main KV 全量参与无 Top-K（变量），CSA Indexer K 扫描压缩段 `seq/4`（变量）。

| 序列长度 | 常量 CSA (Top512) | 常量 SWA (w=128) | 变量 HCA (m=128) | 变量 Idx K (FP4) | 总量 |
| ---------------- | ----------------- | ---------------- | ---------------- | ---------------- | ------------------------- |
| 每 token | 6.279 MB | 3.214 MB | seq×91.25 B | seq×357 B | 9.494 MB + seq×448.25 B |
| KV序列 8K | 6.279 MB | 3.214 MB | 0.748 MB | 2.925 MB | 13.166 MB |
| KV序列 32K | 6.279 MB | 3.214 MB | 2.990 MB | 11.698 MB | 24.182 MB |
| KV序列 128K | 6.279 MB | 3.214 MB | 11.960 MB | 46.793 MB | 68.247 MB |

> 对照：若 Indexer K 退回 FP8 (`132 B`)，128K Indexer 读翻倍至 `90.833 MB`，Decode 总 KV 访存增至 `112.287 MB`。

```python
CSA Main KV = 21 × 512 × 584 B       = 6.279168 MB  # 压缩后 Top512，不再除 4
SWA Local   = 43 × 128 × 584 B       = 3.214336 MB
HCA Main KV = 20 × seq/128 × 584 B   = seq × 91.25 B  (128K: 11.960320 MB)
CSA Idx K   = 21 × seq/4 × 68 B      = seq × 357 B    (128K: 46.792704 MB)
```

## 四、Decoder 访存量和计算量

V4-Flash 的 Attention 天然是 **吸收形态 MQA**：`wq_b` 直接投到 `64 × 512`，KV 为单头 `512` 维 latent，输出经 8 组分组 LoRA `wo_a [8, 1024, 4096]` + `wo_b [4096, 8192]` 回到 `D = 4096`。

### 4.1 激活权重访存分解

> **运行时 vs Checkpoint Scale 说明**：Checkpoint 中 FP8 线性层存 `128×128` UE8M0 scale（合计仅 `0.358 MB`）；SM100 DeepGEMM (`layout.hpp:44-50`) 加载时沿 N 维广播为 **`1×128` packed UE8M0**（合计 **`45.761 MB`**，`+45.403 MB`；所有 K 均为 512 整数倍，无 padding）。本表按 SM100 实际运行时访存统计。

| # | 模块 (执行序) | 激活参数 | 精度 (SM100 运行时) | 权重访存/token (batch=1) |
| --- | ----------------------------------- | -------- | ------------------------- | ------------------------ |
| 1 | Embedding (只读 1 行) | — | BF16 | 8.192 KB |
| 2 | Input/Post RMSNorm (+final) | 0.0004 B | BF16 | 712.704 KB |
| 3a | attn wq_a `[1024, 4096]` (43 层) | 0.180 B | FP8 | 180.355 MB |
| 3b | attn wq_b `[32768, 1024]` (43 层) | 1.443 B | FP8 | 1.4428 GB |
| 3c | attn wkv `[512, 4096]` (43 层) | 0.090 B | FP8 | 90.178 MB |
| 3d | attn wo_a `[8192, 4096]` (43 层) | 1.443 B | FP8 | 1.4428 GB |
| 3e | attn wo_b `[4096, 8192]` (43 层) | 1.443 B | FP8 | 1.4428 GB |
| 3f | attn FP8 `1×128` scale + norm/sink | 0.0001 B | UE8M0 / BF16 / FP32 | 36.074 MB |
| 3 | **Attn 小计 (43 层)** | 4.599 B | | **4.6351 GB** |
| 4 | Main Compressor (21 CSA `coff=2` + 20 HCA `coff=1`) | 0.260 B | BF16 (+ FP32 `ape`) | 525.723 MB |
| 5 | Indexer (21 层: wq_b FP8 + weights + idx.compressor BF16) | 0.226 B | FP8 (`1×128` SF) / BF16 | 276.719 MB |
| 6 | Hyper-Connections hc_attn/ffn (43 层) + hc_head | 0.034 B | FP32 | 135.538 MB |
| 7 | MoE Router gate (43 层, L0–2 含 `tid2eid` 查表) | 0.045 B | BF16 (+ FP32 bias) | 90.219 MB |
| 8 | MoE 路由专家 (43 层 × top6 / 256) | 6.493 B | MXFP4 (`1×32` UE8M0) | 3.4493 GB |
| 9 | MoE 共享专家 (43 层 × 1) | 1.082 B | FP8 (`1×128` UE8M0) | 1.0906 GB |
| 10 | lm_head `[129280, 4096]` | 0.530 B | BF16 | 1.0591 GB |
| | 合计 | 13.268 B | | **≈ 11.263 GB** |

> 注：激活 GEMM 参数 `13.268 B` + Embedding `0.530 B` = `13.798 B`（对应论文 A13B）；全模型（不含 MTP）`284.33 B`，含 3 层 MTP 的官方 checkpoint 实测 `166.879 GB`。若按 checkpoint 静态 `128×128` scale 计，batch=1 权重访存为 `11.218 GB`（差 `45.4 MB`）。

```python
# 关键细项公式
Attn FP8 数据:  43 × (1024×4096 + 32768×1024 + 512×4096 + 8192×4096 + 4096×8192) = 4.599077 GB (+ 35.930 MB 1×128 SF)
Main Comp:      (21 × 2 × 1024×4096 + 20 × 2 × 512×4096) × 2 B + 5.587 MB ape + 0.042 MB norm = 525.723 MB
Indexer (21L):  21 × (8192×1024 × (1 + 1/128) + 64×4096×2 + 2×256×4096×2 + 4×256×4 + 128×2) = 276.719 MB
HC (43L+head):  (43 × 2 × 24×16384 + 4×16384) × 4 B + 9.3 KB = 135.538 MB
Routed 单槽(1L):3 × (4096×2048) × 0.5 + (2×2048×128 + 4096×64) = 13.369344 MB → 43 层 = 0.574882 GB → top6 = 3.449291 GB
Shared 单槽(1L):3 × (4096×2048) × 1.0 + (2×2048×32  + 4096×16) = 25.362432 MB → 43 层 = 1.090585 GB
```

### 4.2 Batch 摊薄与 KV 访存对比

均匀路由下 `min(B × 6, 256)` 在 `B = 43` 时饱和全部 256 个路由专家；非路由权重 (`7.814 GB` = 共享 `1.091 GB` + 非专家 `6.723 GB`) 按 `1/B` 摊薄：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV 8K | KV 32K | KV 128K | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | -------- | -------- | -------- | ------------- | --------- |
| 1 | 6 | 3.449 GB | 7.814 GB | 0.013 GB | 0.024 GB | 0.068 GB | 99.4% | 11.331 GB |
| 8 | 48 | 3.449 GB | 0.977 GB | 0.013 GB | 0.024 GB | 0.068 GB | 98.5% | 4.494 GB |
| 32 | 192 | 3.449 GB | 0.244 GB | 0.013 GB | 0.024 GB | 0.068 GB | 98.2% | 3.762 GB |
| 64 | 256 | 2.300 GB | 0.122 GB | 0.013 GB | 0.024 GB | 0.068 GB | 97.3% | 2.490 GB |
| 128 | 256 | 1.150 GB | 0.061 GB | 0.013 GB | 0.024 GB | 0.068 GB | 94.7% | 1.279 GB |
| 256 | 256 | 0.575 GB | 0.031 GB | 0.013 GB | 0.024 GB | 0.068 GB | 89.9% | 0.674 GB |

### 4.3 Decoder 计算量 (FLOPs)

> **SM100 实际硬件吞吐口径**（相对 BF16 = 1.0）：`MXF4 (FP4×FP4) = 0.25`，`FP8 / MXF8F6F4 (W4A8) = 0.5`，`BF16 = 1.0`，`TF32 (mHC) = 2.0`。
> **与论文口径差异**：论文按权重位宽把 W4A8 路由专家折算为 `0.25`（`-3.246 GFlops/token`），对应 128K 总量为 `18.641 GFlops`（本文实际硬件为 `21.888 GFlops`）。

**每 token 常量权重计算量**

| # | 模块 (执行序) | 激活参数 | 实际 MMA 精度 | GFlops/token |
| --- | ---------------------------------- | -------- | ------------------- | ------------ |
| 1 | Attn 投影 (wq_a/b + wkv + wo_a/b, 43 层) | 4.599 B | FP8 (0.5) | 4.599 |
| 2 | Main Compressor (21 CSA + 20 HCA) | 0.260 B | BF16 (1.0) | 0.520 |
| 3 | Indexer 权重 (wq_b FP8 + weights/comp BF16) | 0.226 B | FP8 (0.5) / BF16 (1) | 0.275 |
| 4 | Hyper-Connections (43 层 + head) | 0.034 B | TF32 (2.0) | 0.136 |
| 5 | MoE Router gate (43 层) | 0.045 B | BF16 (1.0) | 0.090 |
| 6a | MoE 路由专家 (43 层 × top6) | 6.493 B | `MXF8F6F4` (0.5) | 6.493 |
| 6b | MoE 共享专家 (43 层 × 1) | 1.082 B | FP8 (0.5) | 1.082 |
| 7 | lm_head | 0.530 B | BF16 (1.0) | 1.059 |
| | 合计 | 13.268 B | | **14.254** |

**每 token 总量（按序列长度）**

| 序列长度 | 常量 GEMM | CSA (Top512) | SWA (w=128) | HCA (m=128 变量) | Idx 打分 (FP4 变量) | 总量 (SM100) | 论文 MoE=0.25 |
| -------- | --------- | ------------ | ----------- | ---------------- | ------------------- | ------------ | ------------- |
| 通式 | 14.254 G | 1.409 G | 0.721 G | seq×20,480 | seq×21,504 | 16.385 G + seq×41,984 | 13.138 G + seq×41,984 |
| 4K | 14.254 G | 1.409 G | 0.721 G | 0.084 G | 0.088 G | **16.557 G** | 13.310 G |
| 16K | 14.254 G | 1.409 G | 0.721 G | 0.336 G | 0.352 G | **17.073 G** | 13.826 G |
| 64K | 14.254 G | 1.409 G | 0.721 G | 1.342 G | 1.409 G | **19.136 G** | 15.890 G |
| 128K | 14.254 G | 1.409 G | 0.721 G | 2.684 G | 2.819 G | **21.888 G** | 18.641 G |
| 256K | 14.254 G | 1.409 G | 0.721 G | 5.369 G | 5.637 G | **27.391 G** | 24.144 G |
| 1024K | 14.254 G | 1.409 G | 0.721 G | 21.475 G | 22.549 G | **60.408 G** | 57.162 G |

```python
CSA Attn = 21 × 64 × 512 × 512 × 2 × 2 × BF16(1)          = 1.409286 GFlops
SWA Attn = 43 × 64 × 128 × 512 × 2 × 2 × BF16(1)          = 0.721420 GFlops
HCA Attn = 20 × 64 × (seq/128) × 512 × 2 × 2 × BF16(1)    = seq × 20,480 FLOPs
CSA Idx  = 21 × 64 × (seq/4)   × 128 × 2 × MXF4(0.25)     = seq × 21,504 FLOPs  # [FP8 0.5 为 seq × 43,008]
```

## 五、Prefill 访存量和计算量

V4.0 无 YoCo Bounded Replay，全部 43 层跑全序列 `S`，`lm_head` 对齐推理部署仅算末尾 **1 个 token**；因果掩码下 HCA 与 Indexer 算下三角 `≈ S²/2`，CSA Top-512 按精确因果平均 `avg_keys` 计算（4K `383.9`、16K `480.0`、64K `504.0`、128K `508.0`、256K `510.0`、1024K `511.5`）。

### 5.1 激活权重访存（按 S 摊薄）

`S ≥ 43` 全命中 256 路由专家（`256 × 0.574882 = 147.170 GB`）+ 其余权重 `7.814 GB` = **`154.983 GB/step`**：

| S | 权重/step | 权重/token | KV/token (BF16) | 权重占比 |
| ----- | ---------- | ---------- | --------------- | -------- |
| 4K | 154.983 GB | 0.0378 GB | 0.015 GB | 71.6% |
| 16K | 154.983 GB | 0.00946 GB | 0.020 GB | 31.8% |
| 64K | 154.983 GB | 0.00237 GB | 0.033 GB | 6.6% |
| 128K | 154.983 GB | 0.00118 GB | 0.050 GB | 2.3% |
| 256K | 154.983 GB | 0.00059 GB | 0.084 GB | 0.7% |
| 1024K | 154.983 GB | 0.00015 GB | 0.288 GB | 0.1% |

### 5.2 KV 访存（写 + 读，FlashMLA BF16 Prefill 实跑口径）

> FlashMLA / SGLang / vLLM 在 Prefill 阶段将 `584 B` 压缩缓存反量化为连续 **BF16 (`1024 B/token`)** 工作区供 CSA/HCA/SWA 读取（`sparse_prefill_utils.py:44`）。

| S | CSA 读 (BF16) | HCA 读 (BF16) | SWA 读 (BF16) | Idx 读 (FP4) | KV 写/准备 | 合计/token | 单步合计 |
| ----- | ------------- | ------------- | ------------- | ------------ | ---------- | ---------- | --------- |
| 4K | 8.255 MB | 0.328 MB | 5.636 MB | 0.731 MB | 0.057 MB | **15.007 MB** | 0.061 TB |
| 16K | 10.321 MB | 1.311 MB | 5.636 MB | 2.925 MB | 0.056 MB | **20.249 MB** | 0.332 TB |
| 64K | 10.838 MB | 5.243 MB | 5.636 MB | 11.698 MB | 0.056 MB | **33.471 MB** | 2.194 TB |
| 128K | 10.924 MB | 10.486 MB | 5.636 MB | 23.396 MB | 0.056 MB | **50.498 MB** | **6.619 TB** |
| 256K | 10.967 MB | 20.972 MB | 5.636 MB | 46.793 MB | 0.056 MB | **84.424 MB** | 22.131 TB |
| 1024K | 10.999 MB | 83.886 MB | 5.636 MB | 187.171 MB | 0.056 MB | **287.749 MB** | 301.726 TB |

> 对照（按 `584 B` 存储位宽估算下界）：4K `8.869 MB/tok`、128K `38.850 MB/tok`（`5.092 TB/step`，BF16 实跑高 30%）、1024K `244.528 MB/tok`。

### 5.3 Prefill 计算量 (FLOPs)

```python
GEMM = 13.195 GFlops/token × S + 0.0011 TFlops (末尾 1 token lm_head)
CSA  = 21 × 64 × avg_keys × 512 × 4 × S
HCA  = 20,480 × S² / 2 = 10,240 × S²
SWA  = 0.721420 GFlops/token × S
Idx  = 21,504 × S² / 2 = 10,752 × S²  # MXF4 (0.25)
```

| S | 激活权重 GEMM | CSA QK/PV | HCA QK/PV | SWA QK/PV | Indexer (FP4) | 总量 (SM100) | 论文 MoE=0.25 |
| ----- | ------------- | --------- | --------- | --------- | ------------- | ------------ | ------------- |
| 4K | 54.048 T | 4.328 T | 0.172 T | 2.955 T | 0.180 T | **61.683 TFlops** | 48.386 TFlops |
| 16K | 216.188 T | 21.645 T | 2.749 T | 11.820 T | 2.886 T | **255.288 TFlops** | 202.099 TFlops |
| 64K | 864.750 T | 90.914 T | 43.980 T | 47.279 T | 46.179 T | **1,093.103 TFlops** | 880.348 TFlops |
| 128K | 1,729.498 T | 183.273 T | 175.922 T | 94.558 T | 184.718 T | **2,367.970 TFlops** | 1,942.459 TFlops |
| 256K | 3,458.996 T | 367.991 T | 703.687 T | 189.116 T | 738.872 T | **5,458.663 TFlops** | 4,607.641 TFlops |
| 1024K | 13,835.981 T | 1,476.299 T | 11,258.999 T | 756.464 T | 11,821.949 T | **39,149.692 TFlops** | 35,745.604 TFlops |

## 六、Kernel 实现

- **Attention (FlashMLA / vLLM / SGLang)**：V4.0 采用统一吸收态 MQA（`head_dim = 512`），Decode 读 `584 B` FP8 (`fp8_ds_mla`) 反量化为 BF16 tile，Prefill 经 `dequantize_k_cache_paged_dsv4` / `SparsePrefillKVBuffer` 读 BF16 `1024 B/tok`；`wo_a` 支持 FP8 分组 GEMM (`sglang_per_token_group_quant_fp8_dsv4_wo_a`)。
- **MoE & mHC (DeepGEMM)**：路由专家走 `deep_gemm_mega_moe` (`MXF8F6F4` W4A8，吞吐 0.5)，FP8 dense 权重在 SM100 经 `layout.hpp` 广播为 `1×128` packed UE8M0；mHC 4-stream 走 TF32 Tensor Core (`SM100_MMA_TF32_TS`, 2.0)。
- **Indexer (DeepGEMM MQA Logits)**：`use_fp4_indexer_cache: true` 时 Q/K 经 Hadamard 旋转后量化为 MXFP4 (`68 B/tok`)，走 `MXF4` (`UMMA_K=64`, 0.25)。

## 参考

- 官方模型与部署配方 https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731 ；本地 `models/DeepSeek-V4-Flash-0731-FP8/{config.json,README.md,inference/model.py,inference/kernel.py}`
- 模型卡片 https://sebastianraschka.com/llm-architecture-gallery/#card-deepseek-v4-flash
- 模型结构 https://github.com/CalvinXKY/InfraTech/blob/main/models/deepseek_v4/README.md
- 推理引擎实现 `vllm/vllm/models/deepseek_v4/{attention.py,compressor.py,quant_config.py}`、`sglang/python/sglang/srt/models/deepseek_v4.py`、`sglang/.../dsv4/sparse_prefill_utils.py`
- 同系列分析 `deepseek_v3_2.md`、`deepseek_v4_0_pro.md`、`deepseek_v4_1_flash.md`
