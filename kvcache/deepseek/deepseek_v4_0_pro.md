# DeepSeek-V4-Pro(1.6T-A49B)：CSA + HCA w/ Top1024

<!-- 优先级：官方发布与推理部署 (vLLM / SGLang + DeepGEMM MegaMoE + FlashMLA) > 官方 inference/ 参考实现 (model.py + kernel.py) -->

> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

> 结构参数与权重格式取自 `deepseek-ai/DeepSeek-V4-Pro-0813`（本地 `models/DeepSeek-V4-Pro-0813-FP8/{config.json,model.safetensors.index.json,inference/model.py}`）：149,782 个张量，`total_size` 892,727,580,904 B（892.728 GB，含 3 层 DSpark MTP）。

模型不含 MTP 共计 61 层：`30 CSA(m=4)/SWA(w=128) + 31 HCA(m=128)/SWA(w=128)`（L0–1 为 HCA(m=128) 无纯 SWA 层，L2–60 交替 CSA 与 HCA；全 61 层均为 MoE + 4-stream Hyper-Connections，前 3 层 L0–2 为 Hash 路由）。

> 口径范围：主模型 61 层；不含 3 层 MTP/DSpark（`mtp.0`–`mtp.2`，权重约 `41.98 GB`，见 1.2）。与 V4.1-Flash 不同，V4-Pro **无 CED 跨层复用**、**无 Engram**、**无 YoCo Bounded Replay**（Prefill 全 61 层跑全序列 S）。

## 一、部署精度（官方 SM100 / DeepGEMM MegaMoE + FlashMLA 口径）

官方推荐部署（`DeepSeek-V4-Pro-0813/README.md`，vLLM/SGLang：`--kv-cache-dtype fp8 --moe-backend deep_gemm_mega_moe --attention-config '{"use_fp4_indexer_cache": true}'`）：路由专家 **MXFP4 权重 × FP8 激活 (W4A8)**（SM100 `MXF8F6F4` 吞吐等价 FP8 = 0.5× BF16）；dense 线性层 **FP8 E4M3 W8A8**（checkpoint `128×128` UE8M0，SM100 运行时广播为 **`1×128` packed UE8M0**）；Main/SWA KV **584 B/token**；Indexer K **MXFP4 68 B/token**（`MXF4` = 0.25）；Attention QK/PV **BF16**（decode 反量化 584 B，prefill 读 BF16 1024 B）。

### 1.1 精度总表

| 组件 | 权重（运行时） | 激活 / 输入 | 计算 MMA（系数） | 依据 |
| ---- | -------------- | ----------- | ---------------- | ---- |
| 路由专家 w1/w2/w3 (61 层 × 384, top6) | MXFP4 E2M1 + `1×32` UE8M0 | FP8 E4M3 | FP8×FP4 (`MXF8F6F4`, `0.5`) | `config.json:7` (`expert_dtype="fp4"`)；`deep_gemm_mega_moe` |
| 共享专家 (每层 1 份) | FP8 E4M3 (ckpt `128×128` → 运行时 `1×128` UE8M0) | FP8 E4M3 | FP8×FP8 (`0.5`) | `inference/model.py:557`；DeepGEMM `layout.hpp:44-50` |
| attn wq_a / wq_b / wkv / wo_a / wo_b、idx.wq_b | FP8 E4M3 (ckpt `128×128` → 运行时 `1×128` UE8M0) | FP8 E4M3 | FP8×FP8 (`0.5`) | `safetensors.index.json`（均含 `.scale`）；SGLang/vLLM FP8 分组 `wo_a` |
| Attention QK / PV (CSA / HCA / SWA) | Q BF16；decode 读 584 B，prefill 读 BF16 1024 B | — | BF16×BF16→FP32 (`1.0`) | `vllm/.../attention.py:854`；`sglang/.../sparse_prefill_utils.py:44` |
| Indexer 打分 q_idx / k_idx (30 层 CSA) | k_idx MXFP4 (`68 B/token`) | q_idx MXFP4 | FP4×FP4 (`MXF4`, `0.25`) | `README.md:114` (`use_fp4_indexer_cache: true`)；`inference/model.py:376` |
| Main Compressor (61 层) & Idx Compressor (30 层) | BF16 (`wkv`/`wgate`, CSA overlap `coff=2`) + FP32 `ape` | BF16 / FP32 池化 | BF16 (`1.0`) | `inference/model.py:258-345`（CSA m=4 `coff=2` → `[1024, D]`/`[256, D]`） |
| Indexer weights_proj (30 层) & MoE Router gate (61 层) | BF16 (+ FP32 bias / L0–2 `tid2eid` int32) | BF16 / FP32 | BF16 (`1.0`) | `inference/model.py:360, 486-515`（前 3 层 Hash 路由） |
| Hyper-Connections hc_attn_fn / hc_ffn_fn (61 层) + hc_head_fn | FP32 (`[24, 28672]`) | FP32 | TF32 Tensor Core (`2.0`) | `inference/model.py:582-605`；SM100 `mega_mhc` (`SM100_MMA_TF32_TS`) |
| embed / lm_head | BF16 | BF16 | BF16 (`1.0`) | 官方 checkpoint |

### 1.2 MTP / DSpark 结构与开启后变化（3 层半自回归并行草稿）

- **层结构与静态权重**（`mtp.0`–`mtp.2`、`vllm/models/deepseek_v4/nvidia/dspark.py`）：
  - **Context KV 注入（随主干前向执行 `update_main_cache`）**：拼接主干末 3 层隐状态（L58/59/60，`[T, 21504]`）→ `main_proj [7168, 21504]` FP8 + `main_norm` → `main_kv_proj [3×512, 7168]` FP8 → 写入 3 层草稿 SWA Cache（`584 B/token, w=128`）；
  - **并行草稿主干（1 次前向并行跑整块 `K` token）**：输入 `[golden_tok, noise_id×(K-1)]` 经共享 `embed_tokens` 扩展为 4-stream mHC，一次性通过 **3 层 DSpark Block**（Non-Causal SWA `w=128` + 384E top-6 MXFP4 MoE + 1 Shared FP8 + mHC）→ `hc_head_fn [4, 28672]` FP32 → `post_norm` → 共享 `lm_head` 批量算出 `K` 个位置的 `base_logits`；
  - **轻量串行采样头（×`K` 步）**：每步查 `markov_w1 [129280, 512]` 并乘 `markov_w2 [129280, 512]` BF16（`132.4 MB/步`）注入低秩转移偏置，同步经 `confidence_head [1, 7680]` 预测接受率；
  - **静态额外权重合计 `41.989 GB`**（3 层 384E MXFP4 `40.429 GB` + 3 层 Attn `906.7 MB` + Markov `264.8 MB` + 3 层 Shared `199.7 MB` + `main_proj 155.4 MB` + HC/Gate/Norm `33.5 MB`；不重复计共享 Embed/LM-Head）。
- **KV 容量与 Prefill 变化**：
  - **Global KV 增量为 `0 B`（0%）**，仅增加 3 层 Local SWA **`+224.256 KB`**（`w=128`；含 16 回滚槽为 `+252.288 KB`）。
  - Prefill 仅对尾部 128 窗执行 `update_main_cache`（`0.1652 G/tok × 128 = 0.021 TFlops`，几乎零开销）。
- **Decode 开启后每有效接受 token 变化（@128K，按 `÷ AL` 摊薄）**：
  - 草稿单 token 算力 `4.411 GFlops`（Attn `0.900` + MoE `1.404` + SWA `0.105` + LM-Head `1.853` + Markov `0.132`），仅读 `224 KB` SWA（不碰 128K Global KV）。
  - 接受长度 `AL` 取自 SemiAnalysis InferenceX SPEED-Bench（B300 vLLM DSpark coding `thinking_on` 实测：`K=5` 为 `3.61`、`K=7` 为 `3.73`，较旧版 V4 MTP `2.55` 提升 46%）。

| 投机模式（128K 序列） | 草稿 `K` / 验证 `q_ver` / 接受 `AL` | B=1 等效权重/tok | B=64 等效权重/tok | 等效 KV 访存/tok | 等效算力/tok |
| --------------------- | ----------------------------------- | ---------------- | ----------------- | ---------------- | ------------ |
| **关闭 DSpark（本文主表基线）** | 0 / 1 / 1.00 | 39.843 GB | 13.266 GB | 107.89 MB | 73.44 G |
| **DSpark-5（block=5）** | 5 / 6 / **3.61**（实测） | **30.761 GB (-22.8%)** | **3.866 GB (-70.9%)** | **29.95–54.80 MB (-72.2%~-49.2%)** | 128.44 G (+74.9%) |
| **DSpark-7（官方 vLLM 配方）** | 7 / 8 / **3.73**（实测） | **37.068 GB (-7.0%)** | **3.743 GB (-71.8%)** | **28.98–62.65 MB (-73.1%~-41.9%)** | 166.14 G (+126.2%) |

> 注：KV 访存区间下界为验证期共享 HCA/Idx/SWA 及 L2 复用 CSA Top-1024，上界为 CSA Top-1024 按 `q_ver×` 无重叠计；正文二至五节为主干单步口径，不含草稿。

### 1.3 与 FP8 Indexer / 论文理论口径对照

| 口径（128K 序列） | Global KV / tok | 权重访存/tok (B=1) | Decoder 算力 @128K | Prefill 算力 @128K |
| ----------------- | --------------- | ------------------ | ------------------ | ------------------ |
| **官方 SM100 部署（本文，FP4 Idx + W4A8=0.5）** | **5031.44 B** | **39.843 GB** | **73.436 GFlops** | **8556.694 TFlops** |
| 论文权重位宽折算（FP4 Idx + MoE=0.25） | 5031.44 B | 39.843 GB | 61.347 GFlops | 6972.160 TFlops |
| FP8 Indexer 回退（132 B Idx + W4A8=0.5） | 5511.44 B | 39.843 GB | 77.463 GFlops | 8820.577 TFlops |

## 二、KV 缓存容量 (Bytes)

Attention 缓存包含 Global KV（30 层 CSA `m=4` + 31 层 HCA `m=128` + 30 层 CSA Indexer K）和 Local KV（全 61 层 SWA 固定窗口 `128`）。

| 序列长度 | 常量 SWA 窗口 (FP8) | 变量 Main KV (FP8) | 变量 Idx K (FP4) | 总量 |
| ---------------- | ------------------- | ------------------ | ---------------- | ----------- |
| 每 token | 4.560 MB | seq×4,521.44 B | seq×510 B | 4.560 MB + seq×5,031.44 B |
| KV序列 8K | 4.560 MB | 37.040 MB | 4.178 MB | 45.777 MB |
| KV序列 32K | 4.560 MB | 148.158 MB | 16.712 MB | 169.430 MB |
| KV序列 128K | 4.560 MB | 592.634 MB | 66.847 MB | 664.040 MB |

```shell
# Main KV / SWA KV (584 B/token): 448 B FP8 NoPE + 64×2 B BF16 RoPE + 8 B UE8M0 scale
# Indexer K (MXFP4, 68 B/token): 64 B packed E2M1 + 4 B UE8M0 scale [FP8 回退为 132 B]

# 1) Global KV Cache / token
CSA Main KV:  30 Layers × 584 B ÷   4 = 4,380.0000 B/token
HCA Main KV:  31 Layers × 584 B ÷ 128 =   141.4375 B/token
CSA Idx K:    30 Layers ×  68 B ÷   4 =   510.0000 B/token   # [FP8 132 B 时为 990 B/tok，合计 5511.4375 B]
Global 合计:  4380 + 141.4375 + 510   = 5,031.4375 B/token

# 2) Local KV Cache (SWA window = 128)
SWA Local:    61 Layers × 128 × 584 B = 4.559872 MB          # 含 16 回滚槽 (144) 时为 5.130 MB
```

## 三、KV 访存量 (Bytes)

Decoder 每步 (`seq_q = 1`)：CSA Main KV 固定读 Top-1024（常量），SWA 读固定窗口 128（常量），HCA Main KV 全量参与无 Top-K（变量），CSA Indexer K 扫描压缩段 `seq/4`（变量）。

| 序列长度 | 常量 CSA (Top1024) | 常量 SWA (w=128) | 变量 HCA (m=128) | 变量 Idx K (FP4) | 总量 |
| ---------------- | ------------------ | ---------------- | ---------------- | ---------------- | ------------------------- |
| 每 token | 17.940 MB | 4.560 MB | seq×141.44 B | seq×510 B | 22.500 MB + seq×651.44 B |
| KV序列 8K | 17.940 MB | 4.560 MB | 1.159 MB | 4.178 MB | 27.837 MB |
| KV序列 32K | 17.940 MB | 4.560 MB | 4.635 MB | 16.712 MB | 43.847 MB |
| KV序列 128K | 17.940 MB | 4.560 MB | 18.538 MB | 66.847 MB | 107.886 MB |

> 对照：若 Indexer K 退回 FP8 (`132 B`)，128K Indexer 读翻倍至 `129.761 MB`，Decode 总 KV 访存增至 `170.800 MB`。

```python
CSA Main KV = 30 × 1024 × 584 B      = 17.940480 MB  # 压缩后 Top1024，不再除 4
SWA Local   = 61 × 128 × 584 B       =  4.559872 MB
HCA Main KV = 31 × seq/128 × 584 B   = seq × 141.4375 B  (128K: 18.538496 MB)
CSA Idx K   = 30 × seq/4 × 68 B      = seq × 510 B       (128K: 66.846720 MB)
```

## 四、Decoder 访存量和计算量

V4-Pro 的 Attention 天然是 **吸收形态 MQA**：`wq_b` 直接投到 `128 × 512`，KV 为单头 `512` 维 latent，输出经 16 组分组 LoRA `wo_a [16, 1024, 4096]` + `wo_b [7168, 16384]` 回到 `D = 7168`。

### 4.1 激活权重访存分解

> **运行时 vs Checkpoint Scale 说明**：Checkpoint 中 FP8 线性层存 `128×128` UE8M0 scale（合计 `1.386 MB`）；SM100 DeepGEMM 加载时沿 N 维广播为 **`1×128` packed UE8M0**（合计 **`177.349 MB`**，`+175.963 MB`；所有 K 均为 512 整数倍，无 padding）。本表按 SM100 实际运行时访存统计。

| # | 模块 (执行序) | 激活参数 | 精度 (SM100 运行时) | 权重访存/token (batch=1) |
| --- | ----------------------------------- | -------- | ------------------------- | ------------------------ |
| 1 | Embedding (只读 1 行) | — | BF16 | 14.336 KB |
| 2 | Input/Post RMSNorm (+final) | 0.001 B | BF16 | 1.763 MB |
| 3a | attn wq_a `[1536, 7168]` (61 层) | 0.672 B | FP8 | 671.613 MB |
| 3b | attn wq_b `[65536, 1536]` (61 层) | 6.140 B | FP8 | 6.1405 GB |
| 3c | attn wkv `[512, 7168]` (61 层) | 0.224 B | FP8 | 223.871 MB |
| 3d | attn wo_a `[16384, 4096]` (61 层) | 4.094 B | FP8 | 4.0936 GB |
| 3e | attn wo_b `[7168, 16384]` (61 层) | 7.164 B | FP8 | 7.1639 GB |
| 3f | attn FP8 `1×128` scale + norm/sink | 0.0001 B | UE8M0 / BF16 / FP32 | 143.199 MB |
| 3 | **Attn 小计 (61 层)** | 18.293 B | | **18.4367 GB** |
| 4 | Main Compressor (30 CSA `coff=2` + 31 HCA `coff=1`) | 0.668 B | BF16 (+ FP32 `ape`) | 1.3446 GB |
| 5 | Indexer (30 层: wq_b FP8 + weights + idx.compressor BF16) | 0.501 B | FP8 (`1×128` SF) / BF16 | 628.293 MB |
| 6 | Hyper-Connections hc_attn/ffn (61 层) + hc_head | 0.084 B | FP32 | 336.278 MB |
| 7 | MoE Router gate (61 层, L0–2 含 `tid2eid` 查表) | 0.168 B | BF16 (+ FP32 bias) | 335.896 MB |
| 8 | MoE 路由专家 (61 层 × top6 / 384) | 24.178 B | MXFP4 (`1×32` UE8M0) | 12.8446 GB |
| 9 | MoE 共享专家 (61 层 × 1) | 4.030 B | FP8 (`1×128` UE8M0) | 4.0612 GB |
| 10 | lm_head `[129280, 7168]` | 0.927 B | BF16 | 1.8534 GB |
| | 合计 | 48.849 B | | **≈ 39.843 GB** |

> 注：激活 GEMM 参数 `48.849 B` + Embedding `0.927 B` = `49.776 B`（对应论文 A49B）；全模型（不含 MTP）`1,572.99 B`（≈ 1.6T），含 3 层 MTP 的官方 checkpoint 实测 `892.728 GB`。若按 checkpoint 静态 `128×128` scale 计，batch=1 权重访存为 `39.667 GB`（差 `176.0 MB`）。

```python
# 关键细项公式
Attn FP8 数据:  61 × (1536×7168 + 65536×1536 + 512×7168 + 16384×4096 + 7168×16384) = 18.293457 GB (+ 142.918 MB 1×128 SF)
Main Comp:      (30 × 2 × 1024×7168 + 31 × 2 × 512×7168) × 2 B + 8.618 MB ape + 0.062 MB norm = 1.344566 GB
Indexer (30L):  30 × (8192×1536 × (1 + 1/128) + 64×7168×2 + 2×256×7168×2 + 4×256×4 + 128×2) = 628.293 MB
HC (61L+head):  (61 × 2 × 24×28672 + 4×28672) × 4 B + 13.2 KB = 336.278 MB
Routed 单槽(1L):3 × (7168×3072) × 0.5 + (2×3072×224 + 7168×96) = 35.094528 MB → 61 层 = 2.140766 GB → top6 = 12.844597 GB
Shared 单槽(1L):3 × (7168×3072) × 1.0 + (2×3072×56  + 7168×24) = 66.576384 MB → 61 层 = 4.061159 GB
```

### 4.2 Batch 摊薄与 KV 访存对比

均匀路由下 `min(B × 6, 384)` 在 `B = 64` 时饱和全部 384 个路由专家；非路由权重 (`26.998 GB` = 共享 `4.061 GB` + 非专家 `22.937 GB`) 按 `1/B` 摊薄：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV 8K | KV 32K | KV 128K | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | -------- | -------- | -------- | ------------- | --------- |
| 1 | 6 | 12.845 GB | 26.998 GB | 0.028 GB | 0.044 GB | 0.108 GB | 99.7% | 39.950 GB |
| 8 | 48 | 12.845 GB | 3.375 GB | 0.028 GB | 0.044 GB | 0.108 GB | 99.3% | 16.327 GB |
| 32 | 192 | 12.845 GB | 0.844 GB | 0.028 GB | 0.044 GB | 0.108 GB | 99.2% | 13.796 GB |
| 64 | 384 | 12.845 GB | 0.422 GB | 0.028 GB | 0.044 GB | 0.108 GB | 99.2% | 13.374 GB |
| 128 | 384 | 6.422 GB | 0.211 GB | 0.028 GB | 0.044 GB | 0.108 GB | 98.4% | 6.741 GB |
| 256 | 384 | 3.211 GB | 0.105 GB | 0.028 GB | 0.044 GB | 0.108 GB | 96.8% | 3.424 GB |

### 4.3 Decoder 计算量 (FLOPs)

> **SM100 实际硬件吞吐口径**（相对 BF16 = 1.0）：`MXF4 = 0.25`，`FP8 / MXF8F6F4 (W4A8) = 0.5`，`BF16 = 1.0`，`TF32 (mHC) = 2.0`。
> **与论文口径差异**：论文按权重位宽把 W4A8 路由专家折算为 `0.25`（`-12.089 GFlops/token`），对应 128K 总量为 `61.347 GFlops`（本文实际硬件为 `73.436 GFlops`）。

**每 token 常量权重计算量**

| # | 模块 (执行序) | 激活参数 | 实际 MMA 精度 | GFlops/token |
| --- | ---------------------------------- | -------- | ------------------- | ------------ |
| 1 | Attn 投影 (wq_a/b + wkv + wo_a/b, 61 层) | 18.293 B | FP8 (0.5) | 18.293 |
| 2 | Main Compressor (30 CSA + 31 HCA) | 0.668 B | BF16 (1.0) | 1.336 |
| 3 | Indexer 权重 (wq_b FP8 + weights/comp BF16) | 0.501 B | FP8 (0.5) / BF16 (1) | 0.625 |
| 4 | Hyper-Connections (61 层 + head) | 0.084 B | TF32 (2.0) | 0.336 |
| 5 | MoE Router gate (61 层) | 0.168 B | BF16 (1.0) | 0.336 |
| 6a | MoE 路由专家 (61 层 × top6) | 24.178 B | `MXF8F6F4` (0.5) | 24.178 |
| 6b | MoE 共享专家 (61 层 × 1) | 4.030 B | FP8 (0.5) | 4.030 |
| 7 | lm_head | 0.927 B | BF16 (1.0) | 1.853 |
| | 合计 | 48.849 B | | **50.988** |

**每 token 总量（按序列长度）**

| 序列长度 | 常量 GEMM | CSA (Top1024) | SWA (w=128) | HCA (m=128 变量) | Idx 打分 (FP4 变量) | 总量 (SM100) | 论文 MoE=0.25 |
| -------- | --------- | ------------- | ----------- | ---------------- | ------------------- | ------------ | ------------- |
| 通式 | 50.988 G | 8.053 G | 2.047 G | seq×63,488 | seq×30,720 | 61.088 G + seq×94,208 | 48.999 G + seq×94,208 |
| 4K | 50.988 G | 8.053 G | 2.047 G | 0.260 G | 0.126 G | **61.473 G** | 49.384 G |
| 16K | 50.988 G | 8.053 G | 2.047 G | 1.040 G | 0.503 G | **62.631 G** | 50.542 G |
| 64K | 50.988 G | 8.053 G | 2.047 G | 4.161 G | 2.013 G | **67.262 G** | 55.173 G |
| 128K | 50.988 G | 8.053 G | 2.047 G | 8.321 G | 4.027 G | **73.436 G** | 61.347 G |
| 256K | 50.988 G | 8.053 G | 2.047 G | 16.643 G | 8.053 G | **85.784 G** | 73.695 G |
| 1024K | 50.988 G | 8.053 G | 2.047 G | 66.572 G | 32.212 G | **159.872 G** | 147.783 G |

```python
CSA Attn = 30 × 128 × 1024 × 512 × 2 × 2 × BF16(1)         = 8.053064 GFlops
SWA Attn = 61 × 128 ×  128 × 512 × 2 × 2 × BF16(1)         = 2.046820 GFlops
HCA Attn = 31 × 128 × (seq/128) × 512 × 2 × 2 × BF16(1)    = seq × 63,488 FLOPs
CSA Idx  = 30 ×  64 × (seq/4)   × 128 × 2 × MXF4(0.25)     = seq × 30,720 FLOPs  # [FP8 0.5 为 seq × 61,440]
```

## 五、Prefill 访存量和计算量

V4-Pro 无 YoCo Bounded Replay，全部 61 层跑全序列 `S`，`lm_head` 对齐推理部署仅算末尾 **1 个 token**；因果掩码下 HCA 与 Indexer 算下三角 `≈ S²/2`，CSA Top-1024 按精确因果平均 `avg_keys` 计算（4K `511.8`、16K `895.9`、64K `992.0`、128K `1,008.0`、256K `1,016.0`、1024K `1,022.0`）。

### 5.1 激活权重访存（按 S 摊薄）

`S ≥ 64` 全命中 384 路由专家（`384 × 2.140766 = 822.054 GB`）+ 其余权重 `26.998 GB` = **`849.052 GB/step`**：

| S | 权重/step | 权重/token | KV/token (BF16) | 权重占比 |
| ----- | ---------- | ---------- | --------------- | -------- |
| 4K | 849.052 GB | 0.2073 GB | 0.025 GB | 89.1% |
| 16K | 849.052 GB | 0.0518 GB | 0.042 GB | 55.3% |
| 64K | 849.052 GB | 0.0130 GB | 0.063 GB | 17.0% |
| 128K | 849.052 GB | 0.00648 GB | 0.089 GB | 6.8% |
| 256K | 849.052 GB | 0.00324 GB | 0.139 GB | 2.3% |
| 1024K | 849.052 GB | 0.00081 GB | 0.437 GB | 0.2% |

### 5.2 KV 访存（写 + 读，FlashMLA BF16 Prefill 实跑口径）

> FlashMLA / SGLang / vLLM 在 Prefill 阶段将 `584 B` 压缩缓存反量化为连续 **BF16 (`1024 B/token`)** 工作区供 CSA/HCA/SWA 读取。

| S | CSA 读 (BF16) | HCA 读 (BF16) | SWA 读 (BF16) | Idx 读 (FP4) | KV 写/准备 | 合计/token | 单步合计 |
| ----- | ------------- | ------------- | ------------- | ------------ | ---------- | ---------- | ---------- |
| 4K | 15.721 MB | 0.508 MB | 7.995 MB | 1.044 MB | 0.081 MB | **25.350 MB** | 0.104 TB |
| 16K | 27.523 MB | 2.032 MB | 7.995 MB | 4.178 MB | 0.080 MB | **41.808 MB** | 0.685 TB |
| 64K | 30.474 MB | 8.126 MB | 7.995 MB | 16.712 MB | 0.080 MB | **63.387 MB** | 4.154 TB |
| 128K | 30.966 MB | 16.253 MB | 7.995 MB | 33.423 MB | 0.080 MB | **88.717 MB** | **11.628 TB** |
| 256K | 31.211 MB | 32.506 MB | 7.995 MB | 66.847 MB | 0.080 MB | **138.639 MB** | 36.343 TB |
| 1024K | 31.396 MB | 130.023 MB | 7.995 MB | 267.387 MB | 0.080 MB | **436.881 MB** | 458.103 TB |

> 对照（按 `584 B` 存储位宽估算下界）：4K `14.901 MB/tok`、128K `64.953 MB/tok`（`8.514 TB/step`，BF16 实跑高 37%）、1024K `364.047 MB/tok`。

### 5.3 Prefill 计算量 (FLOPs)

```python
GEMM = 49.134 GFlops/token × S + 0.0019 TFlops (末尾 1 token lm_head)
CSA  = 30 × 128 × avg_keys × 512 × 4 × S
HCA  = 63,488 × S² / 2 = 31,744 × S²
SWA  = 2.046820 GFlops/token × S
Idx  = 30,720 × S² / 2 = 15,360 × S²  # MXF4 (0.25)
```

| S | 激活权重 GEMM | CSA QK/PV | HCA QK/PV | SWA QK/PV | Indexer (FP4) | 总量 (SM100) | 论文 MoE=0.25 |
| ----- | ------------- | --------- | --------- | --------- | ------------- | ------------ | ------------- |
| 4K | 201.256 T | 16.485 T | 0.533 T | 8.384 T | 0.258 T | **226.915 TFlops** | 177.398 TFlops |
| 16K | 805.019 T | 115.441 T | 8.521 T | 33.535 T | 4.123 T | **966.640 TFlops** | 768.573 TFlops |
| 64K | 3,220.072 T | 511.265 T | 136.339 T | 134.140 T | 65.971 T | **4,067.787 TFlops** | 3,275.521 TFlops |
| 128K | 6,440.142 T | 1,039.030 T | 545.358 T | 268.281 T | 263.883 T | **8,556.694 TFlops** | 6,972.160 TFlops |
| 256K | 12,880.282 T | 2,094.562 T | 2,181.431 T | 536.562 T | 1,055.531 T | **18,748.368 TFlops** | 15,579.300 TFlops |
| 1024K | 51,521.124 T | 8,427.749 T | 34,902.897 T | 2,146.247 T | 16,888.499 T | **113,886.515 TFlops** | 101,210.245 TFlops |

## 六、Kernel 实现

- **Attention (FlashMLA / vLLM / SGLang)**：统一吸收态 MQA（`Hq = 128`, `head_dim = 512`, `o_groups = 16`），Decode 读 `584 B` FP8 反量化为 BF16 tile，Prefill 读 BF16 `1024 B/tok` 共享工作区。
- **MoE & mHC (DeepGEMM)**：384 路由专家走 `deep_gemm_mega_moe` (`MXF8F6F4` W4A8，吞吐 0.5)，FP8 dense 权重在 SM100 经 `layout.hpp` 广播为 `1×128` packed UE8M0；mHC 4-stream 走 TF32 Tensor Core (`SM100_MMA_TF32_TS`, 2.0)。
- **Indexer (DeepGEMM MQA Logits)**：`use_fp4_indexer_cache: true` 时 Q/K 经 Hadamard 旋转后量化为 MXFP4 (`68 B/tok`)，走 `MXF4` (`UMMA_K=64`, 0.25)。

## 参考

- 官方模型与部署配方 https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813 ；本地 `models/DeepSeek-V4-Pro-0813-FP8/{config.json,README.md,inference/model.py,inference/kernel.py}`
- 模型卡片 https://sebastianraschka.com/llm-architecture-gallery/#card-deepseek-v4-pro
- 模型结构 https://github.com/CalvinXKY/InfraTech/blob/main/models/deepseek_v4/README.md
- 推理引擎实现 `vllm/vllm/models/deepseek_v4/{attention.py,compressor.py,quant_config.py}`、`sglang/python/sglang/srt/models/deepseek_v4.py`、`sglang/.../dsv4/sparse_prefill_utils.py`
- 同系列分析 `deepseek_v3_2.md`、`deepseek_v4_0_flash.md`、`deepseek_v4_1_flash.md`
