# DeepSeek-V4.1-Flash(552B-A16B)：CSA2 + CED w/ Top512

<!-- 优先级：DeepInfer (deepseek-ai/DeepInfer，DeepSeek 生产部署) > 官方 inference/ 参考实现 (model.py + kernel.py) > vLLM / SGLang 部署实现 -->

> 单位约定：容量 Bytes → KB → MB → GB 与计算量 FLOPs → GFLOPs → TFLOPs 均按 1000 换算。

> 部署精度以 DeepInfer（`deepseek-ai/DeepInfer` @ cdd32f0，DeepSeek 线上服务）为准，逐项见**第一节**；kernel 实现见第六节。

> 结构参数取自 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 的 `config.json`，权重 shape / dtype 由官方 checkpoint 的 `model.safetensors` header 实证；1017 与首发 0909 的 config、index 完全一致（96,085 个张量，`total_size` 510,286,023,000 B），只有权重值不同。

模型不含 MTP 共计 40 层：`2 SWA(w=128) + 18 CSA2(m=2)/SWA(w=128) + 20 CSA2(m=1)/SWA(w=128)`

> 注意：V4.1 与 V4 结构有差异，CSA(m=4)+HCA(m=128) 改为两级 CSA2(m=2)+CSA2(m=1)，且引入 CED 跨层复用

> CED 跨层复用：主 KV 仅 `kv_source_layers=[2,8,14,20]` 4 层存储（3 层 m=2 + 1 层 m=1），其余 CSA2 层复用最近源层缓存；Indexer K 仅 `index_source_layers=[2,8,14,20,24,28,32,36]` 8 层参与打分，其中 2/8/14/20 为 Full 层全量扫描，24/28/32/36 为 Reindex 层复用层 20 的 K 与 16384 候选池 (2048 块 x 8)

> 口径范围：主模型 40 层、文本输入；不含 3 层 MTP/DSpark 与 32 层 ViT (权重规模见 4.1 备注)，也不含 Engram 哈希表容量 (202.758 GB，仅每 token 查 2 x 24 行)。

## 一、部署精度（DeepInfer 口径）

本文的权重、激活、KV 缓存与计算量口径全部以 DeepInfer（`deepseek-ai/DeepInfer` @ cdd32f0，DeepSeek 线上服务）为准，checkpoint 为 `deepseek-ai/DeepSeek-V4.1-Flash-1017`。要点：路由专家 **MXFP4 权重 × MXFP8 激活 (W4A8)**（SM100 `MXF8F6F4` MMA，硬件吞吐等价 FP8 = 0.5× BF16）；dense 线性层 **MXFP8 W8A8**（checkpoint 存 FP8 E4M3 + 32×32 UE8M0 块 scale，加载时广播为 **1×32 UE8M0** 参与 SM100 `recipe=(1, 1, 32)` 运行时访存，激活 FP8 E4M3 + 1×32 UE8M0 动态 scale）；压缩主 KV **NVFP4 288 B/token**、SWA 窗口 KV **MXFP8 528 B/token**、Indexer K **MXFP4 68 B/token**；Attention QK/PV **BF16**（decode 读量化缓存反量化，prefill 直接读写 BF16 1024 B/token）。kernel 层面的实现见第六节。

### 1.1 精度总表

| 组件 | 权重 | 激活 | 计算 | 依据 |
| ---- | ---- | ---- | ---- | ---- |
| 路由专家 w1/w2/w3 (40 层 × 384, top6) | MXFP4 E2M1 + 1×32 UE8M0 (int8 packed) | MXFP8 (FP8 E4M3, 1×32 UE8M0) | FP8×FP4 (`MXF8F6F4`, 吞吐同 FP8) | `v4_modules/mlp.py:184-192` (`mma_type = "fp8xfp4"`)；DeepGEMM `sm100_fp8_fp4_mega_moe_inference.hpp:51` (`MmaKind::MXFP8FP4`)、`sm100_fp8_fp4_mega_moe_inference.cuh:157,962` (`UMMA_K=32`) |
| 共享专家 (每层 1 份) | MXFP8 (ckpt 32×32 → 运行时 1×32 UE8M0) | MXFP8 | FP8×FP8 | 融合进 MegaMoE (`shared_l1_acts_sf`)；DeepGEMM `mega_moe_inference.hpp:239-243` (`kGranMN=1, kGranK=32`) |
| attn wq_a / wq_b / wkv / wo_a / wo_b、indexer.wq_b | MXFP8 (ckpt 32×32 → 运行时 1×32 UE8M0) | MXFP8 1×32 UE8M0 | FP8×FP8 | `layers/linear.py:66-76, 155` (`transform_sf_into_required_layout`, `recipe=(1, 1, 32)`)；`v4_modules/attn.py:135` (`wv_sf.repeat_interleave(32)`)；`v41f_projections.py:92-151` |
| Attention QK / PV | Q BF16；decode 读 FP8 (528 B) / FP4 (288 B)，prefill 读 BF16 (1024 B) | — | BF16×BF16→FP32 | FlashMLA `sm100/decode/sparse/head64/config.h`、`sm100/prefill/sparse/fwd/head64/config.h` (`SM100_MMA_F16BF16_*<bf16, bf16, float>`)；`v4_modules/attn.py:869-931` |
| Indexer 打分 q_idx / k_idx | k_idx MXFP4 (68 B/token) | q_idx FP4 | FP4×FP4 (`MXF4`, 吞吐 4× BF16) | `v4_modules/index_attn.py:85-87, 161-175`；DeepGEMM `sm100_mqa_logits.hpp` (`qk_dtype == kPackedFP4`, `UMMA_K=64`) |
| compressor wkv / wgate | BF16 | BF16 | BF16×BF16→FP32 (m=2) / BF16 (m=1) | `v4_modules/mla_attn.py:72-97`、`layers/linear.py:114-137` (`bf16_gemm_nt`)；仅 m=2 后续 softmax 池化在 FP32 下执行 (`v4_modules/compress.py:94-99`) |
| indexer wk / weights_proj | BF16 | BF16 | BF16 | `v4_modules/index_attn.py:85` |
| MoE Router gate | BF16 | FP32 logits | BF16 | `v4_modules/mlp.py:232-237` (`use_fp32_output=True`) |
| Hyper-Connections hc_attn_fn / hc_ffn_fn | FP32 | FP32 | TF32 Tensor Core (吞吐 0.5× BF16) | `v4_modules/hc.py:78-95`、`mhc_ops.py:92-104`；融合为 `deep_gemm.mega_mhc`，kernel `sm100_mega_mhc_inference.cuh:213` (`SM100_MMA_TF32_TS`) |
| Engram 哈希表 | FP8 E4M3 + UE8M0/32 | 直接输出 `(FP8, packed UE8M0 SF)` 喂给 wkv | — | `v4_modules/engram.py:249-253` (`EngramBuffer.fetch(..., use_tma_aligned_col_major_sf=True)`，不反量化到 BF16) |
| Engram wkv | MXFP8 (ckpt 32×32 → 运行时 1×32 UE8M0) | MXFP8 | FP8×FP8 | `v4_modules/engram.py:130` (`ReplicatedLinear`, `recipe=(1, 1, 32)`)；T-HEAD 版改回 BF16 |
| embed / lm_head | BF16 | BF16 | BF16 | 官方 checkpoint |

### 1.2 MTP / DSpark 草稿部署

checkpoint 自带 3 层 DSpark 草稿（HF 命名空间 `mtp.0`–`mtp.2`，DeepInfer 内部叫 DFlash），第二到五节的口径不含它。DeepInfer 公布的部署信息如下。

**结构与权重**（`model_executor/models/mtp/dflash.py`、`v4_modules/builder.py:95-129`、`hugging_face/config.py:181-194`）

| 项 | 值 |
| ---- | ---- |
| 草稿层 | 3 层 (layer id 40–42)，每层是完整 block：SWA attention (`compress_ratio = 0`) + MoE + HC |
| 草稿 MoE | `dflash_cfg.moe`：128 路由专家、top-3、1 共享专家（主干是 384 / top-6） |
| 草稿输入 | 层 0 的 `main_proj` (15360 → 5120) 读主干层 37 / 38 / 39 的 attention 输入；首 token 用 `dspark_noise_token_id` 占位 |
| 草稿头 | 末层带 Markov bias head（`markov_w1` 129280×256 嵌入 + `markov_w2` 256→129280，FP32 logits）和 Confidence head（5376 → 1，BF16） |
| 权重规模 | 约 7.93 GB：路由专家 7.219 GB (MXFP4) + attention 0.380 GB + 共享专家 0.106 GB + main_proj 0.079 GB + Markov head 0.132 GB + 其余 |
| 精度 | 与主干同一套量化配置：专家 MXFP4、dense MXFP8；草稿 SWA KV 同样是 528 B MXFP8 (`v4_modules/attn.py:1053`) |
| KV | 每层 1 个 SWA state slot（window 128 + 回滚 16），与主干共用布局 (`dflash.py:152-153`)；`main_kv_proj` 把 3 层 Wkv.A 合并，main / draft 两份布局都保留 |

**运行方式**（`README.md:24`、`environ.py:129-140`、`worker/cache_engine.py:90-93`）

- `DEEPINFER_USE_NEXTN_DECODE`：投机宽度，默认 5，上限 `dspark_block_size = 5`，设 0 关闭。
- `DEEPINFER_ENABLE_MTP_VARLEN=1`：动态变长验证（生产开启）。Confidence head 预测每个 draft token 的接受率，调度时按期望接受率排序，只验证使有效吞吐最大的前缀子集。
- `DEEPINFER_MTP_DP_SYNC_ALGORITHM`：`auto` / `disable` / `simple` / `complex`，控制 MTP 的 DP 同步。
- SWA state slot 为回滚预留 `max(DEEPINFER_MAX_BACKTRACKING_TOKENS, 3 x nextn + 1)` = 16 token/层。
- PD 分离时 prefill 引擎只加载草稿的 main-cache 路径参数（`prefill_only`），草稿只在 decode 引擎跑。

**官方公布的数据**（`doc/inference_deployment_qa.md:293-320`，Open-PerfectBlend 数据集，EP64/DP64）

| 并发 (seqs/rank) | fixed-5 验证长度 | 动态验证长度 | fixed-5 接受长度 | 动态接受长度 | fixed-5 吞吐 (tok/s/rank) | 动态吞吐 (tok/s/rank) | 增益 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 5 | 4.44 | 3.32 | 3.24 | 4891 | 4816 | −1.5% |
| 32 | 5 | 3.65 | 3.25 | 3.17 | 8964 | 9111 | +1.6% |
| 48 | 5 | 3.94 | 3.3 | 3.26 | 12032 | 12467 | +3.6% |
| 60 | 5 | 3.58 | 3.3 | 3.21 | 13730 | 14466 | +5.4% |
| 72 | 5 | 3.24 | 3.29 | 3.12 | 14962 | 15961 | +6.7% |
| 96 | 5 | 3.24 | 3.3 | 3.15 | 16817 | 18660 | +11.0% |

> 动态变长验证把每步验证的 draft token 数减少约 30% (5.00 → 3.2–4.4)，平均接受长度基本不变 (3.29 vs 3.20)；在生产工作点 (~60 并发/rank) 吞吐 +4–7%。官方另有更新的内部草稿模型，称性能差异很小。
> 离线 benchmark 用固定宽度（`DEEPINFER_ENABLE_MTP_VARLEN=0`）、nextn=3、逐 token 接受率 75% → τ=3.25 画 Pareto；吞吐按满接受口径 `avg_SPS × decode_num_requests × (1 + nextn) / cp` 计。
> 开启 DSpark 后，每个 decode step 主模型要验证 `1 + 验证长度` 个 token，step 数除以接受长度 (~3.2–3.3)。第四、五节的计算量是主模型单 step 口径，未含草稿本身和验证放大。

**开启 DSpark 后的显存、KV 与等效每接受 token 变化（@128K，按 `÷ AL` 摊薄）**

- **静态显存与 KV 增量**：SM100 运行时 `1×32` scale 下静态额外权重 **`7.950 GB`**（checkpoint `32×32` 为 `7.93 GB`：3 层裁剪 `128E top-3` 路由 `7.219 GB` + 3 层 Attn `391.7 MB` + Markov `132.4 MB` + Shared `109.5 MB` + `main_proj 81.1 MB` + HC/Gate `15.7 MB`）；**Global KV 增量为 `0 B`（0%）**，仅增 3 层 Local SWA **`+202.752 KB`**（`w=128`；144 槽为 `+228.096 KB`）。
- **Prefill 影响**：经 YoCo 截断后，`prefill_only` 仅对尾部 128 token 跑 `update_main_cache`（`0.0865 G/tok × 128 = 0.011 TFlops`，占 1280 T 总算力 **`0.0009%`**）。
- **Decode 单步草稿与等效变化**（草稿单 token 算力 `2.263 GFlops`，仅读 `203 KB` SWA，共享 `lm_head` 每轮仅批量读 1 次；`AL` 取自上表 `conc=60` 实测）：

| 投机模式（128K 序列） | 草稿 `K` / 验证 `q_ver` / 接受 `AL` | B=1 等效权重/tok | B=64 等效权重/tok | 等效 KV 访存/tok | 等效算力/tok |
| --------------------- | ----------------------------------- | ---------------- | ----------------- | ---------------- | ------------ |
| **关闭 DSpark（本文主表基线）** | 0 / 1 / 1.00 | 13.242 GB | 4.649 GB | 35.05 MB | 21.04 G |
| **Fixed-5（固定验证 5 草稿）** | 5 / 6.00 / **3.30**（实测） | **11.791 GB (-11.0%)** | **1.454 GB (-68.7%)** | **10.68–19.17 MB (-69.5%~-45.3%)** | 41.83 G (+98.9%) |
| **Dynamic Varlen（动态变长）** | 5 / **4.58** / **3.21**（实测） | **10.716 GB (-19.1%)** | **1.494 GB (-67.9%)** | **10.98–17.23 MB (-68.7%~-50.8%)** | **33.66 G (+60.0%)** |

> 对比可见动态变长验证（Confidence Head 驱动）的价值：在保持大并发权重与 KV 带宽同降 **~68%** 的同时，将验证期多余算力开销从 `+98.9%` 压低至 **`+60.0%`**（算力再省 20%）。

### 1.3 与其他引擎的精度差异

| | DeepInfer (本文) | vLLM | SGLang | T-HEAD (ModelScope) |
| ---- | ---------------- | ---- | ------ | -------------------- |
| 路由专家 | MXFP4 × MXFP8 (W4A8) | 同 | 同 | 同 |
| dense 线性层 | MXFP8 W8A8 | 同 | 同 | FP8 per-channel W8A8 |
| wo_a | MXFP8 (融合 kernel 的 FP8 输出) | MXFP8 分组 bmm | BF16，除非 `flashmla_mega` | FP8 per-channel |
| 压缩主 KV | 288 B NVFP4 | 288 B (mega attention 默认) | 584 B V4 record 默认，`flashmla_mega` / `SGLANG_DSV4_KV_LAYOUT=v41` 才 288 B | 取决于引擎 |
| SWA 窗口 KV | 528 B MXFP8 | 528 B | 584 B 默认 / 528 B (mega) | 取决于引擎 |
| Indexer K | 68 B MXFP4 | 132 B FP8 (auto)，配方显式开 68 B | 68 B 强制 | 取决于引擎 |
| Engram 表 / wkv | 表 FP8，GPU 上可放 host；wkv MXFP8 | `cpu_offload` 默认 true (pinned host + UVA) | 默认在 GPU，`--engram-config '{"placement":"cpu"}'` | 表 FP8；wkv BF16 |
| W4A4 开关 | 无 (GPU 固定 `fp8xfp4`) | `--moe-backend cutlass` | `--moe-a2a-backend megamoe --enable-w4a4-mxfp4-megamoe` | 权重即 W4A4 |
| 投机解码 | DSpark-5 + 动态变长验证 (接受长度 ~3.2–3.3) | DSpark-5，probabilistic draft + block rejection (golden AL 3.51) | DSPARK block 5 | 取决于引擎 |

三种口径的总量对比（均按统一 SM100 实际硬件吞吐、运行时 scale 布局、Prefill 末尾 1 token `lm_head` 统计）：

| 口径 | 权重访存/token (batch=1) | Decoder 计算量 @128K | Prefill 计算量 @128K | Global KV |
| ---- | ------------------------ | --------------------- | --------------------- | --------- |
| **DeepInfer (W4A8, 本文)** | 13.242 GB | 21.035 GFlops | 1280.153 TFlops | 890 B/token |
| 全 FP8 (per-channel, KV FP8) | 17.343 GB | 22.155 GFlops | 1347.825 TFlops | 1650 B/token |
| 全 MXFP4 (W4A4, KV FP4) | 10.286 GB | 13.842 GFlops | 829.216 TFlops | 890 B/token |

> 全 FP8 与全 MXFP4 两行的 Engram wkv 按 BF16 计（T-HEAD 口径）；DeepInfer 口径按官方 checkpoint 的 MXFP8（运行时 1×32 scale）计。
> 对比可见 W4A8 的本质特征：相对全 FP8，DeepInfer 权重访存降 23.6%（`17.343 → 13.242 GB`）、Global KV 降 46.1%（`1650 → 890 B`），但计算量仅降 5.1%（`22.155 → 21.035 GFlops`，仅来自 Indexer FP4 和 Engram wkv FP8），因为 W4A8 在 SM100 上走 `MXF8F6F4`（同 FP8 吞吐 0.5）；若开启 W4A4（`MXF4` 0.25）或按论文权重位宽折算，路由专家算力减半，DeepInfer 对应 Decode @128K 降至 `16.788 GFlops`、Prefill @128K 降至 `1001.568 TFlops`。相对全 MXFP4，DeepInfer 权重多 `2.956 GB`（dense 多 `3.261 GB`、Engram wkv 少 `0.305 GB`）。

## 二、KV 缓存容量 (Bytes)

Attention 部分的缓存容量包含 Main KV 和 Indexer K (Global KV，随序列长度线性增加)，以及 SWA 窗口 KV (Local KV，固定 128 与序列长度无关)。

| 序列长度 | 常量 SWA 窗口 (FP8) | 变量 Main KV (FP4) | 变量 Idx K (FP4) | 总量 |
| ---------------- | ------------------ | ---------------------- | -------------------- | ----------- |
| 每 token | 2.703 MB | seq×720 B | seq×170 B | 2.703 MB + seq×890 B |
| KV序列 8K | 2.703 MB | 5.898 MB | 1.393 MB | 9.994 MB |
| KV序列 32K | 2.703 MB | 23.593 MB | 5.571 MB | 31.867 MB |
| KV序列 128K | 2.703 MB | 94.372 MB | 22.282 MB | 119.357 MB |

### 2.1 Main KV 缓存 (CSA2/SWA)

压缩 Main KV 缓存 `[b, seq, kv_lora(512)]` NVFP4 (QAT 后训练量化) = 256B FP4 + 32B scale = 288B/token

> DeepInfer：`V41_FP4_FORMAT`（e2m1，512 元素，每 16 个元素 1 个 E4M3 scale）= 288 B/token；`use_fp4_sparse_kv` 默认 `true`（`deepinfer/hugging_face/config.py:307`、`model_executor/model_metadata_utils.py:37-39`）

> 精度说明 (论文 §2.4.4)：512 维 FP4 E2M1 + 每 16 通道 1 个 FP8 E4M3 scale（NVFP4 省略二级全局 scale）= `512 x 0.5 + 32 x 1 = 288 Bytes`；post-RoPE 量化，NoPE/RoPE 同格式；对应官方 kernel `fp4_act_quant(latent, 16, scale_dtype=torch.float8_e4m3fn)`

> SWA 窗口 KV 对量化敏感，论文与官方 kernel 均保留 FP8：全 512 维（含 RoPE）FP8 E4M3 + 16 个 UE8M0 scale（每 32 维）= `512 + 16 = 528 Bytes`；DeepInfer `V41_FORMAT`，`cache_engine.py:156-157` 注释 "Each V41 token stores [512B FP8 data | 16B UE8M0 scale]"

> 其他引擎：vLLM mega attention（SM100 默认）同样是压缩 288 B + SWA 528 B；SGLang 默认用 V4 record 584 B（448 FP8 NoPE + 64 BF16 RoPE + 8 UE8M0），要 `--dsv4-attn-backend flashmla_mega` 或 `SGLANG_DSV4_KV_LAYOUT=v41` 才切到 288 / 528

### 2.2 Indexer K 缓存 (CSA2 源层)

Indexer K 缓存 `[b, seq, 1, idx_dim(128)]` MXFP4 = `64 packed values + 4 UE8M0 scales = 68 Bytes`，128 通道每 32 通道 1 个 UE8M0 scale

> DeepInfer：`FP4_INDEX_KV_FORMAT`（e2m1，每 32 个 1 个 UE8M0），`cache_engine.py:76-84`；Indexer 的 Q/K 均为 FP4（`index_attn.py:85-87` "Indexer Q/K always use FP4 (E2M1 + UE8M0 scale); weights and psum use BF16"）

> 备注 (vLLM 部署)：`indexer_kv_dtype` 默认 `auto` → FP8 132 B，`mxfp4` 需 sm_10x 且只能通过 `--attention-config` 设；vLLM / SGLang 的 Blackwell 配方都显式开 mxfp4

### 2.3 整模型 Global KV Cache Per Token（CED 源层 Main KV + Indexer K）

> 注意：DeepSeek 论文中将 SWA 的 128 token 的 KV 设定为 Local KV Cache，因此 2.3 不包含 SWA

```shell
# 1) 编码器 CSA2 Main KV (3 源层, m=2)
3 Layers × 288B/token ÷ 2 compress = 432 Bytes/token

# 2) 解码器 CSA2 Main KV (1 源层, m=1)
1 Layer × 288B/token ÷ 1 compress = 288 Bytes/token

# 3) 编码器 Indexer K (3 源层, m=2)
3 Layers × 68B/token ÷ 2 compress = 102 Bytes/token

# 4) 解码器 Indexer K (1 源层, m=1)
1 Layer × 68B/token ÷ 1 compress = 68 Bytes/token

# 合计
432 + 288 + 102 + 68 = 890 Bytes/token
```

### 2.4 整模型 Local KV Cache (SWA window = 128)

固定窗口 128 与序列长度无关

```shell
# SWA Window KV (FP8)
40 Layers x 128 window x 528B/token = 2.70336 MB
```

> DeepInfer 的 state slot 会为投机解码回滚多留 `3 x nextn + 1` 个 token（DSpark-5 时为 16），即每层 `128 + 16 = 144` token x 528 B = 76.032 KB，40 层合计 3.041 MB（`worker/cache_engine.py:90-93`、`environ.py:232-235`）；开启 YoCo 截断时只持久化前 20 层的 SWA，后 20 层靠 prefill 重算。

> 注意 (论文 §3.2，已部署)：SWA KV 不写入持久化缓存，仅存于 host DRAM 内存池（约 10% DRAM，分钟级 TTL），Global KV 才持久化（≥72 小时）；Encoder SWA 缺失时 Bounded Replay 仅重放尾部 n_win=128 token 重建 SWA（复用 Global KV 不重算）；Decoder SWA 从不缓存，每次 prefill 对尾部 128 token 做 bounded forward 重新生成（见第五节）；持久化 KV 因此降至 V4 的 1/8（去 SWA ≈ 减半 × Global 压至 1/4）。

## 三、KV 访存量 (Bytes)

Decoder 每步 (seq_q=1) 的 KV 访存：Main KV 只读 Top512 (常量)，Indexer K 的 Full 层全量扫描 (变量) + Reindex 层扫候选池 `min(seq, 16384)`（seq ≥ 16K 后饱和为常量 4.456 MB），SWA 窗口固定 128 (常量)。

| 序列长度 | 常量 Main KV (Top512) | 常量 SWA 窗口 | Idx K (Reindex 4 层, 封顶 16K) | 变量 Idx K (Full 4 层) | 总量 |
| ---------------- | ---------------------- | ------------- | ------------------------------ | --------------------- | ----------- |
| 每 token (seq≥16K) | 5.603 MB | 2.703 MB | 4.456 MB (短序列按 seq×272 B) | seq×170 B | 12.763 MB + seq×170 B |
| KV序列 8K | 5.603 MB | 2.703 MB | 2.228 MB | 1.393 MB | 11.928 MB |
| KV序列 32K | 5.603 MB | 2.703 MB | 4.456 MB | 5.571 MB | 18.334 MB |
| KV序列 128K | 5.603 MB | 2.703 MB | 4.456 MB | 22.282 MB | 35.045 MB |

```python
############ 常量 / 封顶部分 #############
# CSA2 Main KV: 38 个 CSA2 层各读 Top512 条压缩 KV (CED 共享缓存，但每层各自取 top-k)
CSA2 Main KV = 38 Layers x Top(512) x 288B/token = 5.603328 MB  # 压缩后的 Top512，不需要除压缩比
# SWA Local KV: 40 层各自的 128 窗口
SWA Local KV = 40 Layers x 128 window x 528B/token = 2.703360 MB
# Reindex 层: 4 层扫候选池 min(seq, 16384) (2048 块 x 8)，seq >= 16K 后封顶 4.456448 MB
Idx K Reindex = 4 Layers x min(seq, 16384) x 68B/token
8K   = 4 x 8,192  x 68 Bytes = 2.228224 MB
32K+ = 4 x 16,384 x 68 Bytes = 4.456448 MB

############ 变量部分：Indexer K 全量 Seq 扫描 #############
# Encoder Full (3 层, m=2): 打分在压缩后的 KV 段上进行
Idx K Enc Full = 3 Layers x seq / 2 compress x 68B/token = seq x 102 B
# Decoder Full (层 20, m=1): 不压缩，全量扫描
Idx K Dec Full = 1 Layer x seq x 68B/token = seq x 68 B
# 合计 = seq x 170 B
8K = 8,192 x 170 Bytes = 1.392640 MB
32K = 32,768 x 170 Bytes = 5.570560 MB
128K = 131,072 x 170 Bytes = 22.282240 MB

############ 总量 #############
8K = 5,603,328 + 2,703,360 + 2,228,224 + 1,392,640 Bytes = 11.927552 MB
32K = 12,763,136 + 5,570,560 Bytes = 18.333696 MB
128K = 12,763,136 + 22,282,240 Bytes = 35.045376 MB
```

## 四、Decoder 访存量和计算量

V4.1 的 Attention 天然是 **吸收形态**：`wq_b` 直接把 q 投到 `head_dim=512` (448 NoPE + 64 RoPE)，KV 是单份 512 维 latent (`wkv`)，输出经 `wo_a` (8 组分组 LoRA) + `wo_b` 回到 hidden；decode 与 prefill 走同一条路径 (官方 `model.py` 只有一个 `Attention.forward`)，没有 V3.2 的 kv_b_proj 展开。

### 4.1 激活权重访存分解

> **运行时 vs Checkpoint Scale 说明**：官方 checkpoint 中 MXFP8 dense 权重（`attn`、`indexer.wq_b`、`共享专家`、`engram.wkv`）以 **32×32** 块粒度存 UE8M0 scale（合计仅 `6.676 MB`）；但 SM100 `tcgen05` MXFP8 MMA (`recipe=(1, 1, 32)`) 要求按行提供 **1×32** UE8M0 scale（每行每 32 个 K 元素 1 Byte，4 字节打包为 `int32`）。DeepInfer 加载时通过 `deep_gemm.transform_sf_into_required_layout`（`DeepGEMM/csrc/apis/layout.hpp:44-50`、`layers/linear.py:66-76`、`v4_modules/attn.py:135`）沿 N 维广播 32 倍，实际运行时 scale 访存合计 **`213.647 MB`**（比 checkpoint 静态值多 **`206.971 MB`**）。本表按 DeepInfer **实际运行时访存**统计。

| #   | 模块 (执行序) | 激活参数 | 精度 (DeepInfer 运行时) | 权重访存/token (batch=1) |
| --- | ------------- | -------- | ----------------------- | ------------------------ |
| 1   | Embedding (只读 1 行) | — | BF16 | 10.240 KB |
| 2   | Input/Post RMSNorm (+final) | 0.0004 B | BF16 | 829.440 KB |
| 3a  | attn wq_a (40 层) | 0.262 B | MXFP8 | 262.144 MB |
| 3b  | attn wq_b (40 层) | 1.678 B | MXFP8 | 1.6777 GB |
| 3c  | attn wkv (40 层) | 0.105 B | MXFP8 | 104.858 MB |
| 3d  | attn wo_a (40 层) | 1.342 B | MXFP8 | 1.3422 GB |
| 3e  | attn wo_b (40 层) | 1.678 B | MXFP8 | 1.6777 GB |
| 3f  | attn MXFP8 1×32 UE8M0 scale (40 层) | — | UE8M0 (运行时 1×32) | 158.269 MB |
| 3g  | attn q_norm/kv_norm (40 层) | 0.0001 B | BF16 | 143.360 KB |
| 3h  | attn_sink (40 层) | — | FP32 | 10.240 KB |
| 3   | **Attn 小计 (40 层)** | 5.065 B | | **5.2230 GB** |
| 4a  | compressor.wkv (4 源层) | 0.010 B | BF16 | 20.972 MB |
| 4b  | compressor.wgate (3 源层 m=2) | 0.0079 B | BF16 | 15.729 MB |
| 4c  | compressor.norm (4 源层) | — | BF16 | 4.096 KB |
| 4   | **Compressor 小计 (4 源层)** | 0.018 B | | **36.704 MB** |
| 5a  | indexer.wq_b (8 层) | 0.042 B | MXFP8 | 41.943 MB |
| 5b  | indexer.wq_b MXFP8 1×32 UE8M0 scale (8 层) | — | UE8M0 (运行时 1×32) | 1.311 MB |
| 5c  | indexer.weights_proj (8 层) | 0.0013 B | BF16 | 2.621 MB |
| 5d  | indexer.wk (4 层) | 0.0003 B | BF16 | 524.288 KB |
| 5e  | indexer.k_norm (4 层) | — | BF16 | 1.024 KB |
| 5   | **Indexer 小计 (8 层)** | 0.044 B | | **46.401 MB** |
| 6a  | Hyper-Connections hc_attn_fn/hc_ffn_fn (40 层) | 0.039 B | FP32 | 157.286 MB |
| 6b  | hc base/scale (40 层) | — | FP32 | 8.640 KB |
| 6   | **HC 小计 (40 层)** | 0.039 B | | **157.295 MB** |
| 7   | MoE Router gate (40 层) | 0.079 B | BF16 (+FP32 bias) | 157.409 MB |
| 8   | MoE 路由专家 (40 层 x top6) | 8.493 B | MXFP4 (+1×32 UE8M0) | 4.5122 GB |
| 9   | MoE 共享专家 (40 层 x 1) | 1.416 B | MXFP8 (+运行时 1×32 UE8M0) | 1.4598 GB |
| 10a | Engram embed 查表 (2 层 x 24 行) | — | MXFP8 | 12.672 KB |
| 10b | Engram wkv (2 层) | 0.315 B | MXFP8 (+运行时 1×32 UE8M0) | 324.403 MB |
| 10c | Engram q_weight/k_weight (2 层) | 0.0001 B | BF16 | 163.840 KB |
| 10  | **Engram 小计 (2 层)** | 0.315 B | | **324.580 MB** |
| 11  | lm_head | 0.662 B | BF16 | 1.3238 GB |
|     | 合计 | 16.130 B | | **≈ 13.242 GB** |

```python
############ 1) Embedding: checkpoint BF16 #############
# 每 token 只读 1 行 BF16
Embedding = 5120 x 2 = 10.240 KB

############ 2) Input/Post-Attention RMSNorm + final norm #############
40 Layers x (5120 + 5120) x 2 + 5120 (final) x 2 = 0.829 MB

############ 3) Attention 投影 (40 层) MXFP8: FP8 E4M3 + 运行时 1x32 UE8M0 scale #############
# 注：各投影 K 维度 (5120 / 1280 / 4096 / 8192) 均为 128 整数倍，int32 打包无额外 padding；
# 下方 scale 按 SM100 运行时 1x32 计，checkpoint 静态 32x32 合计为 4.946 MB (相差 32 倍)
# 3a) wq_a: [1280, 5120]
40 Layers x (1280 x 5120) x 1 = 0.2621 GB
40 Layers x 1280 x (5120/32) x 1 = 8.192 MB    # 运行时 1x32 scale (ckpt 32x32 为 0.256 MB)
# 3b) wq_b: [32768, 1280] = n_heads(64) x head_dim(512)
40 Layers x (32768 x 1280) x 1 = 1.6777 GB
40 Layers x 32768 x (1280/32) x 1 = 52.429 MB  # 运行时 1x32 scale (ckpt 32x32 为 1.638 MB)
# 3c) wkv: [512, 5120] (448 NoPE + 64 RoPE 合并为一条 latent)
40 Layers x (512 x 5120) x 1 = 0.1049 GB
40 Layers x 512 x (5120/32) x 1 = 3.277 MB     # 运行时 1x32 scale (ckpt 32x32 为 0.102 MB)
# 3d) wo_a: [8192, 4096] 分组 LoRA (o_groups=8, o_lora_rank=1024, 每组只吃自己的 8 个 head)
40 Layers x (8192 x 4096) x 1 = 1.3422 GB
40 Layers x 8192 x (4096/32) x 1 = 41.943 MB   # 运行时 1x32 scale (ckpt 32x32 为 1.311 MB)
# 3e) wo_b: [5120, 8192]
40 Layers x (5120 x 8192) x 1 = 1.6777 GB
40 Layers x 5120 x (8192/32) x 1 = 52.429 MB   # 运行时 1x32 scale (ckpt 32x32 为 1.638 MB)
# 3f) attn 1x32 scale 合计 = 158.269 MB
# 3g) q_norm + kv_norm (BF16)
40 x (1280 + 512) x 2 = 0.143 MB
# 3h) attn_sink (FP32)
40 x 64 x 4 = 10.240 KB
# 小计
0.262144 + 1.677722 + 0.104858 + 1.342177 + 1.677722 + 0.158269 + 0.000143 + 0.000010 = 5.223045 GB

############ 4) Compressor (kv_source_layers = [2, 8, 14, 20]) #############
# wkv [512, 5120]: DeepInfer 用 bf16_gemm_nt (BF16 权重/输入，m=2 的 3 层输出 FP32 供 softmax 池化)
4 Layers x (512 x 5120) x 2 = 20.972 MB
# wgate [512, 5120]: 仅 m=2 的 3 层 (层 20 的 ratio=1 没有 gate)
3 Layers x (512 x 5120) x 2 = 15.729 MB
# 小计
20.972 + 15.729 + 4.096 KB = 36.704 MB

############ 5) Indexer (index_source_layers = [2, 8, 14, 20, 24, 28, 32, 36]) #############
# wq_b [4096, 1280] = idx_head(32) x idx_dim(128) MXFP8
8 Layers x (4096 x 1280) x 1 = 41.943 MB
8 Layers x 4096 x (1280/32) x 1 = 1.311 MB     # 运行时 1x32 scale (ckpt 32x32 为 40.960 KB)
# weights_proj [32, 5120]: 对 top-k 离散选择敏感的 gate 类投影，精度保留 BF16
8 Layers x (32 x 5120) x 2 = 2.621 MB
# wk [128, 512]: 仅 4 个 kv_source 层 (其余 indexer 复用源层的 index K)
4 Layers x (128 x 512) x 2 = 0.524 MB
# 小计
41.943 + 1.311 + 2.621 + 0.524 + 1.024 KB = 46.401 MB

############ 6) Hyper-Connections (40 层) #############
# hc_attn_fn / hc_ffn_fn: [mix_hc(24), hc_mult(4) x 5120]，attn 与 ffn 各一次，权重保持 FP32
40 Layers x 2 x (24 x 20480) x 4 = 157.286 MB
40 Layers x 2 x (24 + 3) x 4 = 8.640 KB # base [24] + scale [3]

############ 7) MoE Router gate (40 层) #############
# Gate weight BF16 + e_score_correction_bias / bias_vl (FP32)
40 Layers x (384 x 5120 x 2 + 2 x 384 x 4) = 157.409 MB

############ 8) MoE 路由专家 (40 层: 每 token top6 / 384) MXFP4 #############
# 单槽专家 = w1/w2/w3 三个 [2304, 5120] / [5120, 2304] MXFP4 + 1x32 UE8M0 scale [2304, 160] / [5120, 72]
单槽 = 3 x (5120 x 2304) x 0.5 + (2 x 2304 x 160 + 5120 x 72) x 1 = 18.800640 MB
40 Layers x top6 x 单槽 = 4.5122 GB

############ 9) MoE 共享专家 (40 层: 每层 1 份) MXFP8 #############
# 单槽 (FP8 + 运行时 1x32 UE8M0 scale) = 35.389440 + 1.105920 = 36.495360 MB (ckpt 32x32 scale 单槽为 35.424000 MB)
单槽 = 3 x (5120 x 2304) x 1 + (2 x 2304 x 160 + 5120 x 72) x 1 = 36.495360 MB
40 Layers x 1 x 单槽 = 1.4598 GB  # 其中 1x32 scale 为 44.237 MB (ckpt 32x32 为 1.382 MB)

############ 10) Engram (engram_layer_ids = [1, 14]) #############
# embed: n-gram 哈希表 [384006168, 256] / [384016682, 256] MXFP8 (FP8 + 每 32 维 1 个 UE8M0 scale)
# 每 token 查 (max_ngram_size(4) - 1) x n_heads(8) = 24 行，2 层共 48 行
48 rows x (256 + 8) Bytes = 12.672 KB
# wkv [25600, 6144] = dim x (hc_mult + 1) x (24 x 256): FP8 + 运行时 1x32 UE8M0 scale (ckpt 32x32 scale 为 307.2 KB)
2 Layers x ((25600 x 6144) x 1 + 25600 x (6144/32) x 1) = 324.403 MB
# q_weight / k_weight [4, 5120] BF16 (DeepInfer 初始化时由 tile_kernels.engram.fused_weight 预融合为单个 weight_fused)
2 Layers x 2 x (4 x 5120) x 2 = 163.840 KB

############ 11) lm_head #############
# BF16 (checkpoint)，官方 kernel 内 upcast 到 FP32 出 logits
129280 x 5120 x 2 = 1.3238 GB

############ 总量 (batch=1, 运行时 1x32 scale) #############
0.000010 + 0.000829 + 5.223045 + 0.036704 + 0.046401 + 0.157295 + 0.157409 + 4.512154 + 1.459814 + 0.324580 + 1.323827 = 13.242069 GB
# 对照：若按 checkpoint 静态 32x32 scale 统计，则为 13.035098 GB (差 0.207 GB)
```

> 注：`attn.wo_a` 是分组 LoRA 的 block-diagonal 形式 —— 权重按 `[8, 1024, 4096]` 存储，每组只投影自己的 8 个 head，33.55 M 参数全部参与计算；官方 `model.py` 用 `einsum("bsgd,grd->bsgr")` 而非 `Linear`。
> 注：Engram 哈希表容量 = `2 x 384.01 M x (256 + 8) Bytes = 202.758 GB` (MXFP8)，占官方 checkpoint 的 40%，部署时必须常驻；DeepInfer 在 GPU 上支持放 host (CPU) 由 DeepEP 写入，Ascend 上强制常驻显存 (`DEEPINFER_ENGRAM_FORCE_GPU_STORAGE`)。它是查表而非 GEMM，每 token 只读 12.672 KB。论文的 552B 参数口径不含这两张表。
> 注：不含 3 层 MTP/DSpark (约 7.93 GB：128 专家 MoE + attention + main_proj + markov head) 与 32 层 ViT + aligner (约 0.97 GB，BF16，仅图像输入)。
> 注：激活参数合计 16.130 B (GEMM 部分)，加上 Embedding 查表 0.662 B 为 16.792 B，对应论文的 A16B。

### 4.2 Batch 摊薄与 KV 访存对比

权重访存按均匀路由口径拆分：每个 token 激活 top6 路由专家，均匀路由下单步命中的路由专家并集 = `min(B x top6, 384)`——B ≤ 64 时各 token 的专家互不重叠，之后饱和到全部 384 个，每个专家权重每步只读一次；共享专家（每层 1 份）和非专家权重由 B 个 token 共享，按 `1/B` 摊薄。表中路由专家权重与其余权重分列，KV 按第三节的单 token 访存量单列（不摊薄）：

| batch | 命中路由 (个) | 路由专家/token | 除路由外权重/token | KV 8K | KV 32K | KV 128K | 权重占比@128K | 总和@128K |
| ----- | ------------- | -------------- | ------------------ | -------- | -------- | -------- | ------------- | --------- |
| 1 | 6 | 4.512 GB | 8.730 GB | 0.012 GB | 0.018 GB | 0.035 GB | 99.7% | 13.277 GB |
| 8 | 48 | 4.512 GB | 1.091 GB | 0.012 GB | 0.018 GB | 0.035 GB | 99.4% | 5.638 GB |
| 32 | 192 | 4.512 GB | 0.273 GB | 0.012 GB | 0.018 GB | 0.035 GB | 99.3% | 4.820 GB |
| 64 | 384 | 4.512 GB | 0.136 GB | 0.012 GB | 0.018 GB | 0.035 GB | 99.3% | 4.684 GB |
| 128 | 384 | 2.256 GB | 0.068 GB | 0.012 GB | 0.018 GB | 0.035 GB | 98.5% | 2.359 GB |
| 256 | 384 | 1.128 GB | 0.034 GB | 0.012 GB | 0.018 GB | 0.035 GB | 97.1% | 1.197 GB |

```python
############ 均匀路由：单步命中的路由专家并集 #############
# 单槽专家 (40 层 x 1 个专家) = w1/w2/w3 MXFP4 权重 + UE8M0 scale = 40 x 18.800640 MB = 0.752026 GB
# 路由专家: B 个 token 各激活 top6，均匀路由下并集 = min(B x top6, 384) 个
# 饱和前 (B x top6 <= 384，即 B <= 64): 各 token 专家互不重叠，每 token 6 份
# 饱和后 (B > 64): 并集固定 384 个，每 token 按 384 / B 份摊薄
命中专家 = min(B x 6, 384)
路由专家/token = min(B x 6, 384) x 0.752026 GB / B
B=1 -> 6 x 0.752026 GB / 1 = 4.512 GB
B=8 -> 48 x 0.752026 GB / 8 = 4.512 GB
B=32 -> 192 x 0.752026 GB / 32 = 4.512 GB
B=64 -> 384 x 0.752026 GB / 64 = 4.512 GB
B=128 -> 384 x 0.752026 GB / 128 = 2.256 GB
B=256 -> 384 x 0.752026 GB / 256 = 1.128 GB

############ 除路由专家外的权重/token (按 1/B 摊薄，运行时 1x32 scale) #############
# 共享专家: 每层 1 份 (MXFP8 + 运行时 1x32 scale)，整个 batch 共享
共享专家/token = 1.459814 GB / B
# 非专家权重: Embedding / Norm / Attn / Compressor / Indexer / HC / Router / Engram / lm_head
非专家/token = 7.270101 GB / B
# 合计
除路由专家外权重/token = 8.729915 GB / B
B=1 = 8.730 GB
B=8 = 1.091 GB
B=32 = 0.273 GB
B=64 = 0.136 GB
B=128 = 0.068 GB
B=256 = 0.034 GB

############ 第三节 KV 访存 (每 token 独立，不摊薄) #############
KV 8K   = 0.012 GB  # 11.928 MB (Reindex 按 min(8K, 16K) 截断)
KV 32K  = 0.018 GB  # 18.334 MB
KV 128K = 0.035 GB  # 35.045 MB

############ 总和@128K = 路由专家 + 除路由外权重 + KV 128K #############
# 按未取整值相加后保留 3 位小数
B=1 -> 13.277 GB
B=8 -> 5.638 GB
B=32 -> 4.820 GB
B=64 -> 4.684 GB
B=128 -> 2.359 GB
B=256 -> 1.197 GB
```

> 与 V3.2 (top8 / 256 专家，B=32 饱和) 相比：V4.1 的 top6 / 384 专家把饱和点推到 B=64，路由专家总量 288.778 GB 只有 V3.2 (654.068 GB FP8) 的 44%，单 token 路由专家访存 4.512 GB (V3.2 为 20.440 GB)；因此 batch 摊薄对 V4.1 的收益主要来自非专家权重 (8.730 GB)。
> DeepInfer 的生产部署用 Wide-EP (EP64/DP64)：每卡只放 7 个物理专家 (384 + 64 冗余 ÷ 64)，单步路由专家访存约 5.3 GB/卡，比上表的单卡全量口径低一个数量级；上表是单实例 (TP/EP=1) 的最坏情况。

### 4.3 Decoder 计算量 (FLOPs)

> **SM100 实际硬件吞吐口径**：以 BF16 Tensor Core 峰值为基准（`1.0`），按 Blackwell SM100 `tcgen05` 实际指令吞吐折算：`FP4×FP4 (MXF4, UMMA_K=64)` = **`0.25`**，`FP8×FP8` 与 `FP8×FP4 (MXF8F6F4, UMMA_K=32)` 均为 **`0.5`**，`BF16` = **`1.0`**，`TF32 (UMMA_K=8)` = **`2.0`**。
> **与论文口径的差异**：技术报告的理论算力模型通常按权重位宽把 MXFP4 路由专家折算为 `0.25`（相当于 W4A4 `MXF4` 吞吐）；但 DeepInfer 线上实际跑的是 W4A8 (`fp8xfp4`，`SM100_MMA_MXF8F6F4`)，在 SM100 上其算力吞吐与 FP8 相同（`0.5`，仅省权重访存不省 Tensor Core 算力），因此路由专家多 **`+4.247 GFlops/token`**（若按论文 `0.25` 口径，本节 GEMM 为 `12.761 GFlops`，128K 总量为 `16.788 GFlops`；若再把 HC 按 BF16 计则为 `12.683` / `16.709 GFlops`）。

GEMM、CSA2 Attention (Top512)、SWA Attention (窗口 128) 都是常量；Indexer 的 Reindex 层在 `seq < 16K` 时按 `min(seq, 16384)` 增长、`seq ≥ 16K` 后封顶，Full 层打分随序列线性增长。

**每 token 常量权重计算量**

| #   | 模块 (执行序) | 激活参数 | 实际硬件 MMA 精度 | 计算公式 | GFlops/token |
| --- | ------------- | -------- | ----------------- | -------- | ------------ |
| 1a  | attn wq_a (40 层) | 0.262 B | FP8 (0.5) | 40 × 1280 × 5120 × 2 × 0.5 | 0.262 |
| 1b  | attn wq_b (40 层) | 1.678 B | FP8 (0.5) | 40 × 32768 × 1280 × 2 × 0.5 | 1.678 |
| 1c  | attn wkv (40 层) | 0.105 B | FP8 (0.5) | 40 × 512 × 5120 × 2 × 0.5 | 0.105 |
| 1d  | attn wo_a (40 层) | 1.342 B | FP8 (0.5) | 40 × 8192 × 4096 × 2 × 0.5 | 1.342 |
| 1e  | attn wo_b (40 层) | 1.678 B | FP8 (0.5) | 40 × 5120 × 8192 × 2 × 0.5 | 1.678 |
| 1   | **Attn 投影小计 (40 层)** | 5.065 B | | 1a + 1b + 1c + 1d + 1e | **5.065** |
| 2a  | compressor.wkv (4 源层) | 0.010 B | BF16 (1.0) | 4 × 512 × 5120 × 2 × 1 | 0.021 |
| 2b  | compressor.wgate (3 源层 m=2) | 0.0079 B | BF16 (1.0) | 3 × 512 × 5120 × 2 × 1 | 0.016 |
| 2   | **Compressor 小计** | 0.018 B | | 2a + 2b | **0.037** |
| 3a  | indexer.wq_b (8 层) | 0.042 B | FP8 (0.5) | 8 × 4096 × 1280 × 2 × 0.5 | 0.042 |
| 3b  | indexer.weights_proj (8 层) | 0.0013 B | BF16 (1.0) | 8 × 32 × 5120 × 2 × 1 | 0.003 |
| 3c  | indexer.wk (4 层) | 0.0003 B | BF16 (1.0) | (3 × 0.5 + 1) × 128 × 512 × 2 × 1 | 0.0003 |
| 3   | **Indexer 权重小计** | 0.044 B | | 3a + 3b + 3c | **0.045** |
| 4   | Hyper-Connections (40 层) | 0.039 B | TF32 (2.0) | 40 × 2 × 24 × 20480 × 2 × 2 | 0.157 |
| 5   | MoE Router gate (40 层) | 0.079 B | BF16 (1.0) | 40 × 384 × 5120 × 2 × 1 | 0.157 |
| 6a  | MoE 路由专家 (40 层 x top6) | 8.493 B | FP8×FP4 (`MXF8F6F4`, 0.5) | 40 × 6 × 3 × 5120 × 2304 × 2 × 0.5 | 8.493 |
| 6b  | MoE 共享专家 (40 层 x 1) | 1.416 B | FP8 (0.5) | 40 × 1 × 3 × 5120 × 2304 × 2 × 0.5 | 1.416 |
| 6   | **MoE 小计 (40 层)** | 9.988 B | | 5 + 6a + 6b | **10.066** |
| 7   | Engram wkv (2 层) | 0.315 B | FP8 (0.5) | 2 × 25600 × 6144 × 2 × 0.5 | 0.315 |
| 8   | lm_head | 0.662 B | BF16 (1.0) | 129280 × 5120 × 2 × 1 | 1.324 |
|     | 合计 | 16.130 B | | 1 + 2 + 3 + 4 + 6 + 7 + 8 | **17.008** |

> 计算公式列中 `× 2` 为乘加计 2 FLOPs，末项为相对 BF16 峰值的精度系数（`MXF4` = 0.25，`FP8 / MXF8F6F4` = 0.5，`BF16` = 1.0，`TF32` = 2.0）。
> `indexer.wk` 只在压缩组写完时执行：m=2 的 3 层每 2 步 1 次、m=1 的层 20 每步 1 次，故按 `(3 × 0.5 + 1)` 折算；`compressor.wkv/wgate` 则每步都算 (m=2 层先写 state，攒满 2 个再池化)。

**每 token 总量（按序列长度）**

| 序列长度 (每 token) | 常量权重 GEMM | CSA2 Attn (Top512 常量) | SWA Attn (常量) | Idx Reindex (封顶 16K) | Indexer 打分 (变量) | 总量 |
| ------------------- | ------------- | ----------------------- | --------------- | ---------------------- | ------------------- | ---- |
| 通式 (seq≥16K) | 17.008 GFlops | 2.550 GFlops | 0.671 GFlops | 0.134 GFlops | seq×5,120 FLOPs | 20.364 GFlops + seq×5,120 FLOPs |
| 4K | 17.008 GFlops | 2.550 GFlops | 0.671 GFlops | 0.034 GFlops | 0.021 GFlops | 20.284 GFlops |
| 16K | 17.008 GFlops | 2.550 GFlops | 0.671 GFlops | 0.134 GFlops | 0.084 GFlops | 20.448 GFlops |
| 64K | 17.008 GFlops | 2.550 GFlops | 0.671 GFlops | 0.134 GFlops | 0.336 GFlops | 20.699 GFlops |
| 128K | 17.008 GFlops | 2.550 GFlops | 0.671 GFlops | 0.134 GFlops | 0.671 GFlops | 21.035 GFlops |
| 256K | 17.008 GFlops | 2.550 GFlops | 0.671 GFlops | 0.134 GFlops | 1.342 GFlops | 21.706 GFlops |
| 1024K | 17.008 GFlops | 2.550 GFlops | 0.671 GFlops | 0.134 GFlops | 5.369 GFlops | 25.732 GFlops |

```python
############ 1) 常量部分：Attention 投影 GEMM (40 层) #############
40 Layers x (1280 x 5120) x 2 x FP8(0.5) = 0.262 GFlops  # wq_a
40 Layers x (32768 x 1280) x 2 x FP8(0.5) = 1.678 GFlops  # wq_b
40 Layers x (512 x 5120) x 2 x FP8(0.5) = 0.105 GFlops  # wkv
40 Layers x (8192 x 4096) x 2 x FP8(0.5) = 1.342 GFlops  # wo_a 分组 LoRA
40 Layers x (5120 x 8192) x 2 x FP8(0.5) = 1.678 GFlops  # wo_b
# Attn 投影小计
0.262 + 1.678 + 0.105 + 1.342 + 1.678 = 5.065 GFlops

############ 2) 常量部分：Compressor GEMM (4 源层) #############
# m=2 的 3 层: wkv + wgate 每步都算；m=1 的层 20: 只有 wkv
3 Layers x 2 x (512 x 5120) x 2 x BF16(1) + 1 Layer x (512 x 5120) x 2 x BF16(1) = 0.037 GFlops

############ 3) 常量部分：Indexer 权重 GEMM (8 层) #############
8 Layers x (4096 x 1280) x 2 x FP8(0.5) = 0.042 GFlops  # wq_b
8 Layers x (32 x 5120) x 2 x BF16(1) = 0.003 GFlops  # weights_proj
(3 x 0.5 + 1) x (128 x 512) x 2 x BF16(1) = 0.0003 GFlops  # wk: m=2 层每 2 步 1 次
# Indexer 权重小计
0.042 + 0.003 + 0.0003 = 0.045 GFlops

############ 4) 常量部分：Hyper-Connections (40 层) #############
# hc_mixes: x [b, s, hc_mult x dim = 20480] @ hc_fn [24, 20480]，attn / ffn 各一次
# DeepInfer mega_mhc 在 SM100 上走 TF32 Tensor Core (SM100_MMA_TF32_TS)，吞吐为 BF16 的 0.5x，系数 2.0
40 Layers x 2 x (24 x 20480) x 2 x TF32(2) = 0.157 GFlops

############ 5) 常量部分：MoE 权重 GEMM (40 层) #############
40 Layers x (384 x 5120) x 2 x BF16(1) = 0.157 GFlops  # Router gate
# 路由专家 top6: DeepInfer 走 fp8xfp4 (SM100 MXF8F6F4, UMMA_K=32)，实际硬件吞吐同 FP8 (0.5)
# 注：若按论文权重位宽折算或 W4A4 (MXF4, 0.25)，此项为 4.247 GFlops
40 Layers x 6 x 3 x (5120 x 2304) x 2 x MXF8F6F4(0.5) = 8.493 GFlops  # 路由专家 top6
40 Layers x 1 x 3 x (5120 x 2304) x 2 x FP8(0.5) = 1.416 GFlops       # 共享专家
# MoE 小计
0.157 + 8.493 + 1.416 = 10.066 GFlops

############ 6) 常量部分：Engram wkv (2 层) + lm_head #############
2 Layers x (25600 x 6144) x 2 x FP8(0.5) = 0.315 GFlops  # Engram wkv (官方 checkpoint FP8)
129280 x 5120 x 2 x BF16(1) = 1.324 GFlops               # lm_head

############ 7) 常量部分：CSA2 Attn (Top512) + SWA Attn (窗口 128) #############
# Q@K.T = Q [b, Hq(64), seq_q, head_dim(512)] @ K [b, top(512), 512].T = P [b, Hq(64), seq_q, top(512)]
# P@V   = P [b, Hq(64), seq_q, top(512)] @ V [b, top(512), 512] = O [b, Hq(64), seq_q, 512]
# 注：FlashMLA 的 q / kv 都是 BF16 (FP8/FP4 仅存储，attention 前反量化成 BF16)，MMA 为 BF16xBF16->FP32
38 Layers x Hq(64) x seq_q(1) x top(512) x head_dim(512) x 2 x BF16(1) = 1.275 GFlops  # Q@K.T
38 Layers x Hq(64) x seq_q(1) x top(512) x head_dim(512) x 2 x BF16(1) = 1.275 GFlops  # P@V
CSA2 Attn = 2.550137 GFlops
40 Layers x Hq(64) x seq_q(1) x seq_k(128) x head_dim(512) x 2 x BF16(1) = 0.336 GFlops  # Q@K.T
40 Layers x Hq(64) x seq_q(1) x seq_k(128) x head_dim(512) x 2 x BF16(1) = 0.336 GFlops  # P@V
SWA Attn = 0.671089 GFlops

############ 8) 变量部分：Indexer 打分 (Full 层全量 Seq) #############
# logits = q_idx [b, idx_head(32), seq_q, idx_dim(128)] @ k_idx [b, seq_k / m, idx_dim(128)].T
# Encoder Full (3 层, m=2): seq_k / 2；Decoder Full (层 20, m=1): seq_k；q_idx / k_idx 均为 FP4 (MXF4, 0.25)
3 Layers x idx_head(32) x seq_q(1) x seq_k / 2 x idx_dim(128) x 2 x MXF4(0.25) = 3,072 FLOPs/token
1 Layer  x idx_head(32) x seq_q(1) x seq_k     x idx_dim(128) x 2 x MXF4(0.25) = 2,048 FLOPs/token
4K = 4,096 x 5,120 FLOPs = 0.021 GFlops
16K = 16,384 x 5,120 FLOPs = 0.084 GFlops
64K = 65,536 x 5,120 FLOPs = 0.336 GFlops
128K = 131,072 x 5,120 FLOPs = 0.671 GFlops
256K = 262,144 x 5,120 FLOPs = 1.342 GFlops
1024K = 1,048,576 x 5,120 FLOPs = 5.369 GFlops

############ 9) 封顶部分：Indexer 打分 (Reindex 4 层，候选池 min(seq, 16384)) #############
4 Layers x idx_head(32) x seq_q(1) x min(seq, 16384) x idx_dim(128) x 2 x MXF4(0.25)
4K   = 0.033554 GFlops  # min(4096, 16384) = 4096
16K+ = 0.134218 GFlops  # 封顶 16384

############ 10) 总量 #############
# seq >= 16K 常量合计 (按未取整值相加)
17.008230 + 2.550137 + 0.671089 + 0.134218 = 20.363674 GFlops
4K    = 17.008230 + 2.550137 + 0.671089 + 0.033554 + 0.020972 = 20.284 GFlops
16K   = 20.363674 + 0.083886 = 20.448 GFlops
64K   = 20.363674 + 0.335544 = 20.699 GFlops
128K  = 20.363674 + 0.671089 = 21.035 GFlops
256K  = 20.363674 + 1.342177 = 21.706 GFlops
1024K = 20.363674 + 5.368709 = 25.732 GFlops
```

> 注：Embedding 为查表、RMSNorm / k_norm / hc_split_sinkhorn 为逐元素，均不计 GEMM；scale 只影响访存，不计 FLOPs。
> 与论文理论口径的对照：早期按 `A16B × 2 × FP8(0.5) = 16 GFlops` 粗算激活 GEMM、论文按权重位宽把 W4A8 路由专家计为 `0.25` 时为 ~12.7 GFlops；本节按 SM100 实际硬件 MMA 吞吐逐模块拆解后权重 GEMM 为 `17.008 GFlops`（含路由专家 `MXF8F6F4` 0.5 计 `8.493`、HC TF32 计 `0.157`、Engram wkv `0.315`、gate `0.157`、Compressor/Indexer `0.082` 等），128K 合计 `21.035 GFlops`。

## 五、Prefill 访存量和计算量

> Decoder SWA Bounded Replay (论文 §3.2.2，已部署；DeepInfer 中对应 YoCo `compact` 截断，`deepseek.py:224-237`)：decoder global KV 由 Encoder 末层隐藏态投影生成，decoder 仅对尾部 `n_win = 128` token 做 bounded forward 产生 SWA KV，论文明确 "nearly halving total prefill computation"；本节按此已实现口径计算 = Encoder 20 层全序列 + Decoder 20 层 128 token（注：DeepInfer 线上为投机回滚将 `KEEP_TOKENS` 默认设为 `140` / QA 文档 `134`，`README.md:25`、`doc/inference_deployment_qa.md:229`，仅微增 Decoder 常数项约 5%–9%），末尾给出未优化全量 prefill 的对照。

> 因果掩码：Encoder Indexer Full 层稠密扫描只算下三角 ≈ seq²/2；CSA2 Top-K 天然因果（Encoder 18 个 CSA2 层均为 m=2，位置 p 的 query 只能看到 min(512, p/2) 条，按平均 447.9/512 计 4K 偏低 12.5%、16K 3.1%、64K 0.8%、128K 0.4%，本文表按 512 饱和计，4K 行 KV 访存偏高约 9.3%、计算量偏高约 1.5%，仅在 ≥128K 时可忽略不计）；Decoder bounded 部分为末尾 128 个 query，近似可见全量前缀，不计 causal 折减。

### 5.1 激活权重访存（按 S 摊薄）

权重集合与 4.1 相同（含 DeepInfer SM100 运行时 1×32 MXFP8 scale），单步把全部专家权重与非专家权重读一遍。S ≥ 64 即 `S x top6 ≥ 384`，均匀路由下 384 个路由专家全部命中（每个专家权重每步只读一次），再加上 40 层共享专家与非专家权重：

```python
# 路由专家: 384 个专家并集，单槽 (40 层 x 1 个专家) = 3 x (5120 x 2304) MXFP4 + 1x32 UE8M0 scale = 0.752026 GB
384 x 0.752026 GB = 288.778 GB/step
# 共享专家 + 非专家权重 (同 4.1 / 4.2，运行时 1x32 scale)
1.460 + 7.270 = 8.730 GB/step
# 权重/step (对照：checkpoint 静态 32x32 scale 为 297.301 GB/step)
288.778 + 8.730 = 297.508 GB/step
```

| S | 命中路由专家 | 路由专家/step | 其余权重/step | 权重/step | 权重/token |
| ----- | ------------ | ------------- | ------------- | --------- | ---------- |
| 4K | 384 | 288.778 GB | 8.730 GB | 297.508 GB | 0.0726 GB |
| 16K | 384 | 288.778 GB | 8.730 GB | 297.508 GB | 0.0182 GB |
| 64K | 384 | 288.778 GB | 8.730 GB | 297.508 GB | 0.004540 GB |
| 128K | 384 | 288.778 GB | 8.730 GB | 297.508 GB | 0.002270 GB |
| 256K | 384 | 288.778 GB | 8.730 GB | 297.508 GB | 0.001135 GB |
| 1024K | 384 | 288.778 GB | 8.730 GB | 297.508 GB | 0.000284 GB |

> 注：chunked prefill 下每个 chunk 是一次独立 forward，权重按 chunk 次数重复读取：总权重流量 = `(S / chunk_size) x 297.508 GB`。Engram 查表按 token 计 (每 token 12.672 KB)，不随 step 数重复。
> 注：DeepInfer 的生产部署 prefill 用 EP2–8 / DP2–8（EPLB 实测 EP4DP4 = 16 卡、EP2DP2 = 4 卡），decode 用 EP64–128 / DP64–128，GPU 配比 P:D 约 1:1；因此上表的"单实例全量 384 专家"在 prefill 侧对应每个 EP4 组 4 卡分摊 384 专家（单卡 96 个），单卡路由专家权重约 72.194 GB/step。

### 5.2 KV 访存（写 + 读，DeepInfer / FlashMLA 实跑口径）

> **与 Decode 访存格式的关键差异**：与 6.1 节一致，FlashMLA 的稀疏 prefill kernel（`sm100/prefill/sparse/fwd/head64/`）直接吃 **BF16 KV（`512 × 2 = 1024 B/token`）**，而非 decode 侧就地反量化的 NVFP4 (288 B) / MXFP8 (528 B)。在 DeepInfer（`v4_modules/attn.py:869-950`）中，每层构造连续 BF16 缓冲 `[cached SWA | current SWA | compressed KV]`：4 个 KV 源层各调用一次 `load_paged_kv_cache` 把 `ca_cache` 反量化到共享 BF16 缓冲供同组 CSA2 层复用；当步 `kv_swa_cur` 直接生成 BF16 供 SWA prefill 读取，`store_kv_cache`（`store_kv_cache.py:43-50`）仅将尾部窗口写入持久化 `swa_cache` 环状槽。

每个 token 的 KV 实际 HBM 访存分四部分，互不重叠：

- **KV 写/准备**：Global KV 缓存持久化写 `890 B/token`（NVFP4 288 B + MXFP4 68 B）+ 4 个源层 `load_paged_kv_cache` 反量化准备（读 NVFP4 `720 B` + 写共享 BF16 缓冲 `2,560 B` = `3,280 B/token`）+ SWA BF16 临时缓冲写（Encoder 20 层全序列 `20 × 1024 B/token` + Decoder 20 层尾部 128 token `20 × 128 × 1024 / S`）+ SWA MXFP8 环状槽尾部持久化写（`40 × 128 × 528 / S`）。
- **CSA2 读（Top512, BF16 1024 B/token）**：Encoder 18 个 CSA2 层每 query 读 512 条 BF16 = `18 × 512 × 1024 B/token`；Decoder 20 层只有 128 个 query。
- **SWA 读（窗口 128, BF16 1024 B/token）**：Encoder 20 层每 query 读 128 条 BF16 = `20 × 128 × 1024 B/token`；Decoder 20 层只有 128 个 query。
- **Indexer 读（MXFP4 68 B/token）**：Encoder Full 3 层读因果前缀压缩条目 `3 × (S + 1) / 4 × 68 B/token`；Decoder Full (层 20) 128 个 query 读全量前缀 `128 × 68 B/token`；Reindex 4 层读 `min(S, 16384)` 候选池 = `4 × 128 × min(S, 16384) × 68 / S B/token`。

| S | CSA2 读/token (BF16) | SWA 读/token (BF16) | Indexer 读/token (FP4) | KV 写/准备/token | 合计/token | 单步合计 |
| ----- | -------------------- | ------------------- | ---------------------- | ---------------- | ---------- | -------- |
| 4K | 9.765 MB | 2.703 MB | 0.252 MB | 0.026 MB | 12.747 MB | 0.052 TB |
| 16K | 9.519 MB | 2.642 MB | 0.879 MB | 0.025 MB | 13.065 MB | 0.214 TB |
| 64K | 9.458 MB | 2.627 MB | 3.360 MB | 0.025 MB | 15.469 MB | 1.014 TB |
| 128K | 9.447 MB | 2.624 MB | 6.698 MB | 0.025 MB | 18.794 MB | 2.463 TB |
| 256K | 9.442 MB | 2.623 MB | 13.380 MB | 0.025 MB | 25.470 MB | 6.677 TB |
| 1024K | 9.438 MB | 2.622 MB | 53.487 MB | 0.025 MB | 65.572 MB | 68.757 TB |

> 单步合计 = 合计/token × S ÷ 1e6。
> 对照（按量化缓存存储位宽 288 B / 528 B 估算的理论下界）：128K 时 CSA2 读 `2.657 MB/token`、SWA 读 `1.353 MB/token`、合计 `10.719 MB/token`（单步 `1.405 TB`）；DeepInfer / FlashMLA 实跑因 prefill 直接读 BF16 KV，128K 总 KV 访存比存储下界高 **75%**。

```python
# KV 写与反量化准备 (每 token)
Global KV 持久化写 = 2.5 x 288 + 2.5 x 68 = 890 B/token               # 4 源层写 ca_cache / index_cache
Global KV 反量化准备 = 2.5 x 288 (读 NVFP4) + 2.5 x 1024 (写 BF16) = 3,280 B/token  # 4 源层各反量化一次供同组复用
SWA BF16 临时缓冲写 = 20 x 1024 + 20 x 128 x 1024 / S B/token          # Enc 20 层全序列 + Dec 20 层尾部 128 token
SWA MXFP8 环状槽写  = 40 x 128 x 528 / S B/token                       # store_kv_cache 仅持久化尾部 128 窗口
# 合计: 4K = 25,950 B (0.026 MB/token)，128K = 24,691 B (0.025 MB/token)

# CSA2 读 (Top512, FlashMLA prefill 读 BF16 1024 B/token)
Encoder 18 Layers x 512 x 1024 = 9.437184 MB/token
Decoder 20 Layers x 512 x 1024 x 128 / S = 0.010240 MB/token @128K

# SWA 读 (窗口 128, FlashMLA prefill 读 BF16 1024 B/token)
Encoder 20 Layers x 128 x 1024 = 2.621440 MB/token
Decoder 20 Layers x 128 x 1024 x 128 / S = 0.002560 MB/token @128K

# Indexer 读 (DeepGEMM MQA logits 读 MXFP4 68 B/token)
Encoder Full (3 层, m=2, 因果前缀平均 (S + 1) / 2 条 → 压缩后 / 2) = 3 x (S + 1) / 4 x 68 B/token
Decoder Full (层 20, m=1, 128 query x 全量前缀) = 128 x 68 B/token
Decoder Reindex (4 层, 128 query x min(S, 16384) 候选池) = 4 x 128 x min(S, 16384) x 68 / S B/token
```

**每 token 权重 / KV 对比**

| S | 权重/token | KV/token | 权重占比 |
| ----- | ---------- | -------- | -------- |
| 4K | 0.0726 GB | 0.013 GB | 85.1% |
| 16K | 0.0182 GB | 0.013 GB | 58.2% |
| 64K | 0.004540 GB | 0.015 GB | 22.7% |
| 128K | 0.002270 GB | 0.019 GB | 10.8% |
| 256K | 0.001135 GB | 0.025 GB | 4.3% |
| 1024K | 0.000284 GB | 0.066 GB | 0.4% |

> 权重/token = 297.508 ÷ S（5.1 的单步权重按 S 摊薄）；KV/token = 5.2 首表 `合计/token` 从 MB 换算成 GB（÷ 1000）；权重占比 = 权重/token ÷ (权重/token + KV/token)。
> 因 FlashMLA prefill 读 BF16 KV，权重/KV 拐点大幅前移：16K 时两者已接近（58.2% vs 41.8%），64K 起 KV 占比达 77.3%，128K 时权重占比仅 10.8%。

### 5.3 Prefill 计算量 (FLOPs)

计算量按 4.3 的 SM100 实际硬件吞吐口径拆解，并与 DeepInfer 实跑严格对齐（YoCo Bounded Replay 下前 `S - 128` 个 token 不经过 Decoder 20–39 层，`target_sampling.py:216-231` 仅对末尾 **1 个 token** 执行 `lm_head`），四项互不重叠：

- 激活权重 GEMM：`8.007 GFlops/token (Encoder 20 层，不含 lm_head) x S` + `0.983 TFlops` (Decoder 20 层 bounded 128 token + 末尾 1 token `lm_head`) + 层 20 global KV 生成 `5,373,952 FLOPs/token x S`
- CSA2 Attention：`1.208 GFlops/token（Top512）x S` + `0.172 TFlops`
- SWA Attention：`0.336 GFlops/token（窗口 128）x S` + `0.043 TFlops`
- Indexer：`1,536 FLOPs/(token·token) x S²` + `262,144 FLOPs/token x S` + `128 × 4 × 32 × min(S, 16384) × 128 × 2 × 0.25`（4K 为 `0.0043 TFlops`，16K+ 封顶 `0.0172 TFlops`）

**每 token 激活权重 GEMM 拆解 (Encoder 20 层)**

| #   | 模块 | 实际硬件 MMA 精度 | GFlops/token |
| --- | ---- | ----------------- | ------------ |
| 1a-1e | Attn 投影 GEMM | FP8 (0.5) | 2.532 |
| 2a-2b | Compressor (3 层 m=2) | BF16 (1.0) | 0.031 |
| 3a-3c | Indexer 权重 GEMM (3 层) | FP8 (0.5) / BF16 (1.0) | 0.017 |
| 4 | Hyper-Connections | TF32 (2.0) | 0.079 |
| 5, 6a-6b | MoE (Router 0.079 + 路由专家 4.247 + 共享专家 0.708) | BF16 / `MXF8F6F4` (0.5) / FP8 | 5.033 |
| 7 | Engram wkv (层 1, 14) | FP8 (0.5) | 0.315 |
|     | **Encoder 小计 (每 token)** | | **8.007** |

| S | 激活权重 GEMM | CSA2 QK/PV | SWA QK/PV | Indexer 打分 | 总量 |
| ----- | --------------- | ---------------- | ----------------- | ----------------- | ----------------- |
| 4K | 33.802 TFlops | 5.120 TFlops | 1.417 TFlops | 0.031 TFlops | 40.370 TFlops |
| 16K | 132.259 TFlops | 19.963 TFlops | 5.541 TFlops | 0.434 TFlops | 158.196 TFlops |
| 64K | 526.086 TFlops | 79.337 TFlops | 22.033 TFlops | 6.631 TFlops | 634.087 TFlops |
| 128K | 1051.189 TFlops | 158.501 TFlops | 44.023 TFlops | 26.440 TFlops | 1280.153 TFlops |
| 256K | 2101.394 TFlops | 316.831 TFlops | 88.004 TFlops | 105.639 TFlops | 2611.868 TFlops |
| 1024K | 8402.627 TFlops | 1266.809 TFlops | 351.887 TFlops | 1689.142 TFlops | 11710.464 TFlops |

```python
############ 线性部分：激活权重 GEMM #############
# Encoder 20 层全序列 (SM100 实际硬件吞吐口径，不含 lm_head)
Attn 投影  = 20 Layers x 126,615,552 x 2 x FP8(0.5) = 2.532 GFlops/token
Compressor = 3 Layers x 2 x (512 x 5120) x 2 x BF16(1) = 0.031 GFlops/token
Indexer    = 3 x (4096 x 1280) x 2 x FP8(0.5) + 3 x (32 x 5120) x 2 + 3 x 0.5 x (128 x 512) x 2 = 0.017 GFlops/token
HC         = 20 Layers x 2 x (24 x 20480) x 2 x TF32(2) = 0.079 GFlops/token
Gate       = 20 Layers x (384 x 5120) x 2 x BF16(1) = 0.079 GFlops/token
路由专家   = 20 Layers x 6 x 3 x (5120 x 2304) x 2 x MXF8F6F4(0.5) = 4.247 GFlops/token
共享专家   = 20 Layers x 1 x 3 x (5120 x 2304) x 2 x FP8(0.5) = 0.708 GFlops/token
Engram wkv = 2 Layers (层 1, 14) x (25600 x 6144) x 2 x FP8(0.5) = 0.315 GFlops/token
# Encoder 小计 = 8.007057 GFlops/token

# Decoder 20 层 bounded forward (n_win = 128) + 末尾 1 token lm_head
Attn 投影  = 128 x 20 Layers x 126,615,552 x 2 x FP8(0.5) = 0.3241 TFlops
HC (TF32)  = 128 x 20 Layers x 2 x (24 x 20480) x 2 x TF32(2) = 0.0101 TFlops
Gate       = 128 x 20 Layers x (384 x 5120) x 2 x BF16(1) = 0.0101 TFlops
路由专家   = 128 x 20 Layers x 6 x 3 x (5120 x 2304) x 2 x MXF8F6F4(0.5) = 0.5436 TFlops
共享专家   = 128 x 20 Layers x 1 x 3 x (5120 x 2304) x 2 x FP8(0.5) = 0.0906 TFlops
Indexer    = 128 x 5 Layers (层 20/24/28/32/36) x ((4096 x 1280) x 2 x FP8(0.5) + (32 x 5120) x 2) = 0.0036 TFlops
lm_head    = 1 token x 129280 x 5120 x 2 x BF16(1) = 0.0013 TFlops
# 注：两个 Engram 层 (1, 14) 都 < n_prefill_layer(20)，属于 Encoder；Decoder bounded 不含 Engram
# 注：DeepInfer 在层 20 compact 前会对全序列执行层 20 的 attn_norm_forward (含层 20 hc_attn_fn，约 +0.002 GFlops/token，128K 仅 0.26 TFlops，可忽略)
# Decoder bounded + lm_head(1) 合计 = 0.9833 TFlops

# Decoder global KV 生成: 层 20 的 compressor.wkv (m=1 普通投影) + indexer.wk 对全序列投影
S tokens x ((512 x 5120) + (128 x 512)) x 2 x BF16(1) = 5,373,952 FLOPs/token
4K    = 4,096     x 8.007057 GFlops + 0.9833 TFlops + 4,096     x 5,373,952 FLOPs = 33.802 TFlops
16K   = 16,384    x 8.007057 GFlops + 0.9833 TFlops + 16,384    x 5,373,952 FLOPs = 132.259 TFlops
64K   = 65,536    x 8.007057 GFlops + 0.9833 TFlops + 65,536    x 5,373,952 FLOPs = 526.086 TFlops
128K  = 131,072   x 8.007057 GFlops + 0.9833 TFlops + 131,072   x 5,373,952 FLOPs = 1051.189 TFlops
256K  = 262,144   x 8.007057 GFlops + 0.9833 TFlops + 262,144   x 5,373,952 FLOPs = 2101.394 TFlops
1024K = 1,048,576 x 8.007057 GFlops + 0.9833 TFlops + 1,048,576 x 5,373,952 FLOPs = 8402.627 TFlops

############ 线性部分：CSA2 QK/PV (Top512, BF16) #############
# Encoder 18 个 CSA2 层: 每 query 读 Top512 条压缩 KV
18 Layers x Hq(64) x top(512) x head_dim(512) x 2 x 2 x BF16(1) = 1.207960 GFlops/token
# Decoder 20 层 bounded: 128 query
128 tokens x 20 Layers x Hq(64) x top(512) x head_dim(512) x 2 x 2 x BF16(1) = 0.172 TFlops
4K = 4,096 x 1.208 GFlops + 0.172 TFlops = 5.120 TFlops
16K = 16,384 x 1.208 GFlops + 0.172 TFlops = 19.963 TFlops
64K = 65,536 x 1.208 GFlops + 0.172 TFlops = 79.337 TFlops
128K = 131,072 x 1.208 GFlops + 0.172 TFlops = 158.501 TFlops
256K = 262,144 x 1.208 GFlops + 0.172 TFlops = 316.831 TFlops
1024K = 1,048,576 x 1.208 GFlops + 0.172 TFlops = 1266.809 TFlops

############ 线性部分：SWA QK/PV (窗口 128, BF16) #############
# Encoder 20 层 = 2 纯 SWA + 18 CSA2 的窗口部分
20 Layers x Hq(64) x seq_k(128) x head_dim(512) x 2 x 2 x BF16(1) = 0.335544 GFlops/token
128 tokens x 20 Layers x Hq(64) x seq_k(128) x head_dim(512) x 2 x 2 x BF16(1) = 0.043 TFlops
4K = 4,096 x 0.336 GFlops + 0.043 TFlops = 1.417 TFlops
16K = 16,384 x 0.336 GFlops + 0.043 TFlops = 5.541 TFlops
64K = 65,536 x 0.336 GFlops + 0.043 TFlops = 22.033 TFlops
128K = 131,072 x 0.336 GFlops + 0.043 TFlops = 44.023 TFlops
256K = 262,144 x 0.336 GFlops + 0.043 TFlops = 88.004 TFlops
1024K = 1,048,576 x 0.336 GFlops + 0.043 TFlops = 351.887 TFlops

############ 平方部分：Indexer 打分 (MXF4 FP4, 因果下三角 ≈ seq²/2) #############
# Encoder Full (3 层, m=2): K 为压缩条目，因果下三角
3 Layers x idx_head(32) x seq_q x seq_k / 2 x idx_dim(128) x 2 x MXF4(0.25) x causal(0.5) = 1,536 FLOPs/token²
4K = 1,536 x 4,096² = 0.026 TFlops
16K = 1,536 x 16,384² = 0.412 TFlops
64K = 1,536 x 65,536² = 6.597 TFlops
128K = 1,536 x 131,072² = 26.388 TFlops
256K = 1,536 x 262,144² = 105.553 TFlops
1024K = 1,536 x 1,048,576² = 1688.850 TFlops
# Decoder Full (层 20, m=1): 128 query x 全量前缀
128 tokens x seq x idx_head(32) x idx_dim(128) x 2 x MXF4(0.25) = 262,144 FLOPs/token
# Decoder Reindex (4 层): 128 query x min(seq, 16384) 候选池
128 tokens x 4 Layers x idx_head(32) x min(seq, 16384) x idx_dim(128) x 2 x MXF4(0.25)
4K   = 0.0043 TFlops  # min(4096, 16384) = 4096
16K+ = 0.0172 TFlops  # 封顶 16384

############ 总量 = GEMM + CSA2 QK/PV + SWA QK/PV + Indexer #############
4K    = 33.802 + 5.120 + 1.417 + 0.031 = 40.370 TFlops
16K   = 132.259 + 19.963 + 5.541 + 0.434 = 158.196 TFlops
64K   = 526.086 + 79.337 + 22.033 + 6.631 = 634.087 TFlops
128K  = 1051.189 + 158.501 + 44.023 + 26.440 = 1280.153 TFlops
256K  = 2101.394 + 316.831 + 88.004 + 105.639 = 2611.868 TFlops
1024K = 8402.627 + 1266.809 + 351.887 + 1689.142 = 11710.464 TFlops
```

**对照：未优化全量 prefill (Decoder 20 层也跑全序列，同口径末尾 1 token `lm_head`)**

| S | 激活权重 GEMM | CSA2 QK/PV | SWA QK/PV | Indexer 打分 | 总量 |
| ----- | --------------- | ---------------- | ----------------- | ----------------- | ----------------- |
| 4K | 64.245 TFlops | 10.445 TFlops | 2.749 TFlops | 0.112 TFlops | 77.550 TFlops |
| 16K | 256.975 TFlops | 41.781 TFlops | 10.995 TFlops | 1.787 TFlops | 311.538 TFlops |
| 64K | 1027.894 TFlops | 167.126 TFlops | 43.980 TFlops | 18.692 TFlops | 1257.692 TFlops |
| 128K | 2055.787 TFlops | 334.252 TFlops | 87.961 TFlops | 60.473 TFlops | 2538.473 TFlops |
| 256K | 4111.574 TFlops | 668.503 TFlops | 175.922 TFlops | 210.007 TFlops | 5166.005 TFlops |
| 1024K | 16446.290 TFlops | 2674.012 TFlops | 703.687 TFlops | 2954.388 TFlops | 22778.378 TFlops |

```python
# 全量 prefill: 40 层 x S (不含 lm_head 为 17.008230 - 1.323827 = 15.684403 GFlops/token) + 末尾 1 token lm_head (0.0013 TFlops)
GEMM = 15.684403 GFlops/token x S + 0.0013 TFlops
CSA2 = 38 Layers x Hq(64) x top(512) x head_dim(512) x 2 x 2 = 2.550 GFlops/token x S
SWA  = 40 Layers x Hq(64) x seq_k(128) x head_dim(512) x 2 x 2 = 0.671 GFlops/token x S
# Indexer Full (3 层 m=2 + 1 层 m=1，因果下三角) + Reindex (4 层，每位置 p 因果可见 min(p, 16384) 个 key)
Idx  = 2,560 FLOPs/token² x S² + 4 x 32 x sum_{p=1..S} min(p, 16384) x 128 x 2 x 0.25
# 注：Reindex 因果求和 S <= 16384 时为 S(S+1)/2 (4K 仅 0.069 T，16K 为 1.100 T)；S > 16384 时为 134,217,728 x S - 1.099 TFlops
128K: Bounded Replay = 1280.153 TFlops，全量 prefill = 2538.473 TFlops，Bounded Replay 省 49.6% (精准对应论文 "nearly halving")
```

> 注：本节与 DeepInfer 实跑严格对齐，仅对末尾 1 token 计算 `lm_head`（若全量 prefill 启用 `prompt_logprobs` 算全序列 `lm_head`，会额外增加 `1.324 × (S - 1)` GFlops，128K 约 `+173.515 TFlops`；YoCo Bounded Replay 因前 `S - 128` token 未经 Decoder 层，不支持对被截断前缀算 `lm_head`）。
> 与论文权重位宽折算口径（路由专家按 `0.25`）对照：若将路由专家从 SM100 实际 `MXF8F6F4 (0.5)` 改为 `0.25`，128K Bounded Replay 降至 `1001.568 TFlops`（省 `278.586 TFlops`），全量 prefill 降至 `1981.845 TFlops`（Bounded Replay 仍省 49.5%）。

## 六、Kernel 实现

第一节给出了精度口径，本节把它落到 kernel 代码上。DeepInfer 仓 `deepinfer/`（@ cdd32f0），kernel 仓 `repos/kernels/FlashMLA` @ 98cea92、`repos/kernels/DeepGEMM` @ 09e7d8e。

### 6.1 Attention：FlashMLA

`repos/kernels/FlashMLA` @ 98cea92 (2026-12-02)。三条 kernel 路径的 MMA 都是 BF16：

| 路径 | 源码 | KV 输入 | QK / PV MMA |
| ---- | ---- | ------- | ------------ |
| 稀疏 decode | `csrc/cuda_kernels/sm100/decode/sparse/head64/` | 528 B FP8 或 288 B FP4 → 反量化成 BF16 tile | `SM100_MMA_F16BF16_WS_TS_NOELECT<bf16, bf16, float>` / `..._SS_...` |
| 稀疏 prefill | `csrc/cuda_kernels/sm100/prefill/sparse/fwd/head64/` | BF16 (`1024 B/token`) | 同上 |
| 融合 norm+RoPE+attn+RoPE+cast | `csrc/cuda_kernels/sm100/prefill/sparse/fused_norm_rope_attn_rope_cast_fwd/` | decode 读 FP8/FP4 就地反量化；prefill 读 BF16 | 同上；输出 cast 成 FP8 E4M3 + 每 32 元素 1 个 UE8M0 |

> decode kernel 的注释写明 "Both caches are dequantized into the same bf16 tile (B_TOPK x D_FP8) by the same warpgroup"，线程预算里专门留了 128 个 dequant 线程。所以 **FP8 / FP4 KV cache 只是存储格式，attention 计算全程 BF16**（4.3 / 5.3 中 QK/PV 按 BF16(1) 计）；而在 **prefill** 路径中，FlashMLA 直接读取 BF16 KV 缓冲（5.2 中 CSA2/SWA 读按 `1024 B/token` 计）。
> 融合 kernel 的 FP8 输出直接喂给 `deep_gemm.fp8_einsum(..., recipe=(1, 1, 32))`（或 `v41f_wv_o_proj`）做 wo_a (Wv) 投影，对应 vLLM 的 mega attention 和 SGLang 的 `flashmla_mega`。
> KV 格式定义在 `csrc/cuda_kernels/kv_cache_format.h`：V41 = 512 FP8 + 16 个 E8M0 (每 32 维) = 528 B；V41_FP4 = 256 B (512 个 E2M1) + 32 个 E4M3 (每 16 维) = 288 B；合法组合是 V41 主 cache + V41_FP4 extra cache。该版本自 2026.09.30 起移除了 Hopper 与 V3/V3.2/V4.0 支持，不再有 584 B 的 V4 record。

### 6.2 MoE / Dense / mHC：DeepGEMM

- **MegaMoE (`fp8xfp4` → `MXF8F6F4`)**：DeepInfer `v4_modules/mlp.py:184-192` 固定 `act_type = "fp8"`、`weight_type = "fp4"` → `mma_type = "fp8xfp4"`；`use_mega_moe` 要求 GPU 或 `fp8xfp4`，且 EP 组在 NVLink 域内。
- 权重加载 `mlp.py:215-218`：FP4 checkpoint 直接填 packed 布局；`process_moe_weight(..., use_fp4=True)` 只用于 dummy 初始化 (`mlp.py:65-79`)。
- kernel：`repos/kernels/DeepGEMM` @ 09e7d8e `csrc/jit_kernels/impls/sm100_fp8_fp4_mega_moe_inference.hpp:51`（`MmaKind::MXFP8FP4`）与 `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe_inference.cuh:157,962`（`UMMA_K = 32`、`SM100_MMA_MXF8F6F4_2x1SM_SS`；`sm100_fp8_fp4_gemm_1d1d.hpp:34` 明确 `MXF4` 仅用于 FP4×FP4，其余组合均走 `MXF8F6F4`，SM100 吞吐等价 FP8 = 0.5× BF16）。另有 `sm100_bf16_mega_moe_inference.hpp`、`sm100_bf16_mega_gate.hpp`。
- **Dense MXFP8 运行时 Scale 布局**：DeepGEMM `csrc/apis/layout.hpp:44-50`（`transform_sf_into_required_layout`）把 checkpoint 的 `32×32` 块 scale 沿 N 维广播 32 倍为 SM100 `recipe=(1, 1, 32)` 所需的 `1×32` packed UE8M0（`v41f_qkv_lora.hpp:83-85`、`v41f_wv_o_proj.hpp:66-68`、`mega_moe_inference.hpp:239-243`）。
- **Hyper-Connections (`mega_mhc`)**：`sm100_mega_mhc_inference.hpp` / `sm100_mega_mhc_inference.cuh:213` 使用 `SM100_MMA_TF32_TS`（TF32 Tensor Core，SM100 吞吐为 BF16 的 0.5×）。
- 共享专家与路由专家在同一个 MegaMoE kernel 里融合，共享专家的激活 scale (`shared_l1_acts_sf`) 由前序 norm-cast 顺带产出。
- 生产配置：decode EP64/DP64 (Wide-EP)，每卡 7 个物理专家 (384 + 64 冗余)；EPLB 实测 `moe_lb = 1.090`。草稿的 128 专家 / top-3 走同一个 kernel。

### 6.3 Indexer：DeepGEMM MQA logits

- `v4_modules/index_attn.py:85-87`："Indexer Q/K always use FP4 (E2M1 + UE8M0 scale); weights and psum use BF16"；`_quantize_q` (`:161-175`) 把 wq_b 输出做 RoPE 后量化成 FP4。
- kernel：`deep_gemm.fp8_fp4_mqa_logits` / `fp8_fp4_sparse_mqa_logits`（prefill，`:296` / `:314`）、`fp8_fp4_paged_mqa_logits` / `fp8_fp4_paged_sparse_mqa_logits`（decode，`:431` / `:444`）。名字里的 fp8 是历史命名，SM100 实现 `csrc/jit_kernels/impls/sm100_mqa_logits.hpp` 按 `qk_dtype` 统一支持 `kPackedFP4` 与 `kFloat8_e4m3fn`，DeepInfer 走 FP4。
- 两级 top-k 的第一级 (候选块) 由 DeepSelect 负责 (`vendor/DeepSelect`，本地 submodule 未初始化)。

### 6.4 KV cache 格式

| 缓存 | 格式 | 字节/token | 依据 |
| ---- | ---- | ---------- | ---- |
| 压缩主 KV (CSA2) | NVFP4：512 E2M1 + 32 个 E4M3 (每 16 维) | 288 | `layers/tilelang_ops/cache_common.py` `V41_FP4_FORMAT`；`worker/cache_engine.py:151-152` |
| SWA 窗口 KV | MXFP8：512 FP8 + 16 个 UE8M0 (每 32 维) | 528 | `V41_FORMAT`；`cache_engine.py:156-157` |
| Indexer K | MXFP4：128 E2M1 + 4 个 UE8M0 (每 32 维) | 68 | `FP4_INDEX_KV_FORMAT`；`cache_engine.py:76-84` |

> `use_fp4_sparse_kv` 默认 `true`（`hugging_face/config.py:307`），关掉后压缩主 KV 退回 528 B MXFP8。SWA state slot 为 `128 + 3 x nextn + 1` = 144 token/层（DSpark-5）；草稿 3 层各有 1 个同样的 slot。

## 七、论文 Figure 1(b) 关键数值 (890 / 3514 / 48068) 的计算

> 统计口径 (论文 §1)：Global KV = 主 KV + Indexer K；SWA 窗口 KV 属 Local KV 不计入（固定窗口与序列长度无关，摊到每 token 趋于 0）

### 7.1 DeepSeek-V4.1-Flash = 890 Bytes/token

即本文 2.3：CED 跨层复用后仅 4 个源层存储，每 token 摊销 2.5 条主 KV (NVFP4 288B) + 2.5 条 Indexer K (MXFP4 68B)

```shell
# 主 KV: 3 源层 m=2 + 1 源层 m=1
(3 ÷ 2 + 1 ÷ 1) x 288B = 2.5 x 288 = 720 Bytes/token
# Indexer K: 同样 2.5 条
2.5 x 68B = 170 Bytes/token

# 合计
720 + 170 = 890 Bytes/token
```

### 7.2 DeepSeek-V4-Flash = 3514 Bytes/token

无跨层复用，21 CSA(m=4) + 20 HCA(m=128) 每层各存一份；主 KV 584B (448 FP8 + 64x2 BF16 RoPE + 8 E8M0 scale)，Indexer K 为 FP4 68B（易误记为 FP8）

```shell
# CSA 主 KV
21 Layers ÷ 4 compress x 584B = 3066 Bytes/token
# HCA 主 KV
20 Layers ÷ 128 compress x 584B = 91.25 Bytes/token
# CSA Indexer K (FP4)
21 Layers ÷ 4 compress x 68B = 357 Bytes/token

# 合计
3066 + 91.25 + 357 = 3514.25 ≈ 3514 Bytes/token
```

### 7.3 DeepSeek-V3.2 = 48068 Bytes/token

MLA + Lightning Indexer (DSA)，61 层每层独立缓存完整 KV，无序列压缩无跨层复用；每层 788B = 主 KV 656B + Indexer K 132B

```shell
# 每层主 KV: 512 FP8 + 4 x fp32 scale + 64 x 2 BF16 RoPE
512 + 16 + 128 = 656 Bytes/token
# 每层 Indexer K: 128 FP8 + 1 x fp32 scale
128 + 4 = 132 Bytes/token

# 合计
61 Layers x (656 + 132) = 61 x 788 = 48068 Bytes/token
```

> 注意：V3.2 的 scale 为 fp32 (4B)，Indexer K 为 FP8（与 V4 的 FP4 区分），两个口径均为代码实证的精确值

### 7.4 三代对比与压缩路线

```shell
# V3.2 → V4-Flash (÷13.7): 序列维压缩 (61 条 → 5.4 条主 KV) + Indexer FP4 化
48068 / 3514.25 ≈ 13.7
# V4-Flash → V4.1-Flash (÷3.9): 跨层复用 (41 层 → 4 源层) + 主 KV FP8 → FP4
3514.25 / 890 ≈ 3.95，对应论文 "roughly 1/4 of DeepSeek-V4-Flash"
# 全程
48068 / 890 ≈ 54 倍
```

> 详细推导见 `DeepSeek_Global_KV_Cache_计算分析.md`

## 参考

- DeepInfer (本文精度口径) https://github.com/deepseek-ai/DeepInfer ；本地 `repos/inference/DeepInfer` @ cdd32f0；DSpark 见 `doc/inference_deployment_qa.md` 的 Speculative decoding 一节与 `model_executor/models/mtp/dflash.py`
- FlashMLA (Attention kernel) https://github.com/deepseek-ai/FlashMLA ；本地 `repos/kernels/FlashMLA` @ 98cea92
- DeepGEMM (MegaMoE / MQA logits / mega_mhc) https://github.com/deepseek-ai/DeepGEMM ；本地 `repos/kernels/DeepGEMM` @ 09e7d8e
- DeepSelect (Indexer 候选块 top-k) https://github.com/deepseek-ai/DeepSelect
- 官方推理参考实现 `deepseek-ai/DeepSeek-V4.1-Flash-1017` 仓内 `inference/model.py`、`inference/kernel.py`、`inference/engram.py`
- 模型参数 https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/raw/main/config.json
- 技术报告 DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression (§2 CSA2/CED, §2.4.4 FP4 Main KV Cache, §3.2.2 Bounded Replay)
- SWA bounded replay (SGLang/Miles Day-0) https://www.lmsys.org/blog/2026-09-10-deepseek-v41/
- 其他引擎口径：vLLM `recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml`；SGLang `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx`；T-HEAD https://modelscope.cn/models/T-HEAD/DeepSeek-V4.1-Flash-1017-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken
- 同系列分析 `deepseek_v3_2.md` (本文格式基准)、`deepseek_v4_0_flash.md`
