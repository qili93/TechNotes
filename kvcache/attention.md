# Attention 算法演进：四种技术流派

```mermaid
flowchart TD
    %% ===== 流派①：KV Head 共享 =====
    subgraph S1["<span style='color:red; font-size:1.3em;'>路线一、KV Head 共享</span>"]
        direction TB
        MHA["<b>Multi-Head Attention (MHA) 2017-06</b><br/>旗舰模型：ChatGPT 2022-11"]
        MQA["<b>Multi-Query Attention (MQA) 2019-11</b><br/>旗舰模型：PaLM 2022-04"]
        GQA["<b>Group-Query Attention (GQA) 2023-05</b><br/>旗舰模型：LLaMA2-70B 2023-07"]
        MHA --KVHead=1 精度损失极高--> MQA --典型 Hkv:Hq=8:1 精度有损--> GQA
    end

    %% ===== 流派②：滑动窗口 =====
    subgraph S2["<span style='color:red; font-size:1.3em;'>路线二、滑动窗口</span>"]
        direction TB
        SWA["<b>Sliding Windows Attn(SWA) 2020-04</b><br/>旗舰模型 Mistral(GQA) 2023-09"]
        HSWA["<b>Hybrid SWA（SWA+Full 交替） 2024-06</b><br/>旗舰模型 Gemma-3 2025-03<br/>MiMo-V2.5-Pro 2026-04"]
        SWA --混合 Full 层，降低精度损失--> HSWA
    end

    %% ===== 流派③：DeepSeek 低秩压缩 → 稀疏选择 → KV 压缩 → 跨层复用 =====
    subgraph S3["<span style='color:red; font-size:1.3em;'>路线三、DeepSeek 系列</span>"]
        direction TB
        MLA["<b>Multi-Head Latent Attn (MLA) 2024-05</b><br/>旗舰模型 DeepSeek-V2 2024-05 <br/> DeepSeek-V3 2024-12-16"]
        DSA["<b>DeepSeek Sparse Attn (DSA) 2025-09</b><br/>旗舰模型 DeepSeek-V3.2 2025-09"]
        CSA["<b>Compress Sparse Attn (CSA) 2026-04</b><br/>旗舰模型 DeepSeek-V4 2026-04"]
        CSA2["<b>Compress Sparse Attn 2 (CSA2) 2026-09</b><br/>旗舰模型 V4.1-Flash 2026-09"]
        MLA --TopK 选择有效 token--> DSA --Token 压缩，压缩比 4/128--> CSA --跨层复用，40 层只 3+1 层有效--> CSA2
    end

    %% ===== 流派④：线性 Attn（去 softmax，外积 K⊗V 压缩历史，序列无关） =====
    subgraph S4["<span style='color:red; font-size:1.3em;'>路线四、线性 Attention</span>"]
        direction TB
        Linear["<b>Linear Attn 2020-06</b><br/>旗舰模型 MinMax-Text-01 2025-01"]
        DeltaNet["<b>DeltaNet 2021-02</b><br/>无大规模 LLM 模型落地（仅研究）"]
        GDN["<b>Gated DeltaNet (GDN) 2024-12</b><br/>Qwen3-Next 2025-09 / Qwen3.5 2026-02"]
        KDA["<b>Kimi Delta Attn (KDA) 2025-10</b><br/>Kimi-Linear 2025-11 / Kimi-K3 2026-07"]
        GDN2["<b>Gated DeltaNet (GDN2) 2026-05</b><br/>暂无旗舰模型（研究阶段 by NVIDIA Lab）"]
        EDA["<b>Erase-then-Delta-Attn (EDA) 2026-06</b><br/>暂无旗舰模型（研究阶段 by Qwen Team）"]
        Linear --先清除，再写入--> DeltaNet --引入衰减系数 alpha --> GDN --细化衰减系数 alpha --> KDA --擦除和写入强度 beta 分离--> GDN2 --增加独立擦除地址，定向擦除--> EDA
    end

    %% ===== subgraph 之间的连接线（对应原 PPT 顶部横向主干 + 中列纵向主干） =====
    Linear --记忆无衰减，长文本精度下降--> MHA
    MHA --低秩压缩，计算还原，表达无损--> MLA
    GQA --滑动窗口，减少可见 token 数量--> SWA

    classDef title fill:#1f4e79,color:#fff,font-weight:bold,font-size:16px;
    class Title title;
    linkStyle 11 stroke:#888,stroke-width:1.5px,stroke-dasharray:4 4;
    linkStyle 12 stroke:#888,stroke-width:1.5px,stroke-dasharray:4 4;
    linkStyle 13 stroke:#888,stroke-width:1.5px,stroke-dasharray:4 4;
```

## 路线说明 

| 路线 | 演进链 | 核心思路 |
|------|--------|----------|
| 路线① | MHA → MQA → GQA | 减少 KV HeadNum 头数，典型 GQA `Hq:Hkv = 8:1` |
| 路线② | SWA → Hybrid SWA | 减少可见 token 数量，超过 `window_size` 窗口后丢弃 |
| 路线③ | MLA → DSA → CSA → CSA2 | 低秩压缩表达无损 → 稀疏选择降访存 → KV 压缩 → 跨层复用（DeepSeek 系） |
| 路线④ | Linear → DeltaNet → GDN → KDA → GDN2 → EDA | 线性，去掉 softmax，依靠外积 (K⊗V) 压缩历史，序列无关 |

## 路线③（DeepSeek）四项关键技术

1. **低秩压缩，表达无损** — MLA（2024-05）
2. **TopK 选择有效 token** — DSA（2025-09）
3. **Token 压缩，压缩比 4/128** — CSA（2026-04）
4. **跨层复用，40 层只 3+1 层有效** — CSA2（2026-09）
