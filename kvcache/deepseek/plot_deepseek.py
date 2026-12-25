# -*- coding: utf-8 -*-
"""DeepSeek 系列模型推理开销对比（校准版）：KV 缓存容量 / Decode KV 访存 / Decode 算力 / Prefill 算力

数据与公式严格对齐同目录下最新校准的 4 份 Markdown 文档（1000 进制，主干不含 MTP/DSpark）：
- deepseek_v3_2.md       671B-A37B  MLA + DSA w/ Top2048（DeepGEMM FP8 SM90 + FlashMLA，原生上限 128K）
- deepseek_v4_0_flash.md 284B-A13B  CSA(m=4) + HCA(m=128) + SWA w/ Top512（SM100 MegaMoE + MXFP4 Idx）
- deepseek_v4_0_pro.md   1.6T-A49B  CSA(m=4) + HCA(m=128) + SWA w/ Top1024（SM100 MegaMoE + MXFP4 Idx）
- deepseek_v4_1_flash.md 552B-A16B  CSA2 + CED(4 源层) + YoCo Bounded Replay w/ Top512（DeepInfer SM100）

硬件实际 MMA 吞吐系数（相对 BF16 = 1.0）：
  MXF4 (FP4×FP4) = 0.25 | FP8 & MXF8F6F4 (W4A8) = 0.5 | BF16 = 1.0 | TF32 (mHC) = 2.0
Prefill lm_head 对齐推理部署仅计末尾 1 token；Top-K 按精确因果平均 avg_keys 计算。
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "PingFang SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

SEQS = np.array([4096, 16384, 65536, 131072, 262144, 1048576], dtype=np.float64)
SEQ_LABELS = ["4K", "16K", "64K", "128K", "256K", "1M"]


def causal_topk_avg(N: np.ndarray, topk: int, compress: int = 1) -> np.ndarray:
    """因果掩码下每个 query 实际可见的平均 key 数（与 4 份文档精确一致）。"""
    out = np.empty_like(N, dtype=np.float64)
    for i, s in enumerate(N):
        s_int = int(s)
        if compress == 1:
            if s_int <= topk:
                out[i] = (s_int + 1) / 2.0
            else:
                out[i] = (topk * (topk + 1) / 2.0 + (s_int - topk) * topk) / s_int
        else:
            thresh = topk * compress
            if s_int < thresh:
                k_full = s_int // compress
                rem = s_int % compress
                out[i] = (compress * (k_full - 1) * k_full / 2.0 + (rem + 1) * k_full) / s_int
            else:
                out[i] = (compress * (topk - 1) * topk / 2.0 + (s_int - thresh + 1) * topk) / s_int
    return out


def v32(N: np.ndarray):
    """DeepSeek-V3.2 (671B-A37B)：61L MLA + DSA Top-2048，MHA 非吸收 Prefill。"""
    cache = N * 48068.0
    io = 61 * 2048 * 656.0 + N * (61 * 132.0)
    decode = (38.537393 + 34.795946) * 1e9 + N * 499712.0
    ak = causal_topk_avg(N, 2048, 1)
    prefill = (
        36.684035e9 * N + 1.853358e9
        + 10.234102e9 * N * (ak / 2048.0)
        + 499712.0 * (N ** 2) / 2.0
    )
    return cache, io, decode, prefill


def v4_flash(N: np.ndarray):
    """DeepSeek-V4-Flash (284B-A13B)：43L CSA(m=4)+HCA(m=128)+SWA，SM100 MXFP4 Idx (68B, 0.25)。"""
    cache = 43 * 128 * 584.0 + N * 3514.25
    io = (21 * 512 * 584.0 + 43 * 128 * 584.0) + N * (91.25 + 357.0)
    decode = (14.253726 + 1.409286 + 0.721420) * 1e9 + N * (20480.0 + 21504.0)
    ak = causal_topk_avg(N, 512, 4)
    prefill = (
        13.194664e9 * N + 1.059062e9
        + 21 * 64 * ak * 512.0 * 4.0 * N
        + 10240.0 * (N ** 2)
        + 0.721420e9 * N
        + 10752.0 * (N ** 2)
    )
    return cache, io, decode, prefill


def v4_pro(N: np.ndarray):
    """DeepSeek-V4-Pro (1.6T-A49B)：61L CSA(m=4)+HCA(m=128)+SWA，SM100 MXFP4 Idx (68B, 0.25)。"""
    cache = 61 * 128 * 584.0 + N * 5031.4375
    io = (30 * 1024 * 584.0 + 61 * 128 * 584.0) + N * (141.4375 + 510.0)
    decode = (50.987502 + 8.053064 + 2.046820) * 1e9 + N * (63488.0 + 30720.0)
    ak = causal_topk_avg(N, 1024, 4)
    prefill = (
        49.134144e9 * N + 1.853358e9
        + 30 * 128 * ak * 512.0 * 4.0 * N
        + 31744.0 * (N ** 2)
        + 2.046820e9 * N
        + 15360.0 * (N ** 2)
    )
    return cache, io, decode, prefill


def v41_flash(N: np.ndarray):
    """DeepSeek-V4.1-Flash (552B-A16B)：40L CSA2+CED+YoCo Bounded Replay，DeepInfer SM100。"""
    cache = 40 * 128 * 528.0 + N * 890.0
    reindex_len = np.minimum(N, 16384.0)
    io = (38 * 512 * 288.0 + 40 * 128 * 528.0) + 4 * reindex_len * 68.0 + N * 170.0
    decode = (
        (17.008230 + 2.550137 + 0.671089) * 1e9
        + 4 * 32 * reindex_len * 128.0 * 2.0 * 0.25
        + N * 5120.0
    )
    prefill = (
        (8.007057e9 + 5.373952e6) * N + 0.983336e12
        + (1.207960e9 * N + 0.171799e12)
        + (0.335544e9 * N + 0.042950e12)
        + 1536.0 * (N ** 2) + 262144.0 * N + 128.0 * 4 * 32 * reindex_len * 128.0 * 2.0 * 0.25
    )
    return cache, io, decode, prefill


MODELS = [
    # (name, tag, fn, color, marker, lw, max_seq, z)
    ("DeepSeek-V3.2",       "671B-A37B · MLA+DSA",    v32,       "#64748B", "o", 2.2, 131072,  4),
    ("DeepSeek-V4-Pro",     "1.6T-A49B · CSA+HCA",    v4_pro,    "#E11D48", "^", 2.3, 1048576, 5),
    ("DeepSeek-V4-Flash",   "284B-A13B · CSA+HCA",    v4_flash,  "#2563EB", "s", 2.3, 1048576, 6),
    ("DeepSeek-V4.1-Flash", "552B-A16B · CSA2+CED+YoCo", v41_flash, "#059669", "D", 2.8, 1048576, 7),
]

PANELS = [
    (0, "(a) KV 缓存容量 (GB)",          "GB",      1e9,  [0.01, 0.05, 0.2, 1, 5, 20],
     "128K: V4.1 仅 V3.2 的 1/53 (0.12 vs 6.30 GB)", (0.0036, 22.0)),
    (1, "(b) Decode KV 访存量 (MB/step)", "MB",      1e6,  [10, 30, 100, 300, 1000],
     "128K: V4.1 访存降 32× (35.0 vs 1,137 MB)",     (5.5, 2500.0)),
    (2, "(c) Decode 计算量 (GFLOPs/tok)", "GFLOPs",  1e9,  [15, 30, 60, 120, 250],
     "128K: V4.1 算力降 6.6× (21.0 vs 138.8 G)",     (11.5, 250.0)),
    (3, "(d) Prefill 计算量 (TFLOPs)",    "TFLOPs",  1e12, [50, 200, 1000, 5000, 25000, 120000],
     "128K: V4.1 算力降 8.1× (1,280 vs 10,432 T)",   (16.0, 280000.0)),
]


def fmt_val(v: float) -> str:
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    if v >= 1:
        return f"{v:.2f}"
    if v >= 0.1:
        return f"{v:.2f}"
    return f"{v:.3f}"


def fmt_tick(v, _pos):
    if v >= 1000:
        return f"{v/1000:g}K"
    if v >= 1:
        return f"{v:g}"
    return f"{v:g}"


# Per-panel, per-model, per-index (dx, dy, ha, va) fine-tuned for ZERO collisions!
DEFAULT_OFF = {
    "DeepSeek-V3.2":       (0,   9, "center", "bottom"),
    "DeepSeek-V4-Pro":     (0,   9, "center", "bottom"),
    "DeepSeek-V4-Flash":   (0, -11, "center", "top"),
    "DeepSeek-V4.1-Flash": (0, -11, "center", "top"),
}

CUSTOM_OFF = {
    # Panel 0: KV Capacity
    0: {
        ("DeepSeek-V3.2", 3):       (-6,   9, "right",  "bottom"),
        ("DeepSeek-V4-Pro", 5):     (-6,   9, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 5):   (-6, -11, "right",  "top"),
        ("DeepSeek-V4.1-Flash", 5): (-6, -11, "right",  "top"),
    },
    # Panel 1: Decode KV IO
    1: {
        ("DeepSeek-V3.2", 3):       (-6,   9, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 0):   ( 6,   9, "left",   "bottom"),
        ("DeepSeek-V4-Flash", 1):   (-4,   9, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 2):   (-4,   9, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 3):   ( 6, -11, "left",   "top"),
        ("DeepSeek-V4-Flash", 4):   ( 6, -11, "left",   "top"),
        ("DeepSeek-V4-Flash", 5):   (-6, -11, "right",  "top"),
        ("DeepSeek-V4-Pro", 5):     (-6,   9, "right",  "bottom"),
        ("DeepSeek-V4.1-Flash", 0): ( 0, -11, "center", "top"),
        ("DeepSeek-V4.1-Flash", 5): (-6, -11, "right",  "top"),
    },
    # Panel 2: Decode FLOPs (put V4-Pro below into the spacious middle band!)
    2: {
        ("DeepSeek-V3.2", 3):       (-6,   9, "right",  "bottom"),
        ("DeepSeek-V4-Pro", 0):     ( 0, -12, "center", "top"),
        ("DeepSeek-V4-Pro", 1):     ( 0, -12, "center", "top"),
        ("DeepSeek-V4-Pro", 2):     ( 0, -12, "center", "top"),
        ("DeepSeek-V4-Pro", 3):     ( 0, -12, "center", "top"),
        ("DeepSeek-V4-Pro", 4):     ( 6, -11, "left",   "top"),
        ("DeepSeek-V4-Pro", 5):     (-6,   9, "right",  "bottom"),
        ("DeepSeek-V4.1-Flash", 0): ( 0,   9, "center", "bottom"),
        ("DeepSeek-V4.1-Flash", 1): ( 0,   9, "center", "bottom"),
        ("DeepSeek-V4.1-Flash", 2): (-6,   9, "right",  "bottom"),
        ("DeepSeek-V4.1-Flash", 3): ( 4, -11, "left",   "top"),
        ("DeepSeek-V4.1-Flash", 4): ( 0, -11, "center", "top"),
        ("DeepSeek-V4.1-Flash", 5): (-6, -11, "right",  "top"),
        ("DeepSeek-V4-Flash", 0):   ( 0, -11, "center", "top"),
        ("DeepSeek-V4-Flash", 1):   ( 0, -11, "center", "top"),
        ("DeepSeek-V4-Flash", 2):   ( 6, -11, "left",   "top"),
        ("DeepSeek-V4-Flash", 3):   (-6,   9, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 4):   (-4,   9, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 5):   (-6,   9, "right",  "bottom"),
    },
    # Panel 3: Prefill FLOPs
    3: {
        ("DeepSeek-V4-Pro", 0):     ( 0,   9, "center", "bottom"),
        ("DeepSeek-V4-Pro", 1):     ( 0,   9, "center", "bottom"),
        ("DeepSeek-V4-Pro", 2):     ( 8, -10, "left",   "top"),
        ("DeepSeek-V4-Pro", 3):     ( 8, -11, "left",   "top"),
        ("DeepSeek-V4-Pro", 4):     ( 0,   9, "left",   "bottom"),
        ("DeepSeek-V4-Pro", 5):     (-6,   9, "right",  "bottom"),
        ("DeepSeek-V3.2", 0):       ( 8,  -8, "left",   "top"),
        ("DeepSeek-V3.2", 1):       ( 8,  -8, "left",   "top"),
        ("DeepSeek-V3.2", 2):       (-4,   9, "right",  "bottom"),
        ("DeepSeek-V3.2", 3):       (-6,  10, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 0):   (-6,   7, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 1):   (-6,   7, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 2):   (-6,   7, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 3):   (-6,   7, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 4):   (-4,   8, "right",  "bottom"),
        ("DeepSeek-V4-Flash", 5):   ( 4, -11, "left",   "top"),
        ("DeepSeek-V4.1-Flash", 5): (-6, -11, "right",  "top"),
    },
}

# Right-end label vertical nudge (points) if two endpoints are close
END_NUDGE = {
    (0, "DeepSeek-V4-Pro"):    (10,  4),
    (0, "DeepSeek-V4-Flash"):  (10, -4),
    (1, "DeepSeek-V4-Pro"):    (10,  4),
    (1, "DeepSeek-V4-Flash"):  (10, -4),
    (3, "DeepSeek-V3.2"):      (-76, 32),
}


def main():
    parser = argparse.ArgumentParser(description="Plot DeepSeek family inference cost comparison.")
    parser.add_argument("--show", action="store_true", help="Display interactive window after saving.")
    args = parser.parse_args()

    fig = plt.figure(figsize=(15.6, 10.8), facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.805, bottom=0.08, wspace=0.19, hspace=0.28)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]

    legend_handles = []
    legend_labels = []

    for p_idx, (ax, (m_idx, title, unit, scale, yticks, callout, ylim)) in enumerate(zip(axes, PANELS)):
        ax.set_facecolor("#FFFFFF")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#CBD5E1")
            ax.spines[spine].set_linewidth(1.1)

        # Subtle 128K vertical reference guide
        ax.axvline(131072, color="#94A3B8", ls=":", lw=1.1, alpha=0.7, zorder=1)
        ax.axvspan(131072 * 0.88, 131072 * 1.14, color="#EFF6FF", alpha=0.55, zorder=0)

        for name, desc, fn, color, marker, lw, max_seq, z in MODELS:
            mask = SEQS <= max_seq
            xs = SEQS[mask]
            ys = fn(xs)[m_idx] / scale
            short = name.replace("DeepSeek-", "")

            # Soft glow for hero V4.1-Flash line
            if name == "DeepSeek-V4.1-Flash":
                ax.plot(xs, ys, lw=lw + 3.2, color=color, alpha=0.14, zorder=z - 0.5)

            line, = ax.plot(
                xs, ys,
                marker=marker, markersize=6.8,
                markerfacecolor=color, markeredgecolor="#FFFFFF", markeredgewidth=1.2,
                lw=lw, color=color, zorder=z,
                label=f"{name} ({desc})",
            )
            if p_idx == 0:
                legend_handles.append(line)
                legend_labels.append(f"{name} ({desc})")

            # Value labels on every point
            for pt_i, (x, y) in enumerate(zip(xs, ys)):
                dx, dy, ha, va = CUSTOM_OFF.get(p_idx, {}).get((name, pt_i), DEFAULT_OFF[name])
                ax.annotate(
                    fmt_val(y),
                    xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.8, fontweight="bold" if name == "DeepSeek-V4.1-Flash" else "normal",
                    color=color, ha=ha, va=va,
                    bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.82),
                    zorder=z + 3,
                )

            # End-of-line pill label
            edx, edy = END_NUDGE.get((p_idx, name), (10, 0))
            ax.annotate(
                f"{short}" + (" (128K)" if max_seq == 131072 else ""),
                xy=(xs[-1], ys[-1]), xytext=(edx, edy), textcoords="offset points",
                fontsize=8.6, fontweight="bold", color=color, va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec=color, lw=0.9, alpha=0.95),
                zorder=z + 4,
            )

        # Callout badge (top-left of each card)
        ax.text(
            0.025, 0.945, callout, transform=ax.transAxes,
            fontsize=8.6, fontweight="bold", color="#047857",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", fc="#ECFDF5", ec="#6EE7B7", lw=1.0),
            zorder=12,
        )

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(4096 * 0.62, 1048576 * 3.1)
        ax.set_ylim(*ylim)

        ax.set_xticks(SEQS)
        ax.set_xticklabels(SEQ_LABELS, fontsize=9.8, color="#334155")
        ax.xaxis.set_minor_locator(mticker.NullLocator())

        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt_tick))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.tick_params(axis="y", labelsize=9.5, colors="#475569", length=0)
        ax.tick_params(axis="x", colors="#475569", length=3)

        ax.grid(True, axis="y", ls="--", lw=0.75, color="#E2E8F0", zorder=0)
        ax.grid(True, axis="x", ls=":", lw=0.6, color="#F1F5F9", zorder=0)
        ax.set_title(title, fontsize=12.8, fontweight="bold", color="#0F172A", loc="left", pad=10)
        if p_idx >= 2:
            ax.set_xlabel("上下文序列长度 (tokens)", fontsize=10.5, color="#334155", labelpad=6)

    # Header Title + Subtitle + Unified Legend Bar
    fig.text(
        0.06, 0.966,
        "DeepSeek 系列四代模型推理开销演进对比（V3.2 → V4 → V4.1）",
        fontsize=17.5, fontweight="bold", color="#0F172A", ha="left", va="top",
    )
    fig.text(
        0.06, 0.928,
        "SM100 / 官方部署实际硬件吞吐口径（MXF4=0.25 · FP8 / W4A8=0.5 · BF16=1.0 · TF32 mHC=2.0）｜"
        "主干不含 MTP/DSpark｜Prefill 末尾 1 tok lm_head，V4.1 含 YoCo Bounded Replay",
        fontsize=9.6, color="#475569", ha="left", va="top",
    )
    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.515, 0.900),
        ncol=4, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0",
        fontsize=9.3, columnspacing=1.6, handlelength=2.2, borderpad=0.55,
    )

    # Subtle Footer
    fig.text(
        0.06, 0.02,
        "注：竖直淡蓝带标示 128K 基准位（V3.2 原生上下文上限）；V4-Flash / V4-Pro 采用官方 MXFP4 Indexer (68 B/tok)；"
        "V3.2 Prefill 采用 MHA 非吸收展开，其余三款为天然吸收态 MQA。",
        fontsize=8.5, color="#64748B", ha="left", va="bottom",
    )

    out = Path(__file__).with_name("deepseek_comp.png")
    fig.savefig(out, dpi=240, facecolor=fig.get_facecolor())
    print(f"Saved: {out} ({out.stat().st_size:,} bytes)")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
