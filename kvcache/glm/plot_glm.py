# -*- coding: utf-8 -*-
"""GLM-5 系列 5 模型推理开销演进对比（Blackwell SM100 校准版）：
KV 缓存容量 / Decode KV 访存 / Decode 算力 / Prefill 算力

数据与公式严格对齐同目录下 5 份 Blackwell 校准 Markdown 文档（1000 进制，主干不含 MTP）：
- GLM-5.1.md       744B-A40B  78L MLA + Full DSA (78L)          — Blackwell NVFP4 + fp8_ds_mla (656 B), 原生上限 202K
- GLM-5.2.md       744B-A40B  78L MLA + IndexShare (21 Full)    — Blackwell NVFP4 + fp8_ds_mla (656 B), 1M
- GLM-5.3.md       744B-A40B  78L MLA + IndexShare (21 Full)    — Official FP8 SM100 + fp8_ds_mla (656 B), 1M
- GLM-5.3-Flash.md 320B-A18B  45L 34 KDA + 11 DSA(NoPE,kpool=4) — Official FP8 (KDA BF16) + TRT-LLM FP8 KV (512 B), 1M
- GLM-5.4.md       754B Loop  78L→106L Dual-Bank (w=128)        — Official MXFP8 (1×32) + nvfp4_ds_mla (352 B), 1M

Blackwell SM100 实际硬件 MMA 吞吐系数（相对 BF16 = 1.0）：
  NVFP4 W4A4 = 0.25 | FP8 / MXFP8 W8A8 = 0.5 | BF16 = 1.0 | TF32 (mHC) = 2.0
Prefill lm_head 对齐线上部署仅计末尾 1 token；Top-K 按精确因果平均 avg_keys 计算。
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


def causal_topk_avg(N: np.ndarray, topk: int) -> np.ndarray:
    out = np.empty_like(N, dtype=np.float64)
    for i, s in enumerate(N):
        s_int = int(s)
        if s_int <= topk:
            out[i] = (s_int + 1) / 2.0
        else:
            out[i] = topk - topk * (topk - 1) / (2.0 * s_int)
    return out


def glm51(N: np.ndarray):
    """GLM-5.1 (744B-A40B): Blackwell NVFP4 (MoE W4A4 + Attn BF16) + fp8_ds_mla 656B, 78L Full Idx."""
    cache = N * 61464.0
    io = 78 * np.minimum(N, 2048.0) * 656.0 + N * (78 * 132.0)
    decode = (43.448085 + 22.246588) * 1e9 + N * 319488.0
    ak = causal_topk_avg(N, 2048)
    prefill = (
        41.544919e9 * N + 1.903165e9
        + 78 * 64 * ak * 512.0 * 2.0 * N
        + 319488.0 * N * (N + 1.0) / 2.0
    )
    return cache, io, decode, prefill


def glm52(N: np.ndarray):
    """GLM-5.2 (744B-A40B): Blackwell NVFP4 + fp8_ds_mla 656B, IndexShare 21 Full Idx."""
    cache = N * 53940.0
    io = 78 * np.minimum(N, 2048.0) * 656.0 + N * (21 * 132.0)
    decode = (42.380259 + 22.246588) * 1e9 + N * 86016.0
    ak = causal_topk_avg(N, 2048)
    prefill = (
        40.477094e9 * N + 1.903165e9
        + 78 * 64 * ak * 512.0 * 2.0 * N
        + 86016.0 * N * (N + 1.0) / 2.0
    )
    return cache, io, decode, prefill


def glm53(N: np.ndarray):
    """GLM-5.3 (744B-A40B): Official FP8 SM100 (full linear) + fp8_ds_mla 656B, IndexShare 21 Full Idx."""
    cache = N * 53940.0
    io = 78 * np.minimum(N, 2048.0) * 656.0 + N * (21 * 132.0)
    decode = (41.373889 + 22.246588) * 1e9 + N * 86016.0
    ak = causal_topk_avg(N, 2048)
    prefill = (
        39.470724e9 * N + 1.903165e9
        + 78 * 64 * ak * 512.0 * 2.0 * N
        + 86016.0 * N * (N + 1.0) / 2.0
    )
    return cache, io, decode, prefill


def glm53_flash(N: np.ndarray):
    """GLM-5.3-Flash (320B-A18B): 34 KDA (BF16) + 11 DSA-NoPE (TRT-LLM FP8 512B, kpool=4) + mHC."""
    kda_state = 147619840.0
    cache = kda_state + N * 5995.0
    io = 11 * np.minimum(N, 2048.0) * 512.0 + kda_state + N * (11 * 132.0 / 4.0)
    decode = (22.463136 + 2.952790 + 0.213910) * 1e9 + N * 11264.0
    ak = causal_topk_avg(N, 2048)
    prefill = (
        21.194359e9 * N + 1.268777e9
        + 11 * 64 * ak * 512.0 * 2.0 * N
        + 0.249561e9 * N
        + 11264.0 * N * (N + 1.0) / 2.0
    )
    return cache, io, decode, prefill


def glm54(N: np.ndarray):
    """GLM-5.4 (754B Loop): 78L->106L exec, Native MXFP8 (1x32) + Dual-Bank nvfp4_ds_mla (352B, w=128)."""
    win_bank = 28 * 128 * 352.0
    cache = win_bank + N * 30228.0
    io = (106 * np.minimum(N, 2048.0) + 28 * np.minimum(N, 128.0)) * 352.0 + N * (21 * 132.0)
    decode = (55.595922 + 30.731833) * 1e9 + N * 86016.0
    ak_top = causal_topk_avg(N, 2048)
    ak_swa = causal_topk_avg(N, 128)
    prefill = (
        53.692757e9 * N + 1.903165e9
        + (106 * ak_top + 28 * ak_swa) * 64 * 512.0 * 2.0 * N
        + 86016.0 * N * (N + 1.0) / 2.0
    )
    return cache, io, decode, prefill


MODELS = [
    # (name, tag, fn, color, marker, lw, ls, max_seq, z)
    ("GLM-5.1",       "744B NVFP4 · Full 78L DSA",        glm51,       "#64748B", "o", 2.1, "-",  131072,  4),
    ("GLM-5.2",       "744B NVFP4 · IndexShare 21L",      glm52,       "#2563EB", "s", 2.2, "--", 1048576, 5),
    ("GLM-5.3",       "744B FP8 · IndexShare 21L",        glm53,       "#D97706", "^", 2.2, "-",  1048576, 6),
    ("GLM-5.4",       "754B Loop 106L · MXFP8+FP4 KV",    glm54,       "#E11D48", "P", 2.6, "-",  1048576, 7),
    ("GLM-5.3-Flash", "320B 34KDA+11DSA · TRT-LLM FP8",   glm53_flash, "#059669", "D", 2.7, "-",  1048576, 8),
]

PANELS = [
    (0, "(a) KV 缓存容量 (GB)",          "GB",     1e9,  [0.1, 0.3, 1, 3, 10, 30, 80],
     "128K: 5.4 Loop 降 44% (3.96 vs 7.07 GB) · 5.3-Flash 仅 0.93 GB", (0.085, 98.0)),
    (1, "(b) Decode KV 访存量 (MB/step)", "MB",     1e6,  [80, 150, 300, 600, 1500, 3500],
     "128K: 5.4 (441 MB) < 5.3 (468 MB) · 5.3-Flash 仅 207 MB",        (65.0, 5200.0)),
    (2, "(c) Decode 计算量 (GFLOPs/tok)", "GFLOPs", 1e9,  [20, 40, 80, 140, 220],
     "128K: 5.4 106L (97.6G) · 5.3 (74.9G) · 5.3-Flash 仅 27.1G",       (18.0, 245.0)),
    (3, "(d) Prefill 计算量 (TFLOPs)",    "TFLOPs", 1e12, [100, 500, 2000, 10000, 50000, 150000],
     "128K: 5.4 106L (9,657 T) · 5.3 (7,274 T) · 5.3-Flash 仅 3,099 T", (58.0, 230000.0)),
]


def fmt_val(v: float) -> str:
    if v >= 1000:
        return f"{v:,.0f}"
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.1f}"
    return f"{v:.2f}"


def fmt_tick(v, _pos):
    if v >= 1000:
        return f"{v/1000:g}K"
    return f"{v:g}"


# Careful per-panel label placements to guarantee ZERO collisions (note GLM-5.2 & GLM-5.3 overlap on KV panels!)
SKIP_LABELS = {
    (0, "GLM-5.2"),  # identical KV capacity to GLM-5.3 (53,940 B/tok)
    (1, "GLM-5.2"),  # identical Decode KV IO to GLM-5.3
}

DEFAULT_OFF = {
    "GLM-5.1":       (0,   9, "center", "bottom"),
    "GLM-5.2":       (0,   9, "center", "bottom"),
    "GLM-5.3":       (0, -11, "center", "top"),
    "GLM-5.4":       (0, -11, "center", "top"),
    "GLM-5.3-Flash": (0, -11, "center", "top"),
}

CUSTOM_OFF = {
    0: {
        ("GLM-5.1", 0):       (-5,  9, "right",  "bottom"),
        ("GLM-5.1", 1):       (-5,  9, "right",  "bottom"),
        ("GLM-5.1", 2):       (-5,  9, "right",  "bottom"),
        ("GLM-5.1", 3):       (-6, 10, "right",  "bottom"),
        ("GLM-5.3", 0):       ( 7, -8, "left",   "top"),
        ("GLM-5.3", 1):       ( 7, -8, "left",   "top"),
        ("GLM-5.3", 2):       ( 7, -8, "left",   "top"),
        ("GLM-5.3", 3):       (-5,-11, "right",  "top"),
        ("GLM-5.3", 4):       ( 0,  9, "center", "bottom"),
        ("GLM-5.3", 5):       (-6,  9, "right",  "bottom"),
        ("GLM-5.4", 0):       ( 8,-10, "left",   "top"),
        ("GLM-5.4", 1):       ( 5,-10, "left",   "top"),
        ("GLM-5.4", 2):       ( 5,-10, "left",   "top"),
        ("GLM-5.4", 3):       ( 5,-10, "left",   "top"),
        ("GLM-5.4", 4):       ( 5,-10, "left",   "top"),
        ("GLM-5.4", 5):       (-6,-11, "right",  "top"),
        ("GLM-5.3-Flash", 0): (-6,-10, "right",  "top"),
        ("GLM-5.3-Flash", 5): (-6,-11, "right",  "top"),
    },
    1: {
        ("GLM-5.1", 0):       ( 8,  6, "left",   "bottom"),
        ("GLM-5.1", 1):       (-4,  9, "right",  "bottom"),
        ("GLM-5.1", 2):       (-4,  9, "right",  "bottom"),
        ("GLM-5.1", 3):       (-6,  9, "right",  "bottom"),
        ("GLM-5.3", 0):       (-5, -9, "right",  "top"),
        ("GLM-5.3", 1):       ( 7, -9, "left",   "top"),
        ("GLM-5.3", 2):       (-5,  9, "right",  "bottom"),
        ("GLM-5.3", 3):       (-6,  9, "right",  "bottom"),
        ("GLM-5.3", 4):       (-5,  9, "right",  "bottom"),
        ("GLM-5.3", 5):       (-6,  9, "right",  "bottom"),
        ("GLM-5.4", 0):       ( 0,-11, "center", "top"),
        ("GLM-5.4", 1):       ( 4,-11, "left",   "top"),
        ("GLM-5.4", 2):       ( 6,-11, "left",   "top"),
        ("GLM-5.4", 3):       ( 6,-11, "left",   "top"),
        ("GLM-5.4", 4):       ( 6,-11, "left",   "top"),
        ("GLM-5.4", 5):       (-6,-11, "right",  "top"),
        ("GLM-5.3-Flash", 0): (-5,  9, "right",  "bottom"),
        ("GLM-5.3-Flash", 1): (-4,  9, "right",  "bottom"),
        ("GLM-5.3-Flash", 2): ( 0,-11, "center", "top"),
        ("GLM-5.3-Flash", 3): ( 0,-11, "center", "top"),
        ("GLM-5.3-Flash", 4): ( 0,-11, "center", "top"),
        ("GLM-5.3-Flash", 5): (-6,-11, "right",  "top"),
    },
    2: {
        ("GLM-5.4", 0):       ( 0,  9, "center", "bottom"),
        ("GLM-5.4", 1):       ( 0,  9, "center", "bottom"),
        ("GLM-5.4", 2):       (-5, 10, "right",  "bottom"),
        ("GLM-5.4", 3):       ( 6,-10, "left",   "top"),
        ("GLM-5.4", 4):       ( 0,  9, "center", "bottom"),
        ("GLM-5.4", 5):       (-6,  9, "right",  "bottom"),
        ("GLM-5.1", 0):       ( 0,  8, "center", "bottom"),
        ("GLM-5.1", 1):       ( 0,  8, "center", "bottom"),
        ("GLM-5.1", 2):       ( 8, -9, "left",   "top"),
        ("GLM-5.1", 3):       (-6, 10, "right",  "bottom"),
        ("GLM-5.3", 0):       ( 0,-11, "center", "top"),
        ("GLM-5.3", 1):       ( 0,-11, "center", "top"),
        ("GLM-5.3", 2):       ( 0,-11, "center", "top"),
        ("GLM-5.3", 3):       ( 0,-11, "center", "top"),
        ("GLM-5.3", 4):       ( 5,-11, "left",   "top"),
        ("GLM-5.3", 5):       (-6,-11, "right",  "top"),
        ("GLM-5.3-Flash", 5): (-6,-11, "right",  "top"),
    },
    3: {
        ("GLM-5.4", 0):       (-4,  9, "right",  "bottom"),
        ("GLM-5.4", 1):       (-4,  9, "right",  "bottom"),
        ("GLM-5.4", 2):       (-5,  9, "right",  "bottom"),
        ("GLM-5.4", 3):       (-6, 10, "right",  "bottom"),
        ("GLM-5.4", 4):       (-5,  9, "right",  "bottom"),
        ("GLM-5.4", 5):       (-6,  9, "right",  "bottom"),
        ("GLM-5.1", 0):       ( 9,  2, "left",   "center"),
        ("GLM-5.1", 1):       ( 9,  1, "left",   "center"),
        ("GLM-5.1", 2):       ( 9, -2, "left",   "center"),
        ("GLM-5.1", 3):       ( 9,-10, "left",   "top"),
        ("GLM-5.3", 0):       (-4,-11, "right",  "top"),
        ("GLM-5.3", 1):       (-4,-11, "right",  "top"),
        ("GLM-5.3", 2):       (-4,-11, "right",  "top"),
        ("GLM-5.3", 3):       (-4,-11, "right",  "top"),
        ("GLM-5.3", 4):       ( 6,-11, "left",   "top"),
        ("GLM-5.3", 5):       (-6,-11, "right",  "top"),
        ("GLM-5.3-Flash", 5): (-6,-11, "right",  "top"),
    },
}

# Skip nearly-identical GLM-5.2 point values on panels 2 & 3 (differs by only ~1.3% from GLM-5.3) to keep chart super clean!
SKIP_LABELS.update({(2, "GLM-5.2"), (3, "GLM-5.2")})

END_NUDGE = {
    (0, "GLM-5.1"): (10,  7),
    (0, "GLM-5.2"): (10,  9),
    (0, "GLM-5.3"): (10, -7),
    (0, "GLM-5.4"): (10, -4),
    (1, "GLM-5.2"): (10, 14),
    (1, "GLM-5.3"): (10,  0),
    (1, "GLM-5.4"): (10,-14),
    (2, "GLM-5.1"): (10,  4),
    (2, "GLM-5.4"): (10,  8),
    (2, "GLM-5.2"): (10, -2),
    (2, "GLM-5.3"): (10,-15),
    (3, "GLM-5.1"): (-72, 22),
    (3, "GLM-5.4"): (10, 10),
    (3, "GLM-5.2"): (10, -3),
    (3, "GLM-5.3"): (10,-16),
}


def main():
    parser = argparse.ArgumentParser(description="Plot GLM-5 series Blackwell inference cost comparison.")
    parser.add_argument("--show", action="store_true", help="Display interactive window after saving.")
    args = parser.parse_args()

    fig = plt.figure(figsize=(16.0, 11.0), facecolor="#F8FAFC")
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.97, top=0.795, bottom=0.08, wspace=0.19, hspace=0.28)
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(2)]

    legend_handles, legend_labels = [], []

    for p_idx, (ax, (m_idx, title, unit, scale, yticks, callout, ylim)) in enumerate(zip(axes, PANELS)):
        ax.set_facecolor("#FFFFFF")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for spine in ("left", "bottom"):
            ax.spines[spine].set_color("#CBD5E1")
            ax.spines[spine].set_linewidth(1.1)

        ax.axvline(131072, color="#94A3B8", ls=":", lw=1.1, alpha=0.7, zorder=1)
        ax.axvspan(131072 * 0.88, 131072 * 1.14, color="#EFF6FF", alpha=0.55, zorder=0)

        for name, desc, fn, color, marker, lw, ls, max_seq, z in MODELS:
            mask = SEQS <= max_seq
            xs = SEQS[mask]
            ys = fn(xs)[m_idx] / scale
            short = name.replace("GLM-", "")

            if name in ("GLM-5.4", "GLM-5.3-Flash"):
                ax.plot(xs, ys, lw=lw + 3.0, color=color, alpha=0.13, zorder=z - 0.5)

            line, = ax.plot(
                xs, ys,
                marker=marker, markersize=6.6,
                markerfacecolor=color, markeredgecolor="#FFFFFF", markeredgewidth=1.2,
                lw=lw, ls=ls, color=color, zorder=z,
                label=f"{name} ({desc})",
            )
            if p_idx == 0:
                legend_handles.append(line)
                legend_labels.append(f"{name} ({desc})")

            if (p_idx, name) not in SKIP_LABELS:
                for pt_i, (x, y) in enumerate(zip(xs, ys)):
                    dx, dy, ha, va = CUSTOM_OFF.get(p_idx, {}).get((name, pt_i), DEFAULT_OFF[name])
                    ax.annotate(
                        fmt_val(y),
                        xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=7.8, fontweight="bold" if name in ("GLM-5.4", "GLM-5.3-Flash") else "normal",
                        color=color, ha=ha, va=va,
                        bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.84),
                        zorder=z + 3,
                    )

            edx, edy = END_NUDGE.get((p_idx, name), (10, 0))
            pill_txt = f"{short}" + (" (202K)" if max_seq == 131072 else "")
            ax.annotate(
                pill_txt,
                xy=(xs[-1], ys[-1]), xytext=(edx, edy), textcoords="offset points",
                fontsize=8.4, fontweight="bold", color=color, va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.20", fc="#FFFFFF", ec=color, lw=0.9, alpha=0.95),
                zorder=z + 4,
            )

        ax.text(
            0.025, 0.945, callout, transform=ax.transAxes,
            fontsize=8.4, fontweight="bold", color="#047857",
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.34", fc="#ECFDF5", ec="#6EE7B7", lw=1.0),
            zorder=12,
        )

        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlim(4096 * 0.62, 1048576 * 3.3)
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

    fig.text(
        0.06, 0.968,
        "GLM-5 全系五代模型 Blackwell (SM100) 推理开销演进对比（GLM-5.1 → 5.4）",
        fontsize=17.5, fontweight="bold", color="#0F172A", ha="left", va="top",
    )
    fig.text(
        0.06, 0.930,
        "Blackwell SM100 实际硬件吞吐口径（NVFP4 W4A4=0.25 · FP8/MXFP8=0.5 · BF16=1.0 · mHC TF32=2.0）｜"
        "主干不含 MTP｜5.1/5.2/5.3 为 fp8_ds_mla 656B，5.3-Flash 为 TRT-LLM 512B，5.4 为 nvfp4_ds_mla 352B Dual-Bank",
        fontsize=9.3, color="#475569", ha="left", va="top",
    )
    fig.legend(
        legend_handles, legend_labels,
        loc="upper center", bbox_to_anchor=(0.515, 0.900),
        ncol=3, frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0",
        fontsize=9.1, columnspacing=1.5, handlelength=2.2, borderpad=0.55,
    )
    fig.text(
        0.06, 0.02,
        "注：竖直淡蓝带标示 128K 基准位；GLM-5.2 与 5.3 拥有相同的 IndexShare KV 布局（图中合并标注数值避免重叠），"
        "GLM-5.1 原生上下文上限为 202K（截断绘至 128K）；GLM-5.4 含 28 循环层 Pass 2 执行（共 106 执行层）。",
        fontsize=8.4, color="#64748B", ha="left", va="bottom",
    )

    out = Path(__file__).with_name("glm_model_comp.png")
    fig.savefig(out, dpi=240, facecolor=fig.get_facecolor())
    print(f"Saved: {out} ({out.stat().st_size:,} bytes)")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
