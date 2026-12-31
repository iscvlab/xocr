#!/usr/bin/env python3
"""Generate publication-grade vector-first (.svg + 300 DPI .png) figures for XOCR v3.0.0.

Zero third-party dependencies for SVG authoring (pure Python stdlib XML).
Optional PNG rasterization uses local headless Edge/Chrome + Pillow when available.
All numeric values trace directly to verified Open AEC, Local 0 CU RTX 5060 Ti,
and Colab A100/L4 benchmark receipts.
"""

import argparse
import html
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "docs" / "figures"

# Publication 2-ink muted palette (Anti-"AI Dashboard" standard)
WHITE = "#ffffff"
PANEL_BG = "#f8fafc"
PARETO_BG = "#eff6ff"
NAVY = "#1e3a5f"
CRIMSON = "#b91c1c"
INK = "#0f172a"
SLATE_700 = "#334155"
SLATE_600 = "#475569"
SLATE_400 = "#94a3b8"
SLATE_300 = "#cbd5e1"
SLATE_200 = "#e2e8f0"

FONT_SERIF = "Georgia, 'Times New Roman', serif"
FONT_SANS = "'Segoe UI', 'Helvetica Neue', Arial, sans-serif"
FONT_MONO = "'Cascadia Code', Consolas, 'DejaVu Sans Mono', monospace"


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _svg_open(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" role="img" aria-label="{_esc(title)}">',
        "<defs>",
        f'  <marker id="arr-navy" viewBox="0 0 10 10" refX="8.5" refY="5" '
        f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{NAVY}"/></marker>',
        f'  <marker id="arr-slate" viewBox="0 0 10 10" refX="8.5" refY="5" '
        f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{SLATE_700}"/></marker>',
        f'  <marker id="arr-muted" viewBox="0 0 10 10" refX="8.5" refY="5" '
        f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{SLATE_400}"/></marker>',
        f'  <marker id="arr-crimson" viewBox="0 0 10 10" refX="8.5" refY="5" '
        f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{CRIMSON}"/></marker>',
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="{WHITE}"/>',
    ]


def _text(
    x: float, y: float, text: str, *, size: float = 12, color: str = INK,
    weight: str = "400", anchor: str = "start", font: str = FONT_SANS,
    style: str = "normal",
) -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-size="{size}" '
        f'font-weight="{weight}" font-style="{style}" fill="{color}" '
        f'text-anchor="{anchor}">{_esc(text)}</text>'
    )


def _rect(
    x: float, y: float, w: float, h: float, *,
    fill: str = WHITE, stroke: str = SLATE_700, sw: float = 1.0,
    dash: str = "", rx: float = 0.0, opacity: float = 1.0,
) -> str:
    attrs = [
        f'x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}"',
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"',
    ]
    if dash:
        attrs.append(f'stroke-dasharray="{dash}"')
    if rx > 0:
        attrs.append(f'rx="{rx:.1f}"')
    if opacity < 1.0:
        attrs.append(f'fill-opacity="{opacity:.2f}"')
    return f"<rect {' '.join(attrs)}/>"


def _line(
    x1: float, y1: float, x2: float, y2: float, *,
    stroke: str = SLATE_700, sw: float = 1.0, dash: str = "", marker_end: str = "",
) -> str:
    attrs = [
        f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}"',
        f'stroke="{stroke}" stroke-width="{sw}"',
    ]
    if dash:
        attrs.append(f'stroke-dasharray="{dash}"')
    if marker_end:
        attrs.append(f'marker-end="url(#{marker_end})"')
    return f"<line {' '.join(attrs)}/>"


def _box_lines(
    x: float, y: float, w: float, h: float, title: str, subs: list[str], *,
    fill: str = WHITE, stroke: str = SLATE_700, sw: float = 1.1, dash: str = "",
    title_color: str = INK, mono_subs: bool = False,
) -> list[str]:
    els = [_rect(x, y, w, h, fill=fill, stroke=stroke, sw=sw, dash=dash, rx=2.0)]
    cx = x + w / 2.0
    if not subs:
        els.append(_text(cx, y + h / 2.0 + 4.5, title, size=12.5, weight="700",
                         color=title_color, anchor="middle"))
        return els
    total_lines = 1 + len(subs)
    top_y = y + (h - (total_lines * 16.0)) / 2.0 + 12.0
    els.append(_text(cx, top_y, title, size=12.0, weight="700", color=title_color, anchor="middle"))
    sub_font = FONT_MONO if mono_subs else FONT_SANS
    sub_size = 10.0 if mono_subs else 10.5
    for idx, line in enumerate(subs, start=1):
        els.append(_text(cx, top_y + 4.0 + idx * 15.0, line, size=sub_size,
                         color=SLATE_600, anchor="middle", font=sub_font))
    return els


def build_fig1_architecture() -> str:
    """Fig. 1: Pure system topology of XOCR v3.0.0 pluggable backend & hybrid routing."""
    w, h = 1220, 495
    els = _svg_open(w, h, "Fig. 1. XOCR v3.0.0 Pluggable PDF Backend and Hybrid Routing Topology")
    els.append(_text(24, 34, "Fig. 1.  XOCR v3.0.0 Pluggable PDF Backend & Hybrid Multi-Stage Routing Topology",
                     size=17.5, weight="700", font=FONT_SERIF, color=INK))
    els.append(_text(
        24, 56,
        "Commercial-clean Apache PDFium primary path (zero fitz / zero torch under CPU profiles) "
        "with conditional language-specialized VLM escalation.",
        size=11.5, color=SLATE_600,
    ))

    # Stage containers
    stages = [
        (178, 76, 224, 376, "STAGE 0A · PLUGGABLE BACKEND"),
        (438, 76, 212, 376, "STAGE 0B · CONFORMAL ROUTER"),
        (686, 76, 258, 376, "STAGE 1–2 · EXTRACTOR TIERS"),
        (980, 76, 216, 376, "STAGE 3 · SURGERY & OUTPUTS"),
    ]
    for sx, sy, sw_w, sh, lbl in stages:
        els.append(_rect(sx, sy, sw_w, sh, fill=PANEL_BG, stroke=SLATE_300, sw=0.9, rx=2.0))
        els.append(_text(sx + 10, sy + 20, lbl, size=9.6, weight="700", color=SLATE_600))

    # Input
    els.extend(_box_lines(
        24, 210, 120, 102, "Input File",
        ["PDF / CAD Sheet", "or Raster Image"], stroke=INK, sw=1.3,
    ))

    # Stage 0A boxes
    els.extend(_box_lines(
        194, 114, 192, 114, "Apache PDFium (Default)",
        ["pypdfium2 + apache_tables", "0 fitz · /Rotate + /CropBox", "O(N_imgs) Stage 0 probe"],
        stroke=NAVY, sw=1.6, title_color=NAVY,
    ))
    els.extend(_box_lines(
        194, 260, 192, 96, "PyMuPDF Adapter",
        ["fitz + native find_tables", "Optional AGPL-3.0 fallback", "Emits fallback warning"],
        stroke=SLATE_400, sw=1.0, dash="5,4", title_color=SLATE_600,
    ))
    els.append(_text(290, 390, "backend=apache fails closed", size=10.0,
                     color=CRIMSON, anchor="middle", font=FONT_MONO, weight="600"))
    els.append(_text(290, 406, "when pypdfium2 is absent", size=10.0,
                     color=CRIMSON, anchor="middle", font=FONT_MONO))

    # Stage 0B boxes
    els.extend(_box_lines(
        454, 120, 180, 148, "4-Regime Conformal",
        ["8D Simplex + Platt", "Digital · Vector CAD", "Raster · Hybrid Sheet", ".SHX & CMap probe"],
        stroke=NAVY, sw=1.4, title_color=NAVY,
    ))
    els.extend(_box_lines(
        454, 306, 180, 102, "Hardware Profile Guard",
        ["nano / edge: 0 torch", "workstation / max:", "lazy CUDA VLM load"],
        stroke=CRIMSON, sw=1.1, dash="5,4", title_color=CRIMSON,
    ))

    # Stage 1-2 boxes
    els.extend(_box_lines(
        702, 110, 226, 98, "Tier 1 · Vector & CAD",
        ["Text atoms · Thai PUA/Sara-Am", "Grid-bubbles · Callouts · Diff"],
        stroke=NAVY, sw=1.5, title_color=NAVY,
    ))
    els.extend(_box_lines(
        702, 228, 226, 94, "Tier 2A · Thai / ASEAN VLM",
        ["typhoon-ocr1.5-2b / 3b-qat", "Local BF16 or 4-bit NF4"],
        stroke=SLATE_700, sw=1.1,
    ))
    els.extend(_box_lines(
        702, 342, 226, 92, "Tier 2B · EN/ZH & Long-Doc",
        ["MinerU2.5-1.2B (2-step)", "Unlimited-OCR-2 / EasyOCR"],
        stroke=SLATE_400, sw=1.0, dash="5,4", title_color=SLATE_600,
    ))

    # Stage 3 boxes
    els.extend(_box_lines(
        996, 114, 184, 98, "6-Gate Table Stitcher",
        ["booktabs · X-IoU >= 0.80", "HTML rowspan -> CSV"],
        stroke=NAVY, sw=1.4, title_color=NAVY,
    ))
    els.extend(_box_lines(
        996, 236, 184, 92, "Spatial Index & Sniper",
        ["A1..D4 grid · drawing_diff", "<10 ms ROI lookup"],
        stroke=SLATE_700, sw=1.1,
    ))
    els.extend(_box_lines(
        996, 354, 184, 76, "Verified Artifacts",
        [".md · .csv · manifest.json"],
        stroke=INK, sw=1.3, mono_subs=True,
    ))

    # Connectors
    els.append(_line(144, 240, 192, 172, stroke=NAVY, sw=1.5, marker_end="arr-navy"))
    els.append(_line(144, 276, 192, 308, stroke=SLATE_400, sw=1.0, dash="5,4", marker_end="arr-muted"))
    els.append(_line(386, 172, 452, 182, stroke=NAVY, sw=1.5, marker_end="arr-navy"))
    els.append(_line(386, 308, 452, 234, stroke=SLATE_400, sw=1.0, dash="5,4", marker_end="arr-muted"))
    els.append(_line(544, 306, 544, 270, stroke=CRIMSON, sw=1.1, dash="4,3", marker_end="arr-crimson"))

    # Router -> Extractors
    els.append(_line(634, 168, 700, 158, stroke=NAVY, sw=1.5, marker_end="arr-navy"))
    els.append(_rect(646, 140, 42, 15, fill=WHITE, stroke="none"))
    els.append(_text(667, 151, "digital", size=9.5, color=NAVY, weight="600", anchor="middle"))

    els.append(_line(634, 206, 700, 272, stroke=SLATE_700, sw=1.15, marker_end="arr-slate"))
    els.append(_rect(640, 223, 54, 16, fill=WHITE, stroke="none"))
    els.append(_text(667, 235, "TH scan", size=9.3, color=SLATE_700, anchor="middle"))

    els.append(_line(634, 240, 700, 386, stroke=SLATE_400, sw=1.0, dash="5,4", marker_end="arr-muted"))
    els.append(_rect(642, 313, 50, 16, fill=WHITE, stroke="none"))
    els.append(_text(667, 325, "EN/ZH", size=9.3, color=SLATE_600, anchor="middle"))

    # Extractors -> Stage 3
    els.append(_line(928, 152, 994, 158, stroke=NAVY, sw=1.5, marker_end="arr-navy"))
    els.append(_line(928, 178, 994, 274, stroke=NAVY, sw=1.2, marker_end="arr-navy"))
    els.append(_line(928, 272, 994, 178, stroke=SLATE_700, sw=1.05, marker_end="arr-slate"))
    els.append(_line(928, 386, 994, 198, stroke=SLATE_400, sw=1.0, dash="5,4", marker_end="arr-muted"))
    els.append(_line(1088, 212, 1088, 234, stroke=SLATE_700, sw=1.1, marker_end="arr-slate"))
    els.append(_line(1088, 328, 1088, 352, stroke=INK, sw=1.3, marker_end="arr-slate"))

    # Footer legend
    els.append(_text(
        24, 476,
        "Solid navy edges: zero-fitz / zero-torch primary deterministic path.   "
        "Dashed borders/edges: optional runtime backends & conditional GPU VLM escalation.",
        size=10.3, color=SLATE_600,
    ))
    els.append("</svg>")
    return "\n".join(els) + "\n"


def build_fig2_cross_lingual_pareto() -> str:
    """Fig. 2: 2-panel 3-corpora specialization bar chart + Open AEC Pareto frontier."""
    w, h = 1240, 520
    els = _svg_open(w, h, "Fig. 2. Cross-Lingual 3-Corpora Accuracy and Open AEC Pareto Frontier")
    els.append(_text(
        24, 34,
        "Fig. 2.  Empirical 3-Way Specialization Across Corpora & Open AEC Speed–Accuracy Pareto Frontier",
        size=17.0, weight="700", font=FONT_SERIF, color=INK,
    ))
    els.append(_text(
        24, 56,
        "Matched benchmark suite: Open AEC (39p / 33-item, CC0), OmniDocBench N=100 (100/100 matched strata, EN/ZH), "
        "ThaiOCRBench N=100 (4×25 tasks, TH/EN).",
        size=11.3, color=SLATE_600,
    ))

    # --- Panel A: Grouped Bar Chart ---
    ax1_x0, ax1_y0, ax1_w, ax1_h = 74, 152, 540, 294
    ax1_y1 = ax1_y0 + ax1_h
    els.append(_text(ax1_x0, 96, "(a) Combined Accuracy (%) Across 3 Benchmark Corpora",
                     size=13.0, weight="700", color=INK))

    # Legend above Panel A (2x2 clean grid)
    leg_a = [
        (ax1_x0, 114, NAVY, "XOCR v3.0 Apache (0 MB, 0 fitz)"),
        (ax1_x0 + 258, 114, SLATE_600, "typhoon-ocr1.5-2b (RTX 5060 Ti)"),
        (ax1_x0, 133, SLATE_400, "MinerU2.5-1.2B (RTX 5060 Ti, 2-step)"),
        (ax1_x0 + 258, 133, CRIMSON, "Qwen2.5-VL-7B (A100/L4, BF16)"),
    ]
    for lx, ly, col, lbl in leg_a:
        els.append(_rect(lx, ly - 9, 13, 10, fill=col, stroke=INK, sw=0.5))
        els.append(_text(lx + 19, ly, lbl, size=10.3, color=SLATE_700))

    # Y-axis grid & labels (0..100%)
    y_max = 110.0

    def y1_px(val: float) -> float:
        return ax1_y1 - (val / y_max) * ax1_h

    for tick in (0, 20, 40, 60, 80, 100):
        ty = y1_px(tick)
        els.append(_line(ax1_x0, ty, ax1_x0 + ax1_w, ty,
                         stroke=SLATE_700 if tick == 0 else SLATE_200, sw=1.0 if tick == 0 else 0.7))
        els.append(_text(ax1_x0 - 8, ty + 4, f"{tick}%", size=10.2, color=SLATE_600, anchor="end"))
    els.append(_line(ax1_x0, ax1_y0, ax1_x0, ax1_y1, stroke=SLATE_700, sw=1.0))
    els.append(
        f'<text x="20" y="{ax1_y0 + ax1_h / 2:.1f}" font-family="{FONT_SANS}" font-size="11.2" '
        f'fill="{INK}" text-anchor="middle" transform="rotate(-90 20 {ax1_y0 + ax1_h / 2:.1f})">'
        f'Combined Score: (EditSim + Trigram F1) / 2 (%)</text>'
    )

    groups = [
        ("Open AEC", "(39p / CAD)", [
            (100.0, NAVY, True), (80.01, SLATE_600, False),
            (76.44, SLATE_400, False), (41.97, CRIMSON, False),
        ]),
        ("OmniDocBench", "N=100 (EN/ZH)", [
            (None, NAVY, False), (58.61, SLATE_600, False),
            (70.56, SLATE_400, True), (61.53, CRIMSON, False),
        ]),
        ("ThaiOCRBench", "N=100 (TH/EN)", [
            (None, NAVY, False), (69.86, SLATE_600, True),
            (11.42, SLATE_400, False), (47.27, CRIMSON, False),
        ]),
    ]
    bw = 31.0
    gap = 4.0
    grp_centers = [ax1_x0 + 96, ax1_x0 + 276, ax1_x0 + 454]
    for cx, (g1, g2, bars) in zip(grp_centers, groups):
        start_x = cx - (4 * bw + 3 * gap) / 2.0
        for bi, (val, col, is_win) in enumerate(bars):
            bx = start_x + bi * (bw + gap)
            if val is None:
                els.append(_text(bx + bw / 2, ax1_y1 - 17, "vector", size=8.3,
                                 color=SLATE_400, anchor="middle", style="italic"))
                els.append(_text(bx + bw / 2, ax1_y1 - 6, "engine", size=8.3,
                                 color=SLATE_400, anchor="middle", style="italic"))
                continue
            by = y1_px(val)
            bh = ax1_y1 - by
            els.append(_rect(bx, by, bw, bh, fill=col, stroke=INK, sw=0.55))
            lbl_col = NAVY if col == NAVY else (CRIMSON if col == CRIMSON else INK)
            els.append(_text(bx + bw / 2, by - 6, f"{val:.1f}", size=9.8,
                             weight="700" if is_win else "400", color=lbl_col, anchor="middle"))
        els.append(_text(cx, ax1_y1 + 20, g1, size=11.0, weight="600", color=INK, anchor="middle"))
        els.append(_text(cx, ax1_y1 + 35, g2, size=10.0, color=SLATE_600, anchor="middle"))

    # --- Panel B: Log-Scale Speed-Accuracy Pareto Frontier ---
    ax2_x0, ax2_y0, ax2_w, ax2_h = 708, 152, 504, 294
    ax2_y1 = ax2_y0 + ax2_h
    els.append(_text(ax2_x0, 96, "(b) Open AEC Speed–Accuracy Pareto Frontier (Log₁₀ Latency)",
                     size=13.0, weight="700", color=INK))
    els.append(_text(ax2_x0, 117, "Upper-left corner is Pareto-dominant (higher accuracy, lower latency).",
                     size=10.3, color=SLATE_600))

    x_min_log, x_max_log = math.log10(3.5), math.log10(35000.0)
    y2_min, y2_max = 30.0, 112.0

    def x2_px(ms: float) -> float:
        return ax2_x0 + ((math.log10(ms) - x_min_log) / (x_max_log - x_min_log)) * ax2_w

    def y2_px(acc: float) -> float:
        return ax2_y1 - ((acc - y2_min) / (y2_max - y2_min)) * ax2_h

    # Shaded Pareto corner (wide enough to cleanly enclose label text)
    pareto_x1 = x2_px(105.0)
    pareto_y1 = y2_px(92.0)
    els.append(_rect(ax2_x0, ax2_y0, pareto_x1 - ax2_x0, pareto_y1 - ax2_y0,
                     fill=PARETO_BG, stroke="none"))
    els.append(_text(ax2_x0 + 8, ax2_y0 + 16, "Pareto-Dominant Zone", size=9.8, weight="700", color=NAVY))
    els.append(_text(ax2_x0 + 8, ax2_y0 + 30, "0 MB VRAM · 0 fitz · 116×–1,959× faster",
                     size=9.2, color=NAVY))

    # Gridlines
    for tick in (40, 60, 80, 100):
        ty = y2_px(tick)
        els.append(_line(ax2_x0, ty, ax2_x0 + ax2_w, ty, stroke=SLATE_200, sw=0.7))
        els.append(_text(ax2_x0 - 8, ty + 4, f"{tick}%", size=10.2, color=SLATE_600, anchor="end"))
    for ms, lbl in [(10, "10 ms"), (100, "100 ms"), (1000, "1 s"), (10000, "10 s")]:
        tx = x2_px(ms)
        els.append(_line(tx, ax2_y0, tx, ax2_y1, stroke=SLATE_200, sw=0.7))
        els.append(_text(tx, ax2_y1 + 19, lbl, size=10.2, color=SLATE_600, anchor="middle"))

    els.append(_line(ax2_x0, ax2_y0, ax2_x0, ax2_y1, stroke=SLATE_700, sw=1.0))
    els.append(_line(ax2_x0, ax2_y1, ax2_x0 + ax2_w, ax2_y1, stroke=SLATE_700, sw=1.0))
    els.append(_text(ax2_x0 + ax2_w / 2, ax2_y1 + 42,
                     "Mean Latency per Page (ms/page, log₁₀ scale)  ← Faster",
                     size=11.0, color=INK, anchor="middle"))
    els.append(
        f'<text x="654" y="{ax2_y0 + ax2_h / 2:.1f}" font-family="{FONT_SANS}" font-size="11.2" '
        f'fill="{INK}" text-anchor="middle" transform="rotate(-90 654 {ax2_y0 + ax2_h / 2:.1f})">'
        f'Open AEC Score (%)</text>'
    )

    # Data points + cleanly spaced callout labels
    # 1. XOCR Apache (6.44 ms Stage 0 / 7.75 ms 40p, 100%)
    px, py = x2_px(6.44), y2_px(100.0)
    els.append(
        f'<polygon points="{px:.1f},{py - 7:.1f} {px + 7:.1f},{py:.1f} '
        f'{px:.1f},{py + 7:.1f} {px - 7:.1f},{py:.1f}" '
        f'fill="{NAVY}" stroke="{INK}" stroke-width="0.8"/>'
    )
    els.append(_line(px + 9, py + 4, px + 56, py + 32, stroke=NAVY, sw=0.85))
    els.append(_text(px + 60, py + 30, "XOCR v3.0 Apache (100.0%)", size=10.4, weight="700", color=NAVY))
    els.append(_text(px + 60, py + 44, "6.44 ms/p Stage 0 · 7.75 ms/p (40p)", size=9.5, color=SLATE_600))

    # 2. XOCR PyMuPDF (10.01 ms 40p, 100%)
    px2, py2 = x2_px(10.01), y2_px(100.0)
    els.append(
        f'<circle cx="{px2:.1f}" cy="{py2:.1f}" r="5.2" fill="{WHITE}" '
        f'stroke="{SLATE_600}" stroke-width="1.5"/>'
    )
    els.append(_line(px2 + 6, py2 + 6, px2 + 34, py2 + 74, stroke=SLATE_400, sw=0.8))
    els.append(_text(px2 + 38, py2 + 76, "XOCR PyMuPDF (100.0%)", size=10.0, weight="600", color=SLATE_700))
    els.append(_text(px2 + 38, py2 + 90, "10.01 ms/p (40p · Apache 0.775×)", size=9.3, color=SLATE_600))

    # 3. Qwen2.5-VL-7B A100 (748.6 ms/p, 41.97%)
    px3, py3 = x2_px(748.6), y2_px(41.97)
    els.append(_rect(px3 - 5.5, py3 - 5.5, 11, 11, fill=CRIMSON, stroke=INK, sw=0.7))
    els.append(_line(px3 - 4, py3 - 7, px3 - 22, py3 - 34, stroke=CRIMSON, sw=0.8))
    els.append(_text(px3 - 22, py3 - 52, "Qwen2.5-VL-7B (A100 vLLM)", size=10.0, weight="600",
                     color=CRIMSON, anchor="middle"))
    els.append(_text(px3 - 22, py3 - 38, "748.6 ms/p · 42.0%", size=9.4, color=SLATE_600, anchor="middle"))

    # 4. Typhoon-2B (5596.5 ms/p, 80.01%)
    px4, py4 = x2_px(5596.5), y2_px(80.01)
    els.append(
        f'<polygon points="{px4:.1f},{py4 - 6.5:.1f} {px4 + 6.5:.1f},{py4 + 5.5:.1f} '
        f'{px4 - 6.5:.1f},{py4 + 5.5:.1f}" fill="{SLATE_600}" stroke="{INK}" stroke-width="0.7"/>'
    )
    els.append(_line(px4 - 6, py4 - 5, px4 - 38, py4 - 28, stroke=SLATE_600, sw=0.8))
    els.append(_text(px4 - 40, py4 - 42, "typhoon-ocr1.5-2b", size=10.0, weight="600", color=INK, anchor="end"))
    els.append(_text(px4 - 40, py4 - 28, "5,597 ms/p · 80.0%", size=9.4, color=SLATE_600, anchor="end"))

    # 5. MinerU2.5-1.2B (12618 ms/p, 76.44%)
    px5, py5 = x2_px(12618.0), y2_px(76.44)
    els.append(
        f'<polygon points="{px5:.1f},{py5 + 6.5:.1f} {px5 + 6.5:.1f},{py5 - 5.5:.1f} '
        f'{px5 - 6.5:.1f},{py5 - 5.5:.1f}" fill="{SLATE_400}" stroke="{INK}" stroke-width="0.7"/>'
    )
    els.append(_line(px5 - 4, py5 + 8, px5 - 24, py5 + 42, stroke=SLATE_400, sw=0.8))
    els.append(_text(px5 - 24, py5 + 56, "MinerU2.5-1.2B (2-step)", size=10.0, weight="600",
                     color=SLATE_700, anchor="middle"))
    els.append(_text(px5 - 24, py5 + 70, "12,618 ms/p · 76.4%", size=9.4, color=SLATE_600, anchor="middle"))

    els.append("</svg>")
    return "\n".join(els) + "\n"


def build_fig3_thai_and_fp8_ablation() -> str:
    """Fig. 3: 2-panel ThaiOCRBench 4x25 breakdown & controlled same-GPU L4 FP8 ablation."""
    w, h = 1240, 520
    els = _svg_open(w, h, "Fig. 3. ThaiOCRBench 4x25 Breakdown and Controlled L4 FP8 KV-Cache Ablation")
    els.append(_text(
        24, 34,
        "Fig. 3.  ThaiOCRBench Task-Level Breakdown (4×25) & Controlled Same-GPU vLLM KV-Cache Ablation",
        size=17.0, weight="700", font=FONT_SERIF, color=INK,
    ))
    els.append(_text(
        24, 56,
        "(a) Specialized 2B Thai VLM beats 3.5×-larger 7B VLM across every task; "
        "(b) Unscaled FP8 KV cache triggers -51.1 pt multimodal collapse on NVIDIA L4.",
        size=11.3, color=SLATE_600,
    ))

    # --- Panel A: Horizontal grouped bar chart (ThaiOCRBench 4x25) ---
    ax1_x0, ax1_y0, ax1_w, ax1_h = 152, 152, 466, 294
    ax1_y1 = ax1_y0 + ax1_h
    els.append(_text(24, 96, "(a) ThaiOCRBench N=100 Breakdown (+Δ vs. Qwen2.5-VL-7B)",
                     size=13.0, weight="700", color=INK))

    leg_a = [
        (24, 118, NAVY, "typhoon-ocr1.5-2b (2B, 0 CU)"),
        (228, 118, SLATE_600, "Qwen2.5-VL-7B (7B, A100 BF16)"),
        (444, 118, SLATE_300, "MinerU2.5-1.2B (1.2B)"),
    ]
    for lx, ly, col, lbl in leg_a:
        els.append(_rect(lx, ly - 9, 13, 10, fill=col, stroke=INK, sw=0.5))
        els.append(_text(lx + 18, ly, lbl, size=10.0, color=SLATE_700))

    x_max_a = 122.0

    def x1_px(val: float) -> float:
        return ax1_x0 + (val / x_max_a) * ax1_w

    for tick in (0, 20, 40, 60, 80, 100):
        tx = x1_px(tick)
        els.append(_line(tx, ax1_y0, tx, ax1_y1,
                         stroke=SLATE_700 if tick == 0 else SLATE_200, sw=1.0 if tick == 0 else 0.7))
        els.append(_text(tx, ax1_y1 + 19, f"{tick}%", size=10.2, color=SLATE_600, anchor="middle"))
    els.append(_line(ax1_x0, ax1_y1, ax1_x0 + ax1_w, ax1_y1, stroke=SLATE_700, sw=1.0))
    els.append(_text(ax1_x0 + ax1_w / 2, ax1_y1 + 42,
                     "Combined Score: (EditSim + Trigram F1) / 2 (%)", size=11.0, color=INK, anchor="middle"))

    rows_a = [
        ("Full-page OCR", "(N=25)", 91.90, 60.96, 9.97),
        ("Document parsing", "(N=25)", 79.74, 66.96, 11.90),
        ("Table parsing", "(N=25)", 57.11, 37.35, 23.04),
        ("Handwritten", "(N=25)", 50.70, 23.81, 0.75),
    ]
    bh = 16.5
    bgap = 3.0
    row_centers = [ax1_y0 + 40, ax1_y0 + 112, ax1_y0 + 184, ax1_y0 + 256]
    for cy, (t1, t2, vt, vq, vm) in zip(row_centers, rows_a):
        els.append(_text(ax1_x0 - 10, cy - 2, t1, size=10.8, weight="600", color=INK, anchor="end"))
        els.append(_text(ax1_x0 - 10, cy + 12, t2, size=9.6, color=SLATE_600, anchor="end"))
        y_top = cy - (3 * bh + 2 * bgap) / 2.0
        for idx, (val, col, extra) in enumerate([
            (vt, NAVY, f" (+{vt - vq:.1f})"),
            (vq, SLATE_600, ""),
            (vm, SLATE_300, ""),
        ]):
            ry = y_top + idx * (bh + bgap)
            rw = max(2.0, (val / x_max_a) * ax1_w)
            els.append(_rect(ax1_x0, ry, rw, bh, fill=col, stroke=INK if col != SLATE_300 else SLATE_600, sw=0.55))
            els.append(_text(
                ax1_x0 + rw + 6, ry + bh / 2 + 3.5, f"{val:.1f}%{extra}",
                size=9.8 if idx == 0 else 9.4, weight="700" if idx == 0 else "400",
                color=NAVY if idx == 0 else SLATE_700,
            ))

    # --- Panel B: Controlled Same-GPU L4 KV-Cache Ablation ---
    ax2_x0, ax2_y0, ax2_w, ax2_h = 720, 152, 492, 294
    ax2_y1 = ax2_y0 + ax2_h
    els.append(_text(ax2_x0, 96, "(b) Controlled Same-GPU KV-Cache Ablation (Qwen2.5-VL-7B)",
                     size=13.0, weight="700", color=INK))

    # Legend above Panel B
    els.append(_rect(ax2_x0, 108, 13, 10, fill=CRIMSON, stroke=INK, sw=0.5))
    els.append(_text(ax2_x0 + 18, 117, 'Unscaled kv_cache_dtype="fp8" (L4 22 GB)', size=10.0, color=SLATE_700))
    els.append(_rect(ax2_x0 + 266, 108, 13, 10, fill=NAVY, stroke=INK, sw=0.5))
    els.append(_text(ax2_x0 + 284, 117, 'Lossless "auto" BF16 (same L4)', size=10.0, color=SLATE_700))
    els.append(
        f'<polygon points="{ax2_x0 + 6:.1f},128 {ax2_x0 + 12:.1f},134 '
        f'{ax2_x0 + 6:.1f},140 {ax2_x0:.1f},134" '
        f'fill="{WHITE}" stroke="{INK}" stroke-width="1.3"/>'
    )
    els.append(_text(ax2_x0 + 18, 138, "A100-80GB Lossless BF16 Reference (1,020p full-res)",
                     size=10.0, color=SLATE_700))

    y2_max = 78.0

    def y2_px(val: float) -> float:
        return ax2_y1 - (val / y2_max) * ax2_h

    for tick in (0, 20, 40, 60):
        ty = y2_px(tick)
        els.append(_line(ax2_x0, ty, ax2_x0 + ax2_w, ty,
                         stroke=SLATE_700 if tick == 0 else SLATE_200, sw=1.0 if tick == 0 else 0.7))
        els.append(_text(ax2_x0 - 8, ty + 4, f"{tick}%", size=10.2, color=SLATE_600, anchor="end"))
    els.append(_line(ax2_x0, ax2_y0, ax2_x0, ax2_y1, stroke=SLATE_700, sw=1.0))
    els.append(
        f'<text x="668" y="{ax2_y0 + ax2_h / 2:.1f}" font-family="{FONT_SANS}" font-size="11.2" '
        f'fill="{INK}" text-anchor="middle" transform="rotate(-90 668 {ax2_y0 + ax2_h / 2:.1f})">'
        f'Combined Accuracy (%)</text>'
    )

    ab_cols = [
        ("Overall", "Combined", 4.62, 55.75, 58.33),
        ("OmniDocBench", "(EN/ZH)", 4.26, 61.53, 58.98),
        ("Open AEC", "(39p CAD)", 13.62, 40.99, 41.97),
    ]
    bw2 = 46.0
    bg2 = 10.0
    ab_centers = [ax2_x0 + 88, ax2_x0 + 250, ax2_x0 + 412]
    for cx, (l1, l2, vf, vb, va) in zip(ab_centers, ab_cols):
        x_f = cx - bw2 - bg2 / 2.0
        x_b = cx + bg2 / 2.0
        yf, yb, ya = y2_px(vf), y2_px(vb), y2_px(va)

        els.append(_rect(x_f, yf, bw2, ax2_y1 - yf, fill=CRIMSON, stroke=INK, sw=0.6))
        els.append(_rect(x_b, yb, bw2, ax2_y1 - yb, fill=NAVY, stroke=INK, sw=0.6))
        # A100 reference diamond
        dx = x_b + bw2 / 2.0
        els.append(
            f'<polygon points="{dx:.1f},{ya - 6:.1f} {dx + 6:.1f},{ya:.1f} '
            f'{dx:.1f},{ya + 6:.1f} {dx - 6:.1f},{ya:.1f}" '
            f'fill="{WHITE}" stroke="{INK}" stroke-width="1.4"/>'
        )

        # Direct value labels
        els.append(_text(x_f + bw2 / 2, yf - 7, f"{vf:.1f}%", size=10.2, weight="700",
                         color=CRIMSON, anchor="middle"))
        top_label_y = min(yb, ya) - 10
        els.append(_text(dx, top_label_y, f"{vb:.1f}%", size=10.4, weight="700",
                         color=NAVY, anchor="middle"))

        # Clean delta tag directly above the crimson bar + crisp stepped connector
        tag_y = yf - 38
        els.append(_rect(x_f - 4, tag_y - 12, bw2 + 8, 17, fill=WHITE, stroke=NAVY, sw=0.75, rx=1.5))
        els.append(_text(x_f + bw2 / 2, tag_y, f"+{vb - vf:.1f} pts", size=9.6, weight="700",
                         color=NAVY, anchor="middle"))
        mx = x_f + bw2 / 2.0
        els.append(
            f'<polyline points="{mx:.1f},{tag_y - 12:.1f} {mx:.1f},{yb + 10:.1f} {x_b - 5:.1f},{yb + 10:.1f}" '
            f'fill="none" stroke="{NAVY}" stroke-width="0.95" marker-end="url(#arr-navy)"/>'
        )

        els.append(_text(cx, ax2_y1 + 20, l1, size=11.0, weight="600", color=INK, anchor="middle"))
        els.append(_text(cx, ax2_y1 + 35, l2, size=10.0, color=SLATE_600, anchor="middle"))

    els.append("</svg>")
    return "\n".join(els) + "\n"


def _find_headless_browser() -> Path | None:
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
    ]
    for p in candidates:
        if p.is_file():
            return p
    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _render_svg_to_png(svg_path: Path, png_path: Path, width: int, height: int) -> bool:
    """Rasterize SVG at 2x Retina scale using local headless Edge/Chrome + Pillow crop."""
    browser = _find_headless_browser()
    if browser is None:
        return False
    try:
        from PIL import Image
    except ImportError:
        return False

    with tempfile.TemporaryDirectory() as tmp:
        html_p = Path(tmp) / "plate.html"
        raw_png = Path(tmp) / "raw.png"
        html_p.write_text(
            "<!doctype html><html><body style='margin:0;padding:0;background:#ffffff;overflow:hidden;'>"
            + svg_path.read_text(encoding="utf-8")
            + "</body></html>",
            encoding="utf-8",
        )
        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--force-device-scale-factor=2",
            f"--window-size={width},{height + 120}",
            f"--screenshot={raw_png}",
            html_p.as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
        if proc.returncode != 0 or not raw_png.is_file():
            return False
        with Image.open(raw_png) as im:
            cropped = im.convert("RGB").crop((0, 0, min(im.width, width * 2), min(im.height, height * 2)))
            cropped.save(png_path, format="PNG", dpi=(300, 300), optimize=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate XOCR v3.0.0 vector-first figures.")
    parser.add_argument("--svg-only", action="store_true", help="Skip optional headless PNG rasterization.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plates = [
        ("fig1_xocr_v3_architecture", 1220, 495, build_fig1_architecture),
        ("fig2_cross_lingual_pareto", 1240, 520, build_fig2_cross_lingual_pareto),
        ("fig3_thai_strata_and_fp8_ablation", 1240, 520, build_fig3_thai_and_fp8_ablation),
    ]
    for stem, pw, ph, fn in plates:
        svg_p = OUT_DIR / f"{stem}.svg"
        svg_p.write_text(fn(), encoding="utf-8", newline="\n")
        print(f"WROTE {svg_p.relative_to(REPO_ROOT)} ({svg_p.stat().st_size:,} B)")
        if not args.svg_only:
            png_p = OUT_DIR / f"{stem}.png"
            ok = _render_svg_to_png(svg_p, png_p, pw, ph)
            if ok:
                print(f"WROTE {png_p.relative_to(REPO_ROOT)} ({png_p.stat().st_size:,} B)")
            else:
                print(f"SKIP_PNG {stem} (no headless browser/PIL)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
