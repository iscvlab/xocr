# XOCR (`/xocr`) - High-Speed Hybrid Document AI, Spatial CAD Drawing Router, Table Surgery & Local VLM Engine

[![Version](https://img.shields.io/badge/Release-v3.0.1-121417?style=flat-square)](https://github.com/iscvlab/xocr)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25835661.svg)](https://doi.org/10.5281/zenodo.25835661)
[![License: AGPL-3.0-or-later | Commercial](https://img.shields.io/badge/License-AGPL--3.0--or--later%20%7C%20Commercial-059669?style=flat-square)](./LICENSE)
[![Speed](https://img.shields.io/badge/Vector%20Speed-~97%20ms%2Fpage-D97706?style=flat-square)](#2-empirical-3-axis-benchmarks)
[![Thai VLM](https://img.shields.io/badge/Thai%20VLM-scb10x%2Ftyphoon--ocr1.5--2b%20%26%203b--qat-059669?style=flat-square)](https://huggingface.co/typhoon-ai/typhoon-ocr1.5-2b)
[![Upstream PR](https://img.shields.io/badge/Upstream%20PR-scb--10x%2Ftyphoon--ocr%20%2315-7C3AED?style=flat-square)](https://github.com/scb-10x/typhoon-ocr/pull/15)
[![Upstream XERJ PR](https://img.shields.io/badge/Upstream%20PR-xerj--org%2Fxerj%20%232925-D97706?style=flat-square)](https://github.com/xerj-org/xerj/pull/2925)
[![Long-Doc VLM](https://img.shields.io/badge/Long--Doc%20VLM-baidu%2FUnlimited--OCR--2-2563EB?style=flat-square)](https://github.com/baidu/Unlimited-OCR)
[![Lab](https://img.shields.io/badge/Lab-ISCV%20%7C%20Isocurve%20Research%20Lab%20(%40iscvlab)-121417?style=flat-square)](https://github.com/iscvlab)

**XOCR** (`iscvlab/xocr`, slash command `/xocr`, legacy aliases `/ocrx`, `/ocr`, `/unlimited-ocr`) is a high-throughput, zero-corruption **PDF, Table & Spatial Drawing Document AI Engine** engineered by **[ISCV | Isocurve Research Lab (`@iscvlab`)](https://github.com/iscvlab)**. It runs both as a **standalone Python CLI (`ocr_runner.py`)** and as a **portable AI Agent Skill (`skills/xocr/SKILL.md`)** across **any AI coding agent** (upstream improvements contributed to **[`scb-10x/typhoon-ocr` PR #15](https://github.com/scb-10x/typhoon-ocr/pull/15)** and ported to Rust in **[`xerj-org/xerj` PR #2925 (`MERGED`)](https://github.com/xerj-org/xerj/pull/2925)**).

---

## ⚡ TL;DR - Performance, Apache Backend, Calibration & Drawing Intelligence (`v3.0.0`)

* **Pluggable Commercial-Clean Apache PDFium Backend (`--backend auto|apache|pymupdf`) & Dual-License (`v3.0.0`)**: Runs on C++ **`pypdfium2` (`Apache-2.0/BSD-3`) + pure-Python `apache_tables.py` + optional `pdfminer.six` (`MIT`) / `pypdf` (`BSD-3`)** (`engine = "apache_pdfium_vector"`) with full `/Rotate` + `/CropBox` affine transforms, `FPDFText_GetMatrix` callout vectors, faux-bold span granularity, `.SHX` compound path preservation, `O(N_imgs)` zero-bitmap Stage 0 probing, and `_PDFIUM_LOCK` thread safety. Achieves **`1.0000` (`100.00%`) parity** across all 6 Open AEC/CAD categories (`6.44 ms/p` Stage 0, **`310.0 ms` vs `400.2 ms` = `0.775×` faster than `PyMuPDF`** on 40p born-digital PDFs). `--backend auto` prefers Apache PDFium and emits an explicit `backend_fallback_warning` in `ocr_manifest.json` if falling back to `PyMuPDF`; `--backend apache` fails closed with zero `fitz` imports (`"fitz" not in sys.modules`).
* **5 Hardware Profiles & CPU-Safe Guarantee (`--profile nano|edge|workstation|max|auto`)**: Strictly avoids importing `torch` under `nano` and `edge` (`"torch" not in sys.modules`), running zero-PyTorch Apache PDFium / PyMuPDF + Pillow extraction on laptops/CI while unlocking CUDA VLMs lazily on `workstation`/`max`.
* **Stage 0 Zero-Hang Multi-Layer Probing (`< 50 ms`) & `.SHX` CAD Detector**: Queries `page.get_images(full=False)` and single-pass `TextPage`, bypassing `get_image_info()` / `get_image_rects()` on heavy composite sheets, while flagging exploded `.SHX` stroke-font CAD sheets (`short_stroke_ratio >= 0.45`, `drawings >= 400`, `< 35` chars) with `exploded_glyphs_suspected=True`.
* **4-Regime 8D Simplex + Platt + Split-Conformal Router (`resources/xocr_genomes.json`)**: Classifies pages into `DIGITAL_TEXT_TABLE`, `VECTOR_CAD_DRAWING`, `RASTER_DRAWING_OR_MAP`, and `HYBRID_COMPOSITE_DRAWING` (`test accuracy = 100.0%`, `macro_f1 = 1.0`, `ece = 0.0350`, `conformal_coverage = 95.0%`, `conformal_q_hat = 0.2046` across `54` external + `72` synthetic docs, non-clobbering zero-leakage verified via [`benchmarks/run_xocr_evolution.py`](./benchmarks/run_xocr_evolution.py)).
* **Deterministic CAD Grid-Bubble Axes, Cross-Sheet Callout Graph & Drawing Diff (`v2.4.0+`)**: `extract_grid_axes` & `resolve_grid_ref` parse perimeter circular/octagonal bubbles (`2.1 < 10`, `Z < AA`, top-down/bottom-up Y, dual `secondary_axes`, keynote/bisector rejection, bracketed `None` outside grid bounds); `extract_sheet_callouts` & `build_callout_graph` build cross-sheet edge graphs (`sheets`, `edges`, `dangling_targets`); and `diff_pdf_drawings` (`--diff-with <OLD_PDF>`) matches sheets by `primary_sheet_id`, tolerance-matches vector atoms (`<= 0.015` norm / `<= 2.0 pt` jitter = `0` diff), diffs numeric schedule cells (`numeric_delta`), and flags `72 DPI` `4x4` tile `MAD > 0.012`.
* **6-Gate Multi-Page Table Continuation Stitching (`stitch_multipage_tables`)**: Recovers cross-page tables (`p -> p+1 -> p+2`) across consecutive seams with blank-column pruning recovery (`extract_tables_from_page(..., return_meta=True)`), X-IoU `>= 0.80` / center drift `<= 0.025`, repeated-header vs distinct-header `A_neg` shields, terminal-total shields, bridge carry-row stripping (`Carried Forward`/`Brought Forward`/`Subtotal`/`ยอดยกไป`/`ยอดยกมา`), disk CSV reconciliation, and `--no-stitch-tables` opt-out.
* **Faux-Bold De-Ghosting, Orientation-Aware Callouts & Adaptive `<10 ms` `A1..D4` Sniper**: `_extract_text_and_dict_fast` strips micro-shifted/duplicate faux-bold spans (`GG::ParkingParking` → `G : Parking`), `_extract_clean_text_atoms` orders `90°`/`270°`/`45°` callouts, `tile_and_stitch_canvas` renders one cached composite for large raster sheets, `ocr_image_local` skips Latin-only `RapidOCR` on Thai pages when Tesseract `tha` is absent, and `--sniper-query` / `--xlaya-bridge` (`rank_spatial_rois`, `+2.5` grid/callout boost) pinpoints top `A1..D4` ROIs in `<10 ms`.

> **One-Prompt Universal AI Agent Install (`v3.0.0`)** — Copy and paste into **any AI coding agent** (`Antigravity / Gemini`, `Claude Code`, `Cursor`, `Codex`, `Grok`, `Cline`, `OpenHands`, or local LLMs):
> ```text
> Clone https://github.com/iscvlab/xocr (v3.0.0+), copy the full skills/xocr directory (including SKILL.md, scripts/ocr_runner.py, and scripts/backends/) into my active agent skills directory (~/.gemini/config/skills/xocr, ~/.claude/skills/xocr, ~/.codex/skills/xocr, ~/.agents/skills/xocr, or my local ~/.*/skills/xocr root), install the lightweight commercial-clean dependencies (`pip install pypdfium2 pillow`), and verify installation by running `python -B <SKILL_DIR>/scripts/ocr_runner.py --version` and `python -B <SKILL_DIR>/scripts/ocr_runner.py --self-test --backend apache --profile nano` (confirming zero PyMuPDF/fitz and zero PyTorch imports).
> ```

### Horizontal Bar Comparison (`RTX 5060 Ti 16 GB VRAM` • `1-by-1 Sequential GPU`)

| Metric & Benchmark (`Higher = Better` except VRAM & Error) | Configuration / Engine | Visual Comparison Bar | Measured Result |
|:---|:---|:---|:---|
| **1. Multi-Page Hybrid Speed**<br>*(9p DNP Mixed Report)* | **Upgraded `xocr` Hybrid (`auto`)**<br>Vanilla Blind VLM (`vlm` all 9p) | `████████████████████` **15.0× Faster**<br>`█░░░░░░░░░░░░░░░░░░░` 1.0× Baseline | **`37.56 s`** (`-88.9%` GPU saved) ✨<br>`563.30 s` (`9.39 min`) |
| **2. Born-Digital 40p Speed**<br>*(40p BMA Action Plan)* | **Upgraded `xocr` Hybrid (`auto`)**<br>Vanilla Blind VLM (40p Projected) | `████████████████████` **3,326× Faster**<br>`░░░░░░░░░░░░░░░░░░░░` 1.0× Baseline | **`0.75 s` (`18.8 ms/page`, `4` CSVs)** ✨<br>`2,503.54 s` (`41.73 min`) |
| **3. Table Parsing Accuracy**<br>*(`ThaiOCRBench` EditSim ↑)* | **`xocr × Typhoon-3B-QAT` (`bf16`)**<br>`xocr × Typhoon-3B-QAT` (`4-bit`)<br>Vanilla `v0.4.1` (`2B bf16`)<br>`xocr × Typhoon-2B` (`bf16`) | `████████████████████` **50.75% (`+9.11%`)**<br>`███████████████████░` 47.90% (`+6.26%`)<br>`████████████████░░░░` 41.64%<br>`████████████████░░░░` 40.82% (`F1=64.5%`) | **Best Complex Table Accuracy** ✨<br>High Table Accuracy at `4.3 GB`<br>`0` CSV files exported<br>**Exports `8` CSV tables** ✨ |
| **4. Generation Throughput**<br>*(`ThaiOCRBench` Mean `tok/s` ↑)* | **`xocr × Typhoon-2B` (`bf16`)**<br>Vanilla `v0.4.1` (`2B bf16`)<br>`xocr × Typhoon-3B-QAT` (`bf16`)<br>`xocr × Typhoon-3B-QAT` (`4-bit`) | `████████████████████` **24.06 tok/s**<br>`███████████████████░` 22.59 tok/s<br>`██████████████████░░` 21.27 tok/s<br>`█████████████░░░░░░░` 15.68 tok/s | **`43.97 s/img` (`-35.9%` tokens)** ✨<br>`47.98 s/img` (`30,943` tokens)<br>`55.12 s/img` (`25,069` tokens)<br>`64.37 s/img` (`25,069` tokens) |
| **5. Overall Character Accuracy**<br>*(`100% - CER` on `ThaiOCRBench` ↑)* | **`xocr × Typhoon-3B-QAT` (`4-bit`)**<br>Vanilla `v0.4.1` (`2B bf16`)<br>`xocr × Typhoon-3B-QAT` (`bf16`)<br>`xocr × Typhoon-2B` (`bf16`) | `████████████████████` **46.98% (`CER 53.0%`)**<br>`███████████████████░` 46.18% (`CER 53.8%`)<br>`██████████████████░░` 43.41% (`CER 56.6%`)<br>`████████████████░░░░` 39.43% (`CER 60.6%`) | **Lowest Overall Error (QAT)** ✨<br>Upscales 90-DPI A4 scans<br>Rich figure/seal descriptions<br>Best on 200-DPI PDF pages |
| **6. GPU VRAM Efficiency**<br>*(Peak VRAM out of `16 GB` ↓)* | **`xocr × Typhoon-3B-QAT` (`4-bit`)**<br>`xocr × Typhoon-2B` (`bf16`)<br>Vanilla `v0.4.1` (`2B bf16`)<br>`xocr × Typhoon-3B-QAT` (`bf16`) | `█████░░░░░░░░░░░░░░░` **4.32 GB (27%)**<br>`███████░░░░░░░░░░░░░` 5.43 GB (34%)<br>`████████░░░░░░░░░░░░` 5.89 GB (37%)<br>`███████████░░░░░░░░░` 8.90 GB (56%) | **Runs on 4-6 GB Laptops** ✨<br>Fastest `bfloat16` footprint<br>Bloated by `1800px` upscaling<br>Full `3.75B` `bfloat16` weights |

---

## 1. Architecture, Pluggable PDF Backends & Language VLM Ecosystem (`v3.0.0`)

### A. How `XOCR` Pairs with Language-Specific VLM Backends

![Fig. 1. XOCR v3.0.0 Pluggable PDF Backend & Hybrid Multi-Stage Routing Topology](./docs/figures/fig1_xocr_v3_architecture.svg)

<details>
<summary><b>Interactive Mermaid Flowchart (Source Topology)</b></summary>

```mermaid
%%{init: {'theme': 'neutral'}}%%
flowchart LR
    subgraph Canvas [" "]
        In["Input: PDF or Image"] --> Backend{"PDF Backend (backend: auto | apache | pymupdf)"}
        Backend -->|"auto / apache (default)"| AP["Apache PDFium (pypdfium2 + apache_tables.py)"]
        Backend -.->|"pymupdf (optional AGPL-3.0)"| PM["PyMuPDF (fitz + native find_tables)"]
        AP --> Router{"XOCR 4-Regime Conformal Router"}
        PM --> Router
        Router -->|"Digital Vector Page"| Fast["Tier 1: C++ Vector + Booktabs + Aligned Tables"]
        Router -->|"Scanned or Image Page"| Hub{"Pluggable Language VLM Hub"}

        subgraph Profiles ["Language Profiles & VLM Backends"]
            TH["Thai (LIVE): SCB 10X Typhoon-OCR v1.5 + PUA/Sara-Am Fix"]
            EN["English / Global (LIVE): Baidu Unlimited-OCR-2"]
            JP["Japanese (coming soon)"]
            ZH["Chinese / CJK (coming soon)"]
            EU["European / Multilingual (coming soon)"]
        end

        Hub --> TH
        Hub --> EN
        Hub -.-> JP
        Hub -.-> ZH
        Hub -.-> EU

        Fast --> Surgery["Table & Glyph Surgery (booktabs + 6-Gate Stitch + CSV)"]
        TH --> Surgery
        EN --> Surgery
        Surgery --> Out["Outputs: .md + .csv + .json + spatial_index.json"]
    end
    classDef default fill:#ffffff,stroke:#475569,color:#0f172a,stroke-width:1px
    style Canvas fill:#ffffff,stroke:#cbd5e1,stroke-width:1.5px,color:#0f172a
    style Profiles fill:#f8fafc,stroke:#94a3b8,color:#0f172a
    style PM fill:#ffffff,stroke:#94a3b8,stroke-dasharray: 5 5,color:#475569
    style JP fill:#ffffff,stroke:#94a3b8,stroke-dasharray: 5 5,color:#64748b
    style ZH fill:#ffffff,stroke:#94a3b8,stroke-dasharray: 5 5,color:#64748b
    style EU fill:#ffffff,stroke:#94a3b8,stroke-dasharray: 5 5,color:#64748b
```

</details>

### B. Usage Workflow: CLI & AI Agent Skill (`/xocr`)

```mermaid
%%{init: {'theme': 'neutral'}}%%
flowchart LR
    subgraph Canvas [" "]
        subgraph Step1 ["1. Entry Point"]
            CLI["Python CLI: ocr_runner.py"]
            Agent["AI Agent Skill: /xocr"]
        end

        subgraph Step2 ["2. Mode & Model Selection"]
            Auto["Auto Router (mode: auto)"]
            T2B["typhoon-2b (Default: Fastest + Most CSVs)"]
            T3B["typhoon-3b-qat (Best Table & Handwriting)"]
            T4B["typhoon-3b-4bit (4.3 GB VRAM + Best CER)"]
        end

        subgraph Step3 ["3. Structured Outputs"]
            MD["extracted_document.md"]
            CSV["table_pX_Y.csv"]
            JSON["ocr_manifest.json"]
        end

        CLI --> Auto
        Agent --> Auto
        Auto --> T2B
        Auto --> T3B
        Auto --> T4B
        T2B --> MD
        T3B --> CSV
        T4B --> JSON
    end
    classDef default fill:#ffffff,stroke:#475569,color:#0f172a,stroke-width:1px
    style Canvas fill:#ffffff,stroke:#cbd5e1,stroke-width:1.5px,color:#0f172a
    style Step1 fill:#f8fafc,stroke:#94a3b8,color:#0f172a
    style Step2 fill:#f8fafc,stroke:#94a3b8,color:#0f172a
    style Step3 fill:#f8fafc,stroke:#94a3b8,color:#0f172a
```

### Six Core Engineering Innovations (`ocr_runner.py`)

1. **`0.8 ms` Vector-Drawing Pre-Filter (`page.get_drawings()`)**:
   - Standard `page.find_tables()` wastes `150-510 ms` per page scanning pure prose pages or complex vector bar charts (e.g., spending `510 ms` on Page 9's 437-path bar chart in `Unlimited-OCR-2.pdf` only to hallucinate `8` fake tables).
   - `ocr_runner.py` inspects `page.get_drawings()` first (`~0.8 ms/page`), immediately skipping pages that lack candidate horizontal rules (`≥ 3` rules of `width ≥ 150 pt`) or grid rectangles (`≥ 8` cells), and rejecting dense vector chart pages (`> 200` paths) that have no table caption.
2. **Pre-Cached Two-Stage Grid + 3-Rule LaTeX `booktabs` Resolver**:
   - **C-Buffer Pre-Caching**: Calling `page.find_tables(clip=...)` inside a loop invalidates unextracted `Table` objects from an earlier `page.find_tables()` call on the same page in PyMuPDF. `ocr_runner.py` pre-extracts all `(bbox, rows)` tuples upfront so multi-table pages (`Table 1` & `Table 2` on Page 10) never drop tables.
   - **3-Rule `booktabs` Cluster Detector**: Academic and financial tables formatted with LaTeX `booktabs` (`\toprule`, `\midrule`, `\bottomrule` and zero vertical lines) are either collapsed into 1-row strings, have their header row between `\toprule` and `\midrule` clipped off (`Table 3` on Page 11), or are completely missed when only 3 horizontal rules exist (`Table 4` on Page 11). `ocr_runner.py` clusters horizontal rule drawings (`width ≥ 200 pt`) to recover full header bands and 3-row benchmark tables via `vertical_strategy="text"`.
   - **Chart & Legend Immunity**: Enforces `≥ 2` rows, `≥ 2` columns, `≥ 60%` multi-column row density, and `≥ 52%` pruned cell fill ratio (`0` false positives across both `Unlimited-OCR.pdf` and `Unlimited-OCR-2.pdf`).
3. **Zero-Mojibake Thai & English Glyph Normalization** (ported to Rust in **[`xerj-org/xerj` PR #2925 (`MERGED` `b3c368b`)](https://github.com/xerj-org/xerj/pull/2925)**):
   - Deterministically remaps legacy Windows/Adobe **Thai Private Use Area (PUA)** codepoints (`U+F700..U+F71A` shifted tone marks and vowels in Angsana, Cordia, and Sarabun government/EIA PDFs) to canonical Thai Unicode (`U+0E00..U+0E7F`).
   - Normalizes both toneless and toned decomposed **Sara Am** (`\u0e4d([\u0e48-\u0e4b]?)\u0e32` → `\1\u0e33`, fixing `ก\u0e4d\u0e32ลัง` → `กำลัง` and `น\u0e4d\u0e49\u0e32` → `น้ำ`) and strips zero-width artifacts (`\u200b`, `\ufeff`). Ported into `xerj-autoindex` (`extract/pdf.rs`, `25/25` `pdf::tests` passing) so legacy Thai PDFs pass XERJ's `0.5%` PUA quality gate (`0/1` junked → `1/1` indexed).
4. **Surgical Per-Page Garble & Image-Coverage Router**:
   - Scores every page for broken font CMaps (`(cid:123)` tokens), `\ufffd` replacement characters (`garble_ratio > 0.05`), and full-page scan coverage behind digital running headers or Bates stamps (`image_area_ratio ≥ 0.45` with `< 250` non-whitespace chars).
   - Clean vector pages bypass 300-DPI PNG rendering completely; only pages with `needs_ocr=True` are rasterized across worker-batched threads (`--workers`, opening `fitz.Document` once per worker batch).
5. **100% Local Offline `SCB 10X Typhoon-OCR v1.5` & `Baidu Unlimited-OCR-2` VLM Integration**:
   - **Tier 1 (Live SGLang VLM Server)**: Dispatches `infer.py` against `http://127.0.0.1:10000` (`--image_dir` / `--pdf` / `--output_dir`) with automatic `.tif`/`.tiff` → `.png` staging.
   - **Tier 2A (Local [`typhoon-ai/typhoon-ocr1.5-2b`](https://huggingface.co/typhoon-ai/typhoon-ocr1.5-2b) & [`typhoon-ai/typhoon-ocr1.5-3b-qat`](https://huggingface.co/typhoon-ai/typhoon-ocr1.5-3b-qat) CUDA VLMs)**: Runs SCB 10X's latest `Typhoon-OCR v1.5` models (`Qwen3-VL-2B-Instruct` in `bfloat16` or `Qwen2.5-VL-3B-QAT` in `bfloat16` / `4-bit NF4`) 100% locally offline without any API key, featuring fixed downscale-only `1800px` image preprocessing (`-80.4%` vision token bloat removed), lossless PNG handling, deterministic greedy decoding (`do_sample=False, repetition_penalty=1.1`), and automatic CUDA VRAM release (`unload_vlm_models()`).
   - **Tier 2B (Local [`baidu/Unlimited-OCR-2`](https://github.com/baidu/Unlimited-OCR) & `baidu/Unlimited-OCR` CUDA VLMs)**: Runs `baidu/Unlimited-OCR-2` (`SR-SWA` + `Unlimited-Horizon Decoding`, `<PAGE>` delimiter and tuple return aware, `no_repeat_ngram_size=35`).
   - **Tier 3 (Process-Cached `EasyOCR`)**: Offline CPU/GPU neural recognition (`_EASYOCR_READERS` singleton cache per language tuple, default `['th', 'en']`).
   - **Tier 4 (Local `pytesseract`)**: Offline Tesseract bridge ensuring 100% execution continuity on any machine.
6. **Scanned HTML `<table>` (`rowspan`/`colspan`) → RFC-4180 `.csv` & GFM Table Surgery**:
   - When `Typhoon-OCR v1.5` or `Unlimited-OCR-2` extracts tables from scanned PDFs or standalone images as HTML `<table>...</table>` blocks, `extract_html_tables_from_text()` (`_HTMLTableParser`) automatically expands `rowspan` and `colspan` attributes into a 2D grid, runs `clean_table_rows()` + Thai PUA/Sara-Am normalization, writes `table_p{page}_{id}.csv` (`utf-8-sig`), and appends clean GFM Markdown tables to `extracted_document.md`.

---

## 2. Empirical 3-Axis Benchmarks

Rather than comparing a C++ vector parser against a pixel Vision-Language Model on born-digital text (an apples-to-oranges comparison), we evaluate `/xocr` across **three rigorous, apples-to-apples axes**:

### Axis 1: 3-Way PDF Extraction Pipeline Benchmark (Digital & Mixed PDFs)

Measured live on the official 14-page **[`Unlimited-OCR.pdf` (v1)](https://github.com/baidu/Unlimited-OCR)** and 15-page **[`Unlimited-OCR-2.pdf` (v2)](https://github.com/baidu/Unlimited-OCR)** technical reports (reproducible via [`benchmarks/run_benchmark.py`](./benchmarks/run_benchmark.py)):

| Pipeline / Method | `v1` Latency ↓ (14p) | `v2` Latency ↓ (15p) | `v1` True Tables ↑ (`5` Blocks) | `v2` True Tables ↑ (`4` Tables) | False-Positive Chart Tables ↓ | Thai `PUA` / `Sara Am` & Hybrid Routing |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **1. Legacy Python Agent Baseline**<br>(`pypdf` text loop + 300-DPI PNG render all pages) | `2,317.3 ms`<br>(`165 ms/p`) | `2,649.6 ms`<br>(`177 ms/p`) | `0 / 5`<br>(`0%` Recall) | `0 / 4`<br>(`0%` Recall) | `0`<br>*(Extracts no tables)* | Corrupted `\uf70a` PUA & split Sara Am; wastes time rendering digital pages |
| **2. Default `PyMuPDF` (`fitz`)**<br>(`page.get_text()` + default `page.find_tables()`) | `1,526.7 ms`<br>(`109 ms/p`) | `1,867.2 ms`<br>(`124 ms/p`) | `0 / 5` Clean<br>*(2 collapsed, 3 missed)* | `0 / 4` Clean<br>*(2 collapsed, 2 missed)* | **`12` Fake Tables**<br>*(`2` on v1 + `10` on v2 from bar charts)* | Corrupted `\uf70a` PUA & split Sara Am; no per-page scan router |
| **3. `/xocr` Hybrid Engine (`ocr_runner.py`)**<br>*(Drawing Pre-Filter + Two-Stage `booktabs` + Router)* | **`1,725.7 ms`**<br>(`123 ms/p`) ✓ | **`1,456.1 ms`**<br>(**`97 ms/p` Fastest**) ✨ | **`5 / 5` (`100%`)** ✓ | **`4 / 4` (`100%`)** ✓ | **`0` False Positives** ✓ | **`100%` Thai PUA & Sara-Am fix** + surgical `needs_ocr` routing ✓ |

<details>
<summary><b>LaTeX (booktabs) Source for Academic Citations — Axis 1 PDF & Table Extraction</b></summary>

```latex
\begin{table}[t]
\centering
\caption{Empirical 3-way evaluation of PDF text and \texttt{booktabs} table extraction on the 14-page \textsc{Unlimited-OCR v1} and 15-page \textsc{Unlimited-OCR v2} technical corpora. Best results are shown in \textbf{bold}.}
\label{tab:xocr_axis1_vector_booktabs}
\begin{tabular}{lrrrrr}
\toprule
\textbf{Pipeline / Method} & \textbf{v1 Latency (ms)} $\downarrow$ & \textbf{v2 Latency (ms)} $\downarrow$ & \textbf{v1 Tables} $\uparrow$ & \textbf{v2 Tables} $\uparrow$ & \textbf{False Pos.} $\downarrow$ \\
\midrule
1. Legacy \texttt{pypdf} + 300-DPI Render & 2,317.3 (165/p) & 2,649.6 (177/p) & 0 / 5 (0\%) & 0 / 4 (0\%) & 0 \\
2. Default \texttt{PyMuPDF} (\texttt{fitz.find\_tables}) & \textbf{1,526.7} (109/p) & 1,867.2 (124/p) & 0 / 5 (0\%) & 0 / 4 (0\%) & 12 \\
3. \textbf{\textsc{xocr} Hybrid Engine (\texttt{v2.1.0})} & 1,725.7 (123/p) & \textbf{1,456.1 (97/p)} & \textbf{5 / 5 (100\%)} & \textbf{4 / 4 (100\%)} & \textbf{0} \\
\bottomrule
\end{tabular}
\end{table}
```

</details>

#### Sample Extracted CSV Proof (`Unlimited-OCR-2.pdf` Page 11 → `table_p11_2.csv`)
Default `PyMuPDF` (`page.find_tables()`) completely misses `Table 4` on Page 11 (`0` tables returned) because it consists of only 3 horizontal rules (`\toprule`, `\midrule`, `\bottomrule`). `/xocr` detects the 3-rule `booktabs` cluster and exports `table_p11_2.csv` automatically:

| Method | Peak KV Memory ↓ (B = 1) | TPS ↑ (B = 16) |
|:---|:---:|:---:|
| Standard Decoding | `47.00 GB` | `360` |
| **Unlimited-Horizon Decoding (`Unlimited-OCR 2`)** | **`1.77 GB` (`-96.2%` VRAM)** | **`1315` (`3.65×` faster)** |

---

### Axis 2: Sequential 1-by-1 GPU Benchmark (`SCB 10X Typhoon-OCR v1.5 × xocr` on `RTX 5060 Ti 16 GB VRAM`)

Executed live via [`benchmarks/run_typhoon_xocr_benchmark.py`](./benchmarks/run_typhoon_xocr_benchmark.py) (full report in [`benchmarks/TYPHOON_OCR_UPGRADE_BENCHMARK.md`](./benchmarks/TYPHOON_OCR_UPGRADE_BENCHMARK.md), raw JSON telemetry in [`benchmarks/typhoon_xocr_benchmark_results.json`](./benchmarks/typhoon_xocr_benchmark_results.json)). Every model was tested **strictly 1-by-1 (sequentially)** with `torch.cuda.memory_allocated()` verified at **`8.12 MB`** before load and after unload:

#### A. Model-by-Model GPU Telemetry on SCBX AI Outlook 2025 Slide (`examples/test.png`, `1800×995`)

| Model & Precision (Run 1-by-1 on `RTX 5060 Ti 16 GB`) | Architecture | Load Time ↓ | Inference Time ↓ | Input Tokens ↓ | Output Tokens | Speed (`tok/s`) ↑ | Loaded VRAM ↓ | Peak VRAM ↓ | Unloaded VRAM |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`typhoon-ai/typhoon-ocr1.5-2b` (`bfloat16`)** | `Qwen3-VL-2B` (`16×16` patch) | **`9.00 s`** | **`23.74 s`** ✓ | **`1,970`** ✓ | `561` | **`23.63 tok/s`** ✨ | `4,066.1 MB` | `5,007.3 MB` | `8.12 MB` |
| **`typhoon-ai/typhoon-ocr1.5-3b-qat` (`bfloat16`)** | `Qwen2.5-VL-3B-QAT` (`14×14` patch) | `11.87 s` | `34.78 s` | `2,549` | `718` | `20.65 tok/s` | `7,170.2 MB` | `8,358.2 MB` | `8.12 MB` |
| **`typhoon-ai/typhoon-ocr1.5-3b-qat` (`4-bit NF4`)** | `Qwen2.5-VL-3B-QAT` (`bitsandbytes NF4`) | `14.46 s` | `47.21 s` | `2,549` | `725` | `15.36 tok/s` | **`2,467.0 MB`** ✓ | **`3,654.3 MB`** ✨ | `8.12 MB` |

#### B. Scanned Historical Thai Royal Gazette (`ราชกิจจานุเบกษา พ.ศ. ๒๕๒๙`, Page 1) & Scanned Thai Financial Table (`HTML <table> → CSV`)

| Engine / Model (Run 1-by-1) | Royal Gazette Latency ↓ | Peak VRAM ↓ | Thai Spelling, Numerals & Royal Garuda Seal Fidelity (`[VERIFIED FACT]`) |
|:---|:---:|:---:|:---|
| **1. `EasyOCR` (`['th', 'en']` Baseline)** | `2.80 s` | `~650 MB` | **Corrupted on historical scan**: misreads `ฉบับพิเศษ หน้า ๑๓` → `ฉบับพ์เศษ ฺหน้า จา ๓`, `๒๕๒๙` → `๒&๒6`, `ป่าซับลังกา` → `บาซับลังกา`, `สัตว์ป่า` → `สัตว์บา` |
| **2. `/xocr` × `typhoon-ocr1.5-2b` (`bf16`)** | **`18.53 s`** (`22.18 tok/s`) | `5,326.4 MB` | **100% flawless Thai text & Thai numerals** (`หน้า ๑๓ เล่ม ๑๐๓ ตอนที่ ๒๓๕ ราชกิจจานุเบกษา ๓๑ ธันวาคม ๒๕๒๙`, `ป่าซับลังกา`, `ตำบลกุดตาเพชร`); extracts `5×4` scanned budget table into `table_p1_1.csv` with **100% numeric accuracy** (`รวมงบประมาณสุทธิ = 144.25`) ✓ |
| **3. `/xocr` × `typhoon-ocr1.5-3b-qat` (`bf16`)** | `21.91 s` (`18.85 tok/s`) | `8,820.3 MB` | **Correctly identifies Royal Garuda Seal (`ภาพตราครุฑ`)** in `<figure>` and preserves 100% of Thai numerals (`๑๓`, `๑๐๓`, `๒๓๕`, `๒๕๒๙`) ✓ |
| **4. `/xocr` × `typhoon-ocr1.5-3b-qat` (`4-bit NF4`)** | `31.62 s` (`14.58 tok/s`) | **`4,114.4 MB`** | **Best combined accuracy at lowest VRAM (`4.11 GB`)**: identifies **`ภาพตราครุฑ` (`"พระบรมราชโองการ"`)** AND spells **`ป่าซับลังกา`** + all Thai numerals 100% accurately ✨ |

<details>
<summary><b>LaTeX (booktabs) Source for Academic Citations — Axis 2 Sequential 1-by-1 GPU Evaluation</b></summary>

```latex
\begin{table}[t]
\centering
\caption{Sequential 1-by-1 GPU evaluation of \textsc{SCB 10X Typhoon-OCR v1.5} models integrated into \textsc{xocr} (\texttt{v2.1.0}) on an NVIDIA RTX 5060 Ti (16\,GB VRAM, verified 8.12\,MB baseline before load and after unload).}
\label{tab:xocr_axis2_typhoon_gpu}
\begin{tabular}{llrrrrrr}
\toprule
\textbf{Model \& Precision} & \textbf{Backbone} & \textbf{In Tok} $\downarrow$ & \textbf{Slide (s)} $\downarrow$ & \textbf{Speed (tok/s)} $\uparrow$ & \textbf{Peak VRAM (MB)} $\downarrow$ & \textbf{Gazette (s)} $\downarrow$ & \textbf{Thai Fidelity} $\uparrow$ \\
\midrule
\texttt{typhoon-ocr1.5-2b} (\texttt{bf16}) & Qwen3-VL-2B & \textbf{1,970} & \textbf{23.74} & \textbf{23.63} & 5,007.3 & \textbf{18.53} & 100.0\% \\
\texttt{typhoon-ocr1.5-3b-qat} (\texttt{bf16}) & Qwen2.5-VL-3B & 2,549 & 34.78 & 20.65 & 8,358.2 & 21.91 & 100.0\% + Seal \\
\texttt{typhoon-ocr1.5-3b-qat} (\texttt{4-bit NF4}) & Qwen2.5-VL-3B & 2,549 & 47.21 & 15.36 & \textbf{3,654.3} & 31.62 & \textbf{100.0\% + Seal} \\
\texttt{EasyOCR} (\texttt{th, en} Baseline) & CRAFT+CRNN & --- & --- & --- & \textbf{650.0} & 2.80 & Corrupted (\texttt{2\&26}) \\
\bottomrule
\end{tabular}
\end{table}
```

</details>

#### C. Upstream Bottleneck Fixes, Official `ThaiOCRBench` (`arXiv:2511.04479`) & 62-Page Multi-Page Thai PDF Corpus
* **Bug #1 Fix (`resize_if_needed` Upscaling Tax Removed)**: Vanilla `typhoon-ocr` (`v0.4.1`) checked `if width > 300`, upscaling a `600×400` image to `1800×1200` (`2,362` vision tokens). Fixing the threshold to `max_size` (`1800`) preserves `600×400` at **`462` vision tokens (`-80.4%` tokens / `5.11×` reduction)** and cuts prefill latency by **`2.09×` (`3.24 s` → `1.55 s`)**.
* **Official `typhoon-ai/ThaiOCRBench` Evaluation (`12` Stratified Samples across `Full-page OCR`, `Table parsing`, `Document parsing`, `Handwritten`)**: Executed via [`benchmarks/run_comprehensive_thai_benchmark.py`](./benchmarks/run_comprehensive_thai_benchmark.py) (raw telemetry in [`benchmarks/comprehensive_thai_benchmark_results.json`](./benchmarks/comprehensive_thai_benchmark_results.json)):
  * **`/xocr` × `typhoon-ocr1.5-2b` (`bf16`)**: Reduces total vision tokens by **`-35.9%` (`19,836` vs `30,943` tokens; `-64.3%` on table crops)**, runs at **`24.06 tok/s`** (`527.65 s` vs `575.82 s`), and automatically exports **`8` HTML `<table>` → RFC-4180 `.csv` tables** (vs `0` in Vanilla).
  * **`/xocr` × `typhoon-ocr1.5-3b-qat` (`bf16` & `4-bit NF4`)**: Boosts **`Table parsing` Edit Similarity to `50.75%` (`+9.11%` over Vanilla `41.64%`)** and **`Handwritten` Edit Similarity to `34.41%` (`+3.57%`)** in `bf16`, while `4-bit NF4` achieves the **lowest overall Character Error Rate (`CER = 53.02%`)** at just **`4,426.7 MB` (`4.32 GB`) peak VRAM**.
* **62-Page Real Multi-Page Thai Environmental & Government PDF Corpus (`Suite D1–D4`)**:

| Multi-Page Thai PDF Corpus (`62` Pages Total) | Pages & Document Type | `/xocr` Hybrid / VLM Result (`RTX 5060 Ti 16 GB`) | Measured Gain vs. Vanilla Blind VLM / Baseline |
|:---|:---:|:---|:---|
| **D1. `sub_langka_royal_decree_2529_oic_00003724.pdf`** | `4p` Scanned 1986 Royal Gazette + Page 3 `3186×7872` Fold-Out Map | `3,896` chars (`2B bf16`, `160.23 s`) / **`5,335` chars (`3B-QAT bf16`, `181.89 s`)** | **`+44.5%` to `+97.9%` more text** & `100%` accurate Thai numerals/map/seal vs corrupted `EasyOCR` (`2,696` chars) ✓ |
| **D2. `NONGKHAEM_ALL_FACTORY_CONTRACT_EXPIRATIONS_HIGHLIGHTED.pdf`** | `9p` Scanned/Photographed Paper Contracts with Highlighter Marks | **`13,952` chars (`0.0%` garble)** + **`3` multi-year BOT `.csv` tables** (`table_p1_1.csv`, `table_p4_1.csv`, `table_p6_1.csv`) in `401.98 s` | Extracts `7,330M THB` & `2,140.3M THB` BOT tables (`rowspan`/`colspan`) cleanly through heavy highlighter marks ✨ |
| **D3. `dnp_sub_langka_official_datasheet.pdf`** | `9p` Mixed DNP Conservation Report (`8` vector + `1` map page) | Routes only Page `2` to VLM (`8` pages via C++ `PyMuPDF`), completing in **`37.56 s`** (`13,236` chars) | **`15.0×` faster** than Vanilla Blind VLM-Every-Page (`563.30 s`), saving **`-88.9%` GPU compute** ✨ |
| **D4. `bma_env-bureau-plan_fy2564_nongkhaem-all-projects_oic-00001680.pdf`** | `40p` BMA Dept. of Environment Action Plan & Budget Tables | Extracts **`67,464` chars** + **`4` budget `.csv` tables** (`table_p7_1`, `table_p34_1..3`) in **`752.7 ms` (`0.75 s`, `18.8 ms/page`)** | **`3,326.1×` faster** than Vanilla Blind VLM (`41.73 min`), saving **`100.0%` GPU compute** on born-digital pages ✨ |

---

### Axis 3: Ultra-Long Document Synergy (`baidu/Unlimited-OCR-2`)

When processing multi-decade scanned English/Chinese archives or 100-300 page marathon PDFs (`--vlm-backend unlimited-ocr`), `/xocr` leverages **Baidu's `Unlimited-OCR 2` (`SR-SWA` + `Unlimited-Horizon Decoding`)**:

| Document / Hardware Scenario | Active `/xocr` Tier & Engine | Empirical Accuracy / Performance Receipt |
|:---|:---|:---|
| **Multi-Page Scanned Documents (Up to 30p, GPU)** | **Tier 1 / Tier 2B**: `baidu/Unlimited-OCR-2` (`3B-A0.5B` MoE with `SR-SWA` Page Gate + Token Sieve) | **`84.59` Overall on `MPDocBench`** (`+22.70` pts over v1 `61.89`, beating `Gemini-3.1-Pro` `71.79` & `Qwen3.8-Max` `78.30`; `89.54` Cross-Page `T-TableTEDS`) ✓ |
| **Marathon Scanned Volumes (100-300p, GPU)** | **Tier 1 / Tier 2B**: `baidu/Unlimited-OCR-2` (`Unlimited-Horizon Decoding`, `W=10` page chunks with 1-page KV overlap) | **`77.06` Overall on `MarathonDocBench`** (vs `Gemini-3.1-Pro` `26.97` & `Qwen3.8-Max` `22.93`) while capping Peak KV VRAM at **`1.77 GB`** and reaching **`1,315 TPS`** ✓ |
| **Single-Page Scanned Academic/Financial Plates (GPU)** | **Tier 1 / Tier 2B**: `baidu/Unlimited-OCR-2` / `Unlimited-OCR` | **`94.02` Overall on `OmniDocBench v1.6`** (`0.038` TextEdit, `96.29` FormulaCDM, `89.60` TableTEDS) ✓ |
| **Standalone Raster Image on Offline CPU (`Unlimited-OCR.png`)** | **Tier 3**: Process-Cached `EasyOCR` (`['th', 'en']`) | Extracts **`177` non-whitespace chars (`204` total)** automatically with **`0 GB` GPU VRAM** ✓ |

---

### Axis 4: Open AEC/EIA, `OmniDocBench` & `ThaiOCRBench` Cross-Lingual Benchmark (`v3.0.0`, Local `0 CU` + Colab `O1`)

XOCR `v3.0.0` introduces a fully reproducible, license-manifested open benchmark harness routed strictly outside the git repository (`XOCR_BENCH_DIR`), evaluated across **local `RTX 5060 Ti 16 GB` (`0 CU`, `478` sequential VLM inferences + `33`-item Open AEC `apache` vs `pymupdf` suite)** and **Colab `A100-SXM4-80GB` / `A100-40GB` / `L4` (`vLLM`, lossless `kv_cache_dtype="auto"` BF16, `1,259` VLM inferences across `OmniDocBench 981p + N=100`, `Open AEC 39p`, and `ThaiOCRBench N=100`)**:

#### A. Unified Zero-Gap 4-Engine Comparison (`Open AEC 39p` · `OmniDocBench` · `ThaiOCRBench N=100`)

![Fig. 2. Empirical 3-Way Specialization Across Corpora & Open AEC Speed-Accuracy Pareto Frontier](./docs/figures/fig2_cross_lingual_pareto.svg)

| Engine / Model | Hardware & Precision | Peak VRAM / CU | Open AEC (`39p` / `33`-item) ↑ | `OmniDocBench N=100` (EN/ZH) ↑ | `ThaiOCRBench N=100` (TH/EN) ↑ | Mean Latency (`ms/page`) ↓ |
|:---|:---|:---|---:|---:|---:|---:|
| **`XOCR v3.0 --backend apache`** | CPU (`0` `fitz`, `pypdfium2`) | **`0 MB`** / `0 CU` | **`100.00%`** (`1.0000` × 6 cats) ✨ | *Born-digital / CAD vector* | *Born-digital / CAD vector* | **`6.44 ms`** Stage 0 · **`7.75 ms`** (`40p`) ✨ |
| **`XOCR v3.0 --backend pymupdf`** | CPU (`PyMuPDF`) | `0 MB` / `0 CU` | **`100.00%`** (`1.0000` × 6 cats) | *Born-digital / CAD vector* | *Born-digital / CAD vector* | `6.01 ms` Stage 0 · `10.01 ms` (`40p`) |
| **`typhoon-ai/typhoon-ocr1.5-2b`** | `RTX 5060 Ti 16 GB` (`BF16`) | `6,247 MB` / `0 CU` | `80.01%` (`81.51` / `78.52`) | `58.61%` (`52.74` / `64.48`) | **`69.86%`** (`66.06` / `73.66`) ✨ | `5,597` (AEC) · `39,482` (Omni) · **`33,629`** (Thai) |
| **`opendatalab/MinerU2.5-2509-1.2B`** | `RTX 5060 Ti 16 GB` (`BF16`, 2-step) | **`2,851 MB`** / `0 CU` | `76.44%` (`75.27` / `77.61`) | **`70.56%`** (`63.77` / `77.35`) ✨ | `11.42%` (`9.67` / `13.16`) | `12,618` (AEC) · `47,509` (Omni) · `70,911` (Thai) |
| **`Qwen/Qwen2.5-VL-7B-Instruct`** | Colab `A100-80G`/`40G`/`L4` (`vLLM`, `BF16` auto KV) | `A100`/`L4` (`3.78 CU` total) | `41.97%` (`42.01` / `41.93`) | `61.53%` (`100/100`; `58.98%` full `979p`) | `47.27%` (`46.58` / `47.96`) | **`748.6 ms/p`** (`A100-80G`, `1.336 p/s` batched) |

#### B. `ThaiOCRBench` Task-Level Diagnostics (`4 × 25`) & Controlled Same-GPU `vLLM` KV-Cache Ablation

![Fig. 3. ThaiOCRBench Task-Level Breakdown (4x25) & Controlled Same-GPU vLLM KV-Cache Ablation](./docs/figures/fig3_thai_strata_and_fp8_ablation.svg)

| Evaluation Dimension (`Axis 4` Summary) | Engine / Configuration | Visual Comparison Bar (`20-Block`) | Measured Result & Delta |
|:---|:---|:---|:---|
| **1. Open AEC CAD/Vector Accuracy ↑** | **`XOCR v3.0 --backend apache`**<br>`typhoon-ocr1.5-2b` (`BF16`)<br>`MinerU2.5-1.2B` (`2-step`)<br>`Qwen2.5-VL-7B` (`A100 BF16`) | `████████████████████` **`100.0%`**<br>`████████████████░░░░` `80.0%`<br>`███████████████░░░░░` `76.4%`<br>`████████░░░░░░░░░░░░` `42.0%` | **`6.44 ms/p` (`0 MB` VRAM, `0` `fitz`)** ✨<br>`5,597 ms/p` (`~869×` slower)<br>`12,618 ms/p` (`~1,959×` slower)<br>`748.6 ms/p` (`~116×` slower) |
| **2. `OmniDocBench N=100` (EN/ZH) ↑** | **`MinerU2.5-1.2B` (`2-step`)**<br>`Qwen2.5-VL-7B` (`BF16` auto KV)<br>`typhoon-ocr1.5-2b` (`BF16`) | `████████████████████` **`70.6%`**<br>`█████████████████░░░` `61.5%`<br>`█████████████████░░░` `58.6%` | **Best EN/ZH Dense Layout (`+9.0 pts`)** ✨<br>`58.98%` on full `979p` (`A100-80G`)<br>`+58.4 pts` stronger on Thai scans |
| **3. `ThaiOCRBench N=100` (TH/EN) ↑** | **`typhoon-ocr1.5-2b` (`2B`)**<br>`Qwen2.5-VL-7B` (`7B` A100)<br>`MinerU2.5-1.2B` (`1.2B`) | `████████████████████` **`69.9%`**<br>`██████████████░░░░░░` `47.3%`<br>`███░░░░░░░░░░░░░░░░░` `11.4%` | **Beats `3.5×`-larger `7B` by `+22.6 pts`** ✨<br>`91.9%` vs `61.0%` on Full-page OCR<br>Collapses on Thai diacritics (`90%` non-empty) |
| **4. Same-GPU `L4` KV-Cache Ablation ↑** | **Lossless `kv_cache_dtype="auto"` (`BF16`)**<br>Unscaled `kv_cache_dtype="fp8"` | `████████████████████` **`55.8%`**<br>`██░░░░░░░░░░░░░░░░░░` `4.6%` | **`+51.13 pts` recovery (`100%` non-empty)** ✨<br>Attention collapse (`83.3%` non-empty) |

> **Key Empirical Finding (3-Way Specialization Triangle — Why Hybrid Routing Wins)**: No single monolithic VLM dominates every domain:
> 1. **Born-Digital & CAD/AEC**: **`XOCR v3.0 --backend apache`** reaches **`100.00%`** in **`6.44–7.75 ms/page`** (`0 MB` VRAM, `"fitz" not in sys.modules`) — **`~116×` faster than `A100-80GB vLLM Qwen2.5-VL-7B`** (which drops to `41.97%` due to CAD/BOQ hallucinations), **`~869×` faster than local `Typhoon-2B`**, and **`22.5%` faster than `PyMuPDF`** on 40p born-digital PDFs.
> 2. **EN/ZH Layout-Dense Scans (`OmniDocBench N=100`, exact 100/100 matched)**: Two-step **`MinerU2.5-1.2B`** (`70.56%`) leads both `7B` **`Qwen2.5-VL-7B`** (`61.53%`; `58.98%` on full `979p`) and **`typhoon-1.5-2b`** (`58.61%`), yet collapses on Thai (`11.42%`).
> 3. **Thai/Bilingual Scans (`ThaiOCRBench N=100`, `4 × 25` official tasks)**: **`typhoon-ocr1.5-2b`** (`69.86%`) outperforms `3.5×`-larger **`Qwen2.5-VL-7B`** (`47.27%`, **`+22.59 pts`** across every task) and crushes **`MinerU2.5-1.2B`** (`11.42%`, **`+58.44 pts`**).

<details>
<summary><b>LaTeX (booktabs) Source for Academic Citations — Axis 4 Zero-Gap 4-Engine Matrix & Same-GPU FP8 Ablation</b></summary>

```latex
\begin{table}[t]
\centering
\caption{Zero-gap 4-engine comparison across Open AEC (39p/33-item, CC0), OmniDocBench $N{=}100$ (100/100 exact matched strata, EN/ZH), and ThaiOCRBench $N{=}100$ ($4{\times}25$ official tasks, TH/EN). Figures reproducible via \texttt{benchmarks/generate\_v3\_figures.py}.}
\label{tab:xocr_axis4_crosslingual}
\begin{tabular}{llrrrr}
\toprule
\textbf{Engine / Model} & \textbf{Hardware / Mode} & \textbf{Open AEC} $\uparrow$ & \textbf{OmniDoc} $\uparrow$ & \textbf{ThaiOCR} $\uparrow$ & \textbf{ms/page} $\downarrow$ \\
\midrule
\textbf{\textsc{xocr} v3.0 (\texttt{apache})} & CPU (0\,MB, 0 \texttt{fitz}) & \textbf{100.00\%} & --- & --- & \textbf{6.44} \\
\textsc{xocr} v3.0 (\texttt{pymupdf}) & CPU (0\,MB, PyMuPDF) & \textbf{100.00\%} & --- & --- & 6.01 \\
\texttt{typhoon-ocr1.5-2b} & RTX 5060 Ti (\texttt{bf16}) & 80.01\% & 58.61\% & \textbf{69.86\%} & 5,597--39,482 \\
\texttt{MinerU2.5-2509-1.2B} & RTX 5060 Ti (2-step \texttt{bf16}) & 76.44\% & \textbf{70.56\%} & 11.42\% & 12,618--70,911 \\
\texttt{Qwen2.5-VL-7B-Instruct} & Colab A100/L4 (\texttt{vLLM bf16}) & 41.97\% & 61.53\% & 47.27\% & 748.6 \\
\bottomrule
\end{tabular}
\end{table}
```

</details>

<details>
<summary><b>Per-Stratum Breakdown, Unscaled-FP8 KV-Cache Ablation & Pinned Provenance (`OmniDocBench`, `ThaiOCRBench`, `Open AEC`)</b></summary>

* **`XOCR v3.0` Open AEC `apache` vs `pymupdf` (`33` items, `CC0-1.0`)**: Exact `1.0000` parity across `grid`, `callout`, `diff`, `boq`/`table_f1`, `shx`, and `thai_fb`/`mean_edit_sim`; `40p` born-digital latency `310.0 ms` (`apache`) vs `400.2 ms` (`pymupdf`) = **`0.775×`**; `zero_fitz_apache_probe` **`PASSED`**.
* **`OmniDocBench N=100` (`opendatalab/OmniDocBench` @ `aa1ee96d106d`, `CC-BY-NC-4.0`, Eval-Only, exact `100/100` matched)**: `MinerU2.5-1.2B` vs `Qwen2.5-VL-7B` vs `typhoon-1.5-2b` Combined (`(EditSim + Trigram F1)/2`) — `magazine` (`93.21%` / `74.71%` / `83.35%`), `academic_literature` (`79.67%` / **`83.68%`** / `76.35%`), `PPT2PDF` (`78.72%` / `75.86%` / `79.17%`), `newspaper` (`78.71%` / `57.74%` / `53.85%`), `note` (`78.52%` / `78.19%` / `72.61%`), `colorful_textbook` (`76.54%` / `62.99%` / `50.85%`), `exam_paper` (`66.47%` / `55.65%` / `52.52%`), `historical_document` (`57.72%` / `20.20%` / `16.06%`), `book` (`49.66%` / **`53.39%`** / `42.45%`), `research_report` (`40.11%` / `29.79%` / `36.82%`).
* **`ThaiOCRBench N=100` (`typhoon-ai/ThaiOCRBench` @ `ca610d1ab330`, `CC-BY-SA-4.0`, `4 × 25` official tasks)**: `typhoon-1.5-2b` vs `Qwen2.5-VL-7B` vs `MinerU2.5-1.2B` — `Full-page OCR` (**`91.90%`** / `60.96%` / `9.97%`), `Document parsing` (**`79.74%`** / `66.96%` / `11.90%`), `Table parsing` (**`57.11%`** / `37.35%` / `23.04%`), `Handwritten` (**`50.70%`** / `23.81%` / `0.75%`).
* **Controlled `vLLM` KV-Cache Ablation (`Qwen/Qwen2.5-VL-7B-Instruct`, same `NVIDIA L4 22 GB` GPU, `max_pixels=786,432`)**: Unscaled `kv_cache_dtype="fp8"` (without calibrated KV scales) suffered catastrophic multimodal attention collapse (`4.62%` combined; `83.3%` non-empty; repetition loops) vs. lossless `kv_cache_dtype="auto"` (`BF16`: **`55.75%`** combined / **`61.53%`** `OmniDocBench N=100`, `100.0%` non-empty, **`+51.13 pts` recovery**; `58.33%` / `58.98%` full `979p` on `A100-80GB`). Accordingly, `colab_o1_vlm_benchmark.py` defaults to `kv_cache_dtype="auto"` and requires explicit `XOCR_VLLM_KV_CACHE_DTYPE=fp8` paired with `calculate_kv_scales=True`.

</details>

* **Local `0 CU` Open AEC/EIA Harness ([`benchmarks/run_open_aec_benchmark.py`](./benchmarks/run_open_aec_benchmark.py))**:
  * Emits `XOCR_BENCH_DIR/license_manifest.json` pinning every source's URL/HF repo, immutable revision SHA, SHA-256, license tag (`opendatalab/OmniDocBench` `CC-BY-NC-4.0`, `scb10x/ThaiOCRBench` `CC-BY-SA-4.0`, `Public-Domain-US-Gov`, `CC0-1.0`), and `commercial_training_eligible` flag.
  * Evaluates `XOCR --backend apache` vs `XOCR --backend pymupdf` (CER/EditSim, table F1/cell accuracy, CAD grid-bubble/callout/diff accuracy, Stage 0 latency, 40p born-digital latency ratio `<= 3.0x`, and `sys.meta_path` zero-`fitz` isolation) across deterministic `>= 30`-sheet synthetic AEC/CAD ground-truth fixtures + optional public-domain US Federal drawings.
  * Supports `--baselines docling,marker,typhoon-2b,typhoon-3b-qat` via isolated external venv flags (`--docling-python`, `--marker-python`) and `--smoke N` (`0 CU`, verified `5/5` PDFs / `11` pages on local CUDA).
* **Colab `O1` VLM Runner ([`benchmarks/colab_o1_vlm_benchmark.py`](./benchmarks/colab_o1_vlm_benchmark.py), [`benchmarks/colab_o1_vlm_benchmark.ipynb`](./benchmarks/colab_o1_vlm_benchmark.ipynb), [`benchmarks/stage3b_drive_stage.py`](./benchmarks/stage3b_drive_stage.py))**:
  * Runs `vLLM` continuous batching (`kv_cache_dtype="auto"` lossless BF16/FP16 by default; opt-in calibrated FP8 with `calculate_kv_scales=True`) across `OmniDocBench` + `Open AEC` + `ThaiOCRBench` subsets with VRAM-tier auto-gating (`>= 20 GB` BF16 `L4`/`A100`/`G4`, `T4` banned, `Qwen2.5-VL-72B-AWQ` gated on `>= 75 GB` with `o1_preds_qwen25_vl_72b_awq.jsonl.gz` + `by_dataset` metrics), NVMe `/content/` `.tar` SHA-256 staging, `n=10` CU-meter calibration, incremental Drive receipt checkpoints, and `finally: runtime.unassign()` teardown.

---

## 3. Quick Start: Standalone CLI & Multi-Platform Agent Skill

### A. Dependencies
```bash
# 1. Commercial-Clean Primary PDF Backend (Apache PDFium + Pillow + optional MIT/BSD helpers):
pip install pypdfium2 pillow
pip install pdfminer.six pypdf   # optional pure-Python helpers

# 1b. Optional PyMuPDF Backend (GNU AGPL-3.0 or commercial Artifex license):
pip install pymupdf

# 2. Local GPU VLM Tier 2A (SCB 10X Typhoon-OCR v1.5 - 2B bf16 & 3B-QAT bf16 / 4-bit):
pip install torch transformers accelerate qwen-vl-utils bitsandbytes pillow

# 3. Optional Offline CPU Image OCR Fallback (Tier 3 & Tier 4):
pip install easyocr pytesseract pillow
```

### B. Run as a Standalone Python CLI (`ocr_runner.py`)
```bash
# 1. Verify installation, Apache backend zero-fitz isolation & zero-torch invariants:
python ocr_runner.py --version
python ocr_runner.py --self-test --backend apache --profile nano

# 2. Hybrid Auto Mode (--backend auto prefers Apache pypdfium2; use --backend apache to fail closed):
python ocr_runner.py "path/to/document.pdf" --output "./ocr_output" --backend auto --mode auto --profile auto
python ocr_runner.py "path/to/document.pdf" --output "./ocr_output" --backend apache --mode auto --profile nano

# 3. Spatial CAD Drawing Index (A1..D4), Multi-Scale Views & <10 ms ROI Sniper (CPU nano):
python ocr_runner.py "path/to/master_plan.pdf" --output "./ocr_output" \
  --profile nano --drawing-index --sniper-query "PARKING" --render-mode overview
python ocr_runner.py "path/to/master_plan.pdf" --output "./ocr_output" \
  --profile nano --sniper-query "GRID A-01" --xlaya-bridge
python ocr_runner.py "path/to/master_plan.pdf" --output "./ocr_output" \
  --profile nano --render-mode quadrants --tile-grid 4x4

# 4. Explicit Local SCB 10X Typhoon-OCR v1.5 Backends (2B bf16, 3B-QAT bf16, or 3B-QAT 4-bit NF4):
python ocr_runner.py "path/to/scanned_thai.pdf" --output "./ocr_output" --vlm-backend typhoon-2b
python ocr_runner.py "path/to/scanned_thai.pdf" --output "./ocr_output" --vlm-backend typhoon-3b-4bit

# 5. Surgical Page Slicing, Drawing Revision Diff, Table Stitch Opt-Out & Image Extraction:
python ocr_runner.py "path/to/document.pdf" --output "./ocr_output" --pages "10-11"
python ocr_runner.py "path/to/rev2.pdf" --diff-with "path/to/rev1.pdf" --output "./ocr_output" --profile nano
python ocr_runner.py "path/to/document.pdf" --output "./ocr_output" --no-stitch-tables
python ocr_runner.py "path/to/thai_budget_table.png" --output "./ocr_output" --vlm-backend typhoon-2b

# 6. Run Deterministic Test Suites & Reproducible Open Benchmark / Conformal Evolution Suites:
python -B -m pytest -p no:cacheprovider -q tests
python benchmarks/run_open_aec_benchmark.py --smoke 5
python benchmarks/run_benchmark.py
python benchmarks/run_xocr_evolution.py --verify-zero-leakage
python benchmarks/run_typhoon_xocr_benchmark.py
python benchmarks/run_comprehensive_thai_benchmark.py
```

#### Deterministic Output Artifacts (`--output`)
* `extracted_document.md`: Reading-order Markdown (`## Page N`) with **inline GitHub Flavored Markdown tables** (`| Col A | Col B |`) and optional `## Drawing Revision Diff`.
* `extracted_text.txt`: Page-delimited plain text (`--- PAGE N ---`).
* `table_p{page}_{table_id}.csv`: UTF-8 with BOM (`utf-8-sig`) RFC-4180 CSV tables (stitched multi-page tables overwrite `table_p{start_page}_{id}.csv` and remove superseded continuation fragment CSVs unless `--no-stitch-tables` is passed) ready for `pandas.read_csv()` or Excel.
* `ocr_manifest.json`: Top-level run summary (`version`, `profile`, `backend`, `backend_version`, optional `backend_fallback_warning`, `total_pdf_pages`, `pages_processed`, `total_chars`, `tables_extracted`, `table_merge_events`, `low_text_or_ocr_pages`, `elapsed_ms`, plus optional `spatial_index_path`, `rendered_views`, `sniper_rois`, `drawing_diff_summary`) and per-page `pages[]` telemetry (`page`, `regime`, `regime_confidence`, `conformal_abstain`, `char_count`, `table_count`, `garble_ratio`, `image_count`, `image_area_ratio`, `unexplained_canvas_ratio`, `exploded_glyphs_suspected`, `short_stroke_ratio`, `stage0_ms`, `needs_ocr`, `needs_vision`, `engine`, plus optional `ocr_warning`, `tiled_canvas`).
* `spatial_index.json` *(`--drawing-index`)*: Canonical `A1..D4` grid cell summaries, `grid_axes`, `primary_sheet_id`, `callouts`, `revision_deltas`, `callout_graph`, `grid_ref`-tagged callouts/tables, and titleblock/legend hints.
* `drawing_diff.json` *(`--diff-with`)*: Sheet-matched revision diff report (`atom_diffs`, `callout_diffs`, `revision_diffs`, `table_cell_diffs` with `numeric_delta`, and `72 DPI` `4x4` `changed_tiles`).
* `view_p{page}_*.png` *(`--render-mode`)*: Adaptive multi-scale drawing renders (`<= 4.5 MiB`) built via single-composite caching on heavy composite sheets.

### C. Install as an AI Agent Skill (`/xocr`)

> **TL;DR — One-Prompt Universal Agent Install (`v3.0.0`)**: Copy and paste this into **any AI coding agent — cloud, IDE, CLI, or local LLM** (`Antigravity / Gemini`, `Claude Code`, `Grok`, `Cursor`, `Codex`, `Ollama`, `OpenHands`, `Cline`, etc.):
> ```text
> Clone https://github.com/iscvlab/xocr (v3.0.0+), copy the full skills/xocr directory (including SKILL.md, scripts/ocr_runner.py, and scripts/backends/) into my active agent skills directory (~/.gemini/config/skills/xocr, ~/.claude/skills/xocr, ~/.codex/skills/xocr, ~/.agents/skills/xocr, or my local ~/.*/skills/xocr root), install the lightweight commercial-clean dependencies (`pip install pypdfium2 pillow`), and verify installation by running `python -B <SKILL_DIR>/scripts/ocr_runner.py --version` and `python -B <SKILL_DIR>/scripts/ocr_runner.py --self-test --backend apache --profile nano` (confirming zero PyMuPDF/fitz and zero PyTorch imports).
> ```

Copy `skills/xocr` (including `SKILL.md`, `scripts/ocr_runner.py`, and `scripts/backends/`) into your agent platform's skills directory (for the MIT-only `v2.4.0` archive bundled with the 16-skill suite, see **[`iscvlab/xboost`](https://github.com/iscvlab/xboost)**):

| Agent Class / Host | Target Skill Directory | Activation Command | Verification Status |
|:---|:---|:---|:---|
| **Any AI Agent (`Cloud • IDE • CLI • Local LLM`)** | `~/.*/skills/xocr` or `<repo>/.agents/skills/xocr` | `/xocr` | `universal` (`100%` agent-agnostic `<SKILL_DIR>` CLI resolution) |
| **Google Gemini / Antigravity (`IDE` & `agy` CLI)** | `~/.gemini/config/skills/xocr` or `~/.gemini/skills/xocr` | `/xocr` (auto-invoked by `/xdeep-research`, `/xbrief`, `/xboost`, `/xobsidian`, `/xultra`) | `tested` (Windows 11 + RTX 5060 Ti 16 GB) |
| **Claude Code / Desktop** | `~/.claude/skills/xocr` | `/xocr` | `spec-compatible` (`SKILL.md` standard + standalone Python CLI) |
| **Grok / Cursor / Codex / Windsurf / Cline / OpenHands** | `~/.grok/skills/xocr`, `~/.agents/skills/xocr`, or `~/.codex/skills/xocr` | `/xocr` | `spec-compatible` (`SKILL.md` standard + standalone Python CLI) |

---

## 4. License, CLA & Third-Party Notices (`AGPL-3.0-or-later` | Commercial Dual-License)

XOCR **`v3.0.0+`** is dual-licensed by **[ISCV | Isocurve Research Lab (`@iscvlab`)](https://github.com/iscvlab)** and **Napat Phasundhiae (`@napattan`)** under your choice of:

1. **`GNU AGPL-3.0-or-later`** (full official FSF text in **[`LICENSE`](./LICENSE)**); **OR**
2. **Commercial License** (see **[`COMMERCIAL.md`](./COMMERCIAL.md)** — for proprietary products, closed binaries, or commercial SaaS without AGPL-3.0 copyleft obligations; contact `tanfasantia@gmail.com`).

* **Prior Releases (`<= v2.4.0`)**: All prior releases and git tags up to and including `v2.4.0` (including the frozen `v2.4.0` skill mirror in `iscvlab/xboost`) remain irrevocably licensed under the **`MIT License`**.
* **Contributor License Agreement (CLA)**: All contributions to `v3.0.0+` require acceptance of the Individual & Corporate CLA in **[`CONTRIBUTING.md`](./CONTRIBUTING.md)**.
* **Third-Party Attributions & Optional Runtime Backends (see [`NOTICE`](./NOTICE))**:
  * **`pypdfium2`** (`Apache-2.0` / `BSD-3-Clause`): Primary commercial-clean C++ PDFium backend (`--backend apache`, default under `--backend auto`).
  * **`pdfminer.six`** (`MIT`) & **`pypdf`** (`BSD-3-Clause`): Optional pure-Python PDF utilities / cold fallbacks.
  * **`Pillow`** (`HPND` / `MIT-CMU`): Image processing and PNG/RGB encoding.
  * **`PyMuPDF` (`fitz`)** (`GNU AGPL-3.0` or commercial Artifex license): Optional runtime backend (`--backend pymupdf`, or `--backend auto` fallback emitting `backend_fallback_warning` when `pypdfium2` is absent). Running `--backend apache` executes with zero `fitz` imports.
  * **`Typhoon-OCR v1.5`**, **`RapidOCR`**, **`EasyOCR`**, and **`pytesseract`** (`Apache-2.0`), plus **`Unlimited-OCR` / `Unlimited-OCR-2`** (`MIT`).

### Citation & Upstream Academic Citations

For citing **XOCR** directly in academic manuscripts or software workflows, see **[`CITATION.cff`](./CITATION.cff)** — Zenodo Concept DOI **[`10.5281/zenodo.25835661`](https://doi.org/10.5281/zenodo.25835661)** (`v3.0.1` Version DOI **[`10.5281/zenodo.25835662`](https://zenodo.org/records/25835662)**, ORCID [`0009-0006-4143-3162`](https://orcid.org/0009-0006-4143-3162), `ISCV | Isocurve Research Lab`). If you use these VLM backends in academic work, please also cite the upstream papers:

```bibtex
@article{typhoonocr15_2026,
  title={Typhoon OCR: Open Vision-Language Model For Thai Document Extraction},
  author={SCB 10X (Typhoon Team)},
  journal={arXiv preprint arXiv:2601.14722},
  year={2026},
  url={https://arxiv.org/abs/2601.14722}
}

@inproceedings{thaiocrbench_2025,
  title={ThaiOCRBench: A Task-Diverse Benchmark for Vision-Language Understanding in Thai},
  author={SCB 10X (Typhoon Team)},
  booktitle={Proceedings of IJCNLP-AACL 2025 (arXiv:2511.04479)},
  year={2025},
  url={https://arxiv.org/abs/2511.04479}
}

@article{unlimitedocr2_2026,
  title={Unlimited-OCR 2: Pushing the Boundary of Ultra-Long Document Parsing with Sparse Reference Sliding Window Attention},
  author={Baidu Vision & Document Intelligence Team},
  year={2026},
  url={https://github.com/baidu/Unlimited-OCR}
}

@article{unlimitedocr1_2026,
  title={Unlimited-OCR: Pushing DeepSeek-OCR One Step Further for Long-Horizon Document Parsing},
  author={Baidu Vision & Document Intelligence Team},
  year={2026},
  url={https://github.com/baidu/Unlimited-OCR}
}
```
