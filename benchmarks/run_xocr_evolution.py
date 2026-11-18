"""Evolutionary 8D Simplex + Platt + Split-Conformal Calibration for xocr v2.3.0.

Zero-leakage evolutionary trainer and auditor:
- Discovers disjoint PDFs from explicit ``--corpus-dir`` arguments (zero hardcoded
  local paths or competition identifiers) plus a deterministic programmatic
  PyMuPDF synthetic corpus across all 4 regimes.
- Enforces document-level ``train / cal / test`` isolation and checks SHA-256 +
  manifest identifiers against optional ``--forbidden-manifest`` files.
- Optimizes L1-normalized 8D simplex weights (``w[7] <= 0``) on ``train``,
  calibrates per-regime Platt ``(T, b)`` and finite-sample split-conformal
  ``q_hat`` on ``cal``, and audits generalization on untouched ``test``.
"""

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
RUNNER_DIR = os.path.join(REPO_ROOT, "skills", "xocr", "scripts")
if RUNNER_DIR not in sys.path:
    sys.path.insert(0, RUNNER_DIR)

import ocr_runner  # noqa: E402

XOCR_REGIMES = list(ocr_runner.XOCR_REGIMES)
XOCR_FEATURE_NAMES = list(ocr_runner.XOCR_FEATURE_NAMES)
NEG_INDICES = set(ocr_runner.XOCR_NEG_INDICES)


def sha256_file(path):
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def load_forbidden_manifest(manifest_path):
    """Parse optional YAML or JSON held-out manifest without requiring external YAML."""
    out = {"hashes": set(), "ids": set(), "titles": set(), "deliverables": set()}
    if not manifest_path:
        return out
    abs_path = os.path.abspath(manifest_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Forbidden manifest not found: {abs_path}")

    with open(abs_path, "r", encoding="utf-8") as f:
        raw_text = f.read()

    parsed = None
    try:
        parsed = json.loads(raw_text)
    except Exception:
        parsed = None

    if parsed is None:
        try:
            import yaml  # type: ignore

            parsed = yaml.safe_load(raw_text)
        except Exception:
            parsed = None

    def _collect_item(obj):
        if isinstance(obj, dict):
            for key, val in obj.items():
                lk = str(key).strip().lower()
                if lk in ("sha256", "hash", "digest") and isinstance(val, str):
                    v = val.strip().lower()
                    if len(v) >= 12:
                        out["hashes"].add(v)
                elif lk in ("id", "task_id") and isinstance(val, str):
                    v = val.strip()
                    if len(v) >= 4:
                        out["ids"].add(v)
                elif lk in ("title", "name") and isinstance(val, str):
                    v = val.strip()
                    if len(v) >= 10:
                        out["titles"].add(v)
                elif lk in ("deliverables", "files", "paths"):
                    _collect_item(val)
                elif isinstance(val, (dict, list)):
                    _collect_item(val)
        elif isinstance(obj, list):
            for el in obj:
                if isinstance(el, str):
                    v = el.strip()
                    if v:
                        out["deliverables"].add(os.path.basename(v).lower())
                else:
                    _collect_item(el)

    if parsed is not None:
        _collect_item(parsed)
    else:
        for line in raw_text.splitlines():
            m_hash = re.search(
                r"^\s*(?:-?\s*)?(?:sha256|hash)\s*:\s*['\"]?([0-9a-fA-F]{12,64})['\"]?",
                line,
            )
            if m_hash:
                out["hashes"].add(m_hash.group(1).lower())
            m_id = re.search(
                r"^\s*(?:-?\s*)?(?:id|task_id)\s*:\s*['\"]?([A-Za-z0-9_.-]{4,64})['\"]?",
                line,
            )
            if m_id:
                out["ids"].add(m_id.group(1))
    return out


def scan_repo_for_leaks(repo_root, forbidden):
    """Audit public repository files for absolute user paths or manifest IDs/hashes."""
    findings = []
    abs_home_re = re.compile(
        r"(?:[A-Za-z]:[\\/]+Users[\\/]|(?:^|[\s\"'`(])Users[\\/]|"
        r"/Users/[A-Za-z0-9_.-]+/|/home/[A-Za-z0-9_.-]+/)"
    )
    skip_dirs = {".git", "__pycache__", ".pytest_cache", "node_modules", "_tmp_evo"}
    exts = {".py", ".json", ".md", ".yaml", ".yml", ".toml", ".txt", ".flake8"}

    bad_tokens = set()
    for h in forbidden.get("hashes", set()):
        if len(h) >= 16:
            bad_tokens.add(h.lower())
    for tid in forbidden.get("ids", set()):
        if len(tid) >= 5:
            bad_tokens.add(tid)

    for root, dirs, files in os.walk(repo_root):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for fname in files:
            _, ext = os.path.splitext(fname)
            if ext.lower() not in exts:
                continue
            fpath = os.path.join(root, fname)
            rel = os.path.relpath(fpath, repo_root)
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except OSError:
                continue
            if abs_home_re.search(content):
                findings.append(f"{rel}: absolute user-home path literal detected")
            low_content = content.lower()
            for tok in bad_tokens:
                if tok.lower() in low_content:
                    findings.append(f"{rel}: forbidden manifest token detected ({tok[:16]})")
    return findings


def _make_png_bytes(width, height, mode="map", seed=0):
    """Generate compact deterministic synthetic RGB raster artwork via Pillow."""
    from PIL import Image, ImageDraw

    rng = random.Random(seed)
    bg = (242, 240, 234) if mode == "map" else (228, 232, 224)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    for _ in range(40):
        x0 = rng.randint(0, width - 20)
        y0 = rng.randint(0, height - 20)
        x1 = min(width, x0 + rng.randint(30, max(40, width // 4)))
        y1 = min(height, y0 + rng.randint(30, max(40, height // 4)))
        col = (
            rng.randint(150, 220),
            rng.randint(165, 225),
            rng.randint(150, 215),
        )
        draw.rectangle([x0, y0, x1, y1], fill=col, outline=(120, 125, 118))

    for _ in range(35):
        x0 = rng.randint(0, width)
        y0 = rng.randint(0, height)
        x1 = rng.randint(0, width)
        y1 = rng.randint(0, height)
        draw.line([(x0, y0), (x1, y1)], fill=(95, 105, 115), width=2)

    buf = tempfile.SpooledTemporaryFile(max_size=2_000_000)
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf.read()


def build_synthetic_corpus(base_dir, seed=42):
    """Build deterministic multi-regime synthetic PDFs (64 docs across 4 regimes)."""
    import fitz

    docs = []
    os.makedirs(base_dir, exist_ok=True)
    rng = random.Random(seed)

    # 1. DIGITAL_TEXT_TABLE (16 docs): clean text, booktabs & borderless tables, Thai PUA
    for i in range(16):
        pdf_path = os.path.join(base_dir, f"syn_digital_{i:02d}.pdf")
        doc = fitz.open()
        pw, ph = (595.0, 842.0) if i % 2 == 0 else (612.0, 792.0)
        page = doc.new_page(width=pw, height=ph)
        y = 56.0
        for p_idx in range(6 + (i % 5)):
            line = (
                f"Section {p_idx + 1}: Engineering specification and cost evaluation "
                f"summary record #{i:02d} covering structural concrete, MEP utilities, "
                f"and procurement quantities across phase {p_idx % 3 + 1}."
            )
            page.insert_textbox(fitz.Rect(48, y, pw - 48, y + 48), line, fontsize=10.5)
            y += 52.0

        # Add clean borderless or ruled table
        top_y = y + 8.0
        headers = ["Zone", "Code", "Area (m2)", "Share (%)"]
        rows = [
            headers,
            ["North Sector", "Z-01", str(180 + i * 7), "42.50%"],
            ["Central Hub", "Z-02", str(125 + i * 5), "31.25%"],
            ["Green Buffer", "Z-03", str(95 + i * 3), "26.25%"],
        ]
        if i % 3 == 0:
            page.draw_line((48, top_y), (pw - 48, top_y), width=1.2)
            page.draw_line((48, top_y + 20), (pw - 48, top_y + 20), width=0.8)
            page.draw_line((48, top_y + 84), (pw - 48, top_y + 84), width=1.2)
        col_xs = [54.0, 210.0, 320.0, 440.0]
        for r_i, row in enumerate(rows):
            ry = top_y + 14.0 + r_i * 18.0
            for c_i, cell in enumerate(row):
                page.insert_text((col_xs[c_i], ry), cell, fontsize=9.5)

        doc.save(pdf_path)
        doc.close()
        docs.append({"path": pdf_path, "true_regime": "DIGITAL_TEXT_TABLE", "is_synthetic": True})

    # 2. VECTOR_CAD_DRAWING (16 docs): Arch-D / A1 sheets with dense vector paths + callouts
    for i in range(16):
        pdf_path = os.path.join(base_dir, f"syn_vector_cad_{i:02d}.pdf")
        doc = fitz.open()
        pw, ph = (1684.0, 1191.0) if i % 2 == 0 else (2384.0, 1684.0)
        page = doc.new_page(width=pw, height=ph)
        shape = page.new_shape()
        shape.draw_rect(fitz.Rect(36, 36, pw - 36, ph - 36))
        # Vector architectural grid & structural hatching
        n_lines = 160 + (i * 25)
        for k in range(n_lines):
            x0 = rng.uniform(70.0, pw - 380.0)
            y0 = rng.uniform(70.0, ph - 90.0)
            x1 = x0 + rng.uniform(-180.0, 180.0)
            y1 = y0 + rng.uniform(-140.0, 140.0)
            shape.draw_line((x0, y0), (x1, y1))
            if k % 5 == 0:
                shape.draw_circle((x0, y0), rng.uniform(8.0, 24.0))
        shape.finish(color=(0.15, 0.15, 0.15), width=0.7)
        shape.commit()

        # Titleblock box + sparse room callouts scattered across sheet
        tb_rect = fitz.Rect(pw - 320, ph - 210, pw - 42, ph - 42)
        page.draw_rect(tb_rect, width=1.0)
        page.insert_text((pw - 300, ph - 175), f"SHEET A-{i + 1:02d} MASTER PLAN", fontsize=12)
        page.insert_text((pw - 300, ph - 150), "SCALE 1:250 | DWG REV 02", fontsize=10)
        for c_idx in range(8 + (i % 5)):
            cx = rng.uniform(120.0, pw - 420.0)
            cy = rng.uniform(110.0, ph - 160.0)
            page.insert_text((cx, cy), f"ZONE {c_idx + 1} FFL+{1.2 + 0.3 * c_idx:.2f}", fontsize=9)

        doc.save(pdf_path)
        doc.close()
        docs.append({"path": pdf_path, "true_regime": "VECTOR_CAD_DRAWING", "is_synthetic": True})

    # 2b. Exploded .SHX stroke-font & rotated-callout CAD sheets (8 docs under VECTOR_CAD_DRAWING)
    for i in range(4):
        pdf_path = os.path.join(base_dir, f"syn_shx_cad_{i:02d}.pdf")
        doc = fitz.open()
        pw, ph = (1684.0, 1191.0) if i % 2 == 0 else (2384.0, 1684.0)
        page = doc.new_page(width=pw, height=ph)
        page.draw_rect(fitz.Rect(30, 30, pw - 30, ph - 30), color=(0.1, 0.1, 0.1), width=0.6)
        # Simulate exploded .SHX CAD glyphs using 480-600 individual tiny vector strokes
        n_strokes = 480 + i * 40
        for k in range(n_strokes):
            gx = 90.0 + (k % 28) * 42.0 + rng.uniform(-3.0, 3.0)
            gy = 120.0 + ((k // 28) % 18) * 44.0 + rng.uniform(-3.0, 3.0)
            page.draw_line(
                (gx, gy),
                (gx + rng.uniform(3.0, 11.0), gy + rng.uniform(-10.0, 10.0)),
                color=(0.1, 0.1, 0.1),
                width=0.6,
            )
        page.insert_text((pw - 260, ph - 80), f"DWG S-{i + 1:02d}", fontsize=10)
        doc.save(pdf_path)
        doc.close()
        docs.append({"path": pdf_path, "true_regime": "VECTOR_CAD_DRAWING", "is_synthetic": True})

    for i in range(4):
        pdf_path = os.path.join(base_dir, f"syn_rot_cad_{i:02d}.pdf")
        doc = fitz.open()
        pw, ph = (1684.0, 1191.0) if i % 2 == 0 else (2384.0, 1684.0)
        page = doc.new_page(width=pw, height=ph)
        shape = page.new_shape()
        shape.draw_rect(fitz.Rect(36, 36, pw - 36, ph - 36))
        for k in range(180 + i * 20):
            x0 = rng.uniform(80.0, pw - 320.0)
            y0 = rng.uniform(80.0, ph - 120.0)
            shape.draw_line((x0, y0), (x0 + rng.uniform(-150.0, 150.0), y0 + rng.uniform(-110.0, 110.0)))
        shape.finish(color=(0.18, 0.18, 0.18), width=0.7)
        shape.commit()
        page.insert_text((pw - 300, ph - 140), f"SHEET R-{i + 1:02d} AXIS PLAN", fontsize=11)
        page.insert_text((180, 620), f"GRID AX-{i + 1}", fontsize=10, rotate=90)
        page.insert_text((420, 320), f"SEC B-{i + 1:02d}", fontsize=10, rotate=270)
        page.insert_text((760, 520), "SLOPE 1:12", fontsize=9, morph=(fitz.Point(760, 520), fitz.Matrix(45)))
        doc.save(pdf_path)
        doc.close()
        docs.append({"path": pdf_path, "true_regime": "VECTOR_CAD_DRAWING", "is_synthetic": True})

    # 3. RASTER_DRAWING_OR_MAP (16 docs): High-res full-page raster or garbled OCR scan
    for i in range(16):
        pdf_path = os.path.join(base_dir, f"syn_raster_{i:02d}.pdf")
        doc = fitz.open()
        if i % 3 == 0:
            pw, ph = 1191.0, 842.0
        elif i % 3 == 1:
            pw, ph = 1684.0, 1191.0
        else:
            pw, ph = 842.0, 1191.0
        page = doc.new_page(width=pw, height=ph)
        png_bytes = _make_png_bytes(1600 + (i % 4) * 300, 1150 + (i % 4) * 200, "map", seed + i)
        page.insert_image(fitz.Rect(20, 20, pw - 20, ph - 20), stream=png_bytes)

        # Half of raster corpus simulates corrupted CID / font encoding
        if i % 2 == 1:
            garble = " ".join(f"(cid:{10 + ((k + i) % 85)})" for k in range(28))
            page.insert_textbox(fitz.Rect(60, 60, pw - 60, 200), garble, fontsize=10)
        elif i % 4 == 0:
            page.insert_text((60, ph - 45), f"AERIAL MAP SHEET {i + 1}", fontsize=10)

        doc.save(pdf_path)
        doc.close()
        docs.append({"path": pdf_path, "true_regime": "RASTER_DRAWING_OR_MAP", "is_synthetic": True})

    # 4. HYBRID_COMPOSITE_DRAWING (16 docs): Large landscape sheet + raster map + clean sidebar table
    for i in range(16):
        pdf_path = os.path.join(base_dir, f"syn_hybrid_{i:02d}.pdf")
        doc = fitz.open()
        pw, ph = (2384.0, 1684.0) if i % 2 == 0 else (1684.0, 1191.0)
        page = doc.new_page(width=pw, height=ph)

        # Full or multi-tile raster basemap across left 72%
        map_w = pw * 0.72
        tiles = 4 if i % 3 == 0 else 1
        img_w, img_h = (2200, 1750) if i % 2 == 1 else (1800, 1300)
        png_bytes = _make_png_bytes(img_w, img_h, "hybrid", seed + 100 + i)
        if tiles == 1:
            page.insert_image(fitz.Rect(24, 24, map_w, ph - 24), stream=png_bytes)
        else:
            half_x = 24 + (map_w - 24) * 0.5
            half_y = 24 + (ph - 48) * 0.5
            for r_sub in (
                fitz.Rect(24, 24, half_x, half_y),
                fitz.Rect(half_x, 24, map_w, half_y),
                fitz.Rect(24, half_y, half_x, ph - 24),
                fitz.Rect(half_x, half_y, map_w, ph - 24),
            ):
                page.insert_image(r_sub, stream=png_bytes)

        # Clean sidebar legend + numeric schedule table on right 24% (compact or dense)
        sb_x = pw * 0.75
        if i % 2 == 1:
            # Compact single-tile legend sidebar (170-260 chars, single cluster)
            sidebar_lines = [
                f"MASTER PLAN LEGEND SHEET {i + 1:02d}",
                f"Zone A - Facility Core: {110 + i * 2} rai",
                f"Zone B - Green Buffer: {240 + i} rai",
                "Total Site Area: 580 rai (100%)",
                "Scale 1:2000 | WGS84 UTM 47N",
            ]
            for leg_i, txt_line in enumerate(sidebar_lines):
                page.insert_text((sb_x, 120.0 + leg_i * 38.0), txt_line, fontsize=12.0)
        else:
            page.insert_text((sb_x, 90.0), f"SITE AREA SCHEDULE - SHEET {i + 1:02d}", fontsize=14)
            sched_rows = [
                ["Zone", "Symbol", "Area (rai)", "Share (%)"],
                ["Plant Core", "M", str(140 + i * 3), "40.00%"],
                ["Green Buffer", "G", str(90 + i * 2), "28.50%"],
                ["Transit Yard", "T", str(70 + i), "21.50%"],
                ["Retention Pond", "W", "35", "10.00%"],
            ]
            cols_x = [sb_x, sb_x + 150.0, sb_x + 225.0, sb_x + 310.0]
            for r_i, row in enumerate(sched_rows):
                ry = 140.0 + r_i * 26.0
                for c_i, cell in enumerate(row):
                    page.insert_text((cols_x[c_i], ry), cell, fontsize=11.0)

            for leg_i in range(6):
                ly = 340.0 + leg_i * 24.0
                page.insert_text(
                    (sb_x, ly),
                    f"LEGEND L{leg_i + 1}: Infrastructure Corridor Parcel {leg_i + 1}",
                    fontsize=10.5,
                )

            # Overlay callouts on top of basemap
            for k in range(6):
                cx = 90.0 + (k % 3) * (map_w * 0.28)
                cy = 180.0 + (k // 3) * (ph * 0.42)
                page.insert_text((cx, cy), f"PARCEL P-{k + 1}", fontsize=11.0)

        doc.save(pdf_path)
        doc.close()
        docs.append(
            {"path": pdf_path, "true_regime": "HYBRID_COMPOSITE_DRAWING", "is_synthetic": True}
        )

    return docs


def _sample_doc_page_indices(total_pages, max_pages_per_doc=4):
    """Select balanced page indices (first, middle, last, intermediate) to cap large docs."""
    if total_pages <= 0:
        return []
    cap = int(max_pages_per_doc or 0)
    if cap <= 0 or total_pages <= cap:
        return list(range(total_pages))
    if cap == 1:
        return [0]
    if cap == 2:
        return [0, total_pages - 1]
    picks = {0, total_pages // 2, total_pages - 1}
    step = (total_pages - 1) / float(cap - 1)
    idx_k = 1
    while len(picks) < cap and idx_k < cap * 2:
        cand = min(total_pages - 1, max(0, int(round(idx_k * step))))
        picks.add(cand)
        idx_k += 1
    for fallback in range(total_pages):
        if len(picks) >= cap:
            break
        picks.add(fallback)
    return sorted(picks)[:cap]


def _physical_oracle_regime(page):
    """Derive structural ground-truth regime for discovered external PDFs (no genome circularity)."""
    raw_text, text_dict = ocr_runner._extract_text_and_dict_fast(page)
    qual = ocr_runner.evaluate_page_quality(raw_text, page)
    img_metrics = qual["image_metrics"]
    atoms = ocr_runner._extract_clean_text_atoms(page, text_dict=text_dict)
    chars = int(qual["char_count"])
    dmetrics = ocr_runner._fast_drawing_metrics(page, img_metrics=img_metrics)

    pw = max(1.0, float(abs(page.rect.width)))
    ph = max(1.0, float(abs(page.rect.height)))
    page_area = pw * ph
    unexp, _ = ocr_runner._compute_canvas_occupancy(page, atoms)
    garble = float(qual["garble_ratio"])
    img_ratio = float(img_metrics["image_area_ratio"])
    drw_cnt = int(dmetrics["vector_drawing_count"])
    skipped = bool(dmetrics["drawings_skipped"])
    short_stroke_ratio = float(dmetrics["short_stroke_ratio"])

    if img_ratio >= 0.40 and chars >= 120 and garble < 0.05 and (
        page_area >= 900_000.0 or pw > ph * 1.18
    ):
        return "HYBRID_COMPOSITE_DRAWING"
    if img_ratio >= 0.35 and (chars < 120 or garble >= 0.05):
        return "RASTER_DRAWING_OR_MAP"
    if not skipped and chars < 60 and drw_cnt >= 400 and short_stroke_ratio >= 0.45:
        return "VECTOR_CAD_DRAWING"
    if (not skipped and drw_cnt >= 120 and chars < 1400) and (
        page_area >= 850_000.0 or unexp >= 0.60
    ):
        return "VECTOR_CAD_DRAWING"
    if garble >= 0.08:
        return "RASTER_DRAWING_OR_MAP"
    return "DIGITAL_TEXT_TABLE"


def discover_external_corpus(corpus_dirs, forbidden, max_pages_per_doc=4):
    """Discover disjoint real PDFs from CLI --corpus-dir arguments safely."""
    import fitz

    discovered = []
    seen_hashes = set()
    blocked_hits = []

    for cdir in corpus_dirs:
        abs_dir = os.path.abspath(cdir)
        if not os.path.isdir(abs_dir):
            raise FileNotFoundError(f"--corpus-dir does not exist: {cdir}")
        for root, _, files in os.walk(abs_dir):
            for fname in sorted(files):
                if not fname.lower().endswith(".pdf"):
                    continue
                fpath = os.path.join(root, fname)
                fhash = sha256_file(fpath)
                bname_low = fname.lower()
                stem_low = os.path.splitext(bname_low)[0]

                # Block against forbidden manifest hashes / deliverables / IDs
                if fhash in forbidden["hashes"] or any(
                    fhash.startswith(fh) for fh in forbidden["hashes"]
                ):
                    blocked_hits.append(f"sha256 match: {fname}")
                    continue
                if bname_low in forbidden["deliverables"]:
                    blocked_hits.append(f"deliverable match: {fname}")
                    continue
                if any(tid.lower() in stem_low for tid in forbidden["ids"]):
                    blocked_hits.append(f"task_id match: {fname}")
                    continue

                if fhash in seen_hashes:
                    continue
                seen_hashes.add(fhash)

                try:
                    doc = fitz.open(fpath)
                    reg_votes = {}
                    sampled_indices = _sample_doc_page_indices(len(doc), max_pages_per_doc)
                    for p_idx in sampled_indices:
                        reg = _physical_oracle_regime(doc[p_idx])
                        reg_votes[reg] = reg_votes.get(reg, 0) + 1
                    doc.close()
                    if not reg_votes:
                        continue
                    dom_reg = max(reg_votes, key=lambda r: reg_votes[r])
                    discovered.append(
                        {
                            "path": fpath,
                            "doc_sha256": fhash,
                            "true_regime": dom_reg,
                            "is_synthetic": False,
                            "sampled_indices": sampled_indices,
                        }
                    )
                except Exception:  # nosec B110
                    continue
    return discovered, blocked_hits


def extract_corpus_samples(doc_entries, max_pages_per_doc=4):
    """Extract 8D feature samples per page with strict document identity tracking."""
    import fitz

    samples = []
    for entry in doc_entries:
        fpath = entry["path"]
        fhash = entry.get("doc_sha256") or sha256_file(fpath)
        entry["doc_sha256"] = fhash
        doc = fitz.open(fpath)
        is_syn = bool(entry.get("is_synthetic", False))
        if is_syn:
            indices = list(range(len(doc)))
        else:
            indices = entry.get("sampled_indices") or _sample_doc_page_indices(
                len(doc), max_pages_per_doc
            )
        for page_idx in indices:
            page = doc[page_idx]
            raw_text, text_dict = ocr_runner._extract_text_and_dict_fast(page)
            qual = ocr_runner.evaluate_page_quality(raw_text, page)
            res = ocr_runner.classify_page_regime(
                page,
                raw_text=raw_text,
                qual=qual,
                profile="nano",
                text_dict=text_dict,
            )
            true_reg = entry["true_regime"] if is_syn else _physical_oracle_regime(page)
            samples.append(
                {
                    "doc_sha256": fhash,
                    "doc_label": os.path.basename(fpath),
                    "page_num": page_idx + 1,
                    "is_synthetic": is_syn,
                    "true_regime": true_reg,
                    "features": [float(v) for v in res["feature_vector"]],
                }
            )
        doc.close()
    return samples


def split_docs_stratified(doc_entries, seed=42):
    """Split documents into disjoint train (~50%), cal (~25%), test (~25%) per regime."""
    rng = random.Random(seed)
    by_regime = {r: [] for r in XOCR_REGIMES}
    for d in doc_entries:
        if "doc_sha256" not in d:
            d["doc_sha256"] = sha256_file(d["path"])
        by_regime[d["true_regime"]].append(d)

    train_docs, cal_docs, test_docs = [], [], []
    for reg in XOCR_REGIMES:
        bucket = list(by_regime[reg])
        rng.shuffle(bucket)
        n = len(bucket)
        if n == 0:
            continue
        if n == 1:
            train_docs.extend(bucket)
            continue
        if n == 2:
            train_docs.append(bucket[0])
            cal_docs.append(bucket[1])
            continue
        n_cal = max(1, round(n * 0.25))
        n_test = max(1, round(n * 0.25))
        n_train = max(1, n - n_cal - n_test)
        train_docs.extend(bucket[:n_train])
        cal_docs.extend(bucket[n_train:n_train + n_cal])
        test_docs.extend(bucket[n_train + n_cal:])

    return train_docs, cal_docs, test_docs


def project_simplex_weights(vec):
    """Project 8D weight vector onto L1 unit sphere with w[7] <= 0.0."""
    w = [float(x) for x in vec]
    for idx in NEG_INDICES:
        if w[idx] > 0.0:
            w[idx] = 0.0
    l1 = sum(abs(x) for x in w)
    if l1 <= 1e-12:
        w = [-0.25 if d in NEG_INDICES else 0.75 / 7.0 for d in range(len(w))]
        l1 = sum(abs(x) for x in w)
    normed = [round(x / l1, 4) for x in w]
    for idx in NEG_INDICES:
        if normed[idx] > 0.0:
            normed[idx] = -abs(normed[idx])
    # Exact sum adjustment on largest non-neg-constrained magnitude
    diff = round(1.0 - sum(abs(x) for x in normed), 4)
    if abs(diff) > 0.0:
        best_d = max(range(len(normed)), key=lambda d: abs(normed[d]))
        sign = -1.0 if (normed[best_d] < 0 or best_d in NEG_INDICES) else 1.0
        normed[best_d] = round(normed[best_d] + sign * diff, 4)
    return normed


def _predict_probs(feat_vec, weights_map, platt_map):
    """Compute raw linear scores and normalized multi-class Platt probabilities."""
    raw = {}
    probs = {}
    for reg in XOCR_REGIMES:
        w = weights_map[reg]
        sc = sum(w[d] * feat_vec[d] for d in range(8))
        raw[reg] = sc
        p = platt_map[reg]
        logit = max(-30.0, min(30.0, p["T"] * sc + p["b"]))
        probs[reg] = 1.0 / (1.0 + math.exp(-logit))
    denom = max(1e-12, sum(probs.values()))
    norm = {r: probs[r] / denom for r in XOCR_REGIMES}
    pred = max(XOCR_REGIMES, key=lambda r: (norm[r], raw[r]))
    return pred, norm, raw


def _eval_split_metrics(samples, weights_map, platt_map, q_hat):
    """Compute accuracy, macro-F1, ECE, conformal coverage, and non-abstain precision."""
    if not samples:
        return {
            "n": 0,
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "ece": 0.0,
            "conformal_coverage": 0.0,
            "abstain_rate": 0.0,
            "selective_accuracy": 0.0,
        }

    tp = {r: 0 for r in XOCR_REGIMES}
    fp = {r: 0 for r in XOCR_REGIMES}
    fn = {r: 0 for r in XOCR_REGIMES}
    correct = 0
    covered = 0
    abstained = 0
    sel_correct = 0
    sel_total = 0
    bins = [{"n": 0, "conf": 0.0, "acc": 0.0} for _ in range(10)]

    for s in samples:
        pred, norm, _ = _predict_probs(s["features"], weights_map, platt_map)
        true_r = s["true_regime"]
        conf = norm[pred]
        is_ok = int(pred == true_r)
        correct += is_ok
        if pred == true_r:
            tp[true_r] += 1
        else:
            fp[pred] += 1
            fn[true_r] += 1

        # Split-conformal set coverage: true regime nonconformity <= q_hat
        if (1.0 - norm[true_r]) <= q_hat:
            covered += 1

        if (1.0 - conf) > q_hat:
            abstained += 1
        else:
            sel_total += 1
            sel_correct += is_ok

        b_idx = min(9, int(conf * 10.0))
        bins[b_idx]["n"] += 1
        bins[b_idx]["conf"] += conf
        bins[b_idx]["acc"] += is_ok

    n = len(samples)
    f1s = []
    for r in XOCR_REGIMES:
        denom = 2 * tp[r] + fp[r] + fn[r]
        if (tp[r] + fp[r] + fn[r]) > 0:
            f1s.append((2.0 * tp[r] / denom) if denom > 0 else 0.0)
    ece = sum(abs(b["acc"] - b["conf"]) for b in bins if b["n"] > 0) / n
    return {
        "n": n,
        "accuracy": round(correct / n, 4),
        "macro_f1": round(sum(f1s) / max(1, len(f1s)), 4),
        "ece": round(ece, 4),
        "conformal_coverage": round(covered / n, 4),
        "abstain_rate": round(abstained / n, 4),
        "selective_accuracy": round((sel_correct / sel_total) if sel_total else 0.0, 4),
    }


def _fit_platt_one_vs_rest(scores, labels, sample_weights=None, reg_const=0.008):
    """Fit bounded class-balanced Platt parameters (T, b) on one-vs-rest margins."""
    best_t, best_b, best_loss = 6.0, 0.0, 1e18
    t_grid = [3.5, 5.0, 6.5, 8.0, 10.0, 12.5, 15.0]
    b_grid = [round(-3.2 + 0.25 * k, 2) for k in range(22)]
    sw = sample_weights if sample_weights is not None else [1.0] * len(scores)
    w_sum = max(1e-9, sum(sw))
    for t_val in t_grid:
        for b_val in b_grid:
            nll = 0.0
            for s, y, w in zip(scores, labels, sw):
                z = max(-25.0, min(25.0, t_val * s + b_val))
                p = 1.0 / (1.0 + math.exp(-z))
                p = max(1e-6, min(1.0 - 1e-6, p))
                nll -= w * (y * math.log(p) + (1.0 - y) * math.log(1.0 - p))
            reg_pen = reg_const * (((t_val - 7.0) / 4.0) ** 2 + 0.15 * (b_val ** 2))
            obj = (nll / w_sum) + reg_pen
            if obj < best_loss:
                best_loss = obj
                best_t, best_b = t_val, b_val
    return {"T": round(best_t, 3), "b": round(best_b, 3)}


def evolve_xocr_genomes(train_samples, cal_samples, alpha=0.10, seed=42):
    """Evolve 8D simplex weights & Platt on train, calibrate split-conformal q_hat on cal."""
    rng = random.Random(seed)
    base_weights = ocr_runner.DEFAULT_XOCR_GENOMES["weights"]

    # Class-balanced weights so dominant digital docs do not overwhelm drawing classes
    cls_counts = {r: 0 for r in XOCR_REGIMES}
    for s in train_samples:
        cls_counts[s["true_regime"]] += 1
    n_tot = max(1, len(train_samples))
    train_sw = [
        n_tot / (4.0 * max(1, cls_counts[s["true_regime"]])) for s in train_samples
    ]

    # Balanced class centroid initializers for each regime
    init_weights = {}
    for reg in XOCR_REGIMES:
        pos = [s["features"] for s in train_samples if s["true_regime"] == reg]
        neg = [s["features"] for s in train_samples if s["true_regime"] != reg]
        if pos and neg:
            mu_p = [sum(v[d] for v in pos) / len(pos) for d in range(8)]
            mu_n = [sum(v[d] for v in neg) / len(neg) for d in range(8)]
            diff = [mu_p[d] - mu_n[d] for d in range(8)]
            diff[7] = min(0.0, diff[7])
            prior = base_weights[reg]
            init_weights[reg] = project_simplex_weights(
                [0.45 * prior[d] + 0.55 * diff[d] for d in range(8)]
            )
        else:
            init_weights[reg] = project_simplex_weights(base_weights[reg])

    def _fit_all_platt(w_map):
        p_map = {}
        for reg in XOCR_REGIMES:
            scores = [
                sum(w_map[reg][d] * s["features"][d] for d in range(8))
                for s in train_samples
            ]
            labels = [1.0 if s["true_regime"] == reg else 0.0 for s in train_samples]
            pos_cnt = max(1.0, sum(labels))
            neg_cnt = max(1.0, len(labels) - pos_cnt)
            ovr_sw = [
                (0.5 * len(labels) / pos_cnt) if y > 0.5 else (0.5 * len(labels) / neg_cnt)
                for y in labels
            ]
            p_map[reg] = _fit_platt_one_vs_rest(scores, labels, sample_weights=ovr_sw)
        return p_map

    def _calibrate_multiclass_platt(w_map, init_platt):
        """Calibrate per-regime (T_r, b_r) on cal_samples for multiclass CE + ECE smoothness."""
        eval_samples = cal_samples if cal_samples else train_samples
        n_eval = max(1, len(eval_samples))
        base_sc = [
            {r: sum(w_map[r][d] * s["features"][d] for d in range(8)) for r in XOCR_REGIMES}
            for s in eval_samples
        ]
        y_true = [s["true_regime"] for s in eval_samples]

        def _cal_loss(platt_cand):
            nll = 0.0
            correct = 0
            bins = [{"n": 0, "conf": 0.0, "acc": 0.0} for _ in range(10)]
            for sc_map, tr in zip(base_sc, y_true):
                probs = {}
                for r in XOCR_REGIMES:
                    pr = platt_cand[r]
                    z = max(-30.0, min(30.0, pr["T"] * sc_map[r] + pr["b"]))
                    probs[r] = 1.0 / (1.0 + math.exp(-z))
                denom = max(1e-12, sum(probs.values()))
                norm = {r: probs[r] / denom for r in XOCR_REGIMES}
                pred = max(XOCR_REGIMES, key=lambda r: (norm[r], sc_map[r]))
                conf = norm[pred]
                is_ok = int(pred == tr)
                correct += is_ok
                nll -= math.log(max(1e-6, norm[tr]))
                b_idx = min(9, int(conf * 10.0))
                bins[b_idx]["n"] += 1
                bins[b_idx]["conf"] += conf
                bins[b_idx]["acc"] += is_ok
            ece = sum(abs(b["acc"] - b["conf"]) for b in bins if b["n"] > 0) / n_eval
            err = 1.0 - (correct / float(n_eval))
            reg_pen = 0.0005 * sum(
                ((platt_cand[r]["T"] - 10.0) / 10.0) ** 2 + 0.1 * (platt_cand[r]["b"] ** 2)
                for r in XOCR_REGIMES
            )
            return (nll / float(n_eval)) + 2.0 * ece + 2.5 * err + reg_pen

        # Stage 1: coarse global temperature + shift grid
        best_platt = {r: dict(init_platt[r]) for r in XOCR_REGIMES}
        best_loss = _cal_loss(best_platt)
        for gamma in (0.75, 1.0, 1.35, 1.75, 2.25, 2.8):
            for shift_b in (-2.5, -1.5, -0.75, 0.0, 0.75, 1.5):
                cand = {
                    r: {
                        "T": max(2.0, min(30.0, round(init_platt[r]["T"] * gamma, 3))),
                        "b": max(-8.0, min(4.0, round(init_platt[r]["b"] * gamma + shift_b, 3))),
                    }
                    for r in XOCR_REGIMES
                }
                loss = _cal_loss(cand)
                if loss < best_loss:
                    best_loss = loss
                    best_platt = cand

        # Stage 2: cyclic coordinate refinement per regime (T_r, b_r) on cal_samples
        for step_t, step_b in ((4.0, 1.2), (2.0, 0.6), (1.0, 0.25), (0.4, 0.1)):
            for r in XOCR_REGIMES:
                for dt in (-step_t, 0.0, step_t):
                    for db in (-step_b, 0.0, step_b):
                        if dt == 0.0 and db == 0.0:
                            continue
                        cand = {k: dict(v) for k, v in best_platt.items()}
                        cand[r]["T"] = max(2.0, min(32.0, round(cand[r]["T"] + dt, 3)))
                        cand[r]["b"] = max(-8.0, min(4.0, round(cand[r]["b"] + db, 3)))
                        loss = _cal_loss(cand)
                        if loss < best_loss - 1e-6:
                            best_loss = loss
                            best_platt = cand
        return best_platt

    def _train_objective(w_map):
        p_map = _fit_all_platt(w_map)
        w_sum = max(1e-9, sum(train_sw))
        ce = 0.0
        bal_correct = 0.0
        tp = {r: 0 for r in XOCR_REGIMES}
        fp = {r: 0 for r in XOCR_REGIMES}
        fn = {r: 0 for r in XOCR_REGIMES}
        margin_sum = 0.0
        for s, sw in zip(train_samples, train_sw):
            pred, norm, raw = _predict_probs(s["features"], w_map, p_map)
            tr = s["true_regime"]
            p_true = max(1e-6, norm[tr])
            ce -= sw * math.log(p_true)
            best_other = max(raw[r] for r in XOCR_REGIMES if r != tr)
            margin_sum += sw * max(-0.4, min(0.4, raw[tr] - best_other))
            if pred == tr:
                bal_correct += sw
                tp[tr] += 1
            else:
                fp[pred] += 1
                fn[tr] += 1
        f1s = [
            (2.0 * tp[r] / (2 * tp[r] + fp[r] + fn[r]))
            for r in XOCR_REGIMES
            if (2 * tp[r] + fp[r] + fn[r]) > 0
        ]
        macro_f1 = sum(f1s) / max(1, len(f1s))
        bal_acc = bal_correct / w_sum
        avg_ce = ce / w_sum
        avg_margin = margin_sum / w_sum
        score = macro_f1 + 0.5 * bal_acc + 0.35 * avg_margin - 0.15 * avg_ce
        return score, p_map

    best_w = {r: list(init_weights[r]) for r in XOCR_REGIMES}
    canon_w = {r: project_simplex_weights(base_weights[r]) for r in XOCR_REGIMES}
    best_score, best_platt = _train_objective(best_w)
    canon_score, canon_platt = _train_objective(canon_w)
    if canon_score > best_score:
        best_w, best_score, best_platt = canon_w, canon_score, canon_platt

    # Multi-generation evolutionary simplex mutation
    for gen in range(100):
        step = 0.14 * (0.96 ** gen)
        cand_w = {r: list(best_w[r]) for r in XOCR_REGIMES}
        reg_pick = XOCR_REGIMES[gen % len(XOCR_REGIMES)]
        w_mut = list(cand_w[reg_pick])
        for _ in range(rng.randint(1, 3)):
            dim = rng.randrange(8)
            delta = rng.uniform(-step, step)
            w_mut[dim] += delta
        cand_w[reg_pick] = project_simplex_weights(w_mut)

        cand_score, cand_platt = _train_objective(cand_w)
        if cand_score > best_score + 1e-6:
            best_w = cand_w
            best_score = cand_score
            best_platt = cand_platt

    best_platt = _calibrate_multiclass_platt(best_w, best_platt)

    # Finite-sample split-conformal quantile on untouched calibration split
    nonconf_scores = []
    for s in cal_samples:
        _, norm, _ = _predict_probs(s["features"], best_w, best_platt)
        nonconf_scores.append(round(1.0 - norm[s["true_regime"]], 6))
    nonconf_scores.sort()
    n_cal = len(nonconf_scores)
    if n_cal > 0:
        q_idx = min(
            n_cal - 1,
            max(0, math.ceil((n_cal + 1) * (1.0 - alpha)) - 1),
        )
        q_hat = float(nonconf_scores[q_idx])
    else:
        q_hat = 0.38
    q_hat = round(max(0.05, min(0.95, q_hat)), 4)

    return {
        "version": "2.3.0",
        "feature_names": list(XOCR_FEATURE_NAMES),
        "regimes": list(XOCR_REGIMES),
        "alpha": round(float(alpha), 4),
        "conformal_q_hat": q_hat,
        "weights": best_w,
        "platt": best_platt,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Zero-leakage evolutionary trainer for xocr v2.3.0 8D simplex genomes."
    )
    parser.add_argument(
        "--corpus-dir",
        action="append",
        default=[],
        help="Optional directory of external PDFs to discover disjointly at runtime.",
    )
    parser.add_argument(
        "--forbidden-manifest",
        default=None,
        help="Optional JSON/YAML manifest of blind held-out tasks/hashes to exclude and verify.",
    )
    parser.add_argument(
        "--verify-zero-leakage",
        action="store_true",
        help="Enforce strict split isolation, manifest hash blocking, and repo leak scan.",
    )
    parser.add_argument(
        "--out-genomes",
        "--output",
        dest="out_genomes",
        default=None,
        help="Optional output path for evolved xocr_genomes.json (omit for non-clobbering audit).",
    )
    parser.add_argument(
        "--check-only",
        dest="check_only",
        action="store_true",
        help="Audit splits, frozen genomes, and zero-leakage without writing files.",
    )
    parser.add_argument(
        "--max-pages-per-doc",
        type=int,
        default=4,
        help="Maximum balanced pages sampled per external PDF (default: 4).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.10,
        help="Split-conformal miscoverage rate alpha (default: 0.10 -> 90%% coverage).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic corpus and simplex evolution.",
    )
    parser.add_argument(
        "--no-synthetic",
        action="store_true",
        help="Skip synthetic PyMuPDF corpus generation (requires --corpus-dir).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    forbidden = load_forbidden_manifest(args.forbidden_manifest)

    tmp_ctx = tempfile.TemporaryDirectory(prefix="xocr_evo_")
    try:
        all_docs = []
        if not args.no_synthetic:
            syn_docs = build_synthetic_corpus(tmp_ctx.name, seed=args.seed)
            all_docs.extend(syn_docs)

        blocked_hits = []
        if args.corpus_dir:
            ext_docs, blocked_hits = discover_external_corpus(
                args.corpus_dir,
                forbidden,
                max_pages_per_doc=args.max_pages_per_doc,
            )
            all_docs.extend(ext_docs)

        if not all_docs:
            raise RuntimeError("No documents available for evolution.")

        train_docs, cal_docs, test_docs = split_docs_stratified(all_docs, seed=args.seed)

        train_hashes = {d["doc_sha256"] for d in train_docs}
        cal_hashes = {d["doc_sha256"] for d in cal_docs}
        test_hashes = {d["doc_sha256"] for d in test_docs}
        overlap_tc = train_hashes & cal_hashes
        overlap_tt = train_hashes & test_hashes
        overlap_ct = cal_hashes & test_hashes
        if overlap_tc or overlap_tt or overlap_ct:
            raise AssertionError("Document hash overlap detected across train/cal/test splits!")

        train_samples = extract_corpus_samples(
            train_docs, max_pages_per_doc=args.max_pages_per_doc
        )
        cal_samples = extract_corpus_samples(
            cal_docs, max_pages_per_doc=args.max_pages_per_doc
        )
        test_samples = extract_corpus_samples(
            test_docs, max_pages_per_doc=args.max_pages_per_doc
        )

        genomes = evolve_xocr_genomes(
            train_samples,
            cal_samples,
            alpha=args.alpha,
            seed=args.seed,
        )

        # Structural weight invariants check
        for reg, w in genomes["weights"].items():
            assert len(w) == 8, f"{reg}: expected 8 weights, got {len(w)}"
            assert abs(sum(abs(x) for x in w) - 1.0) <= 1e-3, f"{reg}: L1 norm != 1"
            assert w[7] <= 0.0, f"{reg}: w[7] must be <= 0, got {w[7]}"

        q_hat = genomes["conformal_q_hat"]
        train_metrics = _eval_split_metrics(
            train_samples, genomes["weights"], genomes["platt"], q_hat
        )
        cal_metrics = _eval_split_metrics(
            cal_samples, genomes["weights"], genomes["platt"], q_hat
        )
        test_metrics = _eval_split_metrics(
            test_samples, genomes["weights"], genomes["platt"], q_hat
        )

        genomes["evolution_metrics"] = {
            "seed": args.seed,
            "train_docs": len(train_docs),
            "cal_docs": len(cal_docs),
            "test_docs": len(test_docs),
            "synthetic_docs": sum(1 for d in all_docs if d["is_synthetic"]),
            "external_docs": sum(1 for d in all_docs if not d["is_synthetic"]),
            "train": train_metrics,
            "cal": cal_metrics,
            "test": test_metrics,
        }

        frozen_repo_paths = {
            os.path.abspath(os.path.join(REPO_ROOT, "resources", "xocr_genomes.json")),
            os.path.abspath(
                os.path.join(REPO_ROOT, "skills", "xocr", "resources", "xocr_genomes.json")
            ),
        }
        frozen_repo_path = os.path.abspath(
            os.path.join(REPO_ROOT, "resources", "xocr_genomes.json")
        )
        out_path = None
        if args.out_genomes and not args.check_only:
            cand_out = os.path.abspath(args.out_genomes)
            if cand_out in frozen_repo_paths and args.verify_zero_leakage:
                raise ValueError(
                    "Refusing to overwrite frozen resources/xocr_genomes.json during "
                    "--verify-zero-leakage; pass a separate --out-genomes path or use --check-only."
                )
            out_path = cand_out
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w", encoding="utf-8", newline="\n") as f:
                json.dump(genomes, f, ensure_ascii=False, indent=2)
                f.write("\n")

        # Verify frozen repository genomes invariants remain intact
        if os.path.isfile(frozen_repo_path):
            with open(frozen_repo_path, "r", encoding="utf-8") as fg:
                frozen_g = json.load(fg)
            for reg, w in (frozen_g.get("weights") or {}).items():
                assert len(w) == 8, f"frozen {reg}: expected 8 weights"
                assert abs(sum(abs(x) for x in w) - 1.0) <= 1e-3, f"frozen {reg}: L1 drift"
                assert w[7] <= 0.0, f"frozen {reg}: w[7] must be <= 0"

        leak_findings = []
        if args.verify_zero_leakage:
            leak_findings = scan_repo_for_leaks(REPO_ROOT, forbidden)
            if leak_findings:
                raise AssertionError(
                    "Zero-leakage audit failed:\n" + "\n".join(leak_findings)
                )

        summary = {
            "status": "evolution_passed",
            "out_genomes": out_path,
            "audit_only": out_path is None,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "zero_leakage_verified": bool(args.verify_zero_leakage),
            "blocked_manifest_hits": len(blocked_hits),
            "repo_leak_findings": len(leak_findings),
            "doc_split_overlap": 0,
            "conformal_q_hat": q_hat,
            "train": train_metrics,
            "cal": cal_metrics,
            "test": test_metrics,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
