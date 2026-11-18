"""Comprehensive pytest suite for XOCR v2.3.0 modules C1, C2, C3, A1, A2, B, and invariants."""

import hashlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import fitz
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "skills" / "xocr" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ocr_runner  # noqa: E402


def _make_blank_png_bytes(width=900, height=650):
    from PIL import Image, ImageDraw
    import io

    img = Image.new("RGB", (width, height), (235, 238, 232))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, width - 20, height - 20], outline=(80, 90, 95), width=4)
    draw.line([(40, 40), (width - 40, height - 40)], fill=(120, 130, 125), width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_version_seam_symbols_and_mirrors_lf():
    """Verify __version__, SEAM_A_SYMBOLS, byte parity of root mirrors, and strict LF endings."""
    ver_tuple = tuple(int(part) for part in ocr_runner.__version__.split(".")[:3])
    assert ver_tuple >= (2, 3, 0)
    required_v23 = {
        "compute_unexplained_canvas_bbox",
        "tile_and_stitch_canvas",
        "rank_spatial_rois",
        "_extract_text_and_dict_fast",
        "_extract_clean_text_atoms",
    }
    assert required_v23.issubset(set(ocr_runner.SEAM_A_SYMBOLS))
    for sym in ocr_runner.SEAM_A_SYMBOLS:
        assert hasattr(ocr_runner, sym), f"Missing SEAM_A symbol: {sym}"

    root_runner = (REPO_ROOT / "ocr_runner.py").read_bytes()
    skill_runner = (SCRIPTS_DIR / "ocr_runner.py").read_bytes()
    assert b"\r\n" not in skill_runner
    assert hashlib.sha256(root_runner).hexdigest() == hashlib.sha256(skill_runner).hexdigest()

    root_genomes = (REPO_ROOT / "resources" / "xocr_genomes.json").read_bytes()
    skill_genomes = (REPO_ROOT / "skills" / "xocr" / "resources" / "xocr_genomes.json").read_bytes()
    assert b"\r\n" not in skill_genomes
    assert hashlib.sha256(root_genomes).hexdigest() == hashlib.sha256(skill_genomes).hexdigest()


def test_module_c1_faux_bold_deghosting_and_untouched_fast_path(tmp_path):
    """Verify micro-shifted & duplicate-line faux-bold stripping plus zero-overhead normal path."""
    # 1) Micro-shifted 0.4pt duplicate spans + exact overlapping duplicate lines
    pdf_ghost = tmp_path / "faux_bold.pdf"
    doc = fitz.open()
    page = doc.new_page(width=800, height=500)
    # Exact overlapping lines simulating BMA double-struck legend text
    page.insert_text((100.0, 100.0), "G : Parking", fontsize=12)
    page.insert_text((100.0, 100.0), "G : Parking", fontsize=12)
    # Micro-shifted 0.4pt faux-bold spans across tokens
    page.insert_text((100.0, 140.0), "M", fontsize=12)
    page.insert_text((100.4, 140.0), "M", fontsize=12)
    page.insert_text((116.0, 140.0), ":", fontsize=12)
    page.insert_text((116.4, 140.0), ":", fontsize=12)
    page.insert_text((126.0, 140.0), "Factory", fontsize=12)
    page.insert_text((126.4, 140.0), "Factory", fontsize=12)
    doc.save(str(pdf_ghost))
    doc.close()

    doc_in = fitz.open(str(pdf_ghost))
    try:
        clean_txt, clean_dict = ocr_runner._extract_text_and_dict_fast(doc_in[0])
        assert "GG::" not in clean_txt
        assert "ParkingParking" not in clean_txt
        assert "MM" not in clean_txt
        assert "FactoryFactory" not in clean_txt
        assert "G : Parking" in clean_txt
        assert "Factory" in clean_txt

        atoms = ocr_runner._extract_clean_text_atoms(doc_in[0], text_dict=clean_dict)
        parking_atoms = [a for a in atoms if "Parking" in a["text"]]
        assert len(parking_atoms) == 1, f"Expected deduplicated atom, got {parking_atoms}"
    finally:
        doc_in.close()

    # 2) Normal page without faux-bold returns exact untouched raw text & dict (UL-07)
    pdf_norm = tmp_path / "normal_text.pdf"
    doc2 = fitz.open()
    p2 = doc2.new_page(width=595, height=842)
    p2.insert_text((60, 80), "Section 1: Standard Engineering Report", fontsize=12)
    p2.insert_text((60, 105), "No duplicate glyphs on this page.", fontsize=11)
    doc2.save(str(pdf_norm))
    doc2.close()

    doc2_in = fitz.open(str(pdf_norm))
    try:
        pg = doc2_in[0]
        expected_raw = pg.get_text("text", sort=True)
        got_raw, got_dict = ocr_runner._extract_text_and_dict_fast(pg)
        assert got_raw == expected_raw
        assert len(got_dict.get("blocks", [])) >= 1
    finally:
        doc2_in.close()


def test_module_c2_orientation_aware_callouts(tmp_path):
    """Verify 90/270/45 rotated callouts assemble along vector direction without cross-merging."""
    pdf_path = tmp_path / "rotated_callouts.pdf"
    doc = fitz.open()
    page = doc.new_page(width=1200, height=900)
    # Two separate words along rotated-90 vector (upward): GRID then A-01
    page.insert_text((100.0, 300.0), "GRID", fontsize=11, rotate=90)
    page.insert_text((100.0, 268.0), "A-01", fontsize=11, rotate=90)
    # Parallel rotated-90 callout nearby in X that MUST stay isolated
    page.insert_text((135.0, 300.0), "ELEV", fontsize=11, rotate=90)
    page.insert_text((135.0, 268.0), "+4.50", fontsize=11, rotate=90)
    # Rotated-270 downward callout: AXIS -> B-02
    page.insert_text((260.0, 200.0), "AXIS", fontsize=11, rotate=270)
    page.insert_text((260.0, 232.0), "B-02", fontsize=11, rotate=270)
    # Diagonal 45-degree callout using morph
    page.insert_text(
        (500.0, 500.0),
        "SLOPE 1:12",
        fontsize=10,
        morph=(fitz.Point(500.0, 500.0), fitz.Matrix(45)),
    )
    # Horizontal anchor
    page.insert_text((60.0, 820.0), "TITLE PLAN", fontsize=12)
    doc.save(str(pdf_path))
    doc.close()

    doc_in = fitz.open(str(pdf_path))
    try:
        atoms = ocr_runner._extract_clean_text_atoms(doc_in[0])
        texts = [a["text"] for a in atoms]
        assert any("GRID A-01" in t for t in texts), f"Missing 'GRID A-01' in {texts}"
        assert not any("A-01 GRID" in t for t in texts), f"Reversed 90deg order in {texts}"
        assert any("ELEV +4.50" in t for t in texts), f"Parallel callouts merged wrongly: {texts}"
        assert not any("GRID" in t and "ELEV" in t for t in texts)
        assert any("AXIS B-02" in t for t in texts), f"Missing 'AXIS B-02' in {texts}"
        assert any("SLOPE 1:12" in t for t in texts), f"Missing 45deg callout in {texts}"
        rot_atom = [a for a in atoms if "GRID A-01" in a["text"]][0]
        assert "dir" in rot_atom and rot_atom["dir"] == [0.0, -1.0]
        horiz_atom = [a for a in atoms if "TITLE PLAN" in a["text"]][0]
        assert "dir" not in horiz_atom
    finally:
        doc_in.close()


def test_module_c3_exploded_shx_cad_detector_and_fast_bailout(tmp_path):
    """Verify .SHX stroke-font CAD escalation and O(1) bailout on multi-image scans."""
    pdf_shx = tmp_path / "shx_strokes.pdf"
    doc = fitz.open()
    page = doc.new_page(width=1684, height=1191)
    page.draw_rect(fitz.Rect(24, 24, 1660, 1167), color=(0.1, 0.1, 0.1), width=0.6)
    for k in range(520):
        gx = 80.0 + (k % 30) * 44.0
        gy = 90.0 + (k // 30) * 48.0
        page.draw_line((gx, gy), (gx + 7.0, gy + 8.0), color=(0.1, 0.1, 0.1), width=0.6)
    page.insert_text((1460, 1140), "DWG A-01", fontsize=10)
    doc.save(str(pdf_shx))
    doc.close()

    doc_in = fitz.open(str(pdf_shx))
    try:
        rec = ocr_runner.classify_page_regime(doc_in[0], profile="nano")
        assert rec["exploded_glyphs_suspected"] is True
        assert rec["short_stroke_ratio"] >= 0.45
        assert rec["regime"] == "VECTOR_CAD_DRAWING"
        assert rec["needs_ocr"] is True
        assert rec["needs_vision"] is True
    finally:
        doc_in.close()

    class _HeavyRasterMock:
        rect = fitz.Rect(0, 0, 2384, 1684)

        def get_images(self, full=False):
            return [(i, 0, 1200, 900, 8) for i in range(42)]

        def get_image_info(self):
            raise AssertionError("O(1) guard violated on >10 images")

        def get_drawings(self):
            raise AssertionError("get_drawings() must bail out on heavy raster image sheet")

    dmetrics = ocr_runner._fast_drawing_metrics(_HeavyRasterMock())
    assert dmetrics["drawings_skipped"] is True
    assert dmetrics["short_stroke_ratio"] == 0.0


def test_module_a1_compute_unexplained_canvas_bbox():
    """Verify right/left/bottom legend exclusion crops and full-canvas fallback."""
    rect = (0.0, 0.0, 1000.0, 1000.0)

    # Right sidebar >= 80 chars with nx >= 0.68
    right_atoms = [
        {"text": "LEGEND ENTRY LINE 0123456789", "x0": 760.0, "y0": 100.0 + i * 40, "x1": 960.0, "y1": 120.0 + i * 40}
        for i in range(4)
    ]
    bbox_r = ocr_runner.compute_unexplained_canvas_bbox(rect, right_atoms)
    assert bbox_r[0] == 0.0 and bbox_r[1] == 0.0 and bbox_r[3] == 1.0
    assert 0.50 <= bbox_r[2] <= 0.80

    # Left sidebar >= 80 chars with nx <= 0.32
    left_atoms = [
        {"text": "LEFT KEYNOTE BLOCK 0123456789", "x0": 40.0, "y0": 100.0 + i * 40, "x1": 240.0, "y1": 120.0 + i * 40}
        for i in range(4)
    ]
    bbox_l = ocr_runner.compute_unexplained_canvas_bbox(rect, left_atoms)
    assert bbox_l[1] == 0.0 and bbox_l[2] == 1.0 and bbox_l[3] == 1.0
    assert 0.20 <= bbox_l[0] <= 0.45

    # Bottom title/legend >= 80 chars with ny >= 0.75
    bottom_atoms = [
        {
            "text": "PROJECT TITLE STAMP BLOCK 012345",
            "x0": 100.0 + i * 220,
            "y0": 820.0,
            "x1": 300.0 + i * 220,
            "y1": 850.0,
        }
        for i in range(4)
    ]
    bbox_b = ocr_runner.compute_unexplained_canvas_bbox(rect, bottom_atoms)
    assert bbox_b[0] == 0.0 and bbox_b[1] == 0.0 and bbox_b[2] == 1.0
    assert 0.55 <= bbox_b[3] <= 0.86

    # Sparse atoms (< 80 chars) -> full canvas fallback
    assert ocr_runner.compute_unexplained_canvas_bbox(rect, right_atoms[:1]) == (0.0, 0.0, 1.0, 1.0)


def test_module_a2_tiling_stitch_dedup_tables_and_extract_wiring(tmp_path, monkeypatch):
    """Verify adaptive 3x2 tiling, cache reuse, <=1800px cap, seam dedup, and extract_pdf routing."""
    pdf_path = tmp_path / "hybrid_and_a4.pdf"
    doc = fitz.open()
    # Page 1: 2384x1684 Hybrid landscape sheet with raster + right sidebar (>= 120 chars)
    p1 = doc.new_page(width=2384, height=1684)
    p1.insert_image(fitz.Rect(24, 24, 1740, 1660), stream=_make_blank_png_bytes(1600, 1150))
    for i in range(5):
        p1.insert_text((1820, 120 + i * 36), f"MASTER SCHEDULE ROW {i + 1}: ZONE Z-{i + 1} OK", fontsize=12)
    # Page 2: Standard A4 scanned page (max dim 842 < 1100 -> must NOT tile!)
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(fitz.Rect(20, 20, 575, 822), stream=_make_blank_png_bytes(800, 1100))
    # Page 3: Wide 2384x1684 raster sheet with no sidebar -> full canvas 3x2 tiling
    p3 = doc.new_page(width=2384, height=1684)
    p3.insert_image(fitz.Rect(24, 24, 2360, 1660), stream=_make_blank_png_bytes(1600, 1150))
    p3.insert_text((60, 1640), "MAP-03", fontsize=10)
    doc.save(str(pdf_path))
    doc.close()

    cache_dir = tmp_path / "cache"
    doc_in = fitz.open(str(pdf_path))
    try:
        pixmap_calls = []
        orig_get_pixmap = fitz.Page.get_pixmap

        def _spy_pixmap(self, *a, **kw):
            pixmap_calls.append(1)
            return orig_get_pixmap(self, *a, **kw)

        monkeypatch.setattr(fitz.Page, "get_pixmap", _spy_pixmap)

        def _fake_tile_ocr(png_path, meta):
            r, c = meta["row"], meta["col"]
            html_bit = "<table><tr><th>Zone</th><th>Area</th></tr><tr><td>Z1</td><td>120</td></tr></table>"
            return {
                "engine": "mock_vlm",
                "text": (
                    "COMMON SEAM HEADER LINE MATCH\n"
                    f"UNIQUE ZONE R{r}C{c} PARKING BAY\n"
                    + (html_bit if (r, c) == (0, 0) else "")
                ),
            }

        res1 = ocr_runner.tile_and_stitch_canvas(
            doc_in,
            0,
            (0.0, 0.0, 1.0, 1.0),
            "edge",
            _fake_tile_ocr,
            cache_dir=str(cache_dir),
        )
        assert res1["grid"] == "3x2"
        assert len(res1["tiles"]) == 6
        assert len(pixmap_calls) == 1
        for t in res1["tiles"]:
            assert max(t["width_px"], t["height_px"]) <= 1800
        # Adjacent tiles share "COMMON SEAM HEADER LINE MATCH"; Jaccard dedup cuts duplicates cleanly
        assert res1["stitched_text"].count("COMMON SEAM HEADER LINE MATCH") < 6
        assert len(res1["tables"]) == 1 and res1["tables"][0][1] == ["Z1", "120"]

        # Second pass on cropped square-ish sidebar-free bbox hits cache & picks 2x2 without re-rendering PDF
        res2 = ocr_runner.tile_and_stitch_canvas(
            doc_in,
            0,
            (0.0, 0.0, 0.76, 1.0),
            "edge",
            _fake_tile_ocr,
            cache_dir=str(cache_dir),
        )
        assert res2["grid"] == "2x2"
        assert res2["composite_cached"] is True
        assert len(pixmap_calls) == 1
    finally:
        doc_in.close()

    # End-to-end extract_pdf with mocked VLM engine verifies tiled page 1 vs whole page 2
    out_dir = tmp_path / "out_extract"

    def _mock_run_vlm(pdf_p, out_d, image_paths=None, vlm_backend="auto", profile="auto"):
        texts = {}
        for p in image_paths or []:
            name = os.path.basename(p)
            if "tile_p1_" in name or "tile_p3_" in name:
                texts[p] = f"TILED CALLOUT {name} PARKING STATION GRID A-01"
            else:
                texts[p] = f"WHOLE PAGE OCR {name}"
        return {
            "vlm_executed": True,
            "engine": "mock_vlm",
            "vlm_texts": texts,
            "page_count": len(texts),
        }

    monkeypatch.setattr(ocr_runner, "run_vlm_engine", _mock_run_vlm)
    ext = ocr_runner.extract_pdf(
        str(pdf_path),
        str(out_dir),
        mode="auto",
        profile="workstation",
        drawing_index=True,
        sniper_query="PARKING",
    )
    manifest = json.loads(Path(ext["manifest_path"]).read_text(encoding="utf-8"))
    # Page 1 has right text sidebar -> A1 crops sidebar and A2 uses 2x2 on square canvas
    assert "tiled_canvas" in manifest["pages"][0]
    assert manifest["pages"][0]["tiled_canvas"]["canvas_bbox"][2] < 0.85
    assert manifest["pages"][0]["tiled_canvas"]["grid"] == "2x2"
    # Page 2 A4 raster stays whole-page OCR (not tiled)
    assert "tiled_canvas" not in manifest["pages"][1]
    # Page 3 wide raster with no sidebar uses full canvas 3x2 tiling
    assert "tiled_canvas" in manifest["pages"][2]
    assert manifest["pages"][2]["tiled_canvas"]["grid"] == "3x2"
    assert "Visual / Tiled Canvas OCR" in Path(ext["text_path"]).read_text(encoding="utf-8")
    assert ext["sniper_rois"][0]["page"] in (1, 3)
    assert "parking" in ext["sniper_rois"][0]["matched_terms"]


def test_thai_script_guard_edge_and_tesseract(tmp_path, monkeypatch):
    """Verify RapidOCR is skipped for Thai pages unless Tesseract 'tha' is available."""
    img_path = tmp_path / "thai_scan.png"
    img_path.write_bytes(_make_blank_png_bytes(400, 300))

    # Provide fake rapidocr_onnxruntime to ensure Thai guard blocks it cleanly
    fake_rapid = types.ModuleType("rapidocr_onnxruntime")

    class _BoomRapid:
        def __call__(self, *a, **kw):
            raise AssertionError("RapidOCR MUST NOT be called when has_thai_hint=True!")

    fake_rapid.RapidOCR = _BoomRapid
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_rapid)
    monkeypatch.setattr(ocr_runner.shutil, "which", lambda cmd: None)

    res_skip = ocr_runner.ocr_image_local(
        str(img_path), langs=["th", "en"], profile="edge", has_thai_hint=True
    )
    assert res_skip["engine"] == "skipped_thai_guard"
    assert res_skip["text"] == ""
    assert res_skip.get("ocr_warning") == "rapidocr_latin_only_skipped_for_thai"

    # When tesseract + tha pack exist, pytesseract runs with lang="tha+eng"
    fake_tess = types.ModuleType("pytesseract")
    fake_tess.get_languages = lambda config="": ["eng", "tha"]
    captured = {}

    def _fake_img_to_str(img, lang="eng"):
        captured["lang"] = lang
        return "สถานีควบคุมมลพิษ"

    fake_tess.image_to_string = _fake_img_to_str
    monkeypatch.setitem(sys.modules, "pytesseract", fake_tess)
    monkeypatch.setattr(ocr_runner.shutil, "which", lambda cmd: "tesseract" if cmd == "tesseract" else None)

    res_tess = ocr_runner.ocr_image_local(
        str(img_path), langs=["th", "en"], profile="edge", has_thai_hint=True
    )
    assert res_tess["engine"] == "pytesseract"
    assert captured.get("lang") == "tha+eng"
    assert "สถานีควบคุมมลพิษ" in res_tess["text"]


def test_module_b_sniper_rank_spatial_rois_latency_and_xlaya(tmp_path):
    """Verify rank_spatial_rois finds target sheet/scale/Thai ROI in <10 ms and fuses xlaya."""
    import time

    spatial_idx = {
        "pages": [
            {
                "page": 1,
                "regime": "DIGITAL_TEXT_TABLE",
                "regime_info": {"vector_drawing_count": 12},
                "tiles": {
                    "A1": {"norm_bbox": [0.0, 0.0, 0.25, 0.25], "sample_labels": ["Project Index Cover"]},
                    "D4": {"norm_bbox": [0.75, 0.75, 1.0, 1.0], "sample_labels": ["General Notes"]},
                },
                "blocks": [],
                "tables": [],
            },
            {
                "page": 2,
                "regime": "VECTOR_CAD_DRAWING",
                "regime_info": {"vector_drawing_count": 480},
                "tiles": {
                    "B2": {"norm_bbox": [0.25, 0.25, 0.5, 0.5], "sample_labels": ["GRID A-01 MAIN PUMP"]},
                    "C3": {"norm_bbox": [0.5, 0.5, 0.75, 0.75], "sample_labels": ["SCALE 1:250 SECTION B"]},
                    "D4": {"norm_bbox": [0.75, 0.75, 1.0, 1.0], "sample_labels": ["โรงจอดรถ อาคารบี"]},
                },
                "blocks": [],
                "tables": [],
            },
        ]
    }
    # Warm bridge check outside timed window if testing pure BM25
    t0 = time.perf_counter()
    hits = ocr_runner.rank_spatial_rois(spatial_idx, "GRID A-01", top_k=3, xlaya_bridge=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 10.0, f"Expected <10ms latency, got {elapsed_ms:.2f}ms"
    assert hits and hits[0]["page"] == 2 and hits[0]["tile_id"] == "B2"
    assert hits[0]["recommended_pdf_render"]["page"] == 2

    scale_hits = ocr_runner.rank_spatial_rois(spatial_idx, "SCALE 1:250", top_k=2)
    assert scale_hits[0]["tile_id"] == "C3"

    thai_hits = ocr_runner.rank_spatial_rois(spatial_idx, "โรงจอดรถ", top_k=2)
    assert thai_hits[0]["page"] == 2 and thai_hits[0]["tile_id"] == "D4"

    # Optional xlaya_bridge runs cleanly when available or gracefully falls back
    bridge_hits = ocr_runner.rank_spatial_rois(spatial_idx, "GRID A-01", top_k=2, xlaya_bridge=True)
    assert bridge_hits and bridge_hits[0]["tile_id"] == "B2"

    # CLI --sniper-query integration
    pdf_sniper = tmp_path / "sniper.pdf"
    d = fitz.open()
    pg = d.new_page(width=1200, height=900)
    pg.insert_text((350, 260), "GRID A-01 PARKING BAY SCALE 1:250", fontsize=12)
    pg.insert_text((60, 820), "COVER SHEET OVERVIEW TEXT", fontsize=12)
    d.save(str(pdf_sniper))
    d.close()

    cli_out = tmp_path / "cli_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPTS_DIR / "ocr_runner.py"),
            str(pdf_sniper),
            "-o",
            str(cli_out),
            "--profile",
            "nano",
            "--sniper-query",
            "A-01",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["sniper_rois"] and payload["sniper_rois"][0]["page"] == 1


def test_genomes_calibration_and_zero_torch_subprocess():
    """Verify v2.3.0 genomes targets and zero torch import under nano and edge."""
    g_path = REPO_ROOT / "skills" / "xocr" / "resources" / "xocr_genomes.json"
    genomes = json.loads(g_path.read_text(encoding="utf-8"))
    assert genomes["version"] == "2.3.0"
    metrics = genomes["evolution_metrics"]
    assert metrics["external_docs"] >= 50
    assert metrics["test"]["ece"] < 0.08
    assert metrics["test"]["accuracy"] >= 0.95
    for reg, w in genomes["weights"].items():
        assert len(w) == 8
        assert abs(sum(abs(x) for x in w) - 1.0) <= 1e-3, f"{reg} L1 norm drift"
        assert w[7] <= 0.0, f"{reg} w[7] must be <= 0"

    for prof_name in ("nano", "edge"):
        code = (
            "import sys; sys.path.insert(0, r'" + str(SCRIPTS_DIR) + "'); "
            "import ocr_runner; "
            f"p = ocr_runner.resolve_hardware_profile({prof_name!r}); "
            "assert 'torch' not in sys.modules, 'torch leaked!'; "
            "print(p['profile'])"
        )
        res = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        assert res.stdout.strip() == prof_name


def test_critic1_raster_vs_shx_and_hatched_table(tmp_path):
    """Verify raster+short-strokes and hatched 40-char legend tables avoid false SHX override."""
    # (a) 1-img full raster + 450 short strokes stays RASTER_DRAWING_OR_MAP
    pdf_raster = tmp_path / "raster_plus_strokes.pdf"
    doc = fitz.open()
    pg = doc.new_page(width=1000, height=700)
    pg.insert_image(pg.rect, stream=_make_blank_png_bytes(1000, 700))
    shape = pg.new_shape()
    for i in range(450):
        x = 50.0 + (i % 30) * 28.0
        y = 50.0 + (i // 30) * 35.0
        shape.draw_line((x, y), (x + 4.0, y + 3.0))
    shape.finish(color=(0.2, 0.2, 0.2), width=0.5)
    shape.commit()
    doc.save(str(pdf_raster))
    doc.close()

    with fitz.open(str(pdf_raster)) as din:
        reg_raster = ocr_runner.classify_page_regime(din[0], profile="nano")
    assert reg_raster["exploded_glyphs_suspected"] is False
    assert reg_raster["regime"] == "RASTER_DRAWING_OR_MAP"

    # (b) >=40-char hatched legend table stays DIGITAL_TEXT_TABLE (not SHX override)
    pdf_hatch = tmp_path / "hatched_legend_table.pdf"
    doc2 = fitz.open()
    pg2 = doc2.new_page(width=612, height=792)
    shape2 = pg2.new_shape()
    # Grid table rules so table_rule_density reflects tabular structure
    for r in range(12):
        y = 100.0 + r * 22.0
        shape2.draw_line((60.0, y), (540.0, y))
    for x in (60.0, 220.0, 380.0, 540.0):
        shape2.draw_line((x, 100.0), (x, 342.0))
    # 450 tiny diagonal hatch strokes inside one legend swatch (no raster image)
    for i in range(450):
        hx = 70.0 + (i % 30) * 4.0
        hy = 104.0 + (i // 30) * 1.1
        shape2.draw_line((hx, hy), (hx + 2.5, hy + 2.5))
    shape2.finish(color=(0.3, 0.3, 0.3), width=0.4)
    shape2.commit()
    rows = [
        ("ZONE", "CODE", "AREA"),
        ("PARK", "G-01", "12.5"),
        ("ROAD", "R-02", "8.2"),
        ("UTIL", "U-03", "3.4"),
    ]
    for r_idx, (c0, c1, c2) in enumerate(rows):
        yy = 136.0 + r_idx * 22.0
        pg2.insert_text((230.0, yy), c0, fontsize=10)
        pg2.insert_text((390.0, yy), f"{c1} {c2}", fontsize=10)
    doc2.save(str(pdf_hatch))
    doc2.close()

    with fitz.open(str(pdf_hatch)) as din2:
        reg_hatch = ocr_runner.classify_page_regime(din2[0], profile="nano")
    assert reg_hatch["exploded_glyphs_suspected"] is False
    assert reg_hatch["regime"] == "DIGITAL_TEXT_TABLE", reg_hatch


def test_critic1_stitch_preserves_repeated_interior_labels():
    """Verify seam duplicates at tile boundaries are stripped while repeated interior labels stay."""
    tiles = [
        {
            "row": 0,
            "col": 0,
            "norm_bbox": [0.0, 0.0, 0.52, 1.0],
            "cell_range": "A1-B4",
            "engine": "mock",
            "text": "\n".join(
                [
                    "ZONE ALPHA HEADER",
                    "PARKING BAY 01",
                    "MAIN ACCESS ROAD",
                    "RESTROOM WC",
                    "SEAM BOUNDARY CALLOUT 99",
                ]
            ),
        },
        {
            "row": 0,
            "col": 1,
            "norm_bbox": [0.48, 0.0, 1.0, 1.0],
            "cell_range": "C1-D4",
            "engine": "mock",
            "text": "\n".join(
                [
                    "SEAM BOUNDARY CALLOUT 99",
                    "ZONE BETA HEADER",
                    "SOUTH SERVICE LANE",
                    "TRANSFORMER BAY",
                    "PARKING BAY 01",
                    "RESTROOM WC",
                ]
            ),
        },
    ]
    stitched = ocr_runner.stitch_tile_results(tiles)
    md = stitched["stitched_text"]
    assert md.count("SEAM BOUNDARY CALLOUT 99") == 1
    assert md.count("PARKING BAY 01") == 2
    assert md.count("RESTROOM WC") == 2


def test_critic1_superscript_whitespace_and_rotated_tables():
    """Verify superscript protection, rotated space preservation, and rotated aligned-table guard."""
    # (d-1) Superscript '2' next to 'm' must not be stripped by faux-bold detector
    pdict_super = {
        "blocks": [
            {
                "type": 0,
                "lines": [
                    {
                        "dir": (1.0, 0.0),
                        "bbox": (100.0, 100.0, 130.0, 114.0),
                        "spans": [
                            {
                                "text": "m",
                                "size": 12.0,
                                "bbox": (100.0, 100.0, 110.0, 112.0),
                                "origin": (100.0, 110.0),
                            },
                            {
                                "text": "2",
                                "size": 7.5,
                                "bbox": (109.5, 98.0, 115.0, 107.0),
                                "origin": (109.5, 105.0),
                            },
                        ],
                    }
                ],
            }
        ]
    }
    stripped_super, detected_super = ocr_runner._detect_and_strip_faux_bold(pdict_super)
    assert detected_super is False
    rebuilt_super = ocr_runner._rebuild_clean_text_from_dict(stripped_super)
    assert "m2" in rebuilt_super.replace(" ", "") or (
        "m" in rebuilt_super and "2" in rebuilt_super
    )
    # Also test same-glyph different-size ('2' 12pt followed closely by superscript '2' 7.5pt)
    pdict_pow = {
        "blocks": [
            {
                "type": 0,
                "lines": [
                    {
                        "dir": (1.0, 0.0),
                        "bbox": (100.0, 100.0, 130.0, 114.0),
                        "spans": [
                            {
                                "text": "2",
                                "size": 12.0,
                                "bbox": (100.0, 100.0, 107.0, 112.0),
                                "origin": (100.0, 110.0),
                            },
                            {
                                "text": "2",
                                "size": 7.5,
                                "bbox": (106.5, 98.0, 111.5, 106.0),
                                "origin": (106.5, 104.0),
                            },
                        ],
                    }
                ],
            }
        ]
    }
    stripped_pow, detected_pow = ocr_runner._detect_and_strip_faux_bold(pdict_pow)
    assert detected_pow is False
    rebuilt_pow = ocr_runner._rebuild_clean_text_from_dict(stripped_pow)
    assert rebuilt_pow.replace(" ", "").strip() == "22"

    # (d-2) Rotated 'GRID' + ' ' + 'A-01' preserves space across whitespace spans
    pdict_rot = {
        "blocks": [
            {
                "type": 0,
                "lines": [
                    {
                        "dir": (0.0, -1.0),
                        "bbox": (200.0, 260.0, 214.0, 320.0),
                        "spans": [
                            {
                                "text": "GRID",
                                "size": 10.0,
                                "bbox": (200.0, 300.0, 212.0, 320.0),
                                "origin": (210.0, 320.0),
                            },
                            {
                                "text": " ",
                                "size": 10.0,
                                "bbox": (200.0, 294.0, 212.0, 300.0),
                                "origin": (210.0, 300.0),
                            },
                            {
                                "text": "A-01",
                                "size": 10.0,
                                "bbox": (200.0, 260.0, 212.0, 294.0),
                                "origin": (210.0, 294.0),
                            },
                        ],
                    }
                ],
            }
        ]
    }
    atoms_rot = ocr_runner._extract_clean_text_atoms(None, text_dict=pdict_rot)
    joined_rot = " ".join(a["text"] for a in atoms_rot)
    assert "GRID A-01" in joined_rot, f"Lost space in rotated atom: {atoms_rot}"

    # (e) Rotated atoms (abs(dir[0]) < 0.90) must not form fake horizontal aligned_block tables
    fake_rot_atoms = [
        {"text": "A1", "x0": 100.0, "y0": 100.0, "x1": 112.0, "y1": 130.0, "dir": (0.0, -1.0)},
        {"text": "B1", "x0": 200.0, "y0": 100.0, "x1": 212.0, "y1": 130.0, "dir": (0.0, -1.0)},
        {"text": "A2", "x0": 100.0, "y0": 150.0, "x1": 112.0, "y1": 180.0, "dir": (0.0, -1.0)},
        {"text": "B2", "x0": 200.0, "y0": 150.0, "x1": 212.0, "y1": 180.0, "dir": (0.0, -1.0)},
    ]
    assert ocr_runner._extract_aligned_block_tables(None, atoms=fake_rot_atoms) == []

