"""Comprehensive pytest & falsification suite for XOCR v2.4.0 modules."""

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import fitz
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "skills" / "xocr" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ocr_runner  # noqa: E402


def _draw_circle_shape(page, cx, cy, r):
    page.draw_circle((cx, cy), r, color=(0.1, 0.1, 0.1), width=0.8)


def _draw_octagon(page, cx, cy, r):
    import math

    pts = [
        fitz.Point(
            cx + r * math.cos(math.pi / 8.0 + k * math.pi / 4.0),
            cy + r * math.sin(math.pi / 8.0 + k * math.pi / 4.0),
        )
        for k in range(8)
    ]
    pts.append(pts[0])
    page.draw_polyline(pts, color=(0.1, 0.1, 0.1), width=0.8)


def test_v24_version_seam_a_frozen_genomes_and_zero_torch():
    """Verify v2.4.0 Seam A exports, LF byte parity, frozen genomes, and zero torch on nano/edge."""
    assert tuple(int(p) for p in ocr_runner.__version__.split(".")[:3]) >= (2, 4, 0)
    required_v24 = {
        "extract_grid_axes",
        "resolve_grid_ref",
        "extract_sheet_callouts",
        "build_callout_graph",
        "stitch_multipage_tables",
        "diff_pdf_drawings",
    }
    assert required_v24.issubset(set(ocr_runner.SEAM_A_SYMBOLS))
    for sym in ocr_runner.SEAM_A_SYMBOLS:
        assert hasattr(ocr_runner, sym), f"Missing SEAM_A symbol: {sym}"

    assert ocr_runner.DEFAULT_XOCR_GENOMES["version"] == "2.3.0"
    assert ocr_runner.DEFAULT_XOCR_GENOMES["conformal_q_hat"] == pytest.approx(0.2046, abs=1e-6)

    root_runner = (REPO_ROOT / "ocr_runner.py").read_bytes()
    skill_runner = (SCRIPTS_DIR / "ocr_runner.py").read_bytes()
    assert b"\r\n" not in skill_runner
    assert hashlib.sha256(root_runner).hexdigest() == hashlib.sha256(skill_runner).hexdigest()

    g_root = (REPO_ROOT / "resources" / "xocr_genomes.json").read_bytes()
    g_skill = (REPO_ROOT / "skills" / "xocr" / "resources" / "xocr_genomes.json").read_bytes()
    assert hashlib.sha256(g_root).hexdigest() == hashlib.sha256(g_skill).hexdigest()
    g_data = json.loads(g_root.decode("utf-8"))
    assert g_data["version"] == "2.3.0"
    assert g_data["conformal_q_hat"] == pytest.approx(0.2046, abs=1e-6)

    for prof in ("nano", "edge"):
        proc = subprocess.run(
            [
                sys.executable,
                "-B",
                str(SCRIPTS_DIR / "ocr_runner.py"),
                "--self-test",
                "--profile",
                prof,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout)
        assert payload["status"] == "self_test_passed"
        assert tuple(int(p) for p in payload["version"].split(".")[:3]) >= (2, 4, 0)
        assert payload["torch_loaded"] is False
        assert payload["tables_extracted"] >= 2


def test_module1_grid_bubbles_natural_sort_secondary_and_keynotes(tmp_path):
    """Verify circular/octagonal grid bubbles, natural sort, bottom-up Y, secondary axes, and keynote rejection."""
    pdf_path = tmp_path / "cad_grid_bubbles.pdf"
    doc = fitz.open()
    page = doc.new_page(width=1600, height=1200)

    # Primary X bubbles on top (y=70) with vertical rays; skip letters cleanly + Z -> AA
    x_specs = [(200, "A"), (400, "B"), (600, "C"), (800, "Z"), (1000, "AA")]
    for cx, lbl in x_specs:
        _draw_circle_shape(page, cx, 70, 16)
        page.insert_text((cx - 5, 74), lbl, fontsize=10)
        page.draw_line((cx, 86), (cx, 1060), color=(0.4, 0.4, 0.4), width=0.5)

    # Secondary offset octagonal X grid at y=125 testing ("2.1") < ("10") natural ordering
    sec_x_specs = [(240, "1"), (460, "2"), (680, "2.1"), (920, "10")]
    for cx, lbl in sec_x_specs:
        _draw_octagon(page, cx, 125, 14)
        page.insert_text((cx - 6, 129), lbl, fontsize=9)

    # Bottom-up primary Y bubbles on left (x=70) with horizontal rays: 1 at bottom, 4 at top
    y_specs = [(980, "1"), (760, "2"), (540, "3"), (320, "4")]
    for cy, lbl in y_specs:
        _draw_circle_shape(page, 70, cy, 16)
        page.insert_text((66, cy + 4), lbl, fontsize=10)
        page.draw_line((86, cy), (1080, cy), color=(0.4, 0.4, 0.4), width=0.5)

    # Right-sidebar circled keynotes (NO horizontal grid ray + inline text) -> MUST be rejected
    for idx, ky in enumerate([350, 420, 490], start=1):
        _draw_circle_shape(page, 1340, ky, 14)
        page.insert_text((1336, ky + 4), str(idx), fontsize=9)
        page.insert_text((1365, ky + 4), f"KEYNOTE DESCRIPTION ITEM {idx}", fontsize=9)

    # Bisected detail circle ("3" over line over "S-501") near top margin -> MUST NOT leak into grid axes
    _draw_circle_shape(page, 1140, 75, 18)
    page.draw_line((1122, 75), (1158, 75), color=(0.1, 0.1, 0.1), width=0.8)
    page.insert_text((1136, 70), "3", fontsize=9)
    page.insert_text((1127, 87), "S-501", fontsize=8)

    doc.save(str(pdf_path))
    doc.close()

    with fitz.open(str(pdf_path)) as din:
        axes = ocr_runner.extract_grid_axes(din[0])

    assert axes["x_labels"] == ["A", "B", "C", "Z", "AA"]
    assert axes["y_labels"] == ["1", "2", "3", "4"]
    assert all(it["has_ray"] for it in axes["x"])
    assert all(it["has_ray"] for it in axes["y"])
    assert axes["y"][0]["coord_pt"] > axes["y"][-1]["coord_pt"]  # bottom-up Y preserved
    assert "x" in axes["secondary_axes"]
    assert [it["label"] for it in axes["secondary_axes"]["x"]] == ["1", "2", "2.1", "10"]
    assert axes["confidence"] >= 0.85

    # Isolated right-sidebar keynote circles without left axis or rays -> zero axes detected
    key_only_pdf = tmp_path / "keynotes_only.pdf"
    d2 = fitz.open()
    p2 = d2.new_page(width=1600, height=1200)
    for idx, ky in enumerate([260, 320, 380], start=1):
        _draw_circle_shape(p2, 1360, ky, 14)
        p2.insert_text((1356, ky + 4), str(idx), fontsize=9)
    d2.save(str(key_only_pdf))
    d2.close()

    with fitz.open(str(key_only_pdf)) as din2:
        axes_key = ocr_runner.extract_grid_axes(din2[0])
    assert axes_key["x_labels"] == []
    assert axes_key["y_labels"] == []


def test_module1_resolve_grid_ref_intersections_and_chk03_bracket():
    """Verify resolve_grid_ref exact snap, bay range, 1D mode, and CHK-03 out-of-bounds None."""
    axes = {
        "x": [
            {"label": "A", "coord_pt": 200.0, "coord_norm": 0.20, "bubble_bboxes": [], "has_ray": True},
            {"label": "B", "coord_pt": 400.0, "coord_norm": 0.40, "bubble_bboxes": [], "has_ray": True},
            {"label": "C", "coord_pt": 600.0, "coord_norm": 0.60, "bubble_bboxes": [], "has_ray": True},
        ],
        "y": [
            {"label": "1", "coord_pt": 800.0, "coord_norm": 0.80, "bubble_bboxes": [], "has_ray": True},
            {"label": "2", "coord_pt": 600.0, "coord_norm": 0.60, "bubble_bboxes": [], "has_ray": True},
            {"label": "3", "coord_pt": 400.0, "coord_norm": 0.40, "bubble_bboxes": [], "has_ray": True},
            {"label": "4", "coord_pt": 200.0, "coord_norm": 0.20, "bubble_bboxes": [], "has_ray": True},
        ],
    }
    # Exact grid line intersection
    assert ocr_runner.resolve_grid_ref([0.40, 0.40], axes) == "B / 3"
    # Mid-bay bbox (between B-C and 2-3)
    assert ocr_runner.resolve_grid_ref([0.48, 0.48, 0.52, 0.52], axes) == "B-C / 2-3"
    # 1D X-only grid
    assert ocr_runner.resolve_grid_ref([0.45, 0.50, 0.55, 0.54], {"x": axes["x"], "y": []}) == "B-C"

    # CHK-03: Delta_med = 0.20 -> margin = 0.10 -> X domain is [0.10, 0.70].
    # Title block at nx=0.88 shares Y with grid (ny=0.50), MUST return None!
    assert ocr_runner.resolve_grid_ref([0.82, 0.45, 0.94, 0.55], axes) is None
    assert ocr_runner.resolve_grid_ref([0.05, 0.50], axes) is None
    assert ocr_runner.resolve_grid_ref([0.50, 0.95], axes) is None


def test_module2_sheet_callouts_spatial_index_sniper_and_graph(tmp_path):
    """Verify callouts, revision clouds/deltas, spatial_index grid_ref, +2.5 sniper boost, and graph."""
    import time

    pdf_path = tmp_path / "callout_set.pdf"
    doc = fitz.open()

    # Page 1: A-101 with grid, bisected callout, text callouts, revision triangle & cloud
    p1 = doc.new_page(width=1600, height=1200)
    for cx, lbl in [(200, "A"), (500, "B"), (800, "C")]:
        _draw_circle_shape(p1, cx, 70, 15)
        p1.insert_text((cx - 4, 74), lbl, fontsize=10)
        p1.draw_line((cx, 85), (cx, 1020), width=0.5)
    for cy, lbl in [(220, "1"), (520, "2"), (820, "3")]:
        _draw_circle_shape(p1, 70, cy, 15)
        p1.insert_text((66, cy + 4), lbl, fontsize=10)
        p1.draw_line((85, cy), (950, cy), width=0.5)

    p1.insert_text((280, 350), "DETAIL 3 / S-501 FOUNDATION", fontsize=11)
    p1.insert_text((600, 620), "SEE SHT M-201", fontsize=11)
    p1.insert_text((290, 680), "REV 2 ADDENDUM 1", fontsize=10)

    # Stacked bisected detail circle ("4" over divider over "A-302")
    _draw_circle_shape(p1, 650, 370, 18)
    p1.draw_line((632, 370), (668, 370), width=0.8)
    p1.insert_text((646, 365), "4", fontsize=9)
    p1.insert_text((636, 382), "A-302", fontsize=8)

    # Delta triangle ("5") + 8-arc revision cloud
    p1.draw_polyline(
        [fitz.Point(340, 420), fitz.Point(355, 395), fitz.Point(370, 420), fitz.Point(340, 420)],
        width=0.8,
    )
    p1.insert_text((351, 416), "5", fontsize=8)
    sh = p1.new_shape()
    pts = [(260 + k * 15, 380) for k in range(9)]
    for k in range(8):
        p_a = fitz.Point(*pts[k])
        p_b = fitz.Point(*pts[k + 1])
        ctrl1 = fitz.Point(p_a.x + 4, p_a.y - 12)
        ctrl2 = fitz.Point(p_b.x - 4, p_b.y - 12)
        sh.draw_bezier(p_a, ctrl1, ctrl2, p_b)
    sh.finish(color=(0.8, 0.1, 0.1), width=0.8)
    sh.commit()

    # Title block outside grid domain (right bottom)
    p1.draw_rect(fitz.Rect(1220, 960, 1560, 1150), width=1.0)
    p1.insert_text((1260, 1050), "SHEET A-101", fontsize=16)

    # Page 2: S-501 referencing A-101 and unresolved E-999
    p2 = doc.new_page(width=1600, height=1200)
    p2.insert_text((200, 200), "FOUNDATION DETAIL 3", fontsize=12)
    p2.insert_text((200, 240), "SEE SHT A-101", fontsize=11)
    p2.insert_text((200, 280), "DETAIL 1 / E-999", fontsize=11)
    p2.insert_text((1260, 1050), "SHEET S-501", fontsize=16)

    doc.save(str(pdf_path))
    doc.close()

    with fitz.open(str(pdf_path)) as din:
        sp1 = ocr_runner.extract_spatial_cad_index(din[0], tile_grid="4x4")
        sp2 = ocr_runner.extract_spatial_cad_index(din[1], tile_grid="4x4")

    assert sp1["primary_sheet_id"] == "A-101"
    assert sp2["primary_sheet_id"] == "S-501"
    tgt_set1 = {(c["kind"], c["detail_no"], c["target_sheet"]) for c in sp1["callouts"]}
    assert ("detail", "3", "S-501") in tgt_set1
    assert ("detail", "4", "A-302") in tgt_set1
    assert ("reference", None, "M-201") in tgt_set1

    rev_kinds1 = {r["kind"] for r in sp1["revision_deltas"]}
    assert "revision_tag" in rev_kinds1
    assert "addendum" in rev_kinds1
    assert "delta_triangle" in rev_kinds1
    assert "revision_cloud" in rev_kinds1

    # Grid_ref tagged on interior blocks, NOT on title block outside grid domain
    det_blk = [b for b in sp1["blocks"] if "DETAIL 3 / S-501" in b["text"]][0]
    assert det_blk.get("grid_ref") == "A-B / 1-2"
    tb_blk = [b for b in sp1["blocks"] if "SHEET A-101" in b["text"]][0]
    assert "grid_ref" not in tb_blk

    # Sniper query with grid_ref / callout +2.5 boost in <10 ms
    t0 = time.perf_counter()
    hits = ocr_runner.rank_spatial_rois({"pages": [sp1, sp2]}, "S-501", top_k=3, xlaya_bridge=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 10.0
    assert hits and hits[0]["page"] == 1

    grid_hits = ocr_runner.rank_spatial_rois({"pages": [sp1, sp2]}, "A-B / 1-2", top_k=2, xlaya_bridge=False)
    assert grid_hits and grid_hits[0]["page"] == 1

    # Callout graph
    graph = ocr_runner.build_callout_graph([sp1, sp2])
    assert graph["sheets"] == {"A-101": 1, "S-501": 2}
    assert graph["dangling_targets"] == ["A-302", "E-999", "M-201"]
    resolved_edges = [e for e in graph["edges"] if e["resolved"]]
    assert any(
        e["from_sheet"] == "A-101" and e["target_sheet"] == "S-501" and e["detail_no"] == "3"
        for e in resolved_edges
    )
    assert any(e["from_sheet"] == "S-501" and e["target_sheet"] == "A-101" for e in resolved_edges)


def test_module2_diff_pdf_drawings_and_cli(tmp_path):
    """Verify sheet ID matching across reordered pages, <=2pt jitter zero-diff, numeric_delta, 72-DPI MAD, and CLI."""
    old_pdf = tmp_path / "rev1.pdf"
    new_pdf = tmp_path / "rev2.pdf"

    def _build_sheet_s501(page, jitter_pt=0.0):
        page.insert_text((100 + jitter_pt, 120 + jitter_pt), "TYPICAL SLAB SECTION", fontsize=12)
        page.insert_text((120 + jitter_pt, 240 + jitter_pt), "REBAR DB16 @ 200", fontsize=10)
        page.insert_text((1260 + jitter_pt, 1050 + jitter_pt), "SHEET S-501", fontsize=14)

    def _build_sheet_a101(page, area_val="120", extra_box=False):
        page.insert_text((120, 100), "SITE SCHEDULE", fontsize=12)
        # Schedule table
        for ry in (140, 170, 200, 230):
            page.draw_line((120, ry), (560, ry), width=0.8)
        for rx in (120, 300, 430, 560):
            page.draw_line((rx, 140), (rx, 230), width=0.8)
        rows = [("Zone", "Code", "Area"), ("North", "Z-1", area_val), ("South", "Z-2", "80")]
        for r_i, (c0, c1, c2) in enumerate(rows):
            yy = 160 + r_i * 30
            page.insert_text((135, yy), c0, fontsize=10)
            page.insert_text((315, yy), c1, fontsize=10)
            page.insert_text((445, yy), c2, fontsize=10)
        if extra_box:
            # Large dark drafting change in tile C2 (nx=0.5..0.75, ny=0.25..0.50)
            page.draw_rect(fitz.Rect(850, 340, 1120, 520), color=(0.0, 0.0, 0.0), fill=(0.1, 0.1, 0.1))
            page.insert_text((860, 560), "SEE SHT A-305", fontsize=11)
            page.insert_text((860, 590), "REV 3", fontsize=11)
        page.insert_text((1260, 1050), "SHEET A-101", fontsize=14)

    d_old = fitz.open()
    _build_sheet_a101(d_old.new_page(width=1600, height=1200), area_val="120", extra_box=False)
    _build_sheet_s501(d_old.new_page(width=1600, height=1200), jitter_pt=0.0)
    d_old.save(str(old_pdf))
    d_old.close()

    # Reorder pages in new_pdf (S-501 -> p1, A-101 -> p2) and add 1.2pt jitter on S-501
    d_new = fitz.open()
    _build_sheet_s501(d_new.new_page(width=1600, height=1200), jitter_pt=1.2)
    _build_sheet_a101(d_new.new_page(width=1600, height=1200), area_val="145", extra_box=True)
    d_new.save(str(new_pdf))
    d_new.close()

    diff = ocr_runner.diff_pdf_drawings(str(old_pdf), str(new_pdf), profile="nano", tile_grid="4x4")
    assert diff["summary"]["matched_sheets"] == 2
    assert diff["summary"]["changed_sheets"] == 1

    by_sid = {s["primary_sheet_id"]: s for s in diff["sheets"]}
    s501 = by_sid["S-501"]
    assert s501["match_method"] == "sheet_id"
    assert s501["old_page"] == 2 and s501["new_page"] == 1
    assert s501["has_changes"] is False
    assert s501["atom_diffs"] == {"added": [], "removed": [], "modified": []}

    a101 = by_sid["A-101"]
    assert a101["has_changes"] is True
    assert any(td["numeric_delta"] == pytest.approx(25.0) for td in a101["table_cell_diffs"])
    assert any(ct["tile_id"] == "C2" and ct["mad"] > 0.012 for ct in a101["changed_tiles"])
    assert any(c["target_sheet"] == "A-305" for c in a101["callout_diffs"]["added"])

    # Positional fallback on unlabelled sheets
    u1 = tmp_path / "unlabelled_1.pdf"
    u2 = tmp_path / "unlabelled_2.pdf"
    du1 = fitz.open()
    du1.new_page(width=800, height=600).insert_text((100, 100), "LEVEL 100", fontsize=12)
    du1.save(str(u1))
    du1.close()
    du2 = fitz.open()
    du2.new_page(width=800, height=600).insert_text((100, 100), "LEVEL 105", fontsize=12)
    du2.save(str(u2))
    du2.close()
    udiff = ocr_runner.diff_pdf_drawings(str(u1), str(u2), profile="nano")
    assert udiff["sheets"][0]["match_method"] == "positional"
    assert udiff["sheets"][0]["atom_diffs"]["modified"][0]["old_text"] == "LEVEL 100"
    assert udiff["sheets"][0]["atom_diffs"]["modified"][0]["new_text"] == "LEVEL 105"

    # CLI --diff-with integration
    cli_out = tmp_path / "cli_diff_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPTS_DIR / "ocr_runner.py"),
            str(new_pdf),
            "-o",
            str(cli_out),
            "--profile",
            "nano",
            "--diff-with",
            str(old_pdf),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert Path(payload["drawing_diff_path"]).is_file()
    md_text = Path(payload["markdown_path"]).read_text(encoding="utf-8")
    assert "## Drawing Revision Diff" in md_text


def test_module3_extract_tables_meta_and_6gate_stitching(tmp_path):
    """Verify return_meta pre-pruned col bounds and all 6 gates of stitch_multipage_tables."""
    # 1. Pre-pruned raw_col_bounds_norm capture on table with an empty 4th column
    pdf_meta = tmp_path / "table_meta.pdf"
    doc = fitz.open()
    p = doc.new_page(width=600, height=800)
    col_xs = [60, 180, 340, 440, 540]
    row_ys = [100, 130, 160, 190]
    for ry in row_ys:
        p.draw_line((60, ry), (540, ry), width=0.8)
    for rx in col_xs:
        p.draw_line((rx, 100), (rx, 190), width=0.8)
    data = [
        ("Item", "Desc", "Qty", ""),
        ("1", "Pump", "4", ""),
        ("2", "Valve", "8", ""),
    ]
    for ri, row in enumerate(data):
        for ci, val in enumerate(row):
            if val:
                p.insert_text((col_xs[ci] + 8, row_ys[ri] + 20), val, fontsize=10)
    doc.save(str(pdf_meta))
    doc.close()

    with fitz.open(str(pdf_meta)) as din:
        tabs_legacy = ocr_runner.extract_tables_from_page(din[0], fitz, return_meta=False)
        tabs_meta = ocr_runner.extract_tables_from_page(din[0], fitz, return_meta=True)

    assert len(tabs_legacy) == 1 and isinstance(tabs_legacy[0], list)
    assert len(tabs_meta) == 1 and isinstance(tabs_meta[0], dict)
    assert len(tabs_meta[0]["col_bounds_norm"]) == 3
    assert len(tabs_meta[0]["raw_col_bounds_norm"]) == 4
    assert tabs_meta[0]["keep_cols"] == [0, 1, 2]

    # 2. Gate 1: >=120 prose chars blocks UNLESS continuation signal present
    cols3 = [[0.1, 0.3], [0.3, 0.7], [0.7, 0.9]]
    t1 = {"page": 1, "rows": [["Item", "Desc", "Qty"], ["1", "Pipe", "10"]], "col_bounds_norm": cols3}
    t2 = {"page": 2, "rows": [["Item", "Desc", "Qty"], ["2", "Elbow", "20"]], "col_bounds_norm": cols3}
    res_g1_blk = ocr_runner.stitch_multipage_tables(
        [t1, t2],
        page_prose_stats={2: {"prose_chars_above_first": 160, "text_above_first": "Section 2 general text"}},
    )
    assert res_g1_blk["merge_events"] == []
    res_g1_cont = ocr_runner.stitch_multipage_tables(
        [t1, t2],
        page_prose_stats={2: {"prose_chars_above_first": 160, "text_above_first": "Table 1 (CONT.)"}},
    )
    assert len(res_g1_cont["merge_events"]) == 1

    # 3. Gate 2: Terminal Grand Total / Thai total blocks vs bridge carry rows stripped
    t_grand = {
        "page": 1,
        "rows": [["Item", "Cost"], ["A", "100"], ["Grand Total", "100"]],
        "col_bounds_norm": [[0.1, 0.5], [0.5, 0.8]],
    }
    t_next = {"page": 2, "rows": [["Item", "Cost"], ["B", "200"]], "col_bounds_norm": [[0.1, 0.5], [0.5, 0.8]]}
    assert ocr_runner.stitch_multipage_tables([t_grand, t_next])["merge_events"] == []

    t_thai_tot = {
        "page": 1,
        "rows": [["รายการ", "ราคา"], ["A", "100"], ["รวมทั้งสิ้น", "100"]],
        "col_bounds_norm": [[0.1, 0.5], [0.5, 0.8]],
    }
    assert ocr_runner.stitch_multipage_tables([t_thai_tot, t_next])["merge_events"] == []

    t_cf = {
        "page": 1,
        "rows": [["Item", "Desc", "Amount"], ["1", "Concrete", "500"], ["Carried Forward", "", "500"]],
        "col_bounds_norm": cols3,
    }
    t_bf = {
        "page": 2,
        "rows": [["Item", "Desc", "Amount"], ["Brought Forward", "", "500"], ["2", "Rebar", "300"]],
        "col_bounds_norm": cols3,
    }
    res_bridge = ocr_runner.stitch_multipage_tables([t_cf, t_bf])
    assert len(res_bridge["merge_events"]) == 1
    assert res_bridge["merge_events"][0]["bridge_detected"] is True
    assert res_bridge["stitched_tables"][0]["rows"] == [
        ["Item", "Desc", "Amount"],
        ["1", "Concrete", "500"],
        ["2", "Rebar", "300"],
    ]

    t_th_cf = {
        "page": 1,
        "rows": [["รายการ", "หมวด", "จำนวนเงิน"], ["1", "งานดิน", "1,000"], ["ยอดยกไป", "", "1,000"]],
        "col_bounds_norm": cols3,
    }
    t_th_bf = {
        "page": 2,
        "rows": [["รายการ", "หมวด", "จำนวนเงิน"], ["ยอดยกมา", "", "1,000"], ["2", "งานเสาเข็ม", "2,500"]],
        "col_bounds_norm": cols3,
    }
    res_th_bridge = ocr_runner.stitch_multipage_tables([t_th_cf, t_th_bf])
    assert len(res_th_bridge["merge_events"]) == 1
    assert res_th_bridge["stitched_tables"][0]["rows"] == [
        ["รายการ", "หมวด", "จำนวนเงิน"],
        ["1", "งานดิน", "1,000"],
        ["2", "งานเสาเข็ม", "2,500"],
    ]

    # 4. Gate 3: Blank-column pruning recovery (4 cols on p1 vs 3 pruned cols on p2)
    cols4 = [[0.08, 0.20], [0.20, 0.50], [0.50, 0.70], [0.70, 0.90]]
    t4_p1 = {
        "page": 1,
        "rows": [["Item", "Desc", "Qty", "Remark"], ["1", "Bolt", "10", "Galv"]],
        "col_bounds_norm": cols4,
        "raw_col_bounds_norm": cols4,
        "keep_cols": [0, 1, 2, 3],
    }
    t3_p2 = {
        "page": 2,
        "rows": [["2", "Nut", "10"], ["3", "Washer", "20"]],
        "col_bounds_norm": cols4[:3],
        "raw_col_bounds_norm": cols4,
        "keep_cols": [0, 1, 2],
    }
    res_g3 = ocr_runner.stitch_multipage_tables([t4_p1, t3_p2])
    assert len(res_g3["merge_events"]) == 1
    assert res_g3["merge_events"][0]["blank_col_recovered"] is True
    assert res_g3["stitched_tables"][0]["rows"][-1] == ["3", "Washer", "20", ""]

    # 5. Gate 4: X-IoU < 0.80 or center drift > 0.025 blocks merge
    t_shift = {
        "page": 2,
        "rows": [["Item", "Desc", "Qty"], ["2", "Elbow", "20"]],
        "col_bounds_norm": [[0.16, 0.36], [0.36, 0.76], [0.76, 0.96]],
    }
    assert ocr_runner.stitch_multipage_tables([t1, t_shift])["merge_events"] == []

    # 6. Gate 5: Fuzzy >=0.90 repeated header stripped vs distinct schema A_neg blocked
    t_fuzzy_hdr = {
        "page": 2,
        "rows": [["Item", "Desc (Cont.)", "Qty"], ["2", "Elbow", "20"]],
        "col_bounds_norm": cols3,
    }
    res_g5_fuzzy = ocr_runner.stitch_multipage_tables([t1, t_fuzzy_hdr])
    assert len(res_g5_fuzzy["merge_events"]) == 1
    assert res_g5_fuzzy["merge_events"][0]["header_stripped"] is True
    assert len(res_g5_fuzzy["stitched_tables"][0]["rows"]) == 3

    t_distinct_hdr = {
        "page": 2,
        "rows": [["Contractor", "Owner", "Budget"], ["ACME", "City", "500"]],
        "col_bounds_norm": cols3,
    }
    assert ocr_runner.stitch_multipage_tables([t1, t_distinct_hdr])["merge_events"] == []

    # 7. Gate 6: Transitive 3-page folding (p1 -> p2 -> p3)
    t3 = {"page": 3, "rows": [["Item", "Desc", "Qty"], ["3", "Tee", "30"]], "col_bounds_norm": cols3}
    res_g6 = ocr_runner.stitch_multipage_tables([t1, t2, t3])
    assert len(res_g6["merge_events"]) == 2
    assert len(res_g6["stitched_tables"]) == 1
    assert res_g6["stitched_tables"][0]["pages"] == [1, 2, 3]
    assert len(res_g6["stitched_tables"][0]["rows"]) == 4


def test_module3_fals_r2_07_csv_reconciliation_and_no_stitch(tmp_path):
    """Verify FALS-R2-07 disk CSV reconciliation on stitched vs --no-stitch-tables vs unmerged PDFs."""
    # Build 3-page continued grid table PDF
    pdf_cont = tmp_path / "multipage_boq.pdf"
    doc = fitz.open()
    col_xs = [60, 160, 380, 520]
    pages_rows = [
        [("Item", "Description", "Cost"), ("1", "Excavation", "100"), ("2", "Formwork", "200")],
        [("Item", "Description", "Cost"), ("3", "Concrete", "300"), ("4", "Rebar", "400")],
        [("Item", "Description", "Cost"), ("5", "Curing", "500"), ("6", "Finish", "600")],
    ]
    for p_rows in pages_rows:
        pg = doc.new_page(width=595, height=842)
        ys = [120, 150, 180, 210]
        for ry in ys:
            pg.draw_line((60, ry), (520, ry), width=0.8)
        for rx in col_xs:
            pg.draw_line((rx, 120), (rx, 210), width=0.8)
        for ri, row in enumerate(p_rows):
            for ci, val in enumerate(row):
                pg.insert_text((col_xs[ci] + 8, ys[ri] + 20), val, fontsize=10)
    doc.save(str(pdf_cont))
    doc.close()

    # Stitched run: 1 CSV on disk, 7 rows (header + 6 items), superseded fragment CSVs deleted
    out_stitched = tmp_path / "out_stitched"
    res_s = ocr_runner.extract_pdf(str(pdf_cont), str(out_stitched), profile="nano", stitch_tables=True)
    assert len(res_s["table_merge_events"]) == 2
    assert res_s["tables_extracted"] == 1
    csv_files = sorted(out_stitched.glob("table_p*.csv"))
    assert [f.name for f in csv_files] == ["table_p1_1.csv"]
    with open(csv_files[0], "r", encoding="utf-8-sig", newline="") as f:
        stitched_rows = list(csv.reader(f))
    assert len(stitched_rows) == 7
    assert stitched_rows[-1] == ["6", "Finish", "600"]
    md_s = Path(res_s["markdown_path"]).read_text(encoding="utf-8")
    assert md_s.count("#### Table ") == 1

    # --no-stitch-tables CLI run: 3 fragment CSVs preserved
    out_nostitch = tmp_path / "out_nostitch"
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(SCRIPTS_DIR / "ocr_runner.py"),
            str(pdf_cont),
            "-o",
            str(out_nostitch),
            "--profile",
            "nano",
            "--no-stitch-tables",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload_ns = json.loads(proc.stdout)
    assert payload_ns["tables_extracted"] == 3
    assert payload_ns["table_merge_events"] == []
    assert len(list(out_nostitch.glob("table_p*.csv"))) == 3

    # Distinct tables across pages (merge_events == []): single-page CSVs untouched
    pdf_sep = tmp_path / "separate_tables.pdf"
    d_sep = fitz.open()
    sep_specs = [
        [("Zone", "Area", "Share"), ("A", "100", "50%"), ("B", "100", "50%")],
        [("Contractor", "Budget", "Status"), ("Firm X", "900", "Active"), ("Firm Y", "700", "Done")],
    ]
    for p_rows in sep_specs:
        pg = d_sep.new_page(width=595, height=842)
        ys = [120, 150, 180, 210]
        for ry in ys:
            pg.draw_line((60, ry), (520, ry), width=0.8)
        for rx in col_xs:
            pg.draw_line((rx, 120), (rx, 210), width=0.8)
        for ri, row in enumerate(p_rows):
            for ci, val in enumerate(row):
                pg.insert_text((col_xs[ci] + 8, ys[ri] + 20), val, fontsize=10)
    d_sep.save(str(pdf_sep))
    d_sep.close()

    out_sep = tmp_path / "out_sep"
    res_sep = ocr_runner.extract_pdf(str(pdf_sep), str(out_sep), profile="nano", stitch_tables=True)
    assert res_sep["table_merge_events"] == []
    assert res_sep["tables_extracted"] == 2
    assert [f.name for f in sorted(out_sep.glob("table_p*.csv"))] == [
        "table_p1_1.csv",
        "table_p2_1.csv",
    ]


def test_evolution_audit_non_clobbering_and_zero_leakage():
    """Verify --verify-zero-leakage without --out-genomes never overwrites frozen resources/xocr_genomes.json."""
    frozen_path = REPO_ROOT / "resources" / "xocr_genomes.json"
    before_sha = hashlib.sha256(frozen_path.read_bytes()).hexdigest()

    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(REPO_ROOT / "benchmarks" / "run_xocr_evolution.py"),
            "--verify-zero-leakage",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["status"] == "evolution_passed"
    assert summary["audit_only"] is True
    assert summary["out_genomes"] is None
    assert summary["repo_leak_findings"] == 0

    after_sha = hashlib.sha256(frozen_path.read_bytes()).hexdigest()
    assert after_sha == before_sha


def test_wave25_critic1_regressions(tmp_path):
    """Regression suite for Wave 2A Critic 1 catches: missing --diff-with, unlabelled-only
    positional fallback, and multi-table FALS-R2-07 CSV index."""
    # 1. Missing --diff-with returns clean CLI JSON error without Python traceback
    base_pdf = tmp_path / "base_ok.pdf"
    d0 = fitz.open()
    pg0 = d0.new_page(width=595, height=842)
    pg0.insert_text((60, 100), "Sheet A-101\nNotes", fontsize=12)
    d0.save(str(base_pdf))
    d0.close()

    missing_pdf = tmp_path / "does_not_exist.pdf"
    cli_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(REPO_ROOT / "skills" / "xocr" / "scripts" / "ocr_runner.py"),
            str(base_pdf),
            "--output",
            str(tmp_path / "out_missing_diff"),
            "--profile",
            "nano",
            "--diff-with",
            str(missing_pdf),
        ],
        capture_output=True,
        text=True,
    )
    assert cli_proc.returncode == 1
    assert "Traceback" not in cli_proc.stderr
    err_payload = json.loads(cli_proc.stdout.strip())
    assert err_payload["status"] == "error"
    assert "not found" in err_payload["message"].lower()

    # 2. Labelled removed S-501 vs added M-301 are NEVER falsely paired positionally
    old_lbl = tmp_path / "old_labelled.pdf"
    new_lbl = tmp_path / "new_labelled.pdf"
    d_o = fitz.open()
    p = d_o.new_page(width=600, height=400)
    p.insert_text((450, 360), "SHEET NO: A-101", fontsize=10)
    p = d_o.new_page(width=600, height=400)
    p.insert_text((450, 360), "SHEET NO: S-501", fontsize=10)
    d_o.save(str(old_lbl))
    d_o.close()

    d_n = fitz.open()
    p = d_n.new_page(width=600, height=400)
    p.insert_text((450, 360), "SHEET NO: A-101", fontsize=10)
    p = d_n.new_page(width=600, height=400)
    p.insert_text((450, 360), "SHEET NO: M-301", fontsize=10)
    d_n.save(str(new_lbl))
    d_n.close()

    diff_lbl = ocr_runner.diff_pdf_drawings(str(old_lbl), str(new_lbl), profile="nano")
    assert len(diff_lbl["sheets"]) == 1
    assert diff_lbl["sheets"][0]["primary_sheet_id"] == "A-101"
    assert [s["primary_sheet_id"] for s in diff_lbl["removed_sheets"]] == ["S-501"]
    assert [s["primary_sheet_id"] for s in diff_lbl["added_sheets"]] == ["M-301"]

    # 3. Page 2 with [T2a (stitched into P1), T2b (remaining on P2)] re-indexes CSV
    #    as table_p2_1.csv matching MD Table 2.1
    pdf_mt = tmp_path / "multi_table_p2_stitch.pdf"
    d_mt = fitz.open()
    col_xs = [60, 180, 400, 520]

    def _draw_tbl(page_obj, y_top, rows_list):
        rh = 24
        ys = [y_top + i * rh for i in range(len(rows_list) + 1)]
        for ry in ys:
            page_obj.draw_line((col_xs[0], ry), (col_xs[-1], ry), width=0.8)
        for rx in col_xs:
            page_obj.draw_line((rx, ys[0]), (rx, ys[-1]), width=0.8)
        for ri, row in enumerate(rows_list):
            for ci, val in enumerate(row):
                page_obj.insert_text((col_xs[ci] + 6, ys[ri] + 16), val, fontsize=10)

    pg1 = d_mt.new_page(width=595, height=842)
    _draw_tbl(pg1, 100, [("Item", "Description", "Qty"), ("1", "Anchor Bolt", "10"), ("2", "Base Plate", "4")])

    pg2 = d_mt.new_page(width=595, height=842)
    pg2.insert_text((60, 70), "Schedule (CONT.)", fontsize=10)
    _draw_tbl(pg2, 95, [("Item", "Description", "Qty"), ("3", "Washer", "20")])
    # Second distinct table lower down on page 2 with different column layout & schema
    alt_xs = [60, 300, 520]
    alt_rows = [("Zone", "Area"), ("North", "1500")]
    ys_alt = [420, 444, 468]
    for ry in ys_alt:
        pg2.draw_line((alt_xs[0], ry), (alt_xs[-1], ry), width=0.8)
    for rx in alt_xs:
        pg2.draw_line((rx, ys_alt[0]), (rx, ys_alt[-1]), width=0.8)
    for ri, row in enumerate(alt_rows):
        for ci, val in enumerate(row):
            pg2.insert_text((alt_xs[ci] + 6, ys_alt[ri] + 16), val, fontsize=10)

    d_mt.save(str(pdf_mt))
    d_mt.close()

    out_mt = tmp_path / "out_multi_p2"
    res_mt = ocr_runner.extract_pdf(str(pdf_mt), str(out_mt), profile="nano", stitch_tables=True)
    assert len(res_mt["table_merge_events"]) == 1
    assert res_mt["tables_extracted"] == 2
    assert [f.name for f in sorted(out_mt.glob("table_p*.csv"))] == [
        "table_p1_1.csv",
        "table_p2_1.csv",
    ]
    md_mt = (out_mt / "extracted_document.md").read_text(encoding="utf-8")
    assert "Table 1.1 (Stitched Pages 1..2)" in md_mt
    assert "#### Table 2.1" in md_mt
    assert "Table 2.2" not in md_mt
