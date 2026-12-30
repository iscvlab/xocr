"""Acceptance & regression suite for XOCR v3.0.0 Apache PDFium backend."""

import hashlib
import json
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "skills" / "xocr" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import ocr_runner  # noqa: E402

_STDLIB_WRITER = sys.modules["_xocr_backends.pdf_writer_stdlib"]


def _make_png_bytes(width=64, height=64, color=(20, 110, 190)):
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _write_raw_pdf(out_path, objs, catalog_id=1):
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offs = [0]
    for obj_num, body in enumerate(objs, start=1):
        offs.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offs[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(objs) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    Path(out_path).write_bytes(bytes(out))
    return str(out_path)


def _build_unicode_pdf(out_path, text_items):
    """Build pure-stdlib PDF with /ToUnicode CMap supporting Thai PUA + superscripts."""
    zero_m = set(
        "\u0e31\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e3a"
        "\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4d\u0e4e"
        "\uf701\uf702\uf705\uf706\uf70a\uf70b\uf710\uf711"
    )
    uni_reg = {}
    ops = []
    for x, y, txt, fsz in text_items:
        py = 600.0 - float(y)
        parts = []
        for ch in txt:
            code = uni_reg.setdefault(ch, 0x21 + len(uni_reg))
            assert code <= 0xFF
            parts.append(f"<{code:02X}>" + (" 600" if ch in zero_m else ""))
        ops.append(f"BT /F1 {fsz:.1f} Tf 0 0 0 rg 1 0 0 1 {x:.2f} {py:.2f} Tm [{' '.join(parts)}] TJ ET")

    bf = "\n".join(f"<{c:02X}> <{ord(ch):04X}>" for ch, c in sorted(uni_reg.items(), key=lambda kv: kv[1]))
    cmap = (
        "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<00> <FF>\n"
        f"endcodespacerange\n{len(uni_reg)} beginbfchar\n{bf}\nendbfchar\nendcmap\n"
        "CMapName currentdict /CMap defineresource pop\nend\nend"
    ).encode("ascii")
    stream_comp = zlib.compress("\n".join(ops).encode("latin-1"))
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [6 0 R] /Count 1 >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(cmap), cmap),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /ToUnicode 3 0 R >>",
        b"<< /Length %d /Filter /FlateDecode >>\nstream\n%s\nendstream" % (len(stream_comp), stream_comp),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 800 600] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
    ]
    return _write_raw_pdf(out_path, objs)


def _build_rotate_crop_pdf(out_path):
    """Build /Rotate=90 + /CropBox [50 40 750 560] PDF with vector rect and text."""
    ops = (
        b"q 1.0 w 0 0 0 RG 150.0 140.0 100.0 80.0 re S Q\n"
        b"q BT /F1 12.0 Tf 0 0 0 rg 1 0 0 1 150.0 140.0 Tm (CROP_ROT_ANCHOR) Tj ET Q\n"
    )
    comp = zlib.compress(ops)
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [5 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Length %d /Filter /FlateDecode >>\nstream\n%s\nendstream" % (len(comp), comp),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 800 600] "
        b"/CropBox [50 40 750 560] /Rotate 90 "
        b"/Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>",
    ]
    return _write_raw_pdf(out_path, objs)


def _build_nested_form_pdf(out_path, depth=8, offset_x=10.0, offset_y=12.0):
    """Build PDF with Form XObject nested to exact depth containing a stroked rect and RGB image."""
    img_comp = zlib.compress(b"\x20\x60\xb0" * (16 * 16))
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [0 0 R] /Count 1 >>"]
    img_hdr = (
        f"<< /Type /XObject /Subtype /Image /Width 16 /Height 16 /ColorSpace /DeviceRGB "
        f"/BitsPerComponent 8 /Filter /FlateDecode /Length {len(img_comp)} >>\nstream\n"
    ).encode("ascii")
    objs.append(img_hdr + img_comp + b"\nendstream")
    img_id = len(objs)

    leaf_stream = zlib.compress(
        b"q 1.0 w 0 0 0 RG 5.0 5.0 40.0 30.0 re S Q\n"
        b"q 24.0 0 0 24.0 60.0 10.0 cm /Im1 Do Q\n"
    )
    leaf_form = (
        f"<< /Type /XObject /Subtype /Form /BBox [0 0 200 200] "
        f"/Resources << /XObject << /Im1 {img_id} 0 R >> >> "
        f"/Length {len(leaf_stream)} /Filter /FlateDecode >>\nstream\n"
    ).encode("ascii") + leaf_stream + b"\nendstream"
    objs.append(leaf_form)
    child_id = len(objs)

    for _ in range(max(0, depth - 1)):
        body = zlib.compress(f"q 1 0 0 1 {offset_x:.2f} {offset_y:.2f} cm /Fm1 Do Q\n".encode("ascii"))
        form_obj = (
            f"<< /Type /XObject /Subtype /Form /BBox [0 0 600 600] "
            f"/Resources << /XObject << /Fm1 {child_id} 0 R >> >> "
            f"/Length {len(body)} /Filter /FlateDecode >>\nstream\n"
        ).encode("ascii") + body + b"\nendstream"
        objs.append(form_obj)
        child_id = len(objs)

    page_stream = zlib.compress(b"q 1 0 0 1 20.0 30.0 cm /FmRoot Do Q\n")
    objs.append(b"<< /Length %d /Filter /FlateDecode >>\nstream\n%s\nendstream" % (len(page_stream), page_stream))
    content_id = len(objs)
    objs.append(
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 600] "
        f"/Resources << /XObject << /FmRoot {child_id} 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
    )
    objs[1] = f"<< /Type /Pages /Kids [{len(objs)} 0 R] /Count 1 >>".encode("ascii")
    return _write_raw_pdf(out_path, objs)


def _run_blocked_py(script_body, block_mods=("fitz", "pymupdf")):
    """Execute Python snippet in fresh -B subprocess with sys.meta_path import blocker."""
    preamble = (
        "import sys\n"
        f"_BLOCKED = set({list(block_mods)!r})\n"
        "_ATTEMPTS = []\n"
        "class _ImportBlocker:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        root = fullname.split('.')[0]\n"
        "        if root in _BLOCKED:\n"
        "            _ATTEMPTS.append(fullname)\n"
        "            raise AssertionError(f'Blocked import attempted: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _ImportBlocker())\n"
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
    )
    return subprocess.run(
        [sys.executable, "-B", "-c", preamble + "\n" + script_body],
        capture_output=True,
        text=True,
        check=False,
    )


def test_zero_fitz_subprocess_isolation_and_self_test():
    """Verify run_self_test(backend='apache') runs with 0 fitz/pymupdf attempts and 0 torch."""
    for prof in ("nano", "edge"):
        code = (
            "import json, sys, ocr_runner\n"
            f"res = ocr_runner.run_self_test(profile={prof!r}, backend='apache')\n"
            "assert _ATTEMPTS == [], f'Unexpected fitz/pymupdf attempts: {_ATTEMPTS}'\n"
            "assert 'fitz' not in sys.modules and 'pymupdf' not in sys.modules\n"
            "assert 'torch' not in sys.modules\n"
            "assert res['status'] == 'self_test_passed' and res['backend'] == 'apache'\n"
            "assert res['tables_extracted'] >= 2 and res['torch_loaded'] is False\n"
            "print(json.dumps(res))\n"
        )
        proc = _run_blocked_py(code)
        assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        assert payload["backend"] == "apache"


def test_zero_fitz_semantic_parity_part1_text_geom_cad(tmp_path):
    """Verify Thai PUA, faux-bold, rotations, CropBox+Rotate, grid-bubbles, callout graph, diff under zero-fitz."""
    uni_pdf = _build_unicode_pdf(
        tmp_path / "thai_pua.pdf",
        [
            (72, 100, "\u0e44\u0e23\uf70a \u0e2a\u0e31\u0e14\u0e2a\uf70a\u0e27\u0e19", 12),
            (72, 140, "\u0e01\u0e4d\u0e32\u0e25\u0e31\u0e07 \u0e19\u0e4d\u0e49\u0e32", 12),
            (72, 180, "Area 25 m\u00b2 and 2\u00b2 = 4", 12),
        ],
    )

    fb_rot_pdf = str(tmp_path / "fb_rot.pdf")
    b1 = _STDLIB_WRITER.StdlibPdfBuilder()
    p1 = b1.add_page(1200, 900)
    p1.insert_text((100, 100), "G : Parking", fontsize=12, faux_bold=True)
    p1.insert_text((100, 140), "M", fontsize=12, faux_bold=True)
    p1.insert_text((116, 140), ":", fontsize=12, faux_bold=True)
    p1.insert_text((126, 140), "Factory", fontsize=12, faux_bold=True)
    p1.insert_text((100, 180), "Area 120 m\u00b2 / 2\u00b2", fontsize=12)
    p1.insert_text((100, 300), "GRID", fontsize=11, rotate=90)
    p1.insert_text((100, 268), "A-01", fontsize=11, rotate=90)
    p1.insert_text((260, 200), "AXIS", fontsize=11, rotate=270)
    p1.insert_text((260, 232), "B-02", fontsize=11, rotate=270)
    p1.insert_text((500, 500), "SLOPE 1:12", fontsize=10, rotate=45)
    p1.insert_text((60, 820), "TITLE PLAN", fontsize=12)
    b1.save(fb_rot_pdf)

    rot_crop_pdf = _build_rotate_crop_pdf(tmp_path / "rot_crop.pdf")

    grid_pdf = str(tmp_path / "grid_callout.pdf")
    bg = _STDLIB_WRITER.StdlibPdfBuilder()
    pg_a = bg.add_page(1600, 1200)
    for cx, lbl in [(200, "A"), (400, "B"), (600, "C"), (800, "Z"), (1000, "AA")]:
        pg_a.draw_circle((cx, 70), 16, width=0.8)
        pg_a.insert_text((cx - 5, 74), lbl, fontsize=10)
        pg_a.draw_line((cx, 86), (cx, 1060), width=0.5)
    for cx, lbl in [(240, "1"), (460, "2"), (680, "2.1"), (920, "10")]:
        pg_a.draw_rect((cx - 12, 113, cx + 12, 137), width=0.8)
        pg_a.insert_text((cx - 6, 129), lbl, fontsize=9)
    for cy, lbl in [(980, "1"), (760, "2"), (540, "3"), (320, "4")]:
        pg_a.draw_circle((70, cy), 16, width=0.8)
        pg_a.insert_text((66, cy + 4), lbl, fontsize=10)
        pg_a.draw_line((86, cy), (1080, cy), width=0.5)
    pg_a.draw_circle((650, 370), 18, width=0.8)
    pg_a.draw_line((632, 370), (668, 370), width=0.8)
    pg_a.insert_text((646, 365), "4", fontsize=9)
    pg_a.insert_text((636, 382), "A-302", fontsize=8)
    pg_a.insert_text((280, 350), "DETAIL 3 / S-501 FOUNDATION", fontsize=11)
    pg_a.insert_text((1260, 1050), "SHEET A-101", fontsize=15)
    pg_b = bg.add_page(1600, 1200)
    pg_b.insert_text((220, 240), "SEE SHT A-101", fontsize=11)
    pg_b.insert_text((220, 280), "DETAIL 1 / E-999", fontsize=11)
    pg_b.insert_text((1260, 1050), "SHEET S-501", fontsize=15)
    bg.save(grid_pdf)

    old_diff_pdf = str(tmp_path / "diff_old.pdf")
    new_diff_pdf = str(tmp_path / "diff_new.pdf")
    for is_new, path in [(False, old_diff_pdf), (True, new_diff_pdf)]:
        bd = _STDLIB_WRITER.StdlibPdfBuilder()
        p_a = bd.add_page(1600, 1200)
        ys, xs = [140, 170, 200, 230], [120, 300, 430, 560]
        for ry in ys:
            p_a.draw_line((120, ry), (560, ry), width=0.8)
        for rx in xs:
            p_a.draw_line((rx, 140), (rx, 230), width=0.8)
        rows = [("Zone", "Code", "Area"), ("North", "Z-1", "145" if is_new else "120"), ("South", "Z-2", "80")]
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                p_a.insert_text((xs[ci] + 8, ys[ri] + 20), val, fontsize=10)
        if is_new:
            p_a.draw_rect((850, 340, 1120, 520), color=(0.0, 0.0, 0.0), fill=(0.1, 0.1, 0.1))
        p_a.insert_text((1260, 1050), "SHEET A-101", fontsize=14)
        p_s = bd.add_page(1600, 1200)
        jit = 1.2 if is_new else 0.0
        p_s.insert_text((100 + jit, 120 + jit), "TYPICAL SLAB SECTION", fontsize=12)
        p_s.insert_text((1260 + jit, 1050 + jit), "SHEET S-501", fontsize=14)
        bd.save(path)

    code = f"""
import sys, ocr_runner
with ocr_runner.open_pdf({uni_pdf!r}, backend='apache') as doc_u:
    txt_u, _ = ocr_runner._extract_text_and_dict_fast(doc_u[0])
    ntxt = ocr_runner.normalize_thai_text(txt_u)
    assert 'ไร่' in ntxt and 'สัดส่วน' in ntxt and 'กำลัง' in ntxt and 'น้ำ' in ntxt, ntxt
    assert 'm²' in ntxt and '2²' in ntxt, ntxt

with ocr_runner.open_pdf({fb_rot_pdf!r}, backend='apache') as doc_fr:
    pg = doc_fr[0]
    clean_txt, pdict = ocr_runner._extract_text_and_dict_fast(pg)
    assert 'GG::' not in clean_txt and 'ParkingParking' not in clean_txt, clean_txt
    assert 'MM' not in clean_txt and 'FactoryFactory' not in clean_txt, clean_txt
    assert 'G : Parking' in clean_txt and 'Factory' in clean_txt
    assert '120 m² / 2²' in clean_txt, clean_txt
    dirs = [ln['dir'] for b in pdict['blocks'] for ln in b['lines']]
    assert any(abs(d[0] - 1.0) < 0.02 and abs(d[1]) < 0.02 for d in dirs), dirs
    assert any(abs(d[0]) < 0.02 and abs(d[1] + 1.0) < 0.02 for d in dirs), dirs
    assert any(abs(d[0]) < 0.02 and abs(d[1] - 1.0) < 0.02 for d in dirs), dirs
    assert any(abs(d[0] - 0.7071) < 0.02 and abs(d[1] + 0.7071) < 0.02 for d in dirs), dirs
    atoms = ocr_runner._extract_clean_text_atoms(pg, text_dict=pdict)
    texts = [a['text'] for a in atoms]
    assert any('GRID A-01' in t for t in texts) and any('AXIS B-02' in t for t in texts), texts
    assert any('SLOPE 1:12' in t for t in texts), texts

with ocr_runner.open_pdf({rot_crop_pdf!r}, backend='apache') as doc_rc:
    prc = doc_rc[0]
    assert abs(prc.rect.width - 520.0) <= 0.5 and abs(prc.rect.height - 700.0) <= 0.5, prc.rect
    drws = prc.get_drawings()
    assert len(drws) == 1
    r = drws[0]['rect']
    assert abs(r.x0 - 100.0) <= 1.0 and abs(r.y0 - 100.0) <= 1.0, r
    assert abs(r.x1 - 180.0) <= 1.0 and abs(r.y1 - 200.0) <= 1.0, r
    rc_atoms = ocr_runner._extract_clean_text_atoms(prc)
    hit = [a for a in rc_atoms if 'CROP_ROT_ANCHOR' in a['text']]
    assert hit and abs(hit[0]['x0'] - 88.0) <= 15.0 and abs(hit[0]['y0'] - 95.0) <= 15.0, hit

with ocr_runner.open_pdf({grid_pdf!r}, backend='apache') as doc_g:
    axes = ocr_runner.extract_grid_axes(doc_g[0])
    assert axes['x_labels'] == ['A', 'B', 'C', 'Z', 'AA'] and axes['y_labels'] == ['1', '2', '3', '4'], axes
    assert ocr_runner._grid_natural_key('2.1') < ocr_runner._grid_natural_key('10')
    sp1, sp2 = ocr_runner.extract_spatial_cad_index(doc_g[0]), ocr_runner.extract_spatial_cad_index(doc_g[1])
    tgts = {{(c['kind'], c['detail_no'], c['target_sheet']) for c in sp1['callouts']}}
    assert ('detail', '4', 'A-302') in tgts and ('detail', '3', 'S-501') in tgts, tgts
    graph = ocr_runner.build_callout_graph([sp1, sp2])
    assert graph['sheets'] == {{'A-101': 1, 'S-501': 2}}, graph
    assert set(['A-302', 'E-999']).issubset(set(graph['dangling_targets'])), graph

diff = ocr_runner.diff_pdf_drawings({old_diff_pdf!r}, {new_diff_pdf!r}, profile='nano', backend='apache')
by_sid = {{s['primary_sheet_id']: s for s in diff['sheets']}}
assert by_sid['S-501']['has_changes'] is False, by_sid['S-501']
a101 = by_sid['A-101']
assert a101['has_changes'] is True
assert any(td.get('numeric_delta') == 25.0 for td in a101['table_cell_diffs']), a101['table_cell_diffs']
assert any(ct['tile_id'] == 'C2' and ct['mad'] > 0.012 for ct in a101['changed_tiles']), a101['changed_tiles']
assert _ATTEMPTS == [] and 'fitz' not in sys.modules and 'pymupdf' not in sys.modules and 'torch' not in sys.modules
print('OK_PART1')
"""
    proc = _run_blocked_py(code)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "OK_PART1" in proc.stdout


def test_zero_fitz_semantic_parity_part2_shx_tables_forms(tmp_path):
    """Verify .SHX compound path, grid+booktabs+Gate3+FALS-R2-07+chart immunity, and nested Form XObjects."""
    shx_pdf = str(tmp_path / "shx_compound.pdf")
    ops = [b"0.1 0.1 0.1 RG 0.6 w "]
    for k in range(470):
        gx, gy = 80.0 + (k % 30) * 44.0, 90.0 + (k // 30) * 48.0
        ops.append(f"{gx:.1f} {1191.0 - gy:.1f} m {gx + 6.5:.1f} {1191.0 - (gy + 7.5):.1f} l ".encode("ascii"))
    ops.append(b"S\nBT /F1 10.0 Tf 0 0 0 rg 1 0 0 1 1460.0 50.0 Tm (DWG A-01) Tj ET\n")
    shx_comp = zlib.compress(b"".join(ops))
    _write_raw_pdf(shx_pdf, [
        b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [5 0 R] /Count 1 >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
        b"<< /Length %d /Filter /FlateDecode >>\nstream\n%s\nendstream" % (len(shx_comp), shx_comp),
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 1684 1191] "
        b"/Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>",
    ])

    tbl_pdf = str(tmp_path / "tables_and_chart.pdf")
    bt = _STDLIB_WRITER.StdlibPdfBuilder()
    pt1 = bt.add_page(600, 842)
    cxs, rys = [60, 180, 340, 440, 540], [80, 110, 140, 170]
    for ry in rys:
        pt1.draw_line((60, ry), (540, ry), width=0.8)
    for rx in cxs:
        pt1.draw_line((rx, 80), (rx, 170), width=0.8)
    for ri, row in enumerate([("Item", "Desc", "Qty", ""), ("1", "Pump", "4", ""), ("2", "Valve", "8", "")]):
        for ci, val in enumerate(row):
            if val:
                pt1.insert_text((cxs[ci] + 8, rys[ri] + 20), val, fontsize=10)
    pt1.insert_text((60, 260), "Table 1: Concrete Design Parameters", fontsize=10)
    for y in (275, 298, 360):
        pt1.draw_line((60, y), (500, y), width=1.0)
    bt_rows = [(292, ("Grade", "MPa", "Slump")), (316, ("C30/37", "30", "100")),
               (338, ("C40/50", "40", "125")), (355, ("C50/60", "50", "150"))]
    for y, rvals in bt_rows:
        for cx, val in zip((70, 240, 400), rvals):
            pt1.insert_text((cx, y), val, fontsize=10)
    pt2 = bt.add_page(800, 600)
    for bi in range(250):
        bx, bh = 40.0 + bi * 2.8, 20.0 + (bi % 12) * 18.0
        pt2.draw_rect((bx, 480.0 - bh, bx + 2.0, 480.0), color=None, fill=(0.2, 0.4, 0.7))
    pt2.insert_text((40, 520), "Figure 1: Dense Bar Chart Distribution", fontsize=11)
    bt.save(tbl_pdf)

    stitch_pdf = str(tmp_path / "boq_gate3.pdf")
    bs = _STDLIB_WRITER.StdlibPdfBuilder()
    sxs, sys_y = [60, 140, 320, 420, 540], [100, 130, 160, 190]
    for prows in (
        [("Item", "Desc", "Qty", "Remark"), ("1", "Bolt", "10", "Galv"), ("2", "Nut", "20", "SS")],
        [("Item", "Desc", "Qty", ""), ("3", "Washer", "30", ""), ("4", "Anchor", "40", "")],
    ):
        spg = bs.add_page(600, 842)
        for ry in sys_y:
            spg.draw_line((60, ry), (540, ry), width=0.8)
        for rx in sxs:
            spg.draw_line((rx, 100), (rx, 190), width=0.8)
        for ri, row in enumerate(prows):
            for ci, val in enumerate(row):
                if val:
                    spg.insert_text((sxs[ci] + 8, sys_y[ri] + 20), val, fontsize=10)
    bs.save(stitch_pdf)

    form_d8 = _build_nested_form_pdf(tmp_path / "form_d8.pdf", depth=8)
    form_d10 = _build_nested_form_pdf(tmp_path / "form_d10.pdf", depth=10)
    out_stitch = str(tmp_path / "out_stitch")

    code = f"""
import csv, pathlib, sys, ocr_runner
with ocr_runner.open_pdf({shx_pdf!r}, backend='apache') as doc_s:
    drws = doc_s[0].get_drawings()
    assert len(drws) == 1 and len(drws[0]['items']) >= 450, len(drws)
    reg = ocr_runner.classify_page_regime(doc_s[0], profile='nano')
    assert reg['exploded_glyphs_suspected'] is True and reg['short_stroke_ratio'] >= 0.45, reg
    assert reg['regime'] == 'VECTOR_CAD_DRAWING', reg

with ocr_runner.open_pdf({tbl_pdf!r}, backend='apache') as doc_t:
    raw0, _ = ocr_runner._extract_text_and_dict_fast(doc_t[0])
    tabs_meta = ocr_runner.extract_tables_from_page(doc_t[0], raw_text=raw0, return_meta=True)
    assert len(tabs_meta) == 2 and tabs_meta[0]['source'] == 'vector_grid', tabs_meta
    assert len(tabs_meta[0]['raw_col_bounds_norm']) == 4 and len(tabs_meta[0]['col_bounds_norm']) == 3
    assert tabs_meta[1]['source'] == 'booktabs'
    raw1, _ = ocr_runner._extract_text_and_dict_fast(doc_t[1])
    assert ocr_runner.extract_tables_from_page(doc_t[1], raw_text=raw1, return_meta=True) == []

res = ocr_runner.extract_pdf({stitch_pdf!r}, {out_stitch!r}, profile='nano', stitch_tables=True, backend='apache')
assert res['tables_extracted'] == 1 and len(res['table_merge_events']) == 1, res
assert res['table_merge_events'][0]['blank_col_recovered'] is True
csvs = sorted(pathlib.Path({out_stitch!r}).glob('table_p*.csv'))
assert [c.name for c in csvs] == ['table_p1_1.csv'], csvs
with open(csvs[0], 'r', encoding='utf-8-sig', newline='') as fh:
    rows = list(csv.reader(fh))
assert len(rows) == 5 and rows[-1] == ['4', 'Anchor', '40', ''], rows

with ocr_runner.open_pdf({form_d8!r}, backend='apache') as doc_f8:
    pg8 = doc_f8[0]
    dr8, im8, ii8 = pg8.get_drawings(), pg8.get_images(full=False), pg8.get_image_info()
    assert len(dr8) == 1 and len(im8) == 1 and len(ii8) == 1, (dr8, im8, ii8)
    assert im8[0][2] == 16 and im8[0][3] == 16
    assert abs(dr8[0]['rect'].x0 - (20.0 + 7 * 10.0 + 5.0)) <= 1.0, dr8[0]['rect']

with ocr_runner.open_pdf({form_d10!r}, backend='apache') as doc_f10:
    assert doc_f10[0].get_drawings() == [] and doc_f10[0].get_images() == []

assert _ATTEMPTS == [] and 'fitz' not in sys.modules and 'pymupdf' not in sys.modules
print('OK_PART2')
"""
    proc = _run_blocked_py(code)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "OK_PART2" in proc.stdout


def test_backend_routing_and_fail_closed_semantics(tmp_path):
    """Verify --backend apache fails closed without pypdfium2, auto warns on fallback, happy path emits tags."""
    pdf_path = str(tmp_path / "routing.pdf")
    b = _STDLIB_WRITER.StdlibPdfBuilder()
    b.add_page(595, 842).insert_text((72, 100), "Routing Verification Document Page 1", fontsize=12)
    b.save(pdf_path)

    out_fail = str(tmp_path / "out_fail")
    code_fail = f"""
import sys, ocr_runner
try:
    ocr_runner.extract_pdf({pdf_path!r}, {out_fail!r}, profile='nano', backend='apache')
    raise SystemExit(99)
except RuntimeError as exc:
    assert 'pypdfium2' in str(exc).lower()
assert 'fitz' not in sys.modules and 'pymupdf' not in sys.modules
print('OK_FAIL_CLOSED')
"""
    proc_fail = _run_blocked_py(code_fail, block_mods=("pypdfium2",))
    assert proc_fail.returncode == 0, proc_fail.stderr
    assert "OK_FAIL_CLOSED" in proc_fail.stdout

    cli_fail = (
        "import sys\nclass Blk:\n    def find_spec(self, n, p=None, t=None):\n"
        "        if n.split('.')[0] in ('pypdfium2', 'fitz', 'pymupdf'): raise AssertionError(n)\n"
        "sys.meta_path.insert(0, Blk())\n"
        f"sys.argv = ['ocr_runner.py', {pdf_path!r}, '-o', {out_fail!r}, '--profile', 'nano', '--backend', 'apache']\n"
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\nimport ocr_runner; ocr_runner.main()\n"
    )
    p_cli_fail = subprocess.run([sys.executable, "-B", "-c", cli_fail], capture_output=True, text=True, check=False)
    assert p_cli_fail.returncode != 0

    out_auto = str(tmp_path / "out_auto_fb")
    code_auto = f"""
import json, pathlib, ocr_runner
res = ocr_runner.extract_pdf({pdf_path!r}, {out_auto!r}, profile='nano', backend='auto')
man = json.loads(pathlib.Path(res['manifest_path']).read_text(encoding='utf-8'))
assert man['backend'] == 'pymupdf' and man['engine'] == 'pymupdf_vector', man
assert 'backend_fallback_warning' in man and 'pypdfium2' in man['backend_fallback_warning'].lower(), man
assert man['pages'][0]['engine'] == 'pymupdf_vector'
print('OK_AUTO_FB')
"""
    proc_auto = _run_blocked_py(code_auto, block_mods=("pypdfium2",))
    assert proc_auto.returncode == 0, proc_auto.stderr
    assert "OK_AUTO_FB" in proc_auto.stdout

    out_happy = tmp_path / "out_happy"
    proc_cli = subprocess.run(
        [sys.executable, "-B", str(SCRIPTS_DIR / "ocr_runner.py"), pdf_path, "-o", str(out_happy),
         "--profile", "nano", "--backend", "apache"],
        capture_output=True, text=True, check=True,
    )
    payload = json.loads(proc_cli.stdout)
    assert payload["backend"] == "apache" and payload["engine"] == "apache_pdfium_vector" and payload["backend_version"]
    man_h = json.loads((out_happy / "ocr_manifest.json").read_text(encoding="utf-8"))
    assert man_h["backend"] == "apache" and man_h["engine"] == "apache_pdfium_vector"
    assert "backend_fallback_warning" not in man_h


def test_cache_isolation_thread_safety_and_anti_shadowing(tmp_path):
    """Verify composite cache isolation in both orders, workers=4 apache safety, and anti-shadowing."""
    pdf_path = str(tmp_path / "multi_4p.pdf")
    png_bytes = _make_png_bytes(400, 300)
    b = _STDLIB_WRITER.StdlibPdfBuilder()
    for pno in range(4):
        pg = b.add_page(1200, 900)
        pg.insert_image((50, 50, 800, 650), png_bytes)
        pg.insert_text((840, 120), f"HYBRID SHEET {pno + 1}", fontsize=12)
    b.save(pdf_path)

    for order_idx, pair in enumerate((("pymupdf", "apache"), ("apache", "pymupdf"))):
        cdir = tmp_path / f"shared_cache_{order_idx}"
        code_cache = f"""
import pathlib, ocr_runner
ocr_runner._COMPOSITE_CACHE.clear()
for bname in {list(pair)!r}:
    with ocr_runner.open_pdf({pdf_path!r}, backend=bname) as doc:
        _, _, h1 = ocr_runner._get_or_build_composite(doc[0], {pdf_path!r}, 1, 100, 2000, cache_dir={str(cdir)!r})
        _, _, h2 = ocr_runner._get_or_build_composite(doc[0], {pdf_path!r}, 1, 100, 2000, cache_dir={str(cdir)!r})
        assert h1 is False and h2 is True
keys = list(ocr_runner._COMPOSITE_CACHE.keys())
assert len(keys) == 2 and {{k[0] for k in keys}} == {{'apache', 'pymupdf'}}, keys
pngs = sorted(p.name for p in pathlib.Path({str(cdir)!r}).glob('composite_*.png'))
assert len(pngs) == 2 and any(n.startswith('composite_apache_') for n in pngs)
assert any(n.startswith('composite_pymupdf_') for n in pngs)
print('OK_CACHE')
"""
        proc = subprocess.run(
            [sys.executable, "-B", "-c", f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n{code_cache}"],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "OK_CACHE" in proc.stdout

    res_w4 = ocr_runner.extract_pdf(
        pdf_path, str(tmp_path / "out_w4"), mode="auto", workers=4, profile="edge", backend="apache"
    )
    assert res_w4["pages_processed"] == 4 and res_w4["backend"] == "apache"

    iso_parent = tmp_path / "poison_root"
    (iso_parent / "resources").mkdir(parents=True)
    (iso_parent / "resources" / "xocr_genomes.json").write_text('{"corrupt": true}', encoding="utf-8")
    dummy_pkg = tmp_path / "dummy_site" / "backends"
    dummy_pkg.mkdir(parents=True)
    (dummy_pkg / "__init__.py").write_text(
        "raise AssertionError('Dummy global backends shadowed _xocr_backends!')\n", encoding="utf-8"
    )

    standalone_skill = iso_parent / "isolated_skill"
    shutil.copytree(REPO_ROOT / "skills" / "xocr", standalone_skill)
    runner_path = standalone_skill / "scripts" / "ocr_runner.py"
    code_iso = f"""
import importlib.util, sys
sys.path.insert(0, {str(tmp_path / 'dummy_site')!r})
spec = importlib.util.spec_from_file_location('iso_ocr_runner', {str(runner_path)!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
g = mod.load_xocr_genomes()
src_norm = g['source_path'].replace('\\\\', '/')
assert 'xocr_genomes.json' in src_norm and 'poison_root/resources' not in src_norm, src_norm
assert mod.run_self_test(profile='nano', backend='apache')['status'] == 'self_test_passed'
print('OK_ISO')
"""
    proc_iso = subprocess.run([sys.executable, "-B", "-c", code_iso], capture_output=True, text=True, check=False)
    assert proc_iso.returncode == 0, proc_iso.stderr
    assert "OK_ISO" in proc_iso.stdout


def test_performance_gates_stage0_and_40p_latency(tmp_path):
    """Verify Stage 0 < 2.0 s on 163-image & 5000-stroke sheets, and 40p apache <= 3.0x pymupdf."""
    img_pdf = str(tmp_path / "sheet_163imgs.pdf")
    png_b = _make_png_bytes(32, 32)
    b_img = _STDLIB_WRITER.StdlibPdfBuilder()
    p_i = b_img.add_page(1600, 1200)
    for idx in range(163):
        p_i.insert_image((20 + (idx % 20) * 75, 20 + (idx // 20) * 120, 80 + (idx % 20) * 75, 100 + (idx // 20) * 120),
                         png_b)
    b_img.save(img_pdf)

    vec_pdf = str(tmp_path / "sheet_5k_strokes.pdf")
    b_vec = _STDLIB_WRITER.StdlibPdfBuilder()
    p_v = b_vec.add_page(1600, 1200)
    for k in range(5000):
        x, y = 20.0 + (k % 100) * 15.0, 20.0 + (k // 100) * 20.0
        p_v.draw_line((x, y), (x + 10.0, y + 10.0), width=0.5)
    b_vec.save(vec_pdf)

    dig_40_pdf = str(tmp_path / "digital_40p.pdf")
    b40 = _STDLIB_WRITER.StdlibPdfBuilder()
    for pno in range(1, 41):
        pg = b40.add_page(595, 842)
        pg.insert_text((60, 80), f"Specification Page {pno:02d} Section {pno}", fontsize=11)
        for ry in (120, 150, 180, 210):
            pg.draw_line((60, ry), (520, ry), width=0.8)
        for rx in (60, 220, 380, 520):
            pg.draw_line((rx, 120), (rx, 210), width=0.8)
        rows = [("Zone", "Code", "Area"), ("North", f"Z-{pno}", str(100 + pno)), ("South", "Z-0", "50")]
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                pg.insert_text(([68, 228, 388][ci], [140, 170, 200][ri]), val, fontsize=10)
    b40.save(dig_40_pdf)

    code_perf = f"""
import json, time, sys, ocr_runner
for path in ({img_pdf!r}, {vec_pdf!r}):
    t0 = time.perf_counter()
    with ocr_runner.open_pdf(path, backend='apache') as doc:
        raw_t, tdict = ocr_runner._extract_text_and_dict_fast(doc[0])
        qual = ocr_runner.evaluate_page_quality(raw_t, doc[0])
        ocr_runner.classify_page_regime(doc[0], raw_text=raw_t, qual=qual, profile='nano', text_dict=tdict)
    dt = time.perf_counter() - t0
    assert dt < 2.0, f'Stage 0 too slow ({{dt:.3f}}s) on {{path}}'

t_a0 = time.perf_counter()
ocr_runner.extract_pdf({dig_40_pdf!r}, {str(tmp_path / 'out40_a')!r}, mode='auto', profile='nano', backend='apache')
apache_ms = (time.perf_counter() - t_a0) * 1000.0
assert _ATTEMPTS == [] and 'fitz' not in sys.modules
print(json.dumps({{'apache_ms': apache_ms}}))
"""
    proc_a = _run_blocked_py(code_perf)
    assert proc_a.returncode == 0, proc_a.stderr
    apache_ms = json.loads(proc_a.stdout.strip().splitlines()[-1])["apache_ms"]

    code_pym = (
        f"import json, time, sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r}); import ocr_runner\n"
        f"t0 = time.perf_counter()\n"
        f"ocr_runner.extract_pdf({dig_40_pdf!r}, {str(tmp_path / 'out40_p')!r}, "
        "mode='auto', profile='nano', backend='pymupdf')\n"
        "print(json.dumps({'pymupdf_ms': (time.perf_counter() - t0) * 1000.0}))\n"
    )
    proc_p = subprocess.run([sys.executable, "-B", "-c", code_pym], capture_output=True, text=True, check=True)
    pymupdf_ms = json.loads(proc_p.stdout.strip().splitlines()[-1])["pymupdf_ms"]
    ratio = apache_ms / max(1.0, pymupdf_ms)
    assert ratio <= 3.0, f"40p apache/pymupdf ratio {ratio:.2f}x > 3.0x ({apache_ms:.1f} vs {pymupdf_ms:.1f} ms)"


def test_mirror_parity_lf_and_seam_a_symbols():
    """Verify byte-identical LF parity across root<->skills mirrors, SEAM_A_SYMBOLS, and zero fitz in Apache."""
    mods = ("__init__", "types", "pymupdf_adapter", "apache_adapter", "apache_tables", "pdf_writer_stdlib")
    pairs = [(REPO_ROOT / "ocr_runner.py", SCRIPTS_DIR / "ocr_runner.py")] + [
        (REPO_ROOT / "backends" / f"{m}.py", SCRIPTS_DIR / "backends" / f"{m}.py") for m in mods
    ]
    for root_f, skill_f in pairs:
        rb, sb = root_f.read_bytes(), skill_f.read_bytes()
        assert b"\r\n" not in rb and b"\r\n" not in sb, f"CRLF detected in {root_f} or {skill_f}"
        assert hashlib.sha256(rb).hexdigest() == hashlib.sha256(sb).hexdigest(), f"Parity mismatch: {root_f.name}"

    for sym in ocr_runner.SEAM_A_SYMBOLS:
        assert hasattr(ocr_runner, sym), f"Missing SEAM_A symbol: {sym}"

    for m in ("__init__", "types", "apache_adapter", "apache_tables", "pdf_writer_stdlib"):
        txt = (REPO_ROOT / "backends" / f"{m}.py").read_text(encoding="utf-8")
        assert "import fitz" not in txt and "import pymupdf" not in txt, f"Forbidden import in {m}.py"


def test_snake_case_baseline_grouping_all_rotations(tmp_path):
    """Regression: snake_case underscores stay grouped via baseline origin across 0/90/180/270/45 deg."""
    pdf_path = str(tmp_path / "snake_case_rot.pdf")
    b = _STDLIB_WRITER.StdlibPdfBuilder()
    pg = b.add_page(1200, 900)
    for xy, lbl, rot in [
        ((100, 120), "GRID_A_01 DETAIL_3_S_501", 0), ((100, 160), "A_101 TARGET_X", 0),
        ((200, 520), "GRID_A_01 DETAIL_3_S_501", 90), ((520, 260), "A_101 TARGET_X", 180),
        ((720, 220), "GRID_A_01 DETAIL_3_S_501", 270), ((900, 620), "TARGET_X A_101", 45),
    ]:
        pg.insert_text(xy, lbl, fontsize=11, rotate=rot)
    b.save(pdf_path)

    code = f"""
import sys, ocr_runner
with ocr_runner.open_pdf({pdf_path!r}, backend='apache') as doc:
    pg = doc[0]
    raw_txt, pdict = ocr_runner._extract_text_and_dict_fast(pg)
    assert 'GRID_A_01' in raw_txt and 'DETAIL_3_S_501' in raw_txt, raw_txt
    assert 'A_101' in raw_txt and 'TARGET_X' in raw_txt, raw_txt
    ltxts = [''.join(sp['text'] for sp in ln['spans']).strip() for blk in pdict['blocks'] for ln in blk['lines']]
    assert all(lt != '_' for lt in ltxts), ltxts
    assert sum('GRID_A_01' in lt and 'DETAIL_3_S_501' in lt for lt in ltxts) == 3, ltxts
    assert sum('A_101' in lt and 'TARGET_X' in lt for lt in ltxts) == 3, ltxts
    atxts = [a['text'] for a in ocr_runner._extract_clean_text_atoms(pg, text_dict=pdict)]
    assert all(at != '_' for at in atxts), atxts
    assert sum('GRID_A_01' in at and 'DETAIL_3_S_501' in at for at in atxts) == 3, atxts
    assert sum('TARGET_X' in at and 'A_101' in at for at in atxts) == 3, atxts
assert _ATTEMPTS == [] and 'fitz' not in sys.modules and 'pymupdf' not in sys.modules
print('OK_SNAKE')
"""
    proc = _run_blocked_py(code)
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert "OK_SNAKE" in proc.stdout


def test_explicit_backend_rejects_mismatched_existing_handles(tmp_path):
    """P1-1 regression: explicit backend rejects incompatible raw fitz.Document and PdfDocHandle."""
    import fitz
    import pytest

    pdf_path = str(tmp_path / "handle_iso.pdf")
    b = _STDLIB_WRITER.StdlibPdfBuilder()
    b.add_page(600, 800).insert_text((72, 100), "SHEET A-101 HANDLE TEST", fontsize=12)
    b.save(pdf_path)

    with fitz.open(pdf_path) as raw_doc:
        with pytest.raises(ValueError, match="apache"):
            ocr_runner.open_pdf(raw_doc, backend="apache")
        with pytest.raises(ValueError, match="apache"):
            ocr_runner.render_drawing_view(raw_doc, 1, profile="nano", backend="apache")
        with pytest.raises(ValueError, match="apache"):
            ocr_runner.tile_and_stitch_canvas(raw_doc, 0, (0.0, 0.0, 1.0, 1.0), "nano", None, backend="apache")
        with pytest.raises(ValueError, match="apache"):
            ocr_runner.diff_pdf_drawings(raw_doc, raw_doc, profile="nano", backend="apache")
        with pytest.raises(ValueError, match="apache"):
            ocr_runner.diff_pdf_drawings(raw_doc, pdf_path, profile="nano", backend="apache")
        wrapped_pym = ocr_runner.open_pdf(raw_doc, backend="pymupdf")
        assert wrapped_pym.backend_name == "pymupdf"
        with pytest.raises(ValueError, match="apache"):
            ocr_runner.open_pdf(wrapped_pym, backend="apache")

    with ocr_runner.open_pdf(pdf_path, backend="apache") as ap_doc:
        with pytest.raises(ValueError, match="pymupdf"):
            ocr_runner.open_pdf(ap_doc, backend="pymupdf")
        with pytest.raises(ValueError, match="pymupdf"):
            ocr_runner.diff_pdf_drawings(ap_doc, ap_doc, profile="nano", backend="pymupdf")


def test_colab_cu_cap_teardown_and_benchmark_guards(tmp_path, monkeypatch):
    """P1-2..P1-6 + P2 regression: CU pre-probe gate, unconditional teardown, manifest, baselines, path guard."""
    import importlib
    import types
    import pytest

    bench_dir = REPO_ROOT / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    colab_mod = importlib.import_module("colab_o1_vlm_benchmark")
    stage_mod = importlib.import_module("stage3b_drive_stage")
    open_aec = importlib.import_module("run_open_aec_benchmark")

    # P1-3: Exhausted CU skips BEFORE 72B probe; stratified slice enforces >=200 min
    calls = []
    monkeypatch.setattr(
        colab_mod,
        "run_vllm_continuous_batch",
        lambda mid, prompts, **kw: calls.append(len(prompts))
        or {"count": len(prompts), "elapsed_s": 120.0, "texts": [""] * len(prompts)},
    )
    prompts_500 = [{"image_path": f"/content/xocr_bench/p{i}.png"} for i in range(500)]
    r_exh = colab_mod.calibrate_cu_and_run_72b(prompts_500, [], spent_cu_so_far=22.0)
    assert r_exh["mode"] == "skipped_budget_exhausted" and r_exh["pages_evaluated"] == 0 and calls == []
    r_zero = colab_mod.calibrate_cu_and_run_72b(
        prompts_500, [], spent_cu_so_far=22.0, load_overhead_s=0.0, probe_overhead_s=0.0
    )
    assert r_zero["mode"] == "skipped_budget_exhausted" and calls == []
    r_low = colab_mod.calibrate_cu_and_run_72b(prompts_500, [], spent_cu_so_far=20.0, cu_per_hr=12.5)
    assert r_low["mode"] == "probe_only_below_min_stratified_200" and calls == [10]
    calls.clear()
    r_strat = colab_mod.calibrate_cu_and_run_72b(prompts_500, [], spent_cu_so_far=8.0, cu_per_hr=12.5)
    assert r_strat["mode"].startswith("stratified_") and 200 <= calls[1] <= 400

    # P1-2: Unconditional runtime.unassign() across write, copy, and os.sync OSError
    unassign_hits = []
    fake_rt = types.SimpleNamespace(unassign=lambda: unassign_hits.append(1))
    monkeypatch.setitem(sys.modules, "google", types.SimpleNamespace(colab=types.SimpleNamespace(runtime=fake_rt)))
    monkeypatch.setitem(sys.modules, "google.colab", types.SimpleNamespace(runtime=fake_rt))
    monkeypatch.setenv("AUTO_UNASSIGN", "1")
    monkeypatch.setattr(colab_mod, "CONTENT_BENCH_DIR", tmp_path / "c_bench")
    monkeypatch.setattr(colab_mod, "DRIVE_RECEIPT_DIR", tmp_path / "drv_parent" / "receipts")
    (tmp_path / "drv_parent").mkdir(parents=True, exist_ok=True)
    with monkeypatch.context() as m:
        m.setattr(Path, "write_text", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            colab_mod.sync_receipts_and_teardown({"status": "ok"})
    assert len(unassign_hits) == 1
    with monkeypatch.context() as m:
        m.setattr(colab_mod.shutil, "copy2", lambda *a, **kw: (_ for _ in ()).throw(OSError("fuse err")))
        with pytest.raises(OSError, match="fuse err"):
            colab_mod.sync_receipts_and_teardown({"status": "ok"})
    assert len(unassign_hits) == 2
    with monkeypatch.context() as m:
        m.setattr(colab_mod.os, "sync", lambda: (_ for _ in ()).throw(OSError("sync err")), raising=False)
        with pytest.raises(OSError, match="sync err"):
            colab_mod.sync_receipts_and_teardown({"status": "ok"})
    assert len(unassign_hits) == 3

    # P1-4: license_manifest records acquired gov PDF hashes + rejects invalid pins & unverified cache
    man_p = open_aec.write_license_manifest(
        tmp_path,
        {"syn_0": {"path": "a.pdf", "sha256": "a" * 64}},
        us_gov={"fhwa_flh_sample": {
            "ok": True, "sha256": "b" * 64, "bytes": 20480, "dest_path": "/ext/f.pdf",
            "content_type": "application/pdf", "pdf_magic_verified": True, "etag": '"v1"',
            "acquired_utc": "2026-12-30T00:00:00Z", "license_evidence": "17 U.S.C. 105",
        }},
        hf_pins={"scb10x/ThaiOCRBench": {"commit_sha": "main", "source_sha256": "bad"}},
    )
    man = json.loads(man_p.read_text(encoding="utf-8"))
    assert man["sources"]["us_gov_fhwa_flh_standard_drawings"]["acquisition_status"] == "verified_acquired"
    assert man["sources"]["us_gov_fhwa_flh_standard_drawings"]["source_sha256"] == "b" * 64
    assert "us_gov:fhwa_flh_sample" in man["artifacts"]
    assert man["sources"]["us_gov_usgs_topo_plans"]["acquisition_status"] == "unacquired_not_fetched"
    assert man["sources"]["us_gov_usgs_topo_plans"]["commercial_training_eligible"] is None
    assert man["sources"]["scb10x/ThaiOCRBench"]["acquisition_status"] == "unacquired_metadata_only"
    assert man["sources"]["scb10x/ThaiOCRBench"]["commercial_training_eligible"] is None
    assert man["sources"]["opendatalab/OmniDocBench"]["commercial_training_eligible"] is False

    orphan_pdf = tmp_path / "orphan.pdf"
    orphan_pdf.write_bytes(b"%PDF-1.4\n" + b"0" * 12000)
    with monkeypatch.context() as m:
        m.setattr(open_aec.urllib.request, "urlopen", lambda *a, **kw: (_ for _ in ()).throw(OSError("offline")))
        f_orphan = open_aec.fetch_public_domain_pdf("https://example.gov/x.pdf", orphan_pdf)
    assert f_orphan["ok"] is False and "unverified_cache" in f_orphan["reason"]

    # P1-5: Real isolated baseline subprocess executes supplied PDFs & propagates unavailable/failed accurately
    stub_pkg = tmp_path / "stub_site" / "docling"
    stub_pkg.mkdir(parents=True)
    (stub_pkg / "__init__.py").write_text("", encoding="utf-8")
    (stub_pkg / "document_converter.py").write_text(
        "class _Doc:\n    tables=[1]\n    def export_to_markdown(self): return 'MD_CONTENT'\n"
        "class _Res:\n    document=_Doc()\n"
        "class DocumentConverter:\n    def convert(self, p): return _Res()\n",
        encoding="utf-8",
    )
    pdf_b = str(tmp_path / "b_sample.pdf")
    b_sample = _STDLIB_WRITER.StdlibPdfBuilder()
    b_sample.add_page(400, 400)
    b_sample.save(pdf_b)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "stub_site"))
    b_ok = open_aec.run_external_baseline("docling", sys.executable, [pdf_b], tmp_path / "bw")
    assert b_ok["status"] == "ok" and b_ok["pdfs_evaluated"] == 1 and b_ok["pages_evaluated"] == 1
    with monkeypatch.context() as m:
        m.setattr(
            open_aec.subprocess, "run",
            lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(cmd="docling", timeout=1)),
        )
        b_to = open_aec.run_external_baseline("docling", sys.executable, [pdf_b], tmp_path / "bw")
    assert b_to["status"] == "failed" and "TimeoutExpired" in b_to["error"]
    b_unav = open_aec.run_external_baseline("marker", None, [pdf_b], tmp_path / "bw")
    assert b_unav["status"] == "unavailable"
    b_skip = open_aec.run_external_baseline("typhoon-3b-qat", None, [pdf_b], tmp_path / "bw", skip_gpu=True)
    assert b_skip["status"] == "skipped"
    seen_profs = []
    with monkeypatch.context() as m:
        import importlib.machinery

        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            empty_cache=lambda: None,
            device_count=lambda: 1,
            get_device_properties=lambda _i: types.SimpleNamespace(total_memory=16 * 1024 ** 3),
        )
        m.setitem(
            sys.modules,
            "torch",
            types.SimpleNamespace(
                __spec__=importlib.machinery.ModuleSpec("torch", None),
                cuda=fake_cuda,
            ),
        )
        m.setattr(
            open_aec.ocr_runner, "run_vlm_engine",
            lambda tp, od, image_paths=None, vlm_backend="auto", profile="auto": (
                seen_profs.append(profile)
                or {"vlm_executed": True, "engine": f"typhoon_{vlm_backend}",
                    "vlm_texts": {p: "VLM_TEXT" for p in (image_paths or [])}}
            ),
        )
        b_gpu_ok = open_aec.run_external_baseline("typhoon-3b-qat", None, [pdf_b], tmp_path / "bw_gpu")
        assert b_gpu_ok["status"] == "ok", b_gpu_ok
        assert seen_profs == ["workstation"] and b_gpu_ok["pages_evaluated"] == 1
        m.setattr(
            open_aec.ocr_runner, "run_vlm_engine",
            lambda *a, **kw: {"vlm_executed": False, "engine": "local_fallback", "vlm_texts": {}, "reason": "oom"},
        )
        b_gpu_fb = open_aec.run_external_baseline("typhoon-3b-qat", None, [pdf_b], tmp_path / "bw_fb")
        assert b_gpu_fb["status"] == "failed" and "oom" in b_gpu_fb["error"]

    # P1-6 & P2: Canonical external-dir validator rejects inside-repo dirs; backoff handles HTTP 520
    with pytest.raises(RuntimeError, match="outside"):
        stage_mod.assert_outside_repo(REPO_ROOT / "benchmarks" / "bad_out", REPO_ROOT, label="test_out")
    with pytest.raises(RuntimeError, match="outside"):
        stage_mod.pack_stage_archives(REPO_ROOT, None, REPO_ROOT / "bad_stage")
    attempts = []
    monkeypatch.setattr(stage_mod.time, "sleep", lambda _d: None)
    monkeypatch.setattr(
        stage_mod.subprocess,
        "run",
        lambda *a, **kw: attempts.append(1) or types.SimpleNamespace(
            returncode=0 if len(attempts) == 2 else 1, stdout="", stderr="HTTP 520 Origin Error"
        ),
    )
    assert stage_mod.run_gdrive_with_backoff(["gdrive", "x"], "acct@example.com", dry_run=False)["attempt"] == 1
