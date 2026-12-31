"""Pure-stdlib (zlib + Pillow) PDF-1.4 fixture writer with zero fitz imports."""

import io
import math
import os
import sys
import zlib
from typing import Any, Sequence, Union

sys.dont_write_bytecode = True


def _pdf_escape(text: str) -> bytes:
    """Escape a string into a PDF literal string byte sequence."""
    out = bytearray(b"(")
    raw = str(text or "").encode("latin-1", errors="replace")
    for b in raw:
        if b in (0x28, 0x29, 0x5C):
            out.append(0x5C)
            out.append(b)
        elif b < 0x20 or b > 0x7E:
            out.extend(f"\\{b:03o}".encode("ascii"))
        else:
            out.append(b)
    out.append(0x29)
    return bytes(out)


def _norm_rgb(color: Sequence[float]) -> tuple[float, float, float]:
    vals = [float(c) for c in color[:3]]
    if any(v > 1.0 for v in vals):
        vals = [v / 255.0 for v in vals]
    return (
        max(0.0, min(1.0, vals[0])),
        max(0.0, min(1.0, vals[1])),
        max(0.0, min(1.0, vals[2])),
    )


class StdlibPdfPage:
    """Single page stream builder in top-left +Y-down coordinates."""

    def __init__(self, builder: "StdlibPdfBuilder", width: float, height: float):
        self._builder = builder
        self.width = float(width)
        self.height = float(height)
        self._ops: list[bytes] = []
        self._xobjects: dict[str, int] = {}

    def _pdf_xy(self, pt: Sequence[float]) -> tuple[float, float]:
        return (float(pt[0]), self.height - float(pt[1]))

    def insert_text(
        self,
        xy: Sequence[float],
        text: str,
        fontsize: float = 10.0,
        rotate: float = 0.0,
        color: Sequence[float] = (0.0, 0.0, 0.0),
        faux_bold: bool = False,
    ) -> None:
        offsets = [(0.0, 0.0), (0.8, 0.3)] if faux_bold else [(0.0, 0.0)]
        r, g, b = _norm_rgb(color)
        rad = math.radians(float(rotate))
        ca = math.cos(rad)
        sa = math.sin(rad)
        esc = _pdf_escape(text)
        for dx, dy in offsets:
            px, py = self._pdf_xy((float(xy[0]) + dx, float(xy[1]) + dy))
            chunk = (
                f"q BT /F1 {float(fontsize):.3f} Tf {r:.3f} {g:.3f} {b:.3f} rg "
                f"{ca:.6f} {sa:.6f} {-sa:.6f} {ca:.6f} {px:.3f} {py:.3f} Tm "
            ).encode("ascii") + esc + b" Tj ET Q\n"
            self._ops.append(chunk)

    def draw_line(
        self,
        p1: Sequence[float],
        p2: Sequence[float],
        width: float = 1.0,
        color: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        x1, y1 = self._pdf_xy(p1)
        x2, y2 = self._pdf_xy(p2)
        r, g, b = _norm_rgb(color)
        self._ops.append(
            f"q {float(width):.3f} w {r:.3f} {g:.3f} {b:.3f} RG "
            f"{x1:.3f} {y1:.3f} m {x2:.3f} {y2:.3f} l S Q\n".encode("ascii")
        )

    def draw_rect(
        self,
        rect: Any,
        width: float = 1.0,
        color: Union[Sequence[float], None] = (0.0, 0.0, 0.0),
        fill: Union[Sequence[float], None] = None,
    ) -> None:
        if hasattr(rect, "x0"):
            vals = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
        else:
            vals = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
        x0, x1 = min(vals[0], vals[2]), max(vals[0], vals[2])
        y0, y1 = min(vals[1], vals[3]), max(vals[1], vals[3])
        rw = max(0.0, x1 - x0)
        rh = max(0.0, y1 - y0)
        px = x0
        py = self.height - y1

        parts = [f"q {float(width):.3f} w"]
        if color is not None:
            sr, sg, sb = _norm_rgb(color)
            parts.append(f"{sr:.3f} {sg:.3f} {sb:.3f} RG")
        if fill is not None:
            fr, fg, fb = _norm_rgb(fill)
            parts.append(f"{fr:.3f} {fg:.3f} {fb:.3f} rg")

        if color is not None and fill is not None:
            paint_op = "B"
        elif fill is not None:
            paint_op = "f"
        else:
            paint_op = "S"

        parts.append(f"{px:.3f} {py:.3f} {rw:.3f} {rh:.3f} re {paint_op} Q\n")
        self._ops.append(" ".join(parts).encode("ascii"))

    def draw_polyline(
        self,
        pts: Sequence[Sequence[float]],
        width: float = 0.8,
        color: Sequence[float] = (0.0, 0.0, 0.0),
        close: bool = False,
    ) -> None:
        if len(pts) < 2:
            return
        r, g, b = _norm_rgb(color)
        x0, y0 = self._pdf_xy(pts[0])
        cmds = [
            f"q {float(width):.3f} w {r:.3f} {g:.3f} {b:.3f} RG {x0:.3f} {y0:.3f} m"
        ]
        for pt in pts[1:]:
            px, py = self._pdf_xy(pt)
            cmds.append(f"{px:.3f} {py:.3f} l")
        if close:
            cmds.append("h")
        cmds.append("S Q\n")
        self._ops.append(" ".join(cmds).encode("ascii"))

    def draw_bezier(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        p2: Sequence[float],
        p3: Sequence[float],
        width: float = 0.8,
        color: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> None:
        x0, y0 = self._pdf_xy(p0)
        x1, y1 = self._pdf_xy(p1)
        x2, y2 = self._pdf_xy(p2)
        x3, y3 = self._pdf_xy(p3)
        r, g, b = _norm_rgb(color)
        self._ops.append(
            f"q {float(width):.3f} w {r:.3f} {g:.3f} {b:.3f} RG "
            f"{x0:.3f} {y0:.3f} m "
            f"{x1:.3f} {y1:.3f} {x2:.3f} {y2:.3f} {x3:.3f} {y3:.3f} c S Q\n".encode(
                "ascii"
            )
        )

    def draw_circle(
        self,
        center: Sequence[float],
        radius: float,
        width: float = 0.8,
        color: Union[Sequence[float], None] = (0.0, 0.0, 0.0),
        fill: Union[Sequence[float], None] = None,
    ) -> None:
        cx, cy = self._pdf_xy(center)
        rad = float(radius)
        k = 0.55228475 * rad
        parts = [f"q {float(width):.3f} w"]
        if color is not None:
            sr, sg, sb = _norm_rgb(color)
            parts.append(f"{sr:.3f} {sg:.3f} {sb:.3f} RG")
        if fill is not None:
            fr, fg, fb = _norm_rgb(fill)
            parts.append(f"{fr:.3f} {fg:.3f} {fb:.3f} rg")
        paint_op = "B" if (color is not None and fill is not None) else ("f" if fill is not None else "S")
        segs = (
            f"{cx + rad:.3f} {cy:.3f} m "
            f"{cx + rad:.3f} {cy + k:.3f} {cx + k:.3f} {cy + rad:.3f} {cx:.3f} {cy + rad:.3f} c "
            f"{cx - k:.3f} {cy + rad:.3f} {cx - rad:.3f} {cy + k:.3f} {cx - rad:.3f} {cy:.3f} c "
            f"{cx - rad:.3f} {cy - k:.3f} {cx - k:.3f} {cy - rad:.3f} {cx:.3f} {cy - rad:.3f} c "
            f"{cx + k:.3f} {cy - rad:.3f} {cx + rad:.3f} {cy - k:.3f} {cx + rad:.3f} {cy:.3f} c "
            f"h {paint_op} Q\n"
        )
        parts.append(segs)
        self._ops.append(" ".join(parts).encode("ascii"))

    def insert_image(self, rect: Any, png_bytes_or_path: Union[bytes, str, os.PathLike]) -> None:
        from PIL import Image

        if hasattr(rect, "x0"):
            vals = (float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1))
        else:
            vals = (float(rect[0]), float(rect[1]), float(rect[2]), float(rect[3]))
        x0, x1 = min(vals[0], vals[2]), max(vals[0], vals[2])
        y0, y1 = min(vals[1], vals[3]), max(vals[1], vals[3])
        rw = max(1.0, x1 - x0)
        rh = max(1.0, y1 - y0)
        py = self.height - y1

        if isinstance(png_bytes_or_path, (bytes, bytearray)):
            pil_im = Image.open(io.BytesIO(bytes(png_bytes_or_path)))
        else:
            pil_im = Image.open(str(png_bytes_or_path))
        with pil_im:
            rgb_im = pil_im.convert("RGB")
            iw, ih = rgb_im.size
            raw_rgb = rgb_im.tobytes()

        obj_id, img_name = self._builder._register_image(iw, ih, raw_rgb)
        self._xobjects[img_name] = obj_id
        self._ops.append(
            f"q {rw:.3f} 0 0 {rh:.3f} {x0:.3f} {py:.3f} cm /{img_name} Do Q\n".encode(
                "ascii"
            )
        )


class StdlibPdfBuilder:
    """Minimal pure-stdlib PDF-1.4 builder with zlib FlateDecode streams."""

    def __init__(self) -> None:
        self._pages: list[StdlibPdfPage] = []
        self._images: list[tuple[int, str, int, int, bytes]] = []
        self._next_img_idx = 1

    def add_page(self, width: float = 595.0, height: float = 842.0) -> StdlibPdfPage:
        pg = StdlibPdfPage(self, width, height)
        self._pages.append(pg)
        return pg

    def _register_image(self, width: int, height: int, raw_rgb: bytes) -> tuple[int, str]:
        name = f"Im{self._next_img_idx}"
        self._next_img_idx += 1
        comp = zlib.compress(raw_rgb, level=6)
        placeholder_id = len(self._images)
        self._images.append((placeholder_id, name, int(width), int(height), comp))
        return placeholder_id, name

    def to_bytes(self) -> bytes:
        objects: list[bytes] = []

        def _alloc(body: bytes) -> int:
            objects.append(body)
            return len(objects)

        catalog_id = _alloc(b"")
        pages_id = _alloc(b"")
        font_id = _alloc(
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
            b"/Encoding /WinAnsiEncoding >>"
        )

        img_obj_ids: dict[int, int] = {}
        for idx, _, iw, ih, comp in self._images:
            hdr = (
                f"<< /Type /XObject /Subtype /Image /Width {iw} /Height {ih} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
                f"/Length {len(comp)} >>\nstream\n"
            ).encode("ascii")
            img_obj_ids[idx] = _alloc(hdr + comp + b"\nendstream")

        page_ids: list[int] = []
        for pg in self._pages:
            stream_raw = b"".join(pg._ops)
            stream_comp = zlib.compress(stream_raw, level=6)
            content_id = _alloc(
                f"<< /Length {len(stream_comp)} /Filter /FlateDecode >>\nstream\n".encode(
                    "ascii"
                )
                + stream_comp
                + b"\nendstream"
            )
            xobj_res = ""
            if pg._xobjects:
                entries = " ".join(
                    f"/{name} {img_obj_ids[img_idx]} 0 R"
                    for name, img_idx in pg._xobjects.items()
                )
                xobj_res = f" /XObject << {entries} >>"
            page_dict = (
                f"<< /Type /Page /Parent {pages_id} 0 R "
                f"/MediaBox [0 0 {pg.width:.3f} {pg.height:.3f}] "
                f"/Resources << /Font << /F1 {font_id} 0 R >>{xobj_res} >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
            page_ids.append(_alloc(page_dict))

        kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects[pages_id - 1] = (
            f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>"
        ).encode("ascii")
        objects[catalog_id - 1] = (
            f"<< /Type /Catalog /Pages {pages_id} 0 R >>"
        ).encode("ascii")

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for obj_num, body in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
            out.extend(body)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
                f"startxref\n{xref_pos}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(out)

    def save(self, path: str) -> str:
        out_path = os.path.abspath(str(path))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "wb") as fh:
            fh.write(self.to_bytes())
        return out_path


def build_self_test_pdf(out_pdf: str, rast_p3_path: str, rast_p4_path: str) -> str:
    """Build the 4-regime synthetic PDF suite for run_self_test() without fitz."""
    pdf = StdlibPdfBuilder()

    # Page 1: DIGITAL_TEXT_TABLE + 3-rule booktabs table
    p1 = pdf.add_page(width=595, height=842)
    p1.insert_text((72, 60), "Engineering Design Specification Report", fontsize=12)
    for y in range(90, 260, 22):
        p1.insert_text(
            (72, y),
            "Detailed structural foundation specification and concrete mix ratios.",
            fontsize=10,
        )
    p1.insert_text((72, 290), "Table 1: Concrete Design Parameters", fontsize=10)
    for y in (305, 325, 385):
        p1.draw_line((72, y), (480, y), width=1.0)
    for y, c1, c2, c3 in [
        (320, "Grade", "f'c (MPa)", "Slump (mm)"),
        (342, "C30/37", "30", "100"),
        (362, "C40/50", "40", "125"),
        (380, "C50/60", "50", "150"),
    ]:
        p1.insert_text((80, y), c1, fontsize=10)
        p1.insert_text((240, y), c2, fontsize=10)
        p1.insert_text((390, y), c3, fontsize=10)

    # Page 2: VECTOR_CAD_DRAWING
    p2 = pdf.add_page(width=1728, height=2592)
    for i in range(180):
        x = 120 + (i % 15) * 95
        y = 140 + (i // 15) * 180
        p2.draw_rect((x, y, x + 70, y + 70), width=1.0)
        p2.draw_line((100, y), (1600, y), width=0.5)
    for gx, lbl in [(200, "A"), (600, "B"), (1000, "C"), (1400, "D")]:
        p2.insert_text((gx, 80), f"GRID {lbl}", fontsize=14)
    for gy, lbl in [(300, "1"), (900, "2"), (1500, "3"), (2100, "4")]:
        p2.insert_text((60, gy), f"AX-{lbl}", fontsize=14)
    p2.insert_text((1350, 2420), "SHEET M-101 SCALE 1:100 REV 02", fontsize=14)

    # Page 3: RASTER_DRAWING_OR_MAP
    p3 = pdf.add_page(width=1190, height=842)
    p3.insert_image((0, 0, 1190, 842), rast_p3_path)

    # Page 4: HYBRID_COMPOSITE_DRAWING
    p4 = pdf.add_page(width=2384, height=1684)
    p4.insert_image((0, 0, 1680, 1684), rast_p4_path)
    sidebar_rows = [
        (1220, ["Category", "Area", "Share"]),
        (1265, ["Green Park", "255", "43.97%"]),
        (1310, ["Waste Plant", "179", "30.86%"]),
        (1355, ["Operations", "95", "16.38%"]),
        (1400, ["Buffer Zone", "51", "8.79%"]),
        (1445, ["Total", "580", "100%"]),
    ]
    for y, cols in sidebar_rows:
        p4.insert_text((1700, y), cols[0], fontsize=18)
        p4.insert_text((2040, y), cols[1], fontsize=18)
        p4.insert_text((2200, y), cols[2], fontsize=18)

    return pdf.save(out_pdf)
