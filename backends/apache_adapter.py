"""Commercial-clean Apache-2.0 PDFium adapter (zero fitz/pymupdf imports)."""

import ctypes
import math
import sys
import threading
import unicodedata
from typing import Any, Sequence, Union

sys.dont_write_bytecode = True

from .types import PixmapData, Point, Rect  # noqa: E402

_PDFIUM_LOCK = threading.Lock()
_IDENTITY_CTM = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_MAX_FORM_DEPTH = 8


def _is_combining_char(ch: str) -> bool:
    """Return True for combining marks (including Thai vowels/tones/PUA marks)."""
    code = ord(ch)
    if 0x0E31 <= code <= 0x0E3A or 0x0E47 <= code <= 0x0E4E:
        return code != 0x0E32 and code != 0x0E33
    if 0xF701 <= code <= 0xF71A:
        return code != 0xF70F
    return unicodedata.category(ch) in ("Mn", "Mc", "Me")


def _compose_ctm(
    outer: tuple[float, float, float, float, float, float],
    inner: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    """Compose two PDF affine matrices such that p' = outer(inner(p))."""
    ao, bo, co, do, eo, fo = outer
    ai, bi, ci, di, ei, fi = inner
    return (
        ao * ai + co * bi,
        bo * ai + do * bi,
        ao * ci + co * di,
        bo * ci + do * di,
        ao * ei + co * fi + eo,
        bo * ei + do * fi + fo,
    )


def _apply_ctm(
    ctm: tuple[float, float, float, float, float, float], x: float, y: float
) -> tuple[float, float]:
    """Transform PDF-space point (x, y) by affine matrix (a, b, c, d, e, f)."""
    a, b, c, d, e, f = ctm
    return (a * x + c * y + e, b * x + d * y + f)


def _dir_bucket_key(ux: float, uy: float) -> str:
    """Quantize display direction unit vector into stable orientation buckets."""
    if ux >= 0.92:
        return "H"
    if uy <= -0.92:
        return "V90"
    if uy >= 0.92:
        return "V270"
    ang = int(round(math.degrees(math.atan2(uy, ux)) / 15.0) * 15) % 360
    return f"A{ang}"


def _clip_bounds(clip: Union[Rect, Sequence[float], None]) -> Union[tuple[float, float, float, float], None]:
    """Normalize clip Rect/tuple into ordered (x0, y0, x1, y1)."""
    if clip is None:
        return None
    if hasattr(clip, "x0") and hasattr(clip, "y0") and hasattr(clip, "x1") and hasattr(clip, "y1"):
        vals = (float(clip.x0), float(clip.y0), float(clip.x1), float(clip.y1))
    else:
        seq = list(clip)
        if len(seq) != 4:
            raise ValueError(f"clip expects 4 coordinates, got {len(seq)}")
        vals = (float(seq[0]), float(seq[1]), float(seq[2]), float(seq[3]))
    return (min(vals[0], vals[2]), min(vals[1], vals[3]), max(vals[0], vals[2]), max(vals[1], vals[3]))


class ApacheTextPage:
    """Retained PDFium textpage wrapper with single-pass span extraction cache."""

    def __init__(self, page_handle: "ApachePageHandle", raw_tp: Any):
        self._page_handle = page_handle
        self._raw_tp = raw_tp
        self._cached_spans: Union[list[dict], None] = None
        self._cached_dict: Union[dict, None] = None

    @property
    def raw(self) -> Any:
        return self._raw_tp

    def close(self) -> None:
        if self._raw_tp is not None:
            import pypdfium2.raw as raw

            tp = self._raw_tp
            self._raw_tp = None
            with _PDFIUM_LOCK:
                try:
                    raw.FPDFText_ClosePage(tp)
                except Exception:  # nosec B110
                    pass

    def __del__(self) -> None:
        self.close()


class ApachePageHandle:
    """Wrapper around pypdfium2.PdfPage conforming to PdfPageHandle."""

    def __init__(
        self,
        doc_handle: "ApacheDocHandle",
        pdf_page: Any,
        page_index: int,
        renderer_version: str,
    ):
        import pypdfium2.raw as raw

        self._doc_handle = doc_handle
        self._pdf_page = pdf_page
        self.backend_name = "apache"
        self.renderer_version = renderer_version
        self.number = int(page_index)
        self.supports_native_tables = False

        with _PDFIUM_LOCK:
            raw_page = pdf_page.raw
            disp_w = max(1.0, float(raw.FPDF_GetPageWidthF(raw_page)))
            disp_h = max(1.0, float(raw.FPDF_GetPageHeightF(raw_page)))
            rot = int(raw.FPDFPage_GetRotation(raw_page)) % 4

            c_l, c_b, c_r, c_t = ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(0.0)
            has_crop = bool(
                raw.FPDFPage_GetCropBox(
                    raw_page, ctypes.byref(c_l), ctypes.byref(c_b), ctypes.byref(c_r), ctypes.byref(c_t)
                )
            )
            if not has_crop:
                has_media = bool(
                    raw.FPDFPage_GetMediaBox(
                        raw_page, ctypes.byref(c_l), ctypes.byref(c_b), ctypes.byref(c_r), ctypes.byref(c_t)
                    )
                )
                if not has_media:
                    c_l.value = c_b.value = 0.0
                    c_r.value, c_t.value = (disp_h, disp_w) if rot in (1, 3) else (disp_w, disp_h)

        cx0 = min(float(c_l.value), float(c_r.value))
        cx1 = max(float(c_l.value), float(c_r.value))
        cy0 = min(float(c_b.value), float(c_t.value))
        cy1 = max(float(c_b.value), float(c_t.value))
        self._cx0 = cx0
        self._cy0 = cy0
        self._cw = max(1.0, cx1 - cx0)
        self._ch = max(1.0, cy1 - cy0)
        self._rot = rot
        self._disp_w = disp_w
        self._disp_h = disp_h
        self._rect = Rect(0.0, 0.0, disp_w, disp_h)

    @property
    def rect(self) -> Rect:
        return self._rect

    def _pdf_pt_to_display(self, x_pdf: float, y_pdf: float) -> tuple[float, float]:
        """Map PDF user-space point to top-left +Y-down display space."""
        u = float(x_pdf) - self._cx0
        v = float(y_pdf) - self._cy0
        if self._rot == 0:
            return (u, self._ch - v)
        if self._rot == 1:
            return (v, u)
        if self._rot == 2:
            return (self._cw - u, v)
        return (self._ch - v, self._cw - u)

    def _pdf_box_to_display(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> tuple[float, float, float, float]:
        """Transform PDF user-space axis-aligned box into display bbox."""
        pts = (
            self._pdf_pt_to_display(x0, y0),
            self._pdf_pt_to_display(x1, y0),
            self._pdf_pt_to_display(x1, y1),
            self._pdf_pt_to_display(x0, y1),
        )
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def _pdf_dir_to_display(self, ma: float, mb: float) -> tuple[float, float]:
        """Map PDF text-matrix baseline vector (a, b) into display unit vector."""
        if self._rot == 0:
            dx, dy = ma, -mb
        elif self._rot == 1:
            dx, dy = mb, ma
        elif self._rot == 2:
            dx, dy = -ma, mb
        else:
            dx, dy = -mb, -ma
        norm = math.hypot(dx, dy)
        if norm <= 1e-6:
            return (1.0, 0.0)
        return (dx / norm, dy / norm)

    def get_textpage(self, flags: int = 0) -> ApacheTextPage:
        del flags
        import pypdfium2.raw as raw

        with _PDFIUM_LOCK:
            tp_raw = raw.FPDFText_LoadPage(self._pdf_page.raw)
        return ApacheTextPage(self, tp_raw)

    def _extract_spans(self, tp_wrap: ApacheTextPage) -> list[dict]:
        """Extract micro-shifted spans preserving faux-bold and rotation granularity."""
        if tp_wrap._cached_spans is not None:
            return tp_wrap._cached_spans

        import pypdfium2.raw as raw

        tp = tp_wrap.raw
        spans: list[dict] = []

        with _PDFIUM_LOCK:
            n_chars = int(raw.FPDFText_CountChars(tp)) if tp else 0
            c_l, c_r = ctypes.c_double(0.0), ctypes.c_double(0.0)
            c_b, c_t = ctypes.c_double(0.0), ctypes.c_double(0.0)
            loose_rect = raw.FS_RECTF()
            mat = raw.FS_MATRIX()

            cur_chars: list[str] = []
            cur_x0 = cur_y0 = cur_x1 = cur_y1 = 0.0
            cur_ly0 = cur_ly1 = 0.0
            cur_fsz = 10.0
            cur_dir = (1.0, 0.0)
            cur_bucket = "H"
            cur_origin = (0.0, 0.0)
            cur_tobj = 0
            cur_n_c = cur_t_end = cur_char_w = 0.0

            def _flush() -> None:
                nonlocal cur_chars
                if not cur_chars:
                    return
                txt = "".join(cur_chars)
                cur_chars = []
                spans.append(
                    {
                        "text": txt,
                        "size": round(cur_fsz, 3),
                        "bbox": (round(cur_x0, 3), round(cur_y0, 3), round(cur_x1, 3), round(cur_y1, 3)),
                        "origin": (round(cur_origin[0], 3), round(cur_origin[1], 3)),
                        "dir": (round(cur_dir[0], 6), round(cur_dir[1], 6)),
                        "bucket": cur_bucket,
                        "_n_c": cur_n_c,
                        "_ly0": cur_ly0,
                        "_ly1": cur_ly1,
                    }
                )

            for idx in range(n_chars):
                ucode = int(raw.FPDFText_GetUnicode(tp, idx))
                if ucode <= 0:
                    continue
                ch = chr(ucode)
                if ch in ("\r", "\n"):
                    _flush()
                    continue

                ok_box = bool(
                    raw.FPDFText_GetCharBox(
                        tp, idx, ctypes.byref(c_l), ctypes.byref(c_r), ctypes.byref(c_b), ctypes.byref(c_t)
                    )
                )
                ok_loose = bool(raw.FPDFText_GetLooseCharBox(tp, idx, ctypes.byref(loose_rect)))
                lxl = lxr = lyb = lyt = 0.0
                if ok_loose:
                    lxl = min(float(loose_rect.left), float(loose_rect.right))
                    lxr = max(float(loose_rect.left), float(loose_rect.right))
                    lyb = min(float(loose_rect.bottom), float(loose_rect.top))
                    lyt = max(float(loose_rect.bottom), float(loose_rect.top))
                xl, xr, yb, yt = float(c_l.value), float(c_r.value), float(c_b.value), float(c_t.value)
                if (not ok_box) or (xr <= xl) or (yt <= yb):
                    if ok_loose:
                        xl, xr, yb, yt = lxl, lxr, lyb, lyt

                fsz = float(raw.FPDFText_GetFontSize(tp, idx))
                if not math.isfinite(fsz) or fsz <= 0.0:
                    fsz = 10.0

                has_mat = bool(raw.FPDFText_GetMatrix(tp, idx, ctypes.byref(mat)))
                if has_mat:
                    ux, uy = self._pdf_dir_to_display(float(mat.a), float(mat.b))
                    ox, oy = self._pdf_pt_to_display(float(mat.e), float(mat.f))
                else:
                    ux, uy = (1.0, 0.0)
                    ox, oy = self._pdf_pt_to_display(xl, yb)

                dx0, dy0, dx1, dy1 = self._pdf_box_to_display(xl, yb, xr, yt)
                if ok_loose and lxr > lxl and lyt > lyb:
                    ldx0, ldy0, ldx1, ldy1 = self._pdf_box_to_display(lxl, lyb, lxr, lyt)
                    lcx, lcy = 0.5 * (ldx0 + ldx1), 0.5 * (ldy0 + ldy1)
                else:
                    ldy0, ldy1 = dy0, dy1
                    lcx, lcy = (ox, oy) if has_mat else (0.5 * (dx0 + dx1), 0.5 * (dy0 + dy1))

                tobj = raw.FPDFText_GetTextObject(tp, idx)
                tobj_ptr = int(ctypes.cast(tobj, ctypes.c_void_p).value or 0) if tobj else 0

                bkey = _dir_bucket_key(ux, uy)
                cx = 0.5 * (dx0 + dx1)
                cy = 0.5 * (dy0 + dy1)
                t_c = cx * ux + cy * uy
                n_c = -lcx * uy + lcy * ux
                raw_half_t = 0.5 * ((dx1 - dx0) * abs(ux) + (dy1 - dy0) * abs(uy))
                half_t = max(0.12 * fsz, raw_half_t - abs(ux * uy) * 0.72 * fsz)
                t_start = t_c - half_t
                t_end = t_c + half_t

                is_comb = _is_combining_char(ch)
                should_split = False
                if not cur_chars:
                    should_split = True
                elif not is_comb:
                    if bkey != cur_bucket or abs(fsz - cur_fsz) > 0.5:
                        should_split = True
                    elif abs(n_c - cur_n_c) > 0.45 * max(fsz, cur_fsz):
                        should_split = True
                    elif t_start < cur_t_end - 0.35 * max(fsz, cur_fsz):
                        should_split = True
                    elif t_start - cur_t_end > 0.45 * max(fsz, cur_fsz):
                        should_split = True
                    elif tobj_ptr and cur_tobj and tobj_ptr != cur_tobj:
                        ov_tol = min(0.05 * max(fsz, cur_fsz), 0.15 * max(0.5, cur_char_w))
                        if t_start < cur_t_end - ov_tol:
                            should_split = True

                if should_split:
                    _flush()
                    cur_chars = [ch]
                    cur_x0, cur_y0, cur_x1, cur_y1 = dx0, dy0, dx1, dy1
                    cur_ly0, cur_ly1 = ldy0, ldy1
                    cur_fsz = fsz
                    cur_dir = (ux, uy)
                    cur_bucket = bkey
                    cur_origin = (ox, oy)
                    cur_tobj = tobj_ptr
                    cur_n_c = n_c
                    cur_t_end = t_end
                    cur_char_w = 2.0 * half_t
                else:
                    cur_chars.append(ch)
                    cur_x0 = min(cur_x0, dx0)
                    cur_y0 = min(cur_y0, dy0)
                    cur_x1 = max(cur_x1, dx1)
                    cur_y1 = max(cur_y1, dy1)
                    cur_ly0 = min(cur_ly0, ldy0)
                    cur_ly1 = max(cur_ly1, ldy1)
                    if not is_comb:
                        cur_t_end = max(cur_t_end, t_end)
                        cur_char_w = 2.0 * half_t
                        if not ch.isspace():
                            cur_n_c = 0.5 * (cur_n_c + n_c)

            _flush()

        tp_wrap._cached_spans = spans
        return spans

    def _build_text_dict(self, tp_wrap: ApacheTextPage) -> dict:
        """Assemble PyMuPDF-compatible text-only dict from extracted spans."""
        if tp_wrap._cached_dict is not None:
            return tp_wrap._cached_dict

        spans = self._extract_spans(tp_wrap)
        lines: list[dict] = []
        for sp in spans:
            ux, uy = sp["dir"]
            bkey = sp["bucket"]
            sx0, sy0, sx1, sy1 = sp["bbox"]
            n_c = float(sp.get("_n_c", -0.5 * (sx0 + sx1) * uy + 0.5 * (sy0 + sy1) * ux))
            fsz = float(sp["size"])

            sp_entry = {
                "text": sp["text"],
                "size": fsz,
                "bbox": sp["bbox"],
                "origin": sp["origin"],
            }

            placed = False
            if lines:
                prev_ln = lines[-1]
                if prev_ln["_bucket"] == bkey:
                    ref_f = max(6.0, fsz, prev_ln["_fsz"])
                    if abs(n_c - prev_ln["_n_c"]) <= 0.45 * ref_f:
                        prev_ln["spans"].append(sp_entry)
                        lb = prev_ln["bbox"]
                        prev_ln["bbox"] = (
                            min(lb[0], sx0),
                            min(lb[1], sy0),
                            max(lb[2], sx1),
                            max(lb[3], sy1),
                        )
                        prev_ln["_n_c"] = 0.5 * (prev_ln["_n_c"] + n_c)
                        prev_ln["_fsz"] = max(prev_ln["_fsz"], fsz)
                        placed = True

            if not placed:
                lines.append(
                    {
                        "dir": (round(ux, 4), round(uy, 4)),
                        "bbox": (sx0, sy0, sx1, sy1),
                        "spans": [sp_entry],
                        "_bucket": bkey,
                        "_n_c": n_c,
                        "_fsz": fsz,
                    }
                )

        blocks = []
        for ln in lines:
            clean_ln = {
                "dir": ln["dir"],
                "bbox": ln["bbox"],
                "spans": ln["spans"],
            }
            blocks.append(
                {
                    "type": 0,
                    "bbox": ln["bbox"],
                    "lines": [clean_ln],
                }
            )

        pdict = {
            "width": round(self._disp_w, 3),
            "height": round(self._disp_h, 3),
            "blocks": blocks,
        }
        tp_wrap._cached_dict = pdict
        return pdict

    def _spans_to_text(
        self,
        spans: list[dict],
        sort: bool = False,
        clip: Union[Rect, Sequence[float], None] = None,
    ) -> str:
        """Assemble clean reading-order text from extracted spans."""
        cb = _clip_bounds(clip)
        filtered = []
        for sp in spans:
            if not sp["text"]:
                continue
            sx0, sy0, sx1, sy1 = sp["bbox"]
            if cb is not None:
                scx = 0.5 * (sx0 + sx1)
                scy = 0.5 * (sy0 + sy1)
                if not (
                    (cb[0] - 1.0) <= scx <= (cb[2] + 1.0)
                    and (cb[1] - 1.0) <= scy <= (cb[3] + 1.0)
                ):
                    continue
            filtered.append(sp)

        if not filtered:
            return ""

        horiz = []
        other = []
        for sp in filtered:
            ux, _ = sp["dir"]
            sx0, sy0, sx1, sy1 = sp["bbox"]
            ly0 = float(sp.get("_ly0", sy0))
            ly1 = float(sp.get("_ly1", sy1))
            if ux >= 0.92:
                horiz.append([sx0, sy0, sx1, sy1, sp["text"], float(sp["size"]), ly0, ly1])
            else:
                if sp["text"].strip():
                    other.append((ly0, sx0, sp["text"].strip()))

        if sort:
            horiz.sort(key=lambda s: (round(s[6], 1), s[0]))

        line_groups: list[list[Any]] = []
        for item in horiz:
            if not item[4].strip():
                if line_groups:
                    last_sp = line_groups[-1][5][-1]
                    if not last_sp[4].endswith((" ", "\t")):
                        last_sp[4] = last_sp[4] + " "
                continue
            iyc = 0.5 * (item[6] + item[7])
            placed = False
            if line_groups:
                if sort:
                    for grp in reversed(line_groups[-4:]):
                        gyc = 0.5 * (grp[6] + grp[7])
                        fref = max(6.0, grp[4], item[5])
                        if abs(item[6] - grp[6]) <= 0.45 * fref or abs(iyc - gyc) <= 0.45 * fref:
                            grp[0] = min(grp[0], item[0])
                            grp[1] = min(grp[1], item[1])
                            grp[2] = max(grp[2], item[2])
                            grp[3] = max(grp[3], item[3])
                            grp[4] = max(grp[4], item[5])
                            grp[6] = min(grp[6], item[6])
                            grp[7] = max(grp[7], item[7])
                            grp[5].append(item)
                            placed = True
                            break
                else:
                    grp = line_groups[-1]
                    gyc = 0.5 * (grp[6] + grp[7])
                    fref = max(6.0, grp[4], item[5])
                    if abs(item[6] - grp[6]) <= 0.45 * fref or abs(iyc - gyc) <= 0.45 * fref:
                        grp[0] = min(grp[0], item[0])
                        grp[1] = min(grp[1], item[1])
                        grp[2] = max(grp[2], item[2])
                        grp[3] = max(grp[3], item[3])
                        grp[4] = max(grp[4], item[5])
                        grp[6] = min(grp[6], item[6])
                        grp[7] = max(grp[7], item[7])
                        grp[5].append(item)
                        placed = True
            if not placed:
                line_groups.append(
                    [item[0], item[1], item[2], item[3], item[5], [item], item[6], item[7]]
                )

        out_rows: list[tuple[float, float, str]] = []
        for grp in line_groups:
            row_spans = sorted(grp[5], key=lambda s: (s[0], s[1])) if sort else grp[5]
            parts = [row_spans[0][4]]
            prev_x1 = row_spans[0][2]
            prev_t = row_spans[0][4]
            for sp in row_spans[1:]:
                gap = sp[0] - prev_x1
                cur_t = sp[4]
                if (
                    gap > 1.5
                    and not prev_t.endswith((" ", "\t"))
                    and not cur_t.startswith((" ", "\t"))
                ):
                    parts.append(" ")
                parts.append(cur_t)
                prev_x1 = max(prev_x1, sp[2])
                prev_t = cur_t
            line_txt = "".join(parts).strip()
            if line_txt:
                out_rows.append((grp[1], grp[0], line_txt))

        out_rows.extend(other)
        if sort:
            out_rows.sort(key=lambda r: (round(r[0], 2), round(r[1], 2)))
        return "\n".join(r[2] for r in out_rows)

    def get_text(
        self,
        option: str = "text",
        textpage: Any = None,
        sort: bool = False,
        flags: int = 0,
        clip: Union[Rect, Sequence[float], None] = None,
    ) -> Union[str, dict, list]:
        del flags
        owns_tp = textpage is None
        tp_wrap = self.get_textpage() if owns_tp else textpage
        try:
            opt = str(option or "text").strip().lower()
            if opt == "dict":
                return self._build_text_dict(tp_wrap)
            if opt == "blocks":
                pdict = self._build_text_dict(tp_wrap)
                out = []
                for bi, blk in enumerate(pdict.get("blocks") or ()):
                    bx0, by0, bx1, by1 = blk["bbox"]
                    line_texts = []
                    for ln in blk.get("lines") or ():
                        line_texts.append("".join(sp["text"] for sp in ln.get("spans") or ()))
                    txt = "\n".join(line_texts).strip()
                    if txt:
                        out.append((bx0, by0, bx1, by1, txt, bi, 0))
                return out
            spans = self._extract_spans(tp_wrap)
            return self._spans_to_text(spans, sort=sort, clip=clip)
        finally:
            if owns_tp:
                tp_wrap.close()

    def _walk_objects(
        self,
        target_type: int,
        ctm: tuple[float, float, float, float, float, float] = _IDENTITY_CTM,
        depth: int = 0,
        container: Any = None,
    ) -> list[tuple[Any, tuple[float, float, float, float, float, float]]]:
        """Recursively traverse top-level or Form XObject children under _PDFIUM_LOCK."""
        import pypdfium2.raw as raw

        if depth > _MAX_FORM_DEPTH:
            return []

        results = []
        if depth == 0:
            n_obj = int(raw.FPDFPage_CountObjects(self._pdf_page.raw))
        else:
            n_obj = int(raw.FPDFFormObj_CountObjects(container))

        mat = raw.FS_MATRIX()
        for i in range(n_obj):
            obj = (
                raw.FPDFPage_GetObject(self._pdf_page.raw, i)
                if depth == 0
                else raw.FPDFFormObj_GetObject(container, i)
            )
            if not obj:
                continue
            otype = int(raw.FPDFPageObj_GetType(obj))
            if otype == target_type:
                results.append((obj, ctm))
            elif otype == raw.FPDF_PAGEOBJ_FORM and depth < _MAX_FORM_DEPTH:
                if raw.FPDFPageObj_GetMatrix(obj, ctypes.byref(mat)):
                    child_ctm = _compose_ctm(
                        ctm,
                        (
                            float(mat.a),
                            float(mat.b),
                            float(mat.c),
                            float(mat.d),
                            float(mat.e),
                            float(mat.f),
                        ),
                    )
                else:
                    child_ctm = ctm
                results.extend(
                    self._walk_objects(
                        target_type, ctm=child_ctm, depth=depth + 1, container=obj
                    )
                )
        return results

    def get_images(self, full: bool = False) -> list:
        del full
        import pypdfium2.raw as raw

        out = []
        w_ul = ctypes.c_ulong(0)
        h_ul = ctypes.c_ulong(0)
        with _PDFIUM_LOCK:
            img_objs = self._walk_objects(raw.FPDF_PAGEOBJ_IMAGE)
            for idx, (obj, _) in enumerate(img_objs):
                w_ul.value = 0
                h_ul.value = 0
                raw.FPDFImageObj_GetImagePixelSize(
                    obj, ctypes.byref(w_ul), ctypes.byref(h_ul)
                )
                out.append((idx, 0, int(w_ul.value), int(h_ul.value), 8))
        return out

    def get_image_info(self) -> list:
        import pypdfium2.raw as raw

        out = []
        w_ul, h_ul = ctypes.c_ulong(0), ctypes.c_ulong(0)
        b_l, b_b, b_r, b_t = ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(0.0), ctypes.c_float(0.0)
        with _PDFIUM_LOCK:
            img_objs = self._walk_objects(raw.FPDF_PAGEOBJ_IMAGE)
            for obj, form_ctm in img_objs:
                w_ul.value = h_ul.value = 0
                raw.FPDFImageObj_GetImagePixelSize(obj, ctypes.byref(w_ul), ctypes.byref(h_ul))
                ok_b = bool(
                    raw.FPDFPageObj_GetBounds(
                        obj, ctypes.byref(b_l), ctypes.byref(b_b), ctypes.byref(b_r), ctypes.byref(b_t)
                    )
                )
                if not ok_b:
                    continue
                lx0, ly0, lx1, ly1 = float(b_l.value), float(b_b.value), float(b_r.value), float(b_t.value)
                # FPDFPageObj_GetBounds already includes M_img; apply M_form_stack only.
                corners_pdf = (
                    _apply_ctm(form_ctm, lx0, ly0),
                    _apply_ctm(form_ctm, lx1, ly0),
                    _apply_ctm(form_ctm, lx1, ly1),
                    _apply_ctm(form_ctm, lx0, ly1),
                )
                disp_pts = [self._pdf_pt_to_display(px, py) for px, py in corners_pdf]
                xs, ys = [p[0] for p in disp_pts], [p[1] for p in disp_pts]
                out.append(
                    {
                        "bbox": (round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)),
                        "width": int(w_ul.value),
                        "height": int(h_ul.value),
                    }
                )
        return out

    def get_drawings(self) -> list:
        import pypdfium2.raw as raw

        drawings = []
        fillmode, stroke = ctypes.c_long(0), ctypes.c_long(0)
        mat = raw.FS_MATRIX()
        fx, fy = ctypes.c_float(0.0), ctypes.c_float(0.0)

        with _PDFIUM_LOCK:
            path_objs = self._walk_objects(raw.FPDF_PAGEOBJ_PATH)
            for obj, form_ctm in path_objs:
                fillmode.value = stroke.value = 0
                raw.FPDFPath_GetDrawMode(obj, ctypes.byref(fillmode), ctypes.byref(stroke))
                has_fill, has_stroke = fillmode.value != 0, stroke.value != 0
                if not has_fill and not has_stroke:
                    continue
                drw_type = "fs" if (has_fill and has_stroke) else ("f" if has_fill else "s")

                if raw.FPDFPageObj_GetMatrix(obj, ctypes.byref(mat)):
                    path_ctm = (
                        float(mat.a), float(mat.b), float(mat.c),
                        float(mat.d), float(mat.e), float(mat.f),
                    )
                else:
                    path_ctm = _IDENTITY_CTM
                full_ctm = _compose_ctm(form_ctm, path_ctm)

                n_seg = int(raw.FPDFPath_CountSegments(obj))
                items = []
                all_pts = []
                sub_start = None
                cur = None
                bez_buf: list[tuple[float, float]] = []

                for si in range(n_seg):
                    seg = raw.FPDFPath_GetPathSegment(obj, si)
                    if not seg:
                        continue
                    stype = int(raw.FPDFPathSegment_GetType(seg))
                    if not raw.FPDFPathSegment_GetPoint(
                        seg, ctypes.byref(fx), ctypes.byref(fy)
                    ):
                        continue
                    px, py = _apply_ctm(full_ctm, float(fx.value), float(fy.value))
                    pt = self._pdf_pt_to_display(px, py)
                    all_pts.append(pt)
                    is_close = int(raw.FPDFPathSegment_GetClose(seg)) == 1

                    if stype == raw.FPDF_SEGMENT_MOVETO:
                        bez_buf.clear()
                        sub_start = pt
                        cur = pt
                    elif stype == raw.FPDF_SEGMENT_LINETO:
                        bez_buf.clear()
                        if cur is not None:
                            items.append(
                                ("l", Point(cur[0], cur[1]), Point(pt[0], pt[1]))
                            )
                        cur = pt
                    elif stype == raw.FPDF_SEGMENT_BEZIERTO:
                        bez_buf.append(pt)
                        if len(bez_buf) == 3:
                            c1, c2, p3 = bez_buf
                            bez_buf.clear()
                            p0 = cur if cur is not None else c1
                            items.append(
                                (
                                    "c",
                                    Point(p0[0], p0[1]),
                                    Point(c1[0], c1[1]),
                                    Point(c2[0], c2[1]),
                                    Point(p3[0], p3[1]),
                                )
                            )
                            cur = p3

                    if is_close and sub_start is not None and cur is not None:
                        if math.hypot(cur[0] - sub_start[0], cur[1] - sub_start[1]) > 1e-3:
                            items.append(
                                (
                                    "l",
                                    Point(cur[0], cur[1]),
                                    Point(sub_start[0], sub_start[1]),
                                )
                            )
                        cur = sub_start

                if items and all_pts:
                    xs = [p[0] for p in all_pts]
                    ys = [p[1] for p in all_pts]
                    drawings.append(
                        {
                            "rect": Rect(min(xs), min(ys), max(xs), max(ys)),
                            "type": drw_type,
                            "items": items,
                        }
                    )
        return drawings

    def get_pixmap(
        self,
        dpi: int = 150,
        clip: Union[Rect, Sequence[float], None] = None,
        colorspace: Any = "RGB",
        alpha: bool = False,
    ) -> PixmapData:
        del alpha
        scale = float(dpi) / 72.0
        is_gray = False
        if isinstance(colorspace, str):
            is_gray = colorspace.strip().upper() in ("L", "GRAY", "GRAYSCALE")

        crop = (0.0, 0.0, 0.0, 0.0)
        cb = _clip_bounds(clip)
        if cb is not None:
            cx0 = max(0.0, min(self._disp_w, cb[0]))
            cy0 = max(0.0, min(self._disp_h, cb[1]))
            cx1 = max(cx0, min(self._disp_w, cb[2]))
            cy1 = max(cy0, min(self._disp_h, cb[3]))
            left_m = max(0.0, cx0)
            bottom_m = max(0.0, self._disp_h - cy1)
            right_m = max(0.0, self._disp_w - cx1)
            top_m = max(0.0, cy0)
            src_w = math.ceil(self._disp_w * scale)
            src_h = math.ceil(self._disp_h * scale)
            if (src_w - math.ceil(left_m * scale) - math.ceil(right_m * scale)) < 1:
                right_m = max(0.0, (src_w - 1) / scale - left_m - (1.0 / scale))
            if (src_h - math.ceil(bottom_m * scale) - math.ceil(top_m * scale)) < 1:
                top_m = max(0.0, (src_h - 1) / scale - bottom_m - (1.0 / scale))
            crop = (left_m, bottom_m, right_m, top_m)

        with _PDFIUM_LOCK:
            bitmap = self._pdf_page.render(
                scale=scale,
                crop=crop,
                grayscale=is_gray,
                rev_byteorder=not is_gray,
            )
            pil_im = bitmap.to_pil()
            target_mode = "L" if is_gray else "RGB"
            if pil_im.mode != target_mode:
                pil_im = pil_im.convert(target_mode)
            samples = pil_im.tobytes()
            w, h = pil_im.size
            try:
                bitmap.close()
            except Exception:  # nosec B110
                pass

        return PixmapData(width=int(w), height=int(h), samples=samples, mode=target_mode)

    def search_for(self, query: str) -> list:
        import pypdfium2.raw as raw

        q = str(query or "")
        if not q:
            return []

        tp_wrap = self.get_textpage()
        hits: list[Rect] = []
        try:
            u16 = (q + "\x00").encode("utf-16-le")
            arr = (ctypes.c_ushort * (len(u16) // 2)).from_buffer_copy(u16)
            c_l, c_r = ctypes.c_double(0.0), ctypes.c_double(0.0)
            c_b, c_t = ctypes.c_double(0.0), ctypes.c_double(0.0)
            with _PDFIUM_LOCK:
                tp = tp_wrap.raw
                sch = raw.FPDFText_FindStart(tp, arr, 0, 0) if tp else None
                if sch:
                    try:
                        while raw.FPDFText_FindNext(sch):
                            start = int(raw.FPDFText_GetSchResultIndex(sch))
                            cnt = int(raw.FPDFText_GetSchCount(sch))
                            if cnt <= 0:
                                continue
                            xs, ys = [], []
                            for ci in range(start, start + cnt):
                                if raw.FPDFText_GetCharBox(
                                    tp, ci, ctypes.byref(c_l), ctypes.byref(c_r), ctypes.byref(c_b), ctypes.byref(c_t)
                                ):
                                    dx0, dy0, dx1, dy1 = self._pdf_box_to_display(
                                        float(c_l.value),
                                        float(c_b.value),
                                        float(c_r.value),
                                        float(c_t.value),
                                    )
                                    xs.extend((dx0, dx1))
                                    ys.extend((dy0, dy1))
                            if xs and ys:
                                hits.append(Rect(min(xs), min(ys), max(xs), max(ys)))
                    finally:
                        raw.FPDFText_FindClose(sch)
        finally:
            tp_wrap.close()
        return hits


class ApacheDocHandle:
    """Thread-guarded pypdfium2.PdfDocument handle conforming to PdfDocHandle."""

    def __init__(self, pdf_doc: Any, name: str, renderer_version: str):
        self._pdf_doc = pdf_doc
        self.backend_name = "apache"
        self.renderer_version = renderer_version
        self.name = str(name or "")
        self._xocr_stream_id: Union[str, None] = None
        with _PDFIUM_LOCK:
            self._page_count = int(len(pdf_doc))
        self._pages: dict[int, ApachePageHandle] = {}

    @property
    def page_count(self) -> int:
        return self._page_count

    def __len__(self) -> int:
        return self._page_count

    def __getitem__(self, idx: int) -> ApachePageHandle:
        if idx < 0:
            idx += self._page_count
        if idx < 0 or idx >= self._page_count:
            raise IndexError(f"Page index {idx} out of range (0..{self._page_count - 1})")
        cached = self._pages.get(idx)
        if cached is not None:
            return cached
        with _PDFIUM_LOCK:
            pdf_page = self._pdf_doc[idx]
        handle = ApachePageHandle(self, pdf_page, idx, self.renderer_version)
        self._pages[idx] = handle
        return handle

    def close(self) -> None:
        with _PDFIUM_LOCK:
            for pg in self._pages.values():
                try:
                    pg._pdf_page.close()
                except Exception:  # nosec B110
                    pass
            self._pages.clear()
            if self._pdf_doc is not None:
                try:
                    self._pdf_doc.close()
                finally:
                    self._pdf_doc = None

    def __enter__(self) -> "ApacheDocHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def open_apache_pdf(path: str) -> ApacheDocHandle:
    """Open a PDF file with pypdfium2 under _PDFIUM_LOCK."""
    import pypdfium2 as pdfium
    import pypdfium2.version as pdfium_ver

    ver = str(getattr(pdfium_ver, "PYPDFIUM_INFO", "unknown"))
    with _PDFIUM_LOCK:
        pdf_doc = pdfium.PdfDocument(str(path))
    return ApacheDocHandle(pdf_doc, str(path), ver)


open = open_apache_pdf
