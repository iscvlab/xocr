"""Lazy PyMuPDF (fitz) adapter implementing PdfDocHandle and PdfPageHandle."""

import sys
from typing import Any, Sequence, Union

sys.dont_write_bytecode = True

from .types import PixmapData, Point, Rect  # noqa: E402


def _norm_clip(clip: Union[Rect, Sequence[float], None], fitz_mod: Any) -> Any:
    """Convert Rect or 4-tuple into a fitz.Rect."""
    if clip is None:
        return None
    if hasattr(clip, "x0") and hasattr(clip, "y0") and hasattr(clip, "x1") and hasattr(clip, "y1"):
        return fitz_mod.Rect(float(clip.x0), float(clip.y0), float(clip.x1), float(clip.y1))
    return fitz_mod.Rect(tuple(float(v) for v in clip))


class PyMuPdfPageHandle:
    """Wrapper around fitz.Page conforming to PdfPageHandle."""

    def __init__(self, raw_page: Any, renderer_version: str):
        import fitz

        self._raw_page = raw_page
        self.backend_name = "pymupdf"
        self.renderer_version = renderer_version
        self.number = int(getattr(raw_page, "number", 0))
        self.supports_native_tables = bool(hasattr(fitz.Page, "find_tables"))

    @property
    def raw_page(self) -> Any:
        return self._raw_page

    @property
    def rect(self) -> Rect:
        return Rect(self._raw_page.rect)

    def get_textpage(self, flags: int = 0) -> Any:
        import fitz

        eff_flags = flags if flags else getattr(fitz, "TEXTFLAGS_TEXT", 0)
        return self._raw_page.get_textpage(flags=eff_flags)

    def get_text(
        self,
        option: str = "text",
        textpage: Any = None,
        sort: bool = False,
        flags: int = 0,
        clip: Union[Rect, Sequence[float], None] = None,
    ) -> Union[str, dict, list]:
        import fitz

        kwargs: dict[str, Any] = {}
        if textpage is not None:
            kwargs["textpage"] = textpage
        elif flags:
            kwargs["flags"] = flags
        elif option in ("text", "dict"):
            txt_flags = getattr(fitz, "TEXTFLAGS_TEXT", 0)
            if txt_flags:
                kwargs["flags"] = txt_flags
        if sort:
            kwargs["sort"] = True
        if clip is not None:
            kwargs["clip"] = _norm_clip(clip, fitz)
        return self._raw_page.get_text(option, **kwargs)

    def get_images(self, full: bool = False) -> list:
        return list(self._raw_page.get_images(full=full) or ())

    def get_image_info(self) -> list:
        return list(self._raw_page.get_image_info() or ())

    def get_drawings(self) -> list:
        out = []
        for drw in self._raw_page.get_drawings() or ():
            nd = dict(drw)
            if nd.get("rect") is not None:
                nd["rect"] = Rect(nd["rect"])
            norm_items = []
            for item in nd.get("items") or ():
                if not item:
                    continue
                op = item[0]
                if op == "l" and len(item) >= 3:
                    norm_items.append(("l", Point(item[1]), Point(item[2])))
                elif op == "c" and len(item) >= 5:
                    norm_items.append(
                        ("c", Point(item[1]), Point(item[2]), Point(item[3]), Point(item[4]))
                    )
                elif op == "re" and len(item) >= 2:
                    norm_items.append(("re", Rect(item[1])))
                elif op == "qu" and len(item) >= 2:
                    q = item[1]
                    if hasattr(q, "__iter__"):
                        norm_items.append(("qu", tuple(Point(p) for p in q)))
                    else:
                        norm_items.append(item)
                else:
                    norm_items.append(item)
            nd["items"] = norm_items
            out.append(nd)
        return out

    def get_pixmap(
        self,
        dpi: int = 150,
        clip: Union[Rect, Sequence[float], None] = None,
        colorspace: Any = "RGB",
        alpha: bool = False,
    ) -> PixmapData:
        import fitz

        is_gray = False
        if isinstance(colorspace, str):
            cs_norm = colorspace.strip().upper()
            if cs_norm in ("L", "GRAY", "GRAYSCALE"):
                cs = fitz.csGRAY
                is_gray = True
            else:
                cs = fitz.csRGB
        else:
            cs = colorspace if colorspace is not None else fitz.csRGB
            is_gray = cs == fitz.csGRAY

        kwargs: dict[str, Any] = {
            "dpi": int(dpi),
            "colorspace": cs,
            "alpha": bool(alpha),
        }
        if clip is not None:
            kwargs["clip"] = _norm_clip(clip, fitz)
        pix = self._raw_page.get_pixmap(**kwargs)
        mode = "L" if is_gray else "RGB"
        return PixmapData(
            width=int(pix.width),
            height=int(pix.height),
            samples=bytes(pix.samples),
            mode=mode,
        )

    def search_for(self, query: str) -> list:
        return [Rect(r) for r in (self._raw_page.search_for(str(query)) or ())]

    def find_tables(self, *args: Any, **kwargs: Any) -> Any:
        import fitz

        if "clip" in kwargs and kwargs["clip"] is not None:
            kwargs["clip"] = _norm_clip(kwargs["clip"], fitz)
        return self._raw_page.find_tables(*args, **kwargs)


class PyMuPdfDocHandle:
    """Wrapper around fitz.Document conforming to PdfDocHandle."""

    def __init__(self, raw_doc: Any, owns_doc: bool = True):
        import fitz

        self._raw_doc = raw_doc
        self._owns_doc = bool(owns_doc)
        self.backend_name = "pymupdf"
        self.renderer_version = str(getattr(fitz, "__version__", "unknown"))

    @property
    def raw_doc(self) -> Any:
        return self._raw_doc

    @property
    def name(self) -> str:
        return str(getattr(self._raw_doc, "name", "") or "")

    @name.setter
    def name(self, value: str) -> None:
        try:
            setattr(self._raw_doc, "name", value)
        except Exception:  # nosec B110
            pass

    @property
    def _xocr_stream_id(self) -> Union[str, None]:
        return getattr(self._raw_doc, "_xocr_stream_id", None)

    @_xocr_stream_id.setter
    def _xocr_stream_id(self, value: Union[str, None]) -> None:
        setattr(self._raw_doc, "_xocr_stream_id", value)

    @property
    def page_count(self) -> int:
        return len(self._raw_doc)

    def __len__(self) -> int:
        return len(self._raw_doc)

    def __getitem__(self, idx: int) -> PyMuPdfPageHandle:
        return PyMuPdfPageHandle(self._raw_doc[idx], self.renderer_version)

    def close(self) -> None:
        if self._owns_doc and self._raw_doc is not None:
            try:
                self._raw_doc.close()
            finally:
                self._raw_doc = None

    def __enter__(self) -> "PyMuPdfDocHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def wrap_pymupdf_doc(raw_doc: Any) -> PyMuPdfDocHandle:
    """Wrap an already-open fitz.Document without taking close ownership."""
    return PyMuPdfDocHandle(raw_doc, owns_doc=False)


def open_pymupdf_pdf(path: str) -> PyMuPdfDocHandle:
    """Open a PDF file with PyMuPDF lazily."""
    import fitz

    if hasattr(fitz, "no_recommend_layout"):
        fitz.no_recommend_layout()
    raw_doc = fitz.open(str(path))
    return PyMuPdfDocHandle(raw_doc, owns_doc=True)


open = open_pymupdf_pdf
