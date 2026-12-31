"""Pluggable PDF backend resolver for XOCR (zero top-level fitz imports)."""

import importlib
import importlib.util
import sys
from typing import Any, Protocol

sys.dont_write_bytecode = True

from .types import PdfDocHandle, PdfPageHandle, PixmapData, Point, Rect  # noqa: E402

BACKEND_NAMES = ("auto", "apache", "pymupdf")


class PdfBackendAdapter(Protocol):
    """Adapter module contract exposing open() for a PDF backend."""

    def open(self, path: str) -> PdfDocHandle:
        ...


def _has_spec(mod_name: str) -> bool:
    """Check whether a Python module is installed without importing it."""
    if mod_name in sys.modules:
        return sys.modules[mod_name] is not None
    try:
        return importlib.util.find_spec(mod_name) is not None
    except (ValueError, ImportError, AssertionError):
        return False


def _apache_version() -> str:
    """Read pypdfium2 version cleanly via pypdfium2.version.PYPDFIUM_INFO."""
    try:
        ver_mod = importlib.import_module("pypdfium2.version")
        return str(getattr(ver_mod, "PYPDFIUM_INFO", "unknown"))
    except Exception:
        return "unknown"


def _pymupdf_version() -> str:
    """Read PyMuPDF version only when pymupdf backend is active."""
    try:
        fitz_mod = importlib.import_module("fitz")
        return str(getattr(fitz_mod, "__version__", "unknown"))
    except Exception:
        return "unknown"


def resolve_pdf_backend(backend: str = "auto") -> dict:
    """Resolve PDF backend ('auto', 'apache', 'pymupdf') with strict isolation."""
    req = str(backend or "auto").strip().lower()
    if req not in BACKEND_NAMES:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {list(BACKEND_NAMES)}."
        )

    if req == "apache":
        if not _has_spec("pypdfium2"):
            raise RuntimeError(
                "Apache PDF backend requested (--backend apache), but pypdfium2 "
                "is not installed. Refusing silent fallback to PyMuPDF."
            )
        ver = _apache_version()
        if ver == "unknown":
            raise RuntimeError(
                "Apache PDF backend requested (--backend apache), but pypdfium2 "
                "could not be imported. Refusing silent fallback to PyMuPDF."
            )
        return {
            "requested": "apache",
            "backend": "apache",
            "version": ver,
            "engine_tag": "apache_pdfium_vector",
            "warning": None,
        }

    if req == "pymupdf":
        if not _has_spec("fitz"):
            raise RuntimeError(
                "PyMuPDF backend requested (--backend pymupdf), but fitz/PyMuPDF "
                "is not installed."
            )
        ver = _pymupdf_version()
        if ver == "unknown" and "fitz" not in sys.modules:
            raise RuntimeError(
                "PyMuPDF backend requested (--backend pymupdf), but fitz/PyMuPDF "
                "could not be imported."
            )
        return {
            "requested": "pymupdf",
            "backend": "pymupdf",
            "version": ver,
            "engine_tag": "pymupdf_vector",
            "warning": None,
        }

    if _has_spec("pypdfium2"):
        ver = _apache_version()
        if ver != "unknown":
            return {
                "requested": "auto",
                "backend": "apache",
                "version": ver,
                "engine_tag": "apache_pdfium_vector",
                "warning": None,
            }

    if _has_spec("fitz"):
        ver = _pymupdf_version()
        return {
            "requested": "auto",
            "backend": "pymupdf",
            "version": ver,
            "engine_tag": "pymupdf_vector",
            "warning": (
                "pypdfium2 not installed; falling back to PyMuPDF (GNU AGPL-3.0 "
                "runtime). Install pypdfium2 for commercial-clean Apache parsing."
            ),
        }

    raise RuntimeError(
        "No PDF backend available: install pypdfium2 (Apache-2.0) or PyMuPDF."
    )


def _is_raw_pymupdf_doc(obj: Any) -> bool:
    """Return True if obj is an already-loaded fitz.Document / pymupdf.Document."""
    for mod_name in ("fitz", "pymupdf"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            doc_cls = getattr(mod, "Document", None)
            if doc_cls is not None and isinstance(obj, doc_cls):
                return True
    return False


def is_pdf_doc(obj: Any) -> bool:
    """Return True if obj is a PdfDocHandle or an already-loaded PyMuPDF Document."""
    return isinstance(obj, PdfDocHandle) or _is_raw_pymupdf_doc(obj)


def open_pdf(path_or_doc: Any, backend: str = "auto") -> PdfDocHandle:
    """Open a PDF path or wrap an existing PdfDocHandle / PyMuPDF Document."""
    req = str(backend or "auto").strip().lower()
    if req not in BACKEND_NAMES:
        raise ValueError(
            f"Unsupported backend {backend!r}; expected one of {list(BACKEND_NAMES)}."
        )

    if isinstance(path_or_doc, PdfDocHandle):
        actual = str(getattr(path_or_doc, "backend_name", "") or "").strip().lower()
        if req != "auto" and actual != req:
            raise ValueError(
                f"Backend mismatch: requested backend={req!r} but received existing "
                f"PdfDocHandle backed by {actual or 'unknown'!r}. "
                "Refusing cross-backend reuse."
            )
        return path_or_doc

    if _is_raw_pymupdf_doc(path_or_doc):
        if req == "apache":
            raise ValueError(
                "Backend mismatch: requested backend='apache' but received raw "
                "PyMuPDF Document handle. Refusing PyMuPDF reuse under explicit "
                "Apache isolation."
            )
        from .pymupdf_adapter import wrap_pymupdf_doc

        return wrap_pymupdf_doc(path_or_doc)

    info = resolve_pdf_backend(req)
    if info["backend"] == "apache":
        from .apache_adapter import open_apache_pdf

        return open_apache_pdf(str(path_or_doc))

    from .pymupdf_adapter import open_pymupdf_pdf

    return open_pymupdf_pdf(str(path_or_doc))


__all__ = [
    "BACKEND_NAMES",
    "PdfBackendAdapter",
    "PdfDocHandle",
    "PdfPageHandle",
    "PixmapData",
    "Point",
    "Rect",
    "is_pdf_doc",
    "open_pdf",
    "resolve_pdf_backend",
]
