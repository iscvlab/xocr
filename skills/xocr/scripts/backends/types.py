"""Shared geometry, raster, and handle protocols for XOCR PDF backends."""

from dataclasses import dataclass
import sys
from typing import Any, Iterator, Protocol, Sequence, Union, runtime_checkable

sys.dont_write_bytecode = True


class Point:
    """2D display-space point with PyMuPDF-compatible .x/.y and sequence protocol."""

    __slots__ = ("x", "y")

    def __init__(self, x: Any = 0.0, y: Any = None):
        if y is None:
            if hasattr(x, "x") and hasattr(x, "y"):
                self.x = float(x.x)
                self.y = float(x.y)
            else:
                vals = list(x)
                if len(vals) != 2:
                    raise ValueError(f"Point expects 2 coordinates, got {len(vals)}")
                self.x = float(vals[0])
                self.y = float(vals[1])
        else:
            self.x = float(x)
            self.y = float(y)

    def __iter__(self) -> Iterator[float]:
        yield self.x
        yield self.y

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> float:
        return (self.x, self.y)[idx]

    def __eq__(self, other: Any) -> bool:
        if hasattr(other, "x") and hasattr(other, "y"):
            return self.x == float(other.x) and self.y == float(other.y)
        if isinstance(other, (tuple, list)) and len(other) == 2:
            return self.x == float(other[0]) and self.y == float(other[1])
        return False

    def __repr__(self) -> str:
        return f"Point({self.x}, {self.y})"


class Rect:
    """Axis-aligned rectangle in display coordinates (top-left +Y down)."""

    __slots__ = ("x0", "y0", "x1", "y1")

    def __init__(
        self,
        x0: Any = 0.0,
        y0: Any = None,
        x1: Any = None,
        y1: Any = None,
    ):
        if y0 is None and x1 is None and y1 is None:
            if hasattr(x0, "x0") and hasattr(x0, "y0") and hasattr(x0, "x1") and hasattr(x0, "y1"):
                self.x0 = float(x0.x0)
                self.y0 = float(x0.y0)
                self.x1 = float(x0.x1)
                self.y1 = float(x0.y1)
            else:
                vals = list(x0)
                if len(vals) != 4:
                    raise ValueError(f"Rect expects 4 coordinates, got {len(vals)}")
                self.x0, self.y0, self.x1, self.y1 = (
                    float(vals[0]),
                    float(vals[1]),
                    float(vals[2]),
                    float(vals[3]),
                )
        elif y0 is not None and x1 is not None and y1 is not None:
            self.x0 = float(x0)
            self.y0 = float(y0)
            self.x1 = float(x1)
            self.y1 = float(y1)
        else:
            raise TypeError("Rect requires either 1 sequence/Rect or 4 numeric arguments")

    @property
    def width(self) -> float:
        return abs(self.x1 - self.x0)

    @property
    def height(self) -> float:
        return abs(self.y1 - self.y0)

    @property
    def is_empty(self) -> bool:
        return self.x1 <= self.x0 or self.y1 <= self.y0

    @property
    def tl(self) -> Point:
        return Point(self.x0, self.y0)

    @property
    def br(self) -> Point:
        return Point(self.x1, self.y1)

    def __iter__(self) -> Iterator[float]:
        yield self.x0
        yield self.y0
        yield self.x1
        yield self.y1

    def __len__(self) -> int:
        return 4

    def __getitem__(self, idx: Union[int, slice]) -> Any:
        return (self.x0, self.y0, self.x1, self.y1)[idx]

    def __eq__(self, other: Any) -> bool:
        if hasattr(other, "x0") and hasattr(other, "y0") and hasattr(other, "x1") and hasattr(other, "y1"):
            return (
                self.x0 == float(other.x0)
                and self.y0 == float(other.y0)
                and self.x1 == float(other.x1)
                and self.y1 == float(other.y1)
            )
        if isinstance(other, (tuple, list)) and len(other) == 4:
            return (
                self.x0 == float(other[0])
                and self.y0 == float(other[1])
                and self.x1 == float(other[2])
                and self.y1 == float(other[3])
            )
        return False

    def __repr__(self) -> str:
        return f"Rect({self.x0}, {self.y0}, {self.x1}, {self.y1})"


@dataclass
class PixmapData:
    """Backend-neutral rasterized page/clip image buffer."""

    width: int
    height: int
    samples: bytes
    mode: str = "RGB"

    def to_pil(self) -> Any:
        from PIL import Image

        return Image.frombytes(self.mode, (int(self.width), int(self.height)), self.samples)

    def save(self, path: str) -> None:
        self.to_pil().save(str(path))


@runtime_checkable
class PdfPageHandle(Protocol):
    """Unified page contract implemented by Apache PDFium and PyMuPDF adapters."""

    backend_name: str
    renderer_version: str
    number: int
    rect: Rect
    supports_native_tables: bool

    def get_textpage(self, flags: int = 0) -> Any:
        ...

    def get_text(
        self,
        option: str = "text",
        textpage: Any = None,
        sort: bool = False,
        flags: int = 0,
        clip: Union[Rect, Sequence[float], None] = None,
    ) -> Union[str, dict, list]:
        ...

    def get_images(self, full: bool = False) -> list:
        ...

    def get_image_info(self) -> list:
        ...

    def get_drawings(self) -> list:
        ...

    def get_pixmap(
        self,
        dpi: int = 150,
        clip: Union[Rect, Sequence[float], None] = None,
        colorspace: Any = "RGB",
        alpha: bool = False,
    ) -> PixmapData:
        ...

    def search_for(self, query: str) -> list:
        ...


@runtime_checkable
class PdfDocHandle(Protocol):
    """Unified document contract implemented by Apache PDFium and PyMuPDF adapters."""

    backend_name: str
    renderer_version: str
    name: str
    _xocr_stream_id: Union[str, None]
    page_count: int

    def __len__(self) -> int:
        ...

    def __getitem__(self, idx: int) -> PdfPageHandle:
        ...

    def close(self) -> None:
        ...

    def __enter__(self) -> "PdfDocHandle":
        ...

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        ...
