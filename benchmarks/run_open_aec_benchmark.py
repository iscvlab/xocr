#!/usr/bin/env python3
"""Open AEC/EIA Multi-Sheet Benchmark Suite for XOCR v3.0.0 (0 CU Local)."""

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path

sys.dont_write_bytecode = True
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
RUNNER_DIR = REPO_ROOT if (REPO_ROOT / "ocr_runner.py").is_file() else (REPO_ROOT / "skills" / "xocr" / "scripts")
for _p in (str(BENCH_DIR), str(RUNNER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ocr_runner  # noqa: E402
from stage3b_drive_stage import assert_outside_repo  # noqa: E402

CURATED_US_GOV_PDFS = [
    ("fhwa_flh_sample", "us_gov_fhwa_flh_standard_drawings",
     "https://highways.dot.gov/sites/fhwa.dot.gov/files/2022-06/FLH_Standard_Drawings_Index.pdf"),
    ("usgs_ngp_sample", "us_gov_usgs_topo_plans",
     "https://pubs.usgs.gov/fs/2009/3054/pdf/FS09-3054.pdf"),
]


def resolve_bench_dir(override: str | None = None) -> Path:
    """Resolve external XOCR_BENCH_DIR via canonical shared validator (fail-closed inside repo)."""
    raw = override or os.environ.get("XOCR_BENCH_DIR") or str(Path(tempfile.gettempdir()) / "xocr_bench_cache")
    return assert_outside_repo(raw, REPO_ROOT, label="XOCR_BENCH_DIR", create=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower()


_GIT_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_GOV_LICENSE_EVIDENCE = (
    "17 U.S.C. 105 (US Federal Government work published on official .gov domain; "
    "https://www.law.cornell.edu/uscode/text/17/105)"
)


def _aggregate_sha256(entries: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(entries):
        h.update(f"{k}:{entries[k].get('sha256', '')}\n".encode("utf-8"))
    return h.hexdigest().lower()


def _build_corpus_artifact_inventory(items: list) -> dict:
    """Hash every generated corpus PDF, including old_pdf revision inputs."""
    inv = {}
    for it in items:
        p = Path(it["pdf"])
        inv[it["id"]] = {"path": str(p), "sha256": sha256_file(p), "role": "primary"}
        if it.get("old_pdf"):
            po = Path(it["old_pdf"])
            inv[f"{it['id']}:old"] = {"path": str(po), "sha256": sha256_file(po), "role": "revision_old"}
    return inv


def write_license_manifest(
    bench_dir: Path,
    artifacts: dict,
    us_gov: dict | None = None,
    hf_pins: dict | None = None,
) -> Path:
    """Pin immutable provenance, acquired hashes, license evidence, and commercial eligibility."""
    gov_map = dict(us_gov or {})
    pins = dict(hf_pins or {})
    all_artifacts = dict(artifacts)

    def _hf_source(
        key: str, url: str, default_rev: str, rev_type: str, lic: str, rr: str,
        ce_acquired: bool, ce_unacquired: bool | None, ver: str,
    ) -> dict:
        pinfo = pins.get(key) or {}
        csha = str(pinfo.get("commit_sha") or "").strip()
        ssha = str(pinfo.get("source_sha256") or "").strip().lower()
        if _GIT_SHA_RE.match(csha) and _SHA256_RE.match(ssha):
            return {
                "url": url, "acquisition_status": "verified_acquired",
                "revision": csha.lower(), "revision_type": "hf_commit_sha",
                "source_sha256": ssha, "license": lic, "redistribution_rights": rr,
                "commercial_training_eligible": ce_acquired, "license_verification": ver,
            }
        return {
            "url": url, "acquisition_status": "unacquired_metadata_only",
            "revision": default_rev, "revision_type": rev_type, "source_sha256": None,
            "license": lic, "redistribution_rights": rr,
            "commercial_training_eligible": ce_unacquired, "license_verification": ver,
        }

    sources = {
        "opendatalab/OmniDocBench": _hf_source(
            "opendatalab/OmniDocBench", "https://huggingface.co/datasets/opendatalab/OmniDocBench",
            "v1.0", "release_tag_unacquired", "CC-BY-NC-4.0", "research_non_commercial_only",
            False, False, "pinned_dataset_card_override_nc_non_commercial",
        ),
        "scb10x/ThaiOCRBench": _hf_source(
            "scb10x/ThaiOCRBench", "https://huggingface.co/datasets/typhoon-ai/ThaiOCRBench",
            "unacquired_pending_commit_pin", "unacquired_pending_commit_pin",
            "CC-BY-SA-4.0", "share_alike_with_attribution",
            True, None, "pinned_hf_card_cc_by_sa_4_0",
        ),
    }

    for sid, skey, url in CURATED_US_GOV_PDFS:
        res = gov_map.get(sid)
        sha = str((res or {}).get("sha256") or "").strip().lower()
        has_lic_ev = bool((res or {}).get("license_evidence") and (res or {}).get("acquired_utc"))
        if res and res.get("ok") and _SHA256_RE.match(sha) and has_lic_ev:
            rev = str(res.get("etag") or res.get("last_modified") or f"sha256:{sha[:16]}")
            sources[skey] = {
                "url": url, "acquisition_status": "verified_acquired",
                "revision": rev, "revision_type": "http_verified_snapshot",
                "source_sha256": sha, "content_type": res.get("content_type", "application/pdf"),
                "pdf_magic_verified": bool(res.get("pdf_magic_verified", True)),
                "bytes": int(res.get("bytes", 0)),
                "acquired_utc": res.get("acquired_utc"),
                "license": "Public-Domain-US-Gov", "redistribution_rights": "unrestricted_17_usc_105",
                "commercial_training_eligible": True,
                "license_verification": str(res.get("license_evidence")),
            }
            all_artifacts[f"us_gov:{sid}"] = {
                "source_key": skey, "url": url, "path": res.get("dest_path", ""),
                "sha256": sha, "bytes": int(res.get("bytes", 0)),
                "content_type": res.get("content_type", "application/pdf"),
                "pdf_magic_verified": bool(res.get("pdf_magic_verified", True)),
                "acquired_utc": res.get("acquired_utc"),
                "license": "Public-Domain-US-Gov",
                "license_evidence": str(res.get("license_evidence")),
            }
        else:
            status = "fetch_failed" if res is not None else "unacquired_not_fetched"
            reason = (res.get("reason") if res else None) or (
                "missing_license_or_acquisition_metadata" if (res and res.get("ok")) else "not_fetched"
            )
            sources[skey] = {
                "url": url, "acquisition_status": status,
                "revision": "unacquired", "revision_type": "unacquired", "source_sha256": None,
                "expected_license": "Public-Domain-US-Gov", "license": "unverified_not_acquired",
                "redistribution_rights": "unverified_not_acquired",
                "commercial_training_eligible": None,
                "license_verification": f"unverified:{reason}",
            }

    sources["xocr_synthetic_aec_cad_corpus"] = {
        "url": "local://deterministic_stdlib_generator", "acquisition_status": "verified_acquired",
        "revision": "v3.0.0", "revision_type": "deterministic_generator",
        "source_sha256": _aggregate_sha256(artifacts),
        "license": "CC0-1.0", "redistribution_rights": "public_domain_dedication",
        "commercial_training_eligible": True,
        "license_verification": "generated_locally_zero_external_copyright",
    }

    manifest = {
        "schema_version": "1.2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sources": sources,
        "artifacts": all_artifacts,
    }
    out = bench_dir / "license_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def fetch_public_domain_pdf(url: str, dest: Path, timeout: int = 15) -> dict:
    """Download public-domain PDF checking HTTP metadata, sidecar cache digest, and 17 U.S.C. 105 provenance."""
    meta_path = Path(f"{dest}.meta.json")
    if dest.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            actual_sha = sha256_file(dest)
            if (
                meta.get("url") == url
                and str(meta.get("sha256", "")).lower() == actual_sha
                and meta.get("content_type") == "application/pdf"
                and meta.get("acquired_utc")
                and meta.get("license_evidence")
                and dest.stat().st_size >= 10_240
                and dest.read_bytes()[:5] == b"%PDF-"
            ):
                return {**meta, "ok": True, "cached": True, "dest_path": str(dest)}
        except Exception:  # nosec B110
            pass

    req = urllib.request.Request(url, headers={"User-Agent": "xocr-open-bench/3.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            ctype = str(resp.headers.get("Content-Type", "")).split(";")[0].strip().lower()
            etag = resp.headers.get("ETag")
            last_mod = resp.headers.get("Last-Modified")
            http_status = int(getattr(resp, "status", 200))
            data = resp.read()
    except Exception as exc:
        reason = "unverified_cache_missing_metadata" if dest.is_file() else f"network_error:{type(exc).__name__}"
        return {"ok": False, "url": url, "reason": reason}
    if ctype != "application/pdf" or not data.startswith(b"%PDF-") or len(data) < 10_240:
        return {"ok": False, "url": url, "content_type": ctype,
                "pdf_magic_verified": data.startswith(b"%PDF-"),
                "reason": f"invalid_pdf_payload:ctype={ctype},len={len(data)}"}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    rec = {
        "ok": True, "cached": False, "url": url, "dest_path": str(dest),
        "bytes": len(data), "sha256": sha256_file(dest),
        "content_type": ctype, "pdf_magic_verified": True,
        "http_status": http_status, "etag": etag, "last_modified": last_mod,
        "acquired_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "license_evidence": _GOV_LICENSE_EVIDENCE,
    }
    meta_path.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return rec


class _StdlibPdfPage:
    """Minimal pure-stdlib PDF-1.4 page builder with /ToUnicode Unicode & vectors."""

    def __init__(self, width: float, height: float, uni_reg: dict):
        self.w, self.h, self.ops, self.uni_reg = float(width), float(height), [], uni_reg

    def _py(self, y: float) -> float:
        return self.h - float(y)

    def line(self, p1, p2, w: float = 0.8):
        self.ops.append(f"0.1 0.1 0.1 RG {w:.2f} w {p1[0]:.2f} {self._py(p1[1]):.2f} m "
                        f"{p2[0]:.2f} {self._py(p2[1]):.2f} l S")

    def rect(self, x0: float, y0: float, x1: float, y1: float, fill=None):
        py, rw, rh = self._py(y1), abs(x1 - x0), abs(y1 - y0)
        self.ops.append(f"{fill[0]:.2f} {fill[1]:.2f} {fill[2]:.2f} rg {x0:.2f} {py:.2f} {rw:.2f} {rh:.2f} re f"
                        if fill else f"0.1 0.1 0.1 RG 0.8 w {x0:.2f} {py:.2f} {rw:.2f} {rh:.2f} re S")

    def poly(self, pts, w: float = 0.8):
        segs = " ".join(f"{px:.2f} {self._py(py):.2f} l" for px, py in pts[1:])
        self.ops.append(f"0.1 0.1 0.1 RG {w:.2f} w {pts[0][0]:.2f} {self._py(pts[0][1]):.2f} m {segs} S")

    def circle(self, cx: float, cy: float, r: float):
        k = 0.55228475 * r
        segs = [((cx + r, cy + k), (cx + k, cy + r), (cx, cy + r)), ((cx - k, cy + r), (cx - r, cy + k), (cx - r, cy)),
                ((cx - r, cy - k), (cx - k, cy - r), (cx, cy - r)), ((cx + k, cy - r), (cx + r, cy - k), (cx + r, cy))]
        cs = " ".join(f"{a[0]:.2f} {self._py(a[1]):.2f} {b[0]:.2f} {self._py(b[1]):.2f} "
                      f"{c[0]:.2f} {self._py(c[1]):.2f} c" for a, b, c in segs)
        self.ops.append(f"0.1 0.1 0.1 RG 0.8 w {cx + r:.2f} {self._py(cy):.2f} m {cs} S")

    def octagon(self, cx: float, cy: float, r: float):
        self.poly([(cx + r * math.cos(math.pi / 8 + k * math.pi / 4),
                    cy + r * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(9)])

    def text(self, x: float, y: float, s: str, sz: float = 10.0):
        py = self._py(y)
        if all(32 <= ord(ch) <= 126 for ch in s):
            esc = s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            self.ops.append(f"BT /F1 {sz:.1f} Tf 0 0 0 rg 1 0 0 1 {x:.2f} {py:.2f} Tm ({esc}) Tj ET")
            return
        zero_m = set("\u0e31\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e3a\u0e47\u0e48\u0e49\u0e4a\u0e4b\u0e4c\u0e4d\u0e4e")
        parts = []
        for ch in s:
            c = self.uni_reg.setdefault(ch, min(126, 0x41 + len(self.uni_reg)))
            parts.append(f"<{c:02X}>" + (" 600" if ch in zero_m else ""))
        self.ops.append(f"BT /F2 {sz:.1f} Tf 0 0 0 rg 1 0 0 1 {x:.2f} {py:.2f} Tm [{' '.join(parts)}] TJ ET")


class _StdlibPdfBuilder:
    """Zero-fitz pure-stdlib PDF-1.4 writer."""

    def __init__(self):
        self.pages, self.uni_reg = [], {}

    def add_page(self, w: float, h: float) -> _StdlibPdfPage:
        pg = _StdlibPdfPage(w, h, self.uni_reg)
        self.pages.append(pg)
        return pg

    def save(self, out_path: Path) -> None:
        objs = [None, None, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
        f2_ref = ""
        if self.uni_reg:
            bf = "\n".join(f"<{c:02X}> <{ord(ch):04X}>" for ch, c in sorted(self.uni_reg.items(), key=lambda x: x[1]))
            cmap = (f"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
                    f"/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
                    f"/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<00> <FF>\n"
                    f"endcodespacerange\n{len(self.uni_reg)} beginbfchar\n{bf}\nendbfchar\nendcmap\n"
                    f"CMapName currentdict /CMap defineresource pop\nend\nend").encode()
            objs.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(cmap), cmap))
            objs.append(f"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /ToUnicode {len(objs)} 0 R >>".encode())
            f2_ref = f" /F2 {len(objs)} 0 R"
        kids = []
        for pg in self.pages:
            comp = zlib.compress("\n".join(pg.ops).encode("latin-1", errors="replace"))
            objs.append(b"<< /Filter /FlateDecode /Length %d >>\nstream\n%s\nendstream" % (len(comp), comp))
            objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {pg.w:.2f} {pg.h:.2f}] "
                        f"/Resources << /Font << /F1 3 0 R{f2_ref} >> >> /Contents {len(objs)} 0 R >>".encode())
            kids.append(f"{len(objs)} 0 R")
        objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
        objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>".encode()
        out, offs = bytearray(b"%PDF-1.4\n"), [0]
        for idx, body in enumerate(objs, 1):
            offs.append(len(out))
            out += f"{idx} 0 obj\n".encode() + body + b"\nendobj\n"
        xref_off = len(out)
        out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
        out += "".join(f"{o:010d} 00000 n \n" for o in offs[1:]).encode()
        out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_off}\n%%EOF\n".encode()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(bytes(out))


def _draw_table(pg: _StdlibPdfPage, col_xs, ys, rows):
    for ry in ys:
        pg.line((col_xs[0], ry), (col_xs[-1], ry))
    for rx in col_xs:
        pg.line((rx, ys[0]), (rx, ys[-1]))
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            if val:
                pg.text(col_xs[ci] + 8, ys[ri] + 18, val)


def generate_synthetic_aec_corpus(corpus_dir: Path) -> list:
    """Generate >=30 deterministic multi-sheet synthetic AEC/CAD PDFs + JSON ground truth."""
    corpus_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for i in range(6):
        p, b = corpus_dir / f"syn_grid_{i:02d}.pdf", _StdlibPdfBuilder()
        for s_idx in range(2):
            pg = b.add_page(1600, 1200)
            for cx, lbl in [(200, "A"), (400, "B"), (600, "C"), (800, "Z"), (1000, "AA")]:
                pg.circle(cx, 70, 16)
                pg.text(cx - 5, 74, lbl)
                pg.line((cx, 86), (cx, 1060), 0.5)
            for cx, lbl in [(240, "1"), (460, "2"), (680, "2.1"), (920, "10")]:
                pg.octagon(cx, 125, 14)
                pg.text(cx - 6, 129, lbl, 9)
            for cy, lbl in [(980, "1"), (760, "2"), (540, "3"), (320, "4")]:
                pg.circle(70, cy, 16)
                pg.text(66, cy + 4, lbl)
                pg.line((86, cy), (1080, cy), 0.5)
            pg.text(1240, 1050, f"SHEET G-{i + 1:02d}.{s_idx + 1}", 14)
        b.save(p)
        items.append({"id": f"grid_{i:02d}", "category": "grid_bubbles", "pdf": str(p),
                      "gt": {"x_labels": ["A", "B", "C", "Z", "AA"], "y_labels": ["1", "2", "3", "4"]}})

    for i in range(6):
        p, b = corpus_dir / f"syn_callout_{i:02d}.pdf", _StdlibPdfBuilder()
        p1 = b.add_page(1600, 1200)
        p1.text(280, 350, "DETAIL 3 / S-501 FOUNDATION", 11)
        p1.circle(650, 370, 18)
        p1.line((632, 370), (668, 370))
        p1.text(646, 365, "4", 9)
        p1.text(636, 382, "A-302", 8)
        p1.text(1260, 1050, "SHEET A-101", 15)
        p2 = b.add_page(1600, 1200)
        p2.text(220, 240, "SEE SHT A-101", 11)
        p2.text(220, 280, "DETAIL 1 / E-999", 11)
        p2.text(1260, 1050, "SHEET S-501", 15)
        b.save(p)
        items.append({"id": f"callout_{i:02d}", "category": "callout_graph", "pdf": str(p),
                      "gt": {"sheets": {"A-101": 1, "S-501": 2}, "dangling": ["A-302", "E-999"]}})

    for i in range(6):
        p_old, p_new = corpus_dir / f"syn_diff_{i:02d}_old.pdf", corpus_dir / f"syn_diff_{i:02d}_new.pdf"
        dval = 25 + i * 5
        for is_new, path in [(False, p_old), (True, p_new)]:
            b = _StdlibPdfBuilder()
            pg = b.add_page(1600, 1200)
            _draw_table(pg, [120, 300, 430, 560], [140, 170, 200, 230],
                        [("Zone", "Code", "Area"), ("North", "Z-1", str(120 + (dval if is_new else 0))),
                         ("South", "Z-2", "80")])
            if is_new:
                pg.rect(850, 340, 1120, 520, fill=(0.1, 0.1, 0.1))
            pg.text(1260, 1050, "SHEET A-101", 14)
            b.add_page(1600, 1200).text(1260, 1050, "SHEET S-501", 14)
            b.save(path)
        items.append({"id": f"diff_{i:02d}", "category": "revision_diff", "pdf": str(p_new), "old_pdf": str(p_old),
                      "gt": {"numeric_delta": float(dval), "changed_tile": "C2"}})

    for i in range(6):
        p, b = corpus_dir / f"syn_boq_{i:02d}.pdf", _StdlibPdfBuilder()
        for rows in [[("Item", "Description", "Qty", "Remark"), ("1", "งานฐานราก Excavation", "10", "OK"),
                      ("2", "Formwork", "20", "OK"), ("ยอดยกไป", "", "30", "")],
                     [("Item", "Description", "Qty", "Remark"), ("ยอดยกมา", "", "30", ""),
                      ("3", "Concrete", "40", ""), ("4", "Rebar", "50", "")],
                     [("5", "Curing", "60", ""), ("6", "Finish", "70", ""),
                      ("7", "Coat", "80", ""), ("8", "Seal", "90", "")]]:
            _draw_table(b.add_page(595, 842), [60, 150, 360, 450, 540], [120, 150, 180, 210, 240], rows)
        b.save(p)
        items.append({"id": f"boq_{i:02d}", "category": "boq_stitching", "pdf": str(p), "gt": {"stitched_rows": 9}})

    for i in range(4):
        p, b = corpus_dir / f"syn_shx_{i:02d}.pdf", _StdlibPdfBuilder()
        for _ in range(2):
            pg = b.add_page(1684, 1191)
            for k in range(480):
                pg.line((90.0 + (k % 28) * 42.0, 120.0 + ((k // 28) % 18) * 44.0),
                        (96.0 + (k % 28) * 42.0, 125.0 + ((k // 28) % 18) * 44.0), 0.6)
            pg.text(1400, 1100, f"DWG S-{i + 1:02d}", 10)
        b.save(p)
        items.append({"id": f"shx_{i:02d}", "category": "shx_strokes", "pdf": str(p)})

    for i in range(4):
        p, b = corpus_dir / f"syn_thai_fb_{i:02d}.pdf", _StdlibPdfBuilder()
        pg = b.add_page(800, 600)
        pg.text(80, 100, "น้ำ\uf70a\uf701 น\u0e4d\u0e49\u0e32ประปา", 12)
        pg.text(80, 140, "G : Parking", 11)
        pg.text(80.4, 140.3, "G : Parking", 11)
        pg.text(80, 180, "Area 120 m\u00b2", 11)
        b.save(p)
        items.append({"id": f"thai_fb_{i:02d}", "category": "thai_faux_bold", "pdf": str(p),
                      "gt": {"tokens": ["น้ำ\u0e48\u0e34", "น้ำประปา", "G : Parking", "120 m\u00b2"]}})

    p40, b40 = corpus_dir / "syn_digital_40p.pdf", _StdlibPdfBuilder()
    for pno in range(1, 41):
        pg = b40.add_page(595, 842)
        pg.text(60, 80, f"Environmental Specification Page {pno:02d} | Section {pno}", 11)
        _draw_table(pg, [60, 220, 380, 520], [120, 150, 180, 210],
                    [("Zone", "Code", "Area"), ("North", f"Z-{pno}", str(100 + pno)), ("South", "Z-0", "50")])
    b40.save(p40)
    items.append({"id": "digital_40p", "category": "latency_40p", "pdf": str(p40)})
    return items


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return _levenshtein(b, a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1, prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]


def check_zero_fitz_subprocess(pdf_path: str, out_dir: str) -> dict:
    """Verify --backend apache runs in fresh subprocess with zero fitz/pymupdf imports."""
    code = (
        "import sys\nclass Blocker:\n    def find_spec(self, n, p=None, t=None):\n"
        "        if n.split('.')[0] in ('fitz', 'pymupdf'): raise AssertionError(n)\n"
        f"sys.meta_path.insert(0, Blocker()); sys.path.insert(0, {str(RUNNER_DIR)!r}); import ocr_runner\n"
        f"r = ocr_runner.extract_pdf({pdf_path!r}, {out_dir!r}, mode='auto', profile='nano', backend='apache')\n"
        "assert 'fitz' not in sys.modules and 'pymupdf' not in sys.modules; print(r.get('backend', 'unknown'))")
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False)
    return {"passed": proc.returncode == 0, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()[:200]}


def evaluate_xocr_backend(items: list, backend: str | None, work_dir: Path) -> dict:
    """Evaluate XOCR on synthetic AEC corpus under given backend."""
    supports_backend = "backend" in inspect.signature(ocr_runner.extract_pdf).parameters
    kw = {"backend": backend} if (supports_backend and backend) else {}
    scores = {k: [0, 0] for k in ("grid", "callout", "diff", "boq", "shx", "thai_fb")}
    stage0_vals, edit_sims, table_f1s, digital_40p_ms = [], [], [], None

    for it in items:
        cat, out_dir = it["category"], work_dir / f"{backend or 'default'}_{it['id']}"
        out_dir.mkdir(parents=True, exist_ok=True)
        if cat == "revision_diff":
            scores["diff"][1] += 1
            dkw = {"backend": backend} if ("backend" in inspect.signature(ocr_runner.diff_pdf_drawings).parameters
                                           and backend) else {}
            res = ocr_runner.diff_pdf_drawings(it["old_pdf"], it["pdf"], profile="nano", **dkw)
            a101 = next((s for s in res["sheets"] if s.get("primary_sheet_id") == "A-101"), None)
            scores["diff"][0] += int(bool(a101 and any(
                abs(td.get("numeric_delta", 0) - it["gt"]["numeric_delta"]) < 1e-3
                for td in a101.get("table_cell_diffs", []))
                and any(ct.get("tile_id") == "C2" for ct in a101.get("changed_tiles", []))))
            continue

        ext_kw = dict(kw, drawing_index=True) if cat in ("grid_bubbles", "callout_graph") else dict(kw)
        res = ocr_runner.extract_pdf(it["pdf"], str(out_dir), mode="auto", profile="nano", **ext_kw)
        man = json.loads(Path(res["manifest_path"]).read_text(encoding="utf-8"))
        stage0_vals.extend(float(p["stage0_ms"]) for p in man.get("pages", []) if "stage0_ms" in p)
        if cat == "grid_bubbles":
            scores["grid"][1] += 1
            ax = json.loads(Path(res["spatial_index_path"]).read_text(encoding="utf-8"))["pages"][0].get(
                "grid_axes", {})
            ok_x = ax.get("x_labels") == it["gt"]["x_labels"]
            scores["grid"][0] += int(ok_x and ax.get("y_labels") == it["gt"]["y_labels"])
        elif cat == "callout_graph":
            scores["callout"][1] += 1
            cg = json.loads(Path(res["spatial_index_path"]).read_text(encoding="utf-8")).get("callout_graph", {})
            scores["callout"][0] += int(
                cg.get("sheets") == it["gt"]["sheets"]
                and set(it["gt"]["dangling"]).issubset(set(cg.get("dangling_targets", []))))
        elif cat == "boq_stitching":
            scores["boq"][1] += 1
            csvs = sorted(out_dir.glob("table_p*.csv"))
            rows = list(csv.reader(open(csvs[0], "r", encoding="utf-8-sig", newline=""))) if csvs else []
            gt_rows = [["Item", "Description", "Qty", "Remark"], ["1", "งานฐานราก Excavation", "10", "OK"],
                       ["2", "Formwork", "20", "OK"], ["3", "Concrete", "40", ""], ["4", "Rebar", "50", ""],
                       ["5", "Curing", "60", ""], ["6", "Finish", "70", ""],
                       ["7", "Coat", "80", ""], ["8", "Seal", "90", ""]]
            pc = {(r_i, c_i, v.strip()) for r_i, r in enumerate(rows) for c_i, v in enumerate(r)}
            gc = {(r_i, c_i, v.strip()) for r_i, r in enumerate(gt_rows) for c_i, v in enumerate(r)}
            table_f1s.append(round(2 * len(pc & gc) / max(len(pc) + len(gc), 1), 4))
            ev = res.get("table_merge_events", [])
            ok_g3 = len(ev) == 2 and any(e.get("blank_col_recovered") for e in ev)
            scores["boq"][0] += int(ok_g3 and len(rows) == it["gt"]["stitched_rows"])
        elif cat == "shx_strokes":
            scores["shx"][1] += 1
            scores["shx"][0] += int(all(
                p.get("regime") == "VECTOR_CAD_DRAWING" and p.get("exploded_glyphs_suspected")
                for p in man.get("pages", [])))
        elif cat == "thai_faux_bold":
            scores["thai_fb"][1] += 1
            txt = Path(res["text_path"]).read_text(encoding="utf-8")
            body = re.sub(r"^--- PAGE \d+ ---\s*", "", txt).strip()
            gt_body = "น้ำ\u0e48\u0e34 น้ำประปา G : Parking Area 120 m\u00b2"
            edit_sims.append(max(0.0, 1.0 - (_levenshtein(gt_body, re.sub(r"\s+", " ", body)) / max(len(body), 1))))
            scores["thai_fb"][0] += int(all(t in txt for t in it["gt"]["tokens"]) and "GG::" not in txt)
        elif cat == "latency_40p":
            digital_40p_ms = float(res["elapsed_ms"])

    out = {"backend": backend or "legacy_default", "supports_backend_flag": supports_backend,
           "table_f1": round(sum(table_f1s) / max(len(table_f1s), 1), 4) if table_f1s else None,
           "mean_edit_sim": round(sum(edit_sims) / max(len(edit_sims), 1), 4) if edit_sims else None,
           "stage0_mean_ms": round(sum(stage0_vals) / max(len(stage0_vals), 1), 2) if stage0_vals else None,
           "digital_40p_ms": digital_40p_ms}
    for k, (ok, tot) in scores.items():
        out[f"{k}_acc"] = round(ok / tot, 4) if tot else None
    return out


_DOCLING_DRIVER = (
    "import json, pathlib, sys, time\n"
    "from docling.document_converter import DocumentConverter\n"
    "pdfs, out_dir = json.loads(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
    "out_dir.mkdir(parents=True, exist_ok=True)\n"
    "conv, per_pdf, tot_chars, tot_tabs, tot_pages = DocumentConverter(), [], 0, 0, 0\n"
    "t_all = time.perf_counter()\n"
    "for idx, pdf in enumerate(pdfs):\n"
    "    t0 = time.perf_counter()\n"
    "    res = conv.convert(pdf)\n"
    "    md = res.document.export_to_markdown() if hasattr(res.document, 'export_to_markdown') else str(res.document)\n"
    "    ntab = len(getattr(res.document, 'tables', []) or [])\n"
    "    npages = len(getattr(res.document, 'pages', {}) or {}) or 1\n"
    "    (out_dir / f'docling_{idx:03d}.md').write_text(md, encoding='utf-8')\n"
    "    dt = round((time.perf_counter() - t0) * 1000.0, 2)\n"
    "    tot_chars += len(md); tot_tabs += ntab; tot_pages += npages\n"
    "    per_pdf.append({'pdf': pdf, 'pages': npages, 'chars': len(md), 'tables': ntab, 'elapsed_ms': dt})\n"
    "wall = round((time.perf_counter() - t_all) * 1000.0, 2)\n"
    "print(json.dumps({'pdfs_evaluated': len(per_pdf), 'pages_evaluated': tot_pages, 'total_chars': tot_chars,\n"
    "                  'tables_extracted': tot_tabs, 'elapsed_ms': wall,\n"
    "                  'mean_ms_per_pdf': round(wall / max(len(per_pdf), 1), 2), 'per_pdf': per_pdf}))\n"
)

_MARKER_DRIVER = (
    "import json, pathlib, sys, time\n"
    "from marker.converters.pdf import PdfConverter\n"
    "from marker.models import create_model_dict\n"
    "from marker.output import text_from_rendered\n"
    "pdfs, out_dir = json.loads(sys.argv[1]), pathlib.Path(sys.argv[2])\n"
    "out_dir.mkdir(parents=True, exist_ok=True)\n"
    "conv, per_pdf, tot_chars, tot_pages = PdfConverter(artifact_dict=create_model_dict()), [], 0, 0\n"
    "t_all = time.perf_counter()\n"
    "for idx, pdf in enumerate(pdfs):\n"
    "    t0 = time.perf_counter()\n"
    "    rendered = conv(pdf)\n"
    "    md, meta, _ = text_from_rendered(rendered)\n"
    "    npages = len((meta or {}).get('page_stats', [])) or 1\n"
    "    (out_dir / f'marker_{idx:03d}.md').write_text(md, encoding='utf-8')\n"
    "    dt = round((time.perf_counter() - t0) * 1000.0, 2)\n"
    "    tot_chars += len(md); tot_pages += npages\n"
    "    per_pdf.append({'pdf': pdf, 'pages': npages, 'chars': len(md), 'elapsed_ms': dt})\n"
    "wall = round((time.perf_counter() - t_all) * 1000.0, 2)\n"
    "print(json.dumps({'pdfs_evaluated': len(per_pdf), 'pages_evaluated': tot_pages, 'total_chars': tot_chars,\n"
    "                  'elapsed_ms': wall, 'mean_ms_per_pdf': round(wall / max(len(per_pdf), 1), 2),\n"
    "                  'per_pdf': per_pdf}))\n"
)


def run_external_baseline(
    name: str,
    exe: str | None,
    pdfs: list[str],
    work_dir: Path,
    *,
    skip_gpu: bool = False,
) -> dict:
    """Execute real baseline evaluation in isolated venv (docling/marker) or local CUDA (typhoon)."""
    if name in ("typhoon-3b-qat", "typhoon-2b"):
        if skip_gpu:
            return {
                "baseline": name, "status": "skipped", "reason": "skip_gpu_baselines_flag",
                "pdfs_evaluated": 0, "pages_evaluated": 0,
            }
        try:
            import gc
            import torch

            if not torch.cuda.is_available():
                return {
                    "baseline": name, "status": "unavailable", "reason": "cuda_unavailable",
                    "pdfs_evaluated": 0, "pages_evaluated": 0,
                }
        except ImportError:
            return {
                "baseline": name, "status": "unavailable", "reason": "torch_not_installed",
                "pdfs_evaluated": 0, "pages_evaluated": 0,
            }
        out_dir = work_dir / f"baseline_{name.replace('-', '_')}"
        out_dir.mkdir(parents=True, exist_ok=True)
        per_pdf, tot_chars, tot_tabs, tot_pages = [], 0, 0, 0
        t_all = time.perf_counter()
        try:
            for idx, pdf in enumerate(pdfs):
                res = ocr_runner.extract_pdf(
                    pdf, str(out_dir / f"pdf_{idx:03d}"),
                    mode="vlm", profile="workstation", backend="apache", vlm_backend=name,
                )
                vlm_info = res.get("vlm") or {}
                vlm_eng = str(vlm_info.get("engine") or "")
                if not vlm_info.get("vlm_executed") or "local_fallback" in vlm_eng.lower():
                    reason = vlm_info.get("reason") or f"vlm_not_executed:engine={vlm_eng or 'none'}"
                    return {
                        "baseline": name, "status": "failed", "error": reason,
                        "pdfs_evaluated": len(per_pdf), "pages_evaluated": tot_pages,
                    }
                npages = int(res.get("pages_processed", 0))
                tot_pages += npages
                tot_chars += int(res.get("total_chars", 0))
                tot_tabs += int(res.get("tables_extracted", 0))
                per_pdf.append({
                    "pdf": pdf, "pages": npages, "vlm_engine": vlm_eng,
                    "chars": int(res.get("total_chars", 0)),
                    "tables": int(res.get("tables_extracted", 0)),
                    "elapsed_ms": float(res.get("elapsed_ms", 0.0)),
                })
            wall = round((time.perf_counter() - t_all) * 1000.0, 2)
            return {
                "baseline": name, "status": "ok",
                "pdfs_evaluated": len(per_pdf), "pages_evaluated": tot_pages,
                "total_chars": tot_chars, "tables_extracted": tot_tabs,
                "elapsed_ms": wall, "mean_ms_per_pdf": round(wall / max(len(per_pdf), 1), 2),
                "per_pdf": per_pdf,
            }
        except Exception as exc:
            return {
                "baseline": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
                "pdfs_evaluated": len(per_pdf), "pages_evaluated": tot_pages,
            }
        finally:
            if hasattr(ocr_runner, "unload_vlm_models"):
                ocr_runner.unload_vlm_models()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if name not in ("docling", "marker"):
        return {
            "baseline": name, "status": "failed",
            "reason": f"unsupported_baseline:{name}", "pdfs_evaluated": 0, "pages_evaluated": 0,
        }
    if not exe or not Path(exe).is_file():
        return {
            "baseline": name, "status": "unavailable",
            "reason": "missing_external_venv_python", "pdfs_evaluated": 0, "pages_evaluated": 0,
        }

    driver = _DOCLING_DRIVER if name == "docling" else _MARKER_DRIVER
    out_dir = work_dir / f"baseline_{name}"
    try:
        proc = subprocess.run(
            [exe, "-B", "-c", driver, json.dumps(pdfs), str(out_dir)],
            capture_output=True, text=True, check=False, timeout=600,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        return {
            "baseline": name, "status": "failed", "error": f"{type(exc).__name__}: {exc}",
            "pdfs_evaluated": 0, "pages_evaluated": 0,
        }
    if proc.returncode != 0:
        return {
            "baseline": name, "status": "failed", "returncode": proc.returncode,
            "error": (proc.stderr or proc.stdout).strip()[:400],
            "pdfs_evaluated": 0, "pages_evaluated": 0,
        }
    try:
        metrics = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception as exc:
        return {
            "baseline": name, "status": "failed", "error": f"invalid_baseline_json:{exc}",
            "pdfs_evaluated": 0, "pages_evaluated": 0,
        }
    if int(metrics.get("pdfs_evaluated", 0)) != len(pdfs):
        return {
            "baseline": name, "status": "failed",
            "error": f"evaluated_{metrics.get('pdfs_evaluated')}_of_{len(pdfs)}", **metrics,
        }
    return {"baseline": name, "status": "ok", **metrics}


def main():
    parser = argparse.ArgumentParser(description="Open AEC/EIA benchmark suite for XOCR v3.0.0.")
    parser.add_argument("--bench-dir", default=None)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--fetch-us-gov", action="store_true")
    parser.add_argument("--baselines", default="")
    parser.add_argument("--docling-python", default=None)
    parser.add_argument("--marker-python", default=None)
    parser.add_argument("--skip-gpu-baselines", action="store_true")
    parser.add_argument("--strict-baselines", action="store_true")
    args = parser.parse_args()

    bench_dir = resolve_bench_dir(args.bench_dir)
    all_corpus_items = generate_synthetic_aec_corpus(bench_dir / "synthetic_aec")
    full_inventory = _build_corpus_artifact_inventory(all_corpus_items)

    corpus_items = list(all_corpus_items)
    if args.smoke > 0:
        picked, seen = [], set()
        for it in corpus_items:
            if it["category"] not in seen:
                seen.add(it["category"])
                picked.append(it)
        corpus_items = (picked + [x for x in corpus_items if x not in picked])[: args.smoke]

    us_gov = {sid: fetch_public_domain_pdf(url, bench_dir / "us_gov" / f"{sid}.pdf")
              for sid, _skey, url in CURATED_US_GOV_PDFS} if args.fetch_us_gov else {}
    manifest_path = write_license_manifest(bench_dir, full_inventory, us_gov=us_gov)

    supports_backend = "backend" in inspect.signature(ocr_runner.extract_pdf).parameters
    work_dir = bench_dir / "work"
    results = {str(b or "default"): evaluate_xocr_backend(corpus_items, b, work_dir)
               for b in (["apache", "pymupdf"] if supports_backend else [None])}
    zero_fitz = check_zero_fitz_subprocess(corpus_items[0]["pdf"], str(work_dir / "zero_fitz_probe")) if (
        supports_backend and corpus_items) else None
    ratio = None
    if "apache" in results and "pymupdf" in results:
        a_ms, p_ms = results["apache"].get("digital_40p_ms"), results["pymupdf"].get("digital_40p_ms")
        if a_ms and p_ms:
            ratio = round(a_ms / max(p_ms, 0.1), 3)

    baselines_out = {
        b.strip(): run_external_baseline(
            b.strip(),
            args.docling_python if b.strip() == "docling" else args.marker_python,
            [it["pdf"] for it in corpus_items],
            work_dir,
            skip_gpu=args.skip_gpu_baselines,
        )
        for b in args.baselines.split(",") if b.strip()
    }
    zero_fitz_ok = True if zero_fitz is None else bool(zero_fitz.get("passed"))
    b_statuses = [v.get("status") for v in baselines_out.values()]
    any_failed = (not zero_fitz_ok) or any(s == "failed" for s in b_statuses)
    any_incomplete = any(s in ("unavailable", "skipped") for s in b_statuses)
    top_status = "failed" if any_failed else ("partial" if any_incomplete else "ok")
    report = {
        "status": top_status,
        "all_baselines_ok": not any_failed and not any_incomplete,
        "bench_dir": str(bench_dir),
        "license_manifest": str(manifest_path),
        "items_evaluated": len(corpus_items),
        "cu_spent": 0,
        "us_gov_fetch": us_gov,
        "xocr_results": results,
        "latency_ratio_40p_apache_vs_pymupdf": ratio,
        "zero_fitz_apache_probe": zero_fitz,
        "baselines": baselines_out,
    }
    (bench_dir / "open_aec_benchmark_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if any_failed or (args.strict_baselines and any_incomplete):
        sys.exit(1)


if __name__ == "__main__":
    main()
