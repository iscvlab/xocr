"""Pure-Python Apache-2.0 vector-grid and 3-rule booktabs table extractor."""

import re
import sys
from typing import Any, Callable, Union

sys.dont_write_bytecode = True


_CAPTION_RE = re.compile(
    r"(?:^|\n)\s*(?:Table|Tab\.|ตาราง)\s*(?:\d+[A-Za-z]?|[IVXLCDM]+)?\s*[:.|\-–—\s]",
    re.IGNORECASE,
)
_STRICT_CAPTION_RE = re.compile(
    r"(?:^|\n)\s*(?:Table|Tab\.|ตาราง)\s*(?:\d+[A-Za-z]?|[IVXLCDM]+)\s*[:.|\-–—\s]",
    re.IGNORECASE,
)
_NON_TABLE_RE = re.compile(r"^(Algorithm|Figure|Fig\.)\b", re.IGNORECASE)


def _builtin_clean_rows_with_meta(raw_rows: list) -> tuple[list, list[int]]:
    """Fallback table cleaner matching ocr_runner._clean_table_rows_with_meta."""
    if not raw_rows:
        return [], []
    rows = []
    for raw_r in raw_rows:
        if not raw_r:
            continue
        norm_r = []
        has_val = False
        for cell in raw_r:
            val = re.sub(r"\s{2,}", " ", str(cell or "").replace("\n", " ").strip())
            if val:
                has_val = True
            norm_r.append(val)
        if has_val:
            rows.append(norm_r)
    if len(rows) < 2:
        return [], []
    ncol = max(len(r) for r in rows)
    keep_cols = [ci for ci in range(ncol) if any(ci < len(r) and r[ci] for r in rows)]
    if len(keep_cols) < 2:
        return [], []
    pruned = [[r[ci] if ci < len(r) else "" for ci in keep_cols] for r in rows]
    multi_col_rows = sum(1 for r in pruned if sum(1 for c in r if c) >= 2)
    if multi_col_rows < 2 or (multi_col_rows / len(pruned)) < 0.60:
        return [], []
    total_cells = len(pruned) * len(keep_cols)
    raw_total = max(1, len(raw_rows) * ncol)
    filled_cells = sum(1 for r in pruned for c in r if c)
    if total_cells > 0 and (
        (filled_cells / total_cells) < 0.52 or (filled_cells / raw_total) < 0.32
    ):
        return [], []
    return pruned, keep_cols


def _builtin_find_booktabs_rule_bboxes(page: Any, drawings: Union[list, None] = None) -> list:
    """Detect LaTeX booktabs 3-rule horizontal clusters."""
    if drawings is None:
        try:
            drawings = page.get_drawings() or []
        except Exception:
            return []
    h_rules = []
    for drw in drawings:
        rect = drw.get("rect")
        if not rect:
            continue
        w = float(rect.x1) - float(rect.x0)
        h = float(rect.y1) - float(rect.y0)
        if w >= 200.0 and h <= 4.5:
            h_rules.append([float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)])
    if len(h_rules) < 3:
        return []
    h_rules.sort(key=lambda r: (r[1], r[0]))
    clusters = []
    for rule in h_rules:
        placed = False
        for cl in clusters:
            if (
                abs(rule[0] - cl["x0"]) < 25.0
                and abs(rule[2] - cl["x1"]) < 25.0
                and 0.0 <= (rule[1] - cl["last_y"]) < 240.0
            ):
                if (rule[1] - cl["last_y"]) > 3.5:
                    cl["rule_count"] += 1
                cl["y1"] = max(cl["y1"], rule[3])
                cl["last_y"] = rule[3]
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "x0": rule[0],
                    "y0": rule[1],
                    "x1": rule[2],
                    "y1": rule[3],
                    "last_y": rule[3],
                    "rule_count": 1,
                }
            )
    return [
        [cl["x0"], cl["y0"], cl["x1"], cl["y1"]]
        for cl in clusters
        if cl["rule_count"] >= 3 and (cl["y1"] - cl["y0"]) >= 25.0
    ]


def _pt_xy(pt: Any) -> tuple[float, float]:
    if hasattr(pt, "x"):
        return float(pt.x), float(pt.y)
    return float(pt[0]), float(pt[1])


def _extract_hv_segments(drawings: list) -> tuple[list, list]:
    """Extract horizontal and vertical rule segments from stroked paths and thin filled rects."""
    h_segs = []
    v_segs = []
    for drw in drawings:
        dtype = drw.get("type")
        rect = drw.get("rect")
        if dtype == "f":
            if rect:
                x0, y0, x1, y1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
                lo_x, hi_x = min(x0, x1), max(x0, x1)
                lo_y, hi_y = min(y0, y1), max(y0, y1)
                w, h = hi_x - lo_x, hi_y - lo_y
                if h <= 4.5 and w >= 25.0:
                    h_segs.append((lo_x, hi_x, 0.5 * (lo_y + hi_y)))
                elif w <= 4.5 and h >= 12.0:
                    v_segs.append((lo_y, hi_y, 0.5 * (lo_x + hi_x)))
            continue

        items = drw.get("items") or ()
        if not items and rect:
            x0, y0, x1, y1 = float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)
            lo_x, hi_x = min(x0, x1), max(x0, x1)
            lo_y, hi_y = min(y0, y1), max(y0, y1)
            w, h = hi_x - lo_x, hi_y - lo_y
            if h <= 4.5 and w >= 25.0:
                h_segs.append((lo_x, hi_x, 0.5 * (lo_y + hi_y)))
            elif w <= 4.5 and h >= 12.0:
                v_segs.append((lo_y, hi_y, 0.5 * (lo_x + hi_x)))
            continue

        for item in items:
            if not item:
                continue
            op = item[0]
            if op == "l" and len(item) >= 3:
                x0, y0 = _pt_xy(item[1])
                x1, y1 = _pt_xy(item[2])
                dx = abs(x1 - x0)
                dy = abs(y1 - y0)
                if dy <= 4.5 and dx >= 25.0:
                    h_segs.append((min(x0, x1), max(x0, x1), 0.5 * (y0 + y1)))
                elif dx <= 4.5 and dy >= 12.0:
                    v_segs.append((min(y0, y1), max(y0, y1), 0.5 * (x0 + x1)))
            elif op == "re" and len(item) >= 2:
                r = item[1]
                rx0, ry0, rx1, ry1 = float(r.x0), float(r.y0), float(r.x1), float(r.y1)
                lo_x, hi_x = min(rx0, rx1), max(rx0, rx1)
                lo_y, hi_y = min(ry0, ry1), max(ry0, ry1)
                rw, rh = hi_x - lo_x, hi_y - lo_y
                if rw >= 25.0:
                    h_segs.append((lo_x, hi_x, lo_y))
                    h_segs.append((lo_x, hi_x, hi_y))
                if rh >= 12.0:
                    v_segs.append((lo_y, hi_y, lo_x))
                    v_segs.append((lo_y, hi_y, hi_x))
    return h_segs, v_segs


def _merge_collinear_spans(segs: list, tol: float = 2.5) -> list:
    """Merge collinear segments (a, b, ortho_pos) within tolerance."""
    if not segs:
        return []
    ordered = sorted(segs, key=lambda s: (s[2], s[0]))
    clusters: list[list[Any]] = []
    for a, b, pos in ordered:
        placed = False
        for cl in reversed(clusters):
            if abs(pos - cl[2]) <= tol:
                if max(a, cl[0]) <= min(b, cl[1]) + tol:
                    cl[0] = min(cl[0], a)
                    cl[1] = max(cl[1], b)
                    cl[2] = 0.5 * (cl[2] + pos)
                    placed = True
                    break
            elif pos - cl[2] > tol:
                break
        if not placed:
            clusters.append([a, b, pos])
    return [(cl[0], cl[1], cl[2]) for cl in clusters]


def _cluster_1d(vals: list[float], tol: float = 2.5) -> list[float]:
    if not vals:
        return []
    s = sorted(vals)
    groups = [[s[0]]]
    for v in s[1:]:
        if v - groups[-1][-1] <= tol:
            groups[-1].append(v)
        else:
            groups.append([v])
    return [sum(g) / float(len(g)) for g in groups]


def _collect_horiz_spans(pdict: dict) -> list[dict]:
    """Flatten horizontal text spans from page.get_text('dict')."""
    spans = []
    for blk in (pdict or {}).get("blocks") or ():
        if blk.get("type", 0) != 0:
            continue
        for ln in blk.get("lines") or ():
            d = ln.get("dir") or (1.0, 0.0)
            if float(d[0]) < 0.85:
                continue
            for sp in ln.get("spans") or ():
                txt = str(sp.get("text") or "")
                if not txt.strip():
                    continue
                sb = sp.get("bbox") or ln.get("bbox")
                if not sb or len(sb) != 4:
                    continue
                x0, y0, x1, y1 = float(sb[0]), float(sb[1]), float(sb[2]), float(sb[3])
                fsz = float(sp.get("size") or 10.0)
                spans.append(
                    {
                        "x0": min(x0, x1),
                        "y0": min(y0, y1),
                        "x1": max(x0, x1),
                        "y1": max(y0, y1),
                        "cx": 0.5 * (x0 + x1),
                        "cy": 0.5 * (y0 + y1),
                        "text": txt,
                        "size": max(4.0, fsz),
                    }
                )
    return spans


def _join_cell_spans(cell_spans: list[dict]) -> str:
    if not cell_spans:
        return ""
    ordered = sorted(cell_spans, key=lambda s: (round(s["y0"], 1), s["x0"]))
    parts = [ordered[0]["text"].strip()]
    prev = ordered[0]
    for sp in ordered[1:]:
        fref = max(6.0, 0.5 * (prev["size"] + sp["size"]))
        same_line = abs(sp["cy"] - prev["cy"]) <= 0.45 * fref
        gap = sp["x0"] - prev["x1"]
        txt = sp["text"].strip()
        if not txt:
            continue
        if same_line and gap <= 1.5 and not parts[-1].endswith(" "):
            parts.append(txt)
        else:
            parts.append(" " + txt)
        prev = sp
    return re.sub(r"\s{2,}", " ", "".join(parts)).strip()


def _extract_ruled_grid_groups(
    h_spans: list,
    v_spans: list,
    text_spans: list[dict],
    rx0: float,
    pw: float,
    clean_rows_fn: Callable,
) -> list[dict]:
    """Cluster intersecting H/V rules into connected grid components."""
    if len(h_spans) < 3 or len(v_spans) < 3:
        return []

    snap = 2.5
    h_adj: list[list[int]] = [[] for _ in range(len(h_spans))]
    v_adj: list[list[int]] = [[] for _ in range(len(v_spans))]
    for hi, (hx0, hx1, hy) in enumerate(h_spans):
        for vi, (vy0, vy1, vx) in enumerate(v_spans):
            if (hx0 - snap) <= vx <= (hx1 + snap) and (vy0 - snap) <= hy <= (vy1 + snap):
                h_adj[hi].append(vi)
                v_adj[vi].append(hi)

    visited_h = [False] * len(h_spans)
    visited_v = [False] * len(v_spans)
    groups = []

    for start_h in range(len(h_spans)):
        if visited_h[start_h] or not h_adj[start_h]:
            continue
        comp_h = []
        comp_v = []
        queue: list[tuple[str, int]] = [("h", start_h)]
        visited_h[start_h] = True
        while queue:
            kind, idx = queue.pop()
            if kind == "h":
                comp_h.append(h_spans[idx])
                for vi in h_adj[idx]:
                    if not visited_v[vi]:
                        visited_v[vi] = True
                        queue.append(("v", vi))
            else:
                comp_v.append(v_spans[idx])
                for hi in v_adj[idx]:
                    if not visited_h[hi]:
                        visited_h[hi] = True
                        queue.append(("h", hi))

        row_ys = _cluster_1d([h[2] for h in comp_h], tol=2.5)
        col_xs = _cluster_1d([v[2] for v in comp_v], tol=2.5)
        if len(row_ys) < 3 or len(col_xs) < 3:
            continue

        gx0, gx1 = col_xs[0], col_xs[-1]
        gy0, gy1 = row_ys[0], row_ys[-1]
        raw_col_bounds_norm = [
            [
                round(max(0.0, min(1.0, (col_xs[ci] - rx0) / pw)), 4),
                round(max(0.0, min(1.0, (col_xs[ci + 1] - rx0) / pw)), 4),
            ]
            for ci in range(len(col_xs) - 1)
        ]

        nrows = len(row_ys) - 1
        ncols = len(col_xs) - 1
        cell_bins: list[list[list[dict]]] = [
            [[] for _ in range(ncols)] for _ in range(nrows)
        ]
        for sp in text_spans:
            cx, cy = sp["cx"], sp["cy"]
            if not ((gx0 - 2.0) <= cx <= (gx1 + 2.0) and (gy0 - 2.0) <= cy <= (gy1 + 2.0)):
                continue
            r_idx = None
            for ri in range(nrows):
                if (row_ys[ri] - 1.5) <= cy <= (row_ys[ri + 1] + 1.5):
                    r_idx = ri
                    break
            c_idx = None
            for ci in range(ncols):
                if (col_xs[ci] - 1.5) <= cx <= (col_xs[ci + 1] + 1.5):
                    c_idx = ci
                    break
            if r_idx is not None and c_idx is not None:
                cell_bins[r_idx][c_idx].append(sp)

        raw_rows = [
            [_join_cell_spans(cell_bins[ri][ci]) for ci in range(ncols)]
            for ri in range(nrows)
        ]
        if len(raw_rows) >= 5:
            r_fill = sum(1 for r in raw_rows for c in r if c) / max(1, nrows * ncols)
            if r_fill < 0.08:
                continue

        cleaned, _ = clean_rows_fn(raw_rows)
        if not cleaned:
            continue

        groups.append(
            {
                "bbox": [gx0, gy0, gx1, gy1],
                "raw_rows": raw_rows,
                "raw_cols": raw_col_bounds_norm,
                "reextract": False,
                "source": "vector_grid",
            }
        )

    groups.sort(key=lambda g: (g["bbox"][1], g["bbox"][0]))
    return groups


def _extract_booktabs_grid(
    bbox: list[float],
    text_spans: list[dict],
    rx0: float,
    pw: float,
) -> tuple[list[list[str]], list[list[float]]]:
    """Extract 2D rows + pre-pruned column bounds via intra-row span merging & X-projection."""
    bx0, by0, bx1, by1 = bbox
    in_spans = [
        sp
        for sp in text_spans
        if (bx0 - 2.0) <= sp["cx"] <= (bx1 + 2.0) and (by0 - 2.0) <= sp["cy"] <= (by1 + 2.0)
    ]
    if not in_spans:
        return [], []

    in_spans.sort(key=lambda s: (s["cy"], s["x0"]))
    row_groups: list[dict] = []
    for sp in in_spans:
        placed = False
        for rg in reversed(row_groups):
            fref = max(6.0, rg["fsz"], sp["size"])
            if abs(sp["cy"] - rg["cy"]) <= 0.45 * fref:
                rg["spans"].append(sp)
                rg["cy"] = sum(s["cy"] for s in rg["spans"]) / float(len(rg["spans"]))
                rg["fsz"] = max(rg["fsz"], sp["size"])
                placed = True
                break
        if not placed:
            row_groups.append({"cy": sp["cy"], "fsz": sp["size"], "spans": [sp]})

    # Merge adjacent intra-row spans (gap <= 0.5 * fsz) BEFORE X-projection
    merged_rows: list[list[dict]] = []
    all_fsz: list[float] = []
    all_tokens: list[dict] = []
    for rg in row_groups:
        row_sp = sorted(rg["spans"], key=lambda s: s["x0"])
        tokens: list[dict] = []
        for sp in row_sp:
            all_fsz.append(sp["size"])
            if not tokens:
                tokens.append(
                    {
                        "x0": sp["x0"],
                        "x1": sp["x1"],
                        "text": sp["text"].strip(),
                        "size": sp["size"],
                    }
                )
                continue
            prev = tokens[-1]
            fref = max(6.0, 0.5 * (prev["size"] + sp["size"]))
            gap = sp["x0"] - prev["x1"]
            if gap <= 0.5 * fref:
                sep = "" if gap <= 1.5 else " "
                prev["x1"] = max(prev["x1"], sp["x1"])
                prev["text"] = f"{prev['text']}{sep}{sp['text'].strip()}".strip()
                prev["size"] = max(prev["size"], sp["size"])
            else:
                tokens.append(
                    {
                        "x0": sp["x0"],
                        "x1": sp["x1"],
                        "text": sp["text"].strip(),
                        "size": sp["size"],
                    }
                )
        tokens = [t for t in tokens if t["text"]]
        if tokens:
            merged_rows.append(tokens)
            all_tokens.extend(tokens)

    if len(merged_rows) < 2 or not all_tokens:
        return [], []

    all_fsz.sort()
    median_fsz = all_fsz[len(all_fsz) // 2]
    min_col_gap = max(6.0, 0.55 * median_fsz)

    intervals = sorted((t["x0"], t["x1"]) for t in all_tokens)
    col_intervals: list[list[float]] = []
    for x0, x1 in intervals:
        if not col_intervals:
            col_intervals.append([x0, x1])
            continue
        prev = col_intervals[-1]
        if (x0 - prev[1]) < min_col_gap:
            prev[1] = max(prev[1], x1)
        else:
            col_intervals.append([x0, x1])

    if len(col_intervals) < 2:
        return [], []

    raw_col_bounds_norm = [
        [
            round(max(0.0, min(1.0, (ci[0] - rx0) / pw)), 4),
            round(max(0.0, min(1.0, (ci[1] - rx0) / pw)), 4),
        ]
        for ci in col_intervals
    ]

    raw_rows: list[list[str]] = []
    for tokens in merged_rows:
        row_cells = [""] * len(col_intervals)
        for tok in tokens:
            tc = 0.5 * (tok["x0"] + tok["x1"])
            best_ci = 0
            best_score = -1e9
            for ci_idx, (cx0, cx1) in enumerate(col_intervals):
                ov = min(cx1, tok["x1"]) - max(cx0, tok["x0"])
                dist = abs(tc - 0.5 * (cx0 + cx1))
                score = ov - 0.05 * dist
                if score > best_score:
                    best_score = score
                    best_ci = ci_idx
            row_cells[best_ci] = (
                f"{row_cells[best_ci]} {tok['text']}".strip()
                if row_cells[best_ci]
                else tok["text"]
            )
        raw_rows.append(row_cells)

    return raw_rows, raw_col_bounds_norm


def extract_tables_from_apache_page(
    page: Any,
    raw_text: str = "",
    drawings: Union[list, None] = None,
    return_meta: bool = False,
    clean_rows_fn: Union[Callable, None] = None,
    find_booktabs_fn: Union[Callable, None] = None,
) -> list:
    """Extract ruled-grid and 3-rule booktabs tables from a PdfPageHandle."""
    if clean_rows_fn is None:
        clean_rows_fn = _builtin_clean_rows_with_meta
    if find_booktabs_fn is None:
        find_booktabs_fn = _builtin_find_booktabs_rule_bboxes

    if drawings is None:
        try:
            drawings = page.get_drawings() or []
        except Exception:
            drawings = []

    if not drawings:
        return []

    h_rules_cnt = 0
    g_rects_cnt = 0
    for drw in drawings:
        rect = drw.get("rect")
        if not rect:
            continue
        w = float(rect.x1) - float(rect.x0)
        h = float(rect.y1) - float(rect.y0)
        if w >= 150.0 and h <= 5.0:
            h_rules_cnt += 1
        elif w >= 25.0 and h >= 10.0 and drw.get("type") != "f":
            g_rects_cnt += 1

    if h_rules_cnt < 3 and g_rects_cnt < 8:
        return []

    if (
        len(drawings) > 200
        and g_rects_cnt < 12
        and not _CAPTION_RE.search(raw_text or "")
    ):
        return []

    rx0 = float(page.rect.x0)
    ry0 = float(page.rect.y0)
    pw = max(1.0, float(abs(page.rect.width)))
    ph = max(1.0, float(abs(page.rect.height)))

    pdict = page.get_text("dict") or {}
    text_spans = _collect_horiz_spans(pdict)

    raw_h, raw_v = _extract_hv_segments(drawings)
    h_spans = _merge_collinear_spans(raw_h, tol=2.5)
    v_spans = _merge_collinear_spans(raw_v, tol=2.5)
    groups = _extract_ruled_grid_groups(
        h_spans, v_spans, text_spans, rx0, pw, clean_rows_fn
    )

    for rbox in find_booktabs_fn(page, drawings=drawings) or ():
        matched = False
        for grp in groups:
            gbox = grp["bbox"]
            y_overlap = min(gbox[3], rbox[3]) - max(gbox[1], rbox[1])
            if (
                abs(gbox[0] - rbox[0]) < 25.0
                and abs(gbox[2] - rbox[2]) < 25.0
                and y_overlap > -15.0
            ):
                if rbox[1] < gbox[1] - 4.0 or rbox[3] > gbox[3] + 4.0:
                    grp["bbox"] = [
                        min(gbox[0], rbox[0]),
                        min(gbox[1], rbox[1]),
                        max(gbox[2], rbox[2]),
                        max(gbox[3], rbox[3]),
                    ]
                    grp["reextract"] = True
                    grp["source"] = "booktabs"
                matched = True
                break
        if not matched:
            near_clip = (0.0, rbox[1] - 48.0, pw, rbox[3] + 48.0)
            top_clip = (rbox[0], rbox[1], rbox[2], rbox[1] + 24.0)
            near_txt = page.get_text("text", clip=near_clip) or ""
            top_txt = (page.get_text("text", clip=top_clip) or "").strip()
            if _STRICT_CAPTION_RE.search(near_txt) and not _NON_TABLE_RE.match(top_txt):
                groups.append(
                    {
                        "bbox": list(rbox),
                        "raw_rows": [],
                        "raw_cols": [],
                        "reextract": True,
                        "source": "booktabs",
                    }
                )

    groups.sort(key=lambda g: (g["bbox"][1], g["bbox"][0]))

    extracted = []
    for grp in groups:
        if grp["reextract"] or not grp["raw_rows"]:
            cand_rows, cand_raw_cols = _extract_booktabs_grid(
                grp["bbox"], text_spans, rx0, pw
            )
            cand_src = "booktabs"
        else:
            cand_rows = grp["raw_rows"]
            cand_raw_cols = grp["raw_cols"]
            cand_src = grp["source"]

        if not cand_rows:
            continue
        cleaned, keep_cols = clean_rows_fn(cand_rows)
        if not cleaned:
            continue

        if return_meta:
            cand_box = grp["bbox"]
            raw_ncol = max((len(r) for r in cand_rows if r), default=len(cleaned[0]))
            if not cand_raw_cols or len(cand_raw_cols) < raw_ncol:
                bx0, bx1 = float(cand_box[0]), float(cand_box[2])
                bw = max(1.0, bx1 - bx0)
                cand_raw_cols = [
                    [
                        round(max(0.0, min(1.0, (bx0 + (ci / float(raw_ncol)) * bw - rx0) / pw)), 4),
                        round(max(0.0, min(1.0, (bx0 + ((ci + 1) / float(raw_ncol)) * bw - rx0) / pw)), 4),
                    ]
                    for ci in range(raw_ncol)
                ]
            col_bounds_norm = [
                cand_raw_cols[ci] for ci in keep_cols if ci < len(cand_raw_cols)
            ]
            norm_bbox = [
                round(max(0.0, min(1.0, (float(cand_box[0]) - rx0) / pw)), 4),
                round(max(0.0, min(1.0, (float(cand_box[1]) - ry0) / ph)), 4),
                round(max(0.0, min(1.0, (float(cand_box[2]) - rx0) / pw)), 4),
                round(max(0.0, min(1.0, (float(cand_box[3]) - ry0) / ph)), 4),
            ]
            extracted.append(
                {
                    "rows": cleaned,
                    "bbox": [round(float(v), 2) for v in cand_box],
                    "norm_bbox": norm_bbox,
                    "col_bounds_norm": col_bounds_norm,
                    "raw_col_bounds_norm": cand_raw_cols,
                    "keep_cols": keep_cols,
                    "source": cand_src,
                }
            )
        else:
            extracted.append(cleaned)

    return extracted
