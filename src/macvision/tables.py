"""Document & table extraction using VNRecognizeDocumentsRequest + spatial grid fallback."""

from __future__ import annotations

import csv
import io
import statistics
from dataclasses import dataclass

import Vision

from .ocr import TextLine, run_ocr


@dataclass
class ExtractedTable:
    rows: list[list[str]]
    source: str  # "vision_document" or "spatial_grid"

    @property
    def num_rows(self) -> int:
        return len(self.rows)

    @property
    def num_cols(self) -> int:
        return max((len(r) for r in self.rows), default=0)

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "rows": self.rows,
        }


@dataclass
class DocumentTablesResult:
    width: int
    height: int
    transcript: str
    tables: list[ExtractedTable]

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "transcript": self.transcript,
            "tables": [t.to_dict() for t in self.tables],
        }


def _extract_native_document_tables(cg_image) -> tuple[str, list[ExtractedTable]]:
    """Run VNRecognizeDocumentsRequest and extract any native tableRegions."""
    transcript = ""
    tables: list[ExtractedTable] = []

    if not hasattr(Vision, "VNRecognizeDocumentsRequest"):
        return transcript, tables

    req = Vision.VNRecognizeDocumentsRequest.alloc().init()
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, {})
    ok, _err = handler.performRequests_error_([req], None)
    if not ok or not req.results():
        return transcript, tables

    doc = req.results()[0]
    if hasattr(doc, "getTranscript"):
        t = doc.getTranscript()
        if t:
            transcript = str(t)

    if hasattr(doc, "getCRDocumentOutputRegion"):
        region = doc.getCRDocumentOutputRegion()
        if region is not None and hasattr(region, "tableRegions"):
            t_regions = region.tableRegions() or []
            for treg in t_regions:
                parsed = _parse_cr_table_region(treg)
                if parsed:
                    tables.append(ExtractedTable(rows=parsed, source="vision_document"))

    return transcript, tables


def _parse_cr_table_region(treg) -> list[list[str]]:
    """Safely extract 2D rows/cells from a CRTableOutputRegion if present."""
    cells = treg.cells() if hasattr(treg, "cells") else None
    if not cells:
        return []

    grid_map: dict[tuple[int, int], str] = {}
    max_r = 0
    max_c = 0
    for cell in cells:
        r_range = cell.rowRange() if hasattr(cell, "rowRange") else None
        c_range = cell.colRange() if hasattr(cell, "colRange") else None
        text = str(cell.text()) if hasattr(cell, "text") and cell.text() else ""
        if r_range is None or c_range is None:
            continue
        r_idx = int(r_range.location)
        c_idx = int(c_range.location)
        max_r = max(max_r, r_idx)
        max_c = max(max_c, c_idx)
        grid_map[(r_idx, c_idx)] = text.strip()

    if not grid_map:
        return []

    rows: list[list[str]] = []
    for r in range(max_r + 1):
        rows.append([grid_map.get((r, c), "") for c in range(max_c + 1)])
    return rows


def _reconstruct_spatial_table(lines: list[TextLine]) -> list[ExtractedTable]:
    """Reconstruct a 2D table from OCR line bounding boxes via row/column clustering."""
    if len(lines) < 2:
        return []

    heights = [max(1, ln.bbox_px[3] - ln.bbox_px[1]) for ln in lines]
    med_h = statistics.median(heights)
    y_tol = max(6.0, 0.65 * med_h)

    # 1. Group lines into horizontal rows by vertical midpoint
    sorted_by_y = sorted(lines, key=lambda ln: (ln.bbox_px[1] + ln.bbox_px[3]) / 2.0)
    row_clusters: list[list[TextLine]] = []
    row_centers: list[float] = []

    for ln in sorted_by_y:
        cy = (ln.bbox_px[1] + ln.bbox_px[3]) / 2.0
        if row_clusters and abs(cy - row_centers[-1]) <= y_tol:
            row_clusters[-1].append(ln)
            row_centers[-1] = sum(
                (x.bbox_px[1] + x.bbox_px[3]) / 2.0 for x in row_clusters[-1]
            ) / len(row_clusters[-1])
        else:
            row_clusters.append([ln])
            row_centers.append(cy)

    # Keep only rows that have >= 2 cells or align with a multi-column table
    multi_col_rows = [r for r in row_clusters if len(r) >= 2]
    if len(multi_col_rows) < 2:
        return []

    # 2. Discover column x-intervals by merging overlapping [x0, x1] spans across all cells
    all_cells = [ln for r in row_clusters for ln in r]
    spans = sorted((ln.bbox_px[0], ln.bbox_px[2]) for ln in all_cells)
    col_intervals: list[list[int]] = []
    for x0, x1 in spans:
        if col_intervals and x0 <= col_intervals[-1][1] + int(med_h * 0.25):
            col_intervals[-1][1] = max(col_intervals[-1][1], x1)
        else:
            col_intervals.append([x0, x1])

    if len(col_intervals) < 2:
        return []

    def assign_col(ln: TextLine) -> int:
        cx = (ln.bbox_px[0] + ln.bbox_px[2]) / 2.0
        best_i = 0
        best_dist = float("inf")
        for i, (ix0, ix1) in enumerate(col_intervals):
            if ix0 <= cx <= ix1:
                return i
            dist = min(abs(cx - ix0), abs(cx - ix1))
            if dist < best_dist:
                best_dist = dist
                best_i = i
        return best_i

    grid: list[list[str]] = []
    for row in row_clusters:
        row_sorted = sorted(row, key=lambda ln: ln.bbox_px[0])
        cells = [""] * len(col_intervals)
        for ln in row_sorted:
            ci = assign_col(ln)
            cells[ci] = (cells[ci] + " " + ln.text).strip() if cells[ci] else ln.text.strip()
        if any(cells):
            grid.append(cells)

    if len(grid) < 2:
        return []
    return [ExtractedTable(rows=grid, source="spatial_grid")]


def extract_tables(
    cg_image,
    size: tuple[int, int],
    *,
    language_correction: bool = False,
) -> DocumentTablesResult:
    """Extract tables from a CGImage using Vision Documents API with spatial fallback."""
    w, h = size
    transcript, tables = _extract_native_document_tables(cg_image)

    if not tables:
        ocr_res = run_ocr(
            cg_image,
            size,
            fast=False,
            language_correction=language_correction,
        )
        if not transcript:
            transcript = ocr_res.text
        tables = _reconstruct_spatial_table(ocr_res.lines)

    return DocumentTablesResult(
        width=w,
        height=h,
        transcript=transcript,
        tables=tables,
    )


def table_to_markdown(table: ExtractedTable) -> str:
    """Format an ExtractedTable as a GitHub-Flavored Markdown table."""
    if not table.rows:
        return ""
    ncols = table.num_cols
    norm_rows = [r + [""] * (ncols - len(r)) for r in table.rows]
    esc = lambda s: s.replace("|", "\\|").replace("\n", " ")
    header = "| " + " | ".join(esc(c) for c in norm_rows[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(ncols)) + " |"
    body = ["| " + " | ".join(esc(c) for c in row) + " |" for row in norm_rows[1:]]
    return "\n".join([header, sep, *body])


def table_to_csv(table: ExtractedTable) -> str:
    """Format an ExtractedTable as RFC 4180 CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    for row in table.rows:
        writer.writerow(row)
    return buf.getvalue()
