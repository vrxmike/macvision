"""Unified image/PDF loading and macOS Quartz/CoreImage/Vision coordinate utilities."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Iterator

import Quartz
from Foundation import NSData, NSURL
from PIL import Image

IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".heic",
    ".heif",
    ".tif",
    ".tiff",
    ".bmp",
    ".gif",
}
PDF_EXTENSIONS = {".pdf"}


def collect_inputs(
    paths: list[Path],
    *,
    recursive: bool = True,
    include_pdfs: bool = False,
) -> list[Path]:
    """Expand files and directories into a sorted, deduplicated list of supported paths."""
    allowed = IMAGE_EXTENSIONS | (PDF_EXTENSIONS if include_pdfs else set())
    found: list[Path] = []
    seen: set[Path] = set()

    for raw in paths:
        p = raw.expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {raw}")
        if p.is_file():
            if p.suffix.lower() not in allowed:
                raise ValueError(
                    f"Unsupported file type '{p.suffix}' for {p}. "
                    f"Supported: {', '.join(sorted(allowed))}"
                )
            if p not in seen:
                seen.add(p)
                found.append(p)
        elif p.is_dir():
            iterator = p.rglob("*") if recursive else p.glob("*")
            for child in sorted(iterator):
                if child.is_file() and child.suffix.lower() in allowed:
                    resolved = child.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append(resolved)

    return found


def pil_to_cgimage(img: Image.Image):
    """Convert a PIL Image to an in-memory Quartz CGImage without writing to disk."""
    buf = io.BytesIO()
    if img.mode not in ("RGB", "RGBA"):
        img = img.convert("RGB")
    img.save(buf, format="PNG")
    raw = buf.getvalue()
    data = NSData.dataWithBytes_length_(raw, len(raw))
    src = Quartz.CGImageSourceCreateWithData(data, None)
    if src is None:
        raise RuntimeError("Failed to create CGImageSource from in-memory PNG bytes.")
    cg = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    if cg is None:
        raise RuntimeError("Failed to decode CGImage from in-memory PNG bytes.")
    return cg


def load_image_cgimage(path: Path):
    """Load an image file into a Quartz CGImage and return (cg_image, (width, height))."""
    url = NSURL.fileURLWithPath_(str(path))
    src = Quartz.CGImageSourceCreateWithURL(url, None)
    cg = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None) if src is not None else None

    if cg is None:
        # Fallback through Pillow (handles exotic WebP/Pillow-supported encodings)
        with Image.open(path) as im:
            im.load()
            cg = pil_to_cgimage(im)

    w = int(Quartz.CGImageGetWidth(cg))
    h = int(Quartz.CGImageGetHeight(cg))
    return cg, (w, h)


def render_pdf_pages_to_cgimages(
    path: Path,
    *,
    dpi: int = 200,
) -> Iterator[tuple[int, object, tuple[int, int]]]:
    """Render each page of a PDF into a CGImage in memory using Quartz.PDFDocument."""
    url = NSURL.fileURLWithPath_(str(path))
    doc = Quartz.PDFDocument.alloc().initWithURL_(url)
    if doc is None:
        raise RuntimeError(f"Failed to open PDF document: {path}")

    scale = dpi / 72.0
    cs = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
    page_count = int(doc.pageCount())

    for idx in range(page_count):
        page = doc.pageAtIndex_(idx)
        bounds = page.boundsForBox_(Quartz.kPDFDisplayBoxMediaBox)
        w = max(1, int(round(bounds.size.width * scale)))
        h = max(1, int(round(bounds.size.height * scale)))

        ctx = Quartz.CGBitmapContextCreate(
            None,
            w,
            h,
            8,
            0,
            cs,
            Quartz.kCGImageAlphaPremultipliedLast,
        )
        if ctx is None:
            raise RuntimeError(f"Failed to create bitmap context for PDF page {idx + 1}")

        # White background so transparent PDFs OCR cleanly
        Quartz.CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0)
        Quartz.CGContextFillRect(ctx, Quartz.CGRectMake(0, 0, w, h))
        Quartz.CGContextScaleCTM(ctx, scale, scale)
        page.drawWithBox_toContext_(Quartz.kPDFDisplayBoxMediaBox, ctx)
        cg = Quartz.CGBitmapContextCreateImage(ctx)
        yield (idx + 1, cg, (w, h))


def load_cgimages(
    path: Path,
    *,
    pdf_dpi: int = 200,
) -> Iterator[tuple[int | None, object, tuple[int, int]]]:
    """Yield (page_number_or_None, cg_image, (width, height)) for an image or PDF."""
    if path.suffix.lower() in PDF_EXTENSIONS:
        yield from render_pdf_pages_to_cgimages(path, dpi=pdf_dpi)
    else:
        cg, size = load_image_cgimage(path)
        yield (None, cg, size)


def vision_box_to_pixels(bbox, width: int, height: int) -> tuple[int, int, int, int]:
    """Convert Vision normalized bottom-left CGRect to top-left pixel (x0, y0, x1, y1)."""
    x0 = max(0, int(math.floor(bbox.origin.x * width)))
    x1 = min(width, int(math.ceil((bbox.origin.x + bbox.size.width) * width)))
    y0 = max(0, int(math.floor((1.0 - bbox.origin.y - bbox.size.height) * height)))
    y1 = min(height, int(math.ceil((1.0 - bbox.origin.y) * height)))
    return (x0, y0, x1, y1)


def vision_box_to_norm_topleft(bbox) -> tuple[float, float, float, float]:
    """Convert Vision normalized bottom-left CGRect to top-left normalized (x, y, w, h)."""
    x = round(float(bbox.origin.x), 6)
    y = round(float(1.0 - bbox.origin.y - bbox.size.height), 6)
    w = round(float(bbox.size.width), 6)
    h = round(float(bbox.size.height), 6)
    return (x, y, w, h)


def topleft_roi_to_vision(roi: tuple[float, float, float, float]):
    """Convert top-left normalized (x, y, w, h) ROI to Vision bottom-left CGRect."""
    x, y, w, h = roi
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError(f"ROI values must be normalized in [0, 1] with positive w,h: {roi}")
    vx = x
    vy = max(0.0, 1.0 - y - h)
    return Quartz.CGRectMake(vx, vy, w, h)


def pixelbuffer_to_pil(cv_pixel_buffer, *, grayscale: bool = False) -> Image.Image:
    """Convert a CVPixelBuffer to a PIL Image via CoreImage in memory."""
    ci = Quartz.CIImage.imageWithCVPixelBuffer_(cv_pixel_buffer)
    ctx = Quartz.CIContext.context()
    cs = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
    png_data = ctx.PNGRepresentationOfImage_format_colorSpace_options_(
        ci,
        Quartz.kCIFormatRGBA8,
        cs,
        {},
    )
    if png_data is None:
        raise RuntimeError("CoreImage failed to encode CVPixelBuffer to PNG bytes.")
    img = Image.open(io.BytesIO(bytes(png_data)))
    img.load()
    return img.convert("L") if grayscale else img.convert("RGBA")
