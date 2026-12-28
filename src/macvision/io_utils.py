"""Unified image/PDF loading and macOS Quartz/CoreImage/Vision coordinate utilities."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import math
import mimetypes
from pathlib import Path
import re
import tempfile
from typing import Iterator, Sequence
import urllib.error
from urllib.parse import unquote, urlparse
import urllib.request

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

CONTENT_TYPE_EXT_MAP = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/heic": ".heic",
    "image/heif": ".heif",
    "image/tiff": ".tif",
    "image/bmp": ".bmp",
    "image/x-ms-bmp": ".bmp",
    "image/gif": ".gif",
    "application/pdf": ".pdf",
}

DEFAULT_USER_AGENT = "macvision/0.1 (+https://github.com/vrxmike/macvision)"
_DOWNLOAD_CHUNK_SIZE = 65536


@dataclass(frozen=True)
class ResolvedInput:
    """A resolved CLI/library input pointing to a local file or downloaded temp file."""

    path: Path
    display: str
    is_remote: bool


def is_url(value: str | Path) -> bool:
    """Return True if value is an http:// or https:// URL string."""
    if not isinstance(value, str):
        return False
    parsed = urlparse(value)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _infer_url_extension(url: str, content_type: str | None) -> str:
    """Infer lowercase file extension from a URL path, falling back to Content-Type."""
    known = IMAGE_EXTENSIONS | PDF_EXTENSIONS
    path_ext = Path(unquote(urlparse(url).path)).suffix.lower()
    if path_ext in known:
        return path_ext

    if content_type:
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type in CONTENT_TYPE_EXT_MAP:
            return CONTENT_TYPE_EXT_MAP[media_type]
        guessed = mimetypes.guess_extension(media_type)
        if guessed:
            guessed = guessed.lower()
            if guessed == ".jpe":
                return ".jpg"
            return guessed

    return path_ext


def _safe_stem_from_url(url: str) -> str:
    """Extract a readable, filesystem-safe filename stem from a URL."""
    raw_name = Path(unquote(urlparse(url).path)).stem or "download"
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._-")
    if not safe:
        safe = "download"
    return safe[:80]


def download_url_to_dir(
    url: str,
    dest_dir: Path,
    *,
    allowed: set[str],
    timeout: float = 30.0,
) -> Path:
    """Stream an http(s):// URL into dest_dir, validating extension/content type."""
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_USER_AGENT})
    try:
        resp_ctx = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Failed to download URL (HTTP {exc.code} {exc.reason}): {url}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Failed to download URL ({exc.reason}): {url}") from exc

    with resp_ctx as resp:
        content_type = resp.headers.get("Content-Type") if resp.headers else None
        ext = _infer_url_extension(url, content_type)
        if ext not in allowed:
            raise ValueError(
                f"Unsupported remote file type '{ext or 'unknown'}' "
                f"(Content-Type: {content_type or 'unknown'}) for {url}. "
                f"Supported: {', '.join(sorted(allowed))}"
            )
        stem = _safe_stem_from_url(url)
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:8]
        out_path = dest_dir / f"{stem}_{digest}{ext}"
        with out_path.open("wb") as fh:
            while True:
                chunk = resp.read(_DOWNLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                fh.write(chunk)
        return out_path


@contextmanager
def resolve_inputs(
    inputs: Sequence[str | Path],
    *,
    recursive: bool = True,
    include_pdfs: bool = False,
    timeout: float = 30.0,
) -> Iterator[list[ResolvedInput]]:
    """Resolve local paths, directories, and http(s):// URLs into local readable files.

    Remote URLs are downloaded to a temporary directory that is automatically removed
    when the context exits. Duplicate URLs and resolved local paths are deduplicated
    while preserving order.
    """
    allowed = IMAGE_EXTENSIONS | (PDF_EXTENSIONS if include_pdfs else set())
    has_remote = any(is_url(item) for item in inputs)

    with tempfile.TemporaryDirectory(prefix="macvision_url_") if has_remote else _nullcontext() as tmp:
        tmp_dir = Path(tmp) if tmp is not None else None
        resolved: list[ResolvedInput] = []
        seen_urls: set[str] = set()
        seen_paths: set[Path] = set()

        for raw in inputs:
            if is_url(raw):
                assert isinstance(raw, str)
                if raw in seen_urls:
                    continue
                seen_urls.add(raw)
                assert tmp_dir is not None
                dl_path = download_url_to_dir(raw, tmp_dir, allowed=allowed, timeout=timeout)
                resolved.append(ResolvedInput(path=dl_path, display=raw, is_remote=True))
            else:
                local_files = collect_inputs(
                    [Path(raw)],
                    recursive=recursive,
                    include_pdfs=include_pdfs,
                )
                for p in local_files:
                    if p not in seen_paths:
                        seen_paths.add(p)
                        resolved.append(ResolvedInput(path=p, display=str(p), is_remote=False))

        yield resolved


@contextmanager
def _nullcontext() -> Iterator[None]:
    yield None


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
