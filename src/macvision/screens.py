"""Universal quadrilateral detection, CoreImage perspective rectification, and UI layout analysis."""

from __future__ import annotations

from dataclasses import dataclass
import io
import math
from pathlib import Path
from typing import Mapping, Sequence

import Quartz
import Vision
from PIL import Image, ImageDraw

from .io_utils import load_image_cgimage, pil_to_cgimage
from .ocr import run_ocr

Point = tuple[float, float]
Quad = tuple[Point, Point, Point, Point]  # (tl, tr, br, bl) in top-left pixel coords

_OVERLAY_COLORS: tuple[tuple[int, int, int, int], ...] = (
    (16, 185, 129, 255),   # emerald
    (56, 189, 248, 255),   # sky
    (250, 204, 21, 255),   # amber
    (244, 63, 94, 255),    # rose
    (167, 139, 250, 255),  # violet
    (251, 146, 60, 255),   # orange
)


@dataclass(frozen=True)
class DetectedRect:
    """A quadrilateral detected by VNDetectRectanglesRequest (top-left pixel coords)."""

    confidence: float
    tl: Point
    tr: Point
    br: Point
    bl: Point

    def as_quad(self) -> Quad:
        return (self.tl, self.tr, self.br, self.bl)

    def to_dict(self) -> dict:
        return {
            "confidence": round(self.confidence, 4),
            "tl": [round(self.tl[0], 1), round(self.tl[1], 1)],
            "tr": [round(self.tr[0], 1), round(self.tr[1], 1)],
            "br": [round(self.br[0], 1), round(self.br[1], 1)],
            "bl": [round(self.bl[0], 1), round(self.bl[1], 1)],
        }


def parse_quad(spec: str) -> Quad:
    """Parse 'tl_x,tl_y,tr_x,tr_y,br_x,br_y,bl_x,bl_y' in pixel coordinates."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 8:
        raise ValueError(
            f"Quad must have 8 comma-separated numbers (tl_x,tl_y,tr_x,tr_y,br_x,br_y,bl_x,bl_y): {spec}"
        )
    vals = [float(p) for p in parts]
    return (
        (vals[0], vals[1]),
        (vals[2], vals[3]),
        (vals[4], vals[5]),
        (vals[6], vals[7]),
    )


def parse_named_quad(spec: str) -> tuple[str, Quad]:
    """Parse 'NAME=tl_x,tl_y,tr_x,tr_y,br_x,br_y,bl_x,bl_y'."""
    if "=" not in spec:
        raise ValueError(f"Expected 'NAME=x1,y1,x2,y2,x3,y3,x4,y4', got: {spec}")
    name, coords = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Screen name cannot be empty in: {spec}")
    return name, parse_quad(coords)


def parse_named_size(spec: str) -> tuple[str, tuple[int, int]]:
    """Parse 'NAME=WxH' (e.g. 'laptop=2560x1600')."""
    if "=" not in spec or "x" not in spec.lower():
        raise ValueError(f"Expected 'NAME=WxH', got: {spec}")
    name, dims = spec.split("=", 1)
    w_s, h_s = dims.lower().split("x", 1)
    name = name.strip()
    w, h = int(w_s.strip()), int(h_s.strip())
    if not name or w <= 0 or h <= 0:
        raise ValueError(f"Invalid named size spec: {spec}")
    return name, (w, h)


def infer_quad_size(quad: Quad, *, scale: float = 2.0, min_dim: int = 128) -> tuple[int, int]:
    """Infer an upright output resolution from a quad's average edge lengths."""
    tl, tr, br, bl = quad
    top_w = math.hypot(tr[0] - tl[0], tr[1] - tl[1])
    bot_w = math.hypot(br[0] - bl[0], br[1] - bl[1])
    lft_h = math.hypot(bl[0] - tl[0], bl[1] - tl[1])
    rgt_h = math.hypot(br[0] - tr[0], br[1] - tr[1])
    w = max(min_dim, int(round(((top_w + bot_w) * 0.5) * scale)))
    h = max(min_dim, int(round(((lft_h + rgt_h) * 0.5) * scale)))
    return (w, h)


def detect_rectangles(
    cg_image,
    size: tuple[int, int],
    *,
    max_observations: int = 10,
    min_confidence: float = 0.3,
    min_aspect_ratio: float = 0.3,
    max_aspect_ratio: float = 1.0,
    min_size: float = 0.1,
    quadrature_tolerance: float = 45.0,
) -> list[DetectedRect]:
    """Run VNDetectRectanglesRequest and return quads in top-left pixel coordinates."""
    w, h = size
    req = Vision.VNDetectRectanglesRequest.alloc().init()
    req.setMaximumObservations_(max_observations)
    req.setMinimumConfidence_(min_confidence)
    req.setMinimumAspectRatio_(min_aspect_ratio)
    req.setMaximumAspectRatio_(max_aspect_ratio)
    req.setMinimumSize_(min_size)
    req.setQuadratureTolerance_(quadrature_tolerance)

    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, None)
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"VNDetectRectanglesRequest failed: {err}")

    out: list[DetectedRect] = []
    for obs in req.results() or []:
        def _pt(p) -> Point:
            return (float(p.x) * w, (1.0 - float(p.y)) * h)

        out.append(
            DetectedRect(
                confidence=float(obs.confidence()),
                tl=_pt(obs.topLeft()),
                tr=_pt(obs.topRight()),
                br=_pt(obs.bottomRight()),
                bl=_pt(obs.bottomLeft()),
            )
        )
    return out


def rectify_quad(
    cg_image,
    size: tuple[int, int],
    quad: Quad,
    *,
    out_size: tuple[int, int] | None = None,
) -> Image.Image:
    """Perspective-correct a top-left pixel quad into an upright PIL RGB image via CoreImage."""
    _, h = size
    tl, tr, br, bl = quad

    def _ci_vec(pt: Point):
        return Quartz.CIVector.vectorWithX_Y_(float(pt[0]), float(h - pt[1]))

    ci_src = Quartz.CIImage.imageWithCGImage_(cg_image)
    flt = Quartz.CIFilter.filterWithName_("CIPerspectiveCorrection")
    flt.setValue_forKey_(ci_src, "inputImage")
    flt.setValue_forKey_(_ci_vec(tl), "inputTopLeft")
    flt.setValue_forKey_(_ci_vec(tr), "inputTopRight")
    flt.setValue_forKey_(_ci_vec(br), "inputBottomRight")
    flt.setValue_forKey_(_ci_vec(bl), "inputBottomLeft")

    ci_out = flt.outputImage()
    if ci_out is None:
        raise RuntimeError("CIPerspectiveCorrection returned no output image.")

    ctx = Quartz.CIContext.context()
    cs = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
    png_data = ctx.PNGRepresentationOfImage_format_colorSpace_options_(
        ci_out,
        Quartz.kCIFormatRGBA8,
        cs,
        {},
    )
    if png_data is None:
        raise RuntimeError("CoreImage failed to encode rectified image to PNG.")

    img = Image.open(io.BytesIO(bytes(png_data))).convert("RGB")
    img.load()
    if out_size is not None and img.size != out_size:
        img = img.resize(out_size, Image.Resampling.LANCZOS)
    return img


def _rgb_to_hex(rgb: Sequence[int]) -> str:
    return f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"


def _image_pixels(img: Image.Image) -> list[tuple[int, int, int]]:
    """Read RGB pixel tuples cleanly across Pillow versions (no deprecation warning)."""
    if hasattr(img, "get_flattened_data"):
        return list(img.get_flattened_data())
    return list(img.getdata())


def sample_screen_palette(img: Image.Image) -> dict[str, str]:
    """Sample dominant UI, accent green/red, and neutral tones from a rectified screen."""
    small = img.convert("RGB").resize((160, 100), Image.Resampling.BILINEAR)
    pixels = _image_pixels(small)

    dark_vals = sorted(
        (p for p in pixels if (p[0] + p[1] + p[2]) < 150),
        key=lambda p: p[0] + p[1] + p[2],
    )
    green_vals = [p for p in pixels if p[1] > 95 and (p[1] - max(p[0], p[2])) > 25]
    red_vals = [p for p in pixels if p[0] > 95 and (p[0] - max(p[1], p[2])) > 25]

    def _median_rgb(vals: list[tuple[int, int, int]], fallback: tuple[int, int, int]) -> str:
        if not vals:
            return _rgb_to_hex(fallback)
        rs = sorted(v[0] for v in vals)
        gs = sorted(v[1] for v in vals)
        bs = sorted(v[2] for v in vals)
        m = len(vals) // 2
        return _rgb_to_hex((rs[m], gs[m], bs[m]))

    if dark_vals:
        n = len(dark_vals)
        screen_bg = _rgb_to_hex(dark_vals[min(n - 1, int(n * 0.25))])
        panel_bg = _rgb_to_hex(dark_vals[min(n - 1, int(n * 0.60))])
        border_rgb = dark_vals[min(n - 1, int(n * 0.90))]
        border = _rgb_to_hex(
            (
                min(255, border_rgb[0] + 18),
                min(255, border_rgb[1] + 20),
                min(255, border_rgb[2] + 24),
            )
        )
    else:
        screen_bg, panel_bg, border = "#11161b", "#171d23", "#262f38"

    return {
        "screenBg": screen_bg,
        "panelBg": panel_bg,
        "border": border,
        "bull": _median_rgb(green_vals, (16, 185, 129)),
        "bear": _median_rgb(red_vals, (239, 68, 68)),
        "textPrimary": "#e5e7eb",
        "textMuted": "#8b949e",
    }


def draw_debug_overlay(
    src_path: Path,
    *,
    proposals: Sequence[DetectedRect],
    quads: Mapping[str, Quad],
    output_path: Path,
    show_grid: bool = True,
    grid_step: int = 100,
) -> Path:
    """Render a debug PNG showing coordinate grid, Vision proposals, and locked screen quads."""
    img = Image.open(src_path).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    if show_grid and grid_step > 0:
        for x in range(0, w, grid_step):
            draw.line([(x, 0), (x, h)], fill=(255, 255, 255, 36), width=1)
            draw.text((x + 3, 4), str(x), fill=(255, 255, 255, 130))
        for y in range(0, h, grid_step):
            draw.line([(0, y), (w, y)], fill=(255, 255, 255, 36), width=1)
            draw.text((4, y + 3), str(y), fill=(255, 255, 255, 130))

    for rect in proposals:
        pts = [rect.tl, rect.tr, rect.br, rect.bl]
        draw.polygon(pts, outline=(250, 204, 21, 140), width=2)

    labels = ("TL", "TR", "BR", "BL")
    for idx, (name, quad) in enumerate(quads.items()):
        color = _OVERLAY_COLORS[idx % len(_OVERLAY_COLORS)]
        fill = (color[0], color[1], color[2], 30)
        draw.polygon(list(quad), fill=fill, outline=color, width=3)
        for lbl, pt in zip(labels, quad):
            r = 5
            draw.ellipse([pt[0] - r, pt[1] - r, pt[0] + r, pt[1] + r], fill=color)
            draw.text(
                (pt[0] + 8, pt[1] - 8),
                f"{name}:{lbl} ({int(round(pt[0]))},{int(round(pt[1]))})",
                fill=color,
            )

    out = Image.alpha_composite(img, overlay).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(output_path)
    return output_path


def _quad_to_dict(quad: Quad) -> dict[str, list[float]]:
    return {
        "tl": [round(quad[0][0], 1), round(quad[0][1], 1)],
        "tr": [round(quad[1][0], 1), round(quad[1][1], 1)],
        "br": [round(quad[2][0], 1), round(quad[2][1], 1)],
        "bl": [round(quad[3][0], 1), round(quad[3][1], 1)],
    }


def analyze_screens(
    image_path: Path,
    *,
    quads: Mapping[str, Quad] | None = None,
    sizes: Mapping[str, tuple[int, int]] | None = None,
    rectified_dir: Path | None = None,
    debug_overlay: Path | None = None,
    auto_scale: float = 2.0,
) -> dict:
    """Analyze arbitrary named screens/planes in an image, rectify, run OCR, and sample palette.

    If ``quads`` is omitted, uses the top ``VNDetectRectanglesRequest`` proposal as ``"screen_1"``.
    When ``sizes`` omits an entry, upright dimensions are inferred automatically from the quad.
    """
    cg, (w, h) = load_image_cgimage(image_path)
    proposals = detect_rectangles(cg, (w, h))

    resolved_quads: dict[str, Quad] = dict(quads) if quads else {}
    if not resolved_quads and proposals:
        resolved_quads["screen_1"] = proposals[0].as_quad()

    if rectified_dir is not None:
        rectified_dir.mkdir(parents=True, exist_ok=True)

    screen_entries: dict[str, dict] = {}
    sampled_palette: dict[str, str] | None = None
    size_overrides = sizes or {}

    for name, quad in resolved_quads.items():
        out_size = size_overrides.get(name) or infer_quad_size(quad, scale=auto_scale)
        rect_img = rectify_quad(cg, (w, h), quad, out_size=out_size)
        if rectified_dir is not None:
            rect_img.save(rectified_dir / f"{name}_rectified.png")

        rect_cg = pil_to_cgimage(rect_img)
        ocr_res = run_ocr(rect_cg, rect_img.size, language_correction=False, word_boxes=False)
        if sampled_palette is None:
            sampled_palette = sample_screen_palette(rect_img)

        screen_entries[name] = {
            "logicalSize": {"width": out_size[0], "height": out_size[1]},
            "corners": _quad_to_dict(quad),
            "ocrLineCount": len(ocr_res.lines),
            "ocrLines": [
                {
                    "text": ln.text,
                    "confidence": round(ln.confidence, 3),
                    "bbox_norm": list(ln.bbox_norm),
                }
                for ln in ocr_res.lines
            ],
        }

    if debug_overlay is not None:
        draw_debug_overlay(
            image_path,
            proposals=proposals,
            quads=resolved_quads,
            output_path=debug_overlay,
        )

    return {
        "source": {"path": str(image_path), "width": w, "height": h},
        "palette": sampled_palette
        or {
            "screenBg": "#11161b",
            "panelBg": "#171d23",
            "border": "#262f38",
            "bull": "#10b981",
            "bear": "#ef4444",
            "textPrimary": "#e5e7eb",
            "textMuted": "#8b949e",
        },
        "visionProposals": [r.to_dict() for r in proposals],
        "screens": screen_entries,
    }
