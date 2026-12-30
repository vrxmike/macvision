"""Foreground subject extraction & background removal via VNGenerateForegroundInstanceMaskRequest."""

from __future__ import annotations

import io
import Quartz
import Vision
from PIL import Image

from .io_utils import pixelbuffer_to_pil


def _cgimage_to_rgb_pil(cg_image) -> Image.Image:
    """Decode a Quartz CGImage to an in-memory PIL RGB image."""
    ci = Quartz.CIImage.imageWithCGImage_(cg_image)
    ctx = Quartz.CIContext.context()
    cs = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)
    png_data = ctx.PNGRepresentationOfImage_format_colorSpace_options_(
        ci, Quartz.kCIFormatRGBA8, cs, {}
    )
    if png_data is None:
        raise RuntimeError("CoreImage failed to encode CGImage to PNG bytes.")
    img = Image.open(io.BytesIO(bytes(png_data))).convert("RGB")
    img.load()
    return img


def _apply_glow_and_feather(
    src_rgb: Image.Image,
    fg_mask: Image.Image,
    *,
    preserve_glow: bool,
    edge_feather: int,
    glow_low: float = 16.0,
    glow_high: float = 58.0,
) -> Image.Image:
    """Combine foreground mask with smoothstep luminance glow alpha and border feathering."""
    w, h = src_rgb.size
    if fg_mask.size != (w, h):
        fg_mask = fg_mask.resize((w, h), Image.Resampling.BILINEAR)

    sp = src_rgb.load()
    mp = fg_mask.load()
    out = Image.new("RGBA", (w, h))
    dp = out.load()

    span = max(1.0, glow_high - glow_low)
    feather = max(0, int(edge_feather))

    for y in range(h):
        for x in range(w):
            r, g, b = sp[x, y]
            m = mp[x, y]
            if preserve_glow:
                lum = max(r, g, b)
                if lum <= glow_low:
                    glow_a = 0
                elif lum >= glow_high:
                    glow_a = 255
                else:
                    t = (lum - glow_low) / span
                    glow_a = int(round(t * t * (3.0 - 2.0 * t) * 255.0))
                alpha = m if m >= glow_a else glow_a
            else:
                alpha = m

            if feather > 0 and alpha > 0:
                d = min(x, y, w - 1 - x, h - 1 - y)
                if d < feather:
                    # Force outer 1px border to exact 0, taper smoothly inward
                    if d == 0:
                        alpha = 0
                    else:
                        t_e = d / float(feather)
                        smooth = t_e * t_e * (3.0 - 2.0 * t_e)
                        alpha = int(round(alpha * smooth))

            if alpha == 0:
                dp[x, y] = (0, 0, 0, 0)
            else:
                dp[x, y] = (r, g, b, alpha)

    return out


def parse_hex_color(color: str) -> tuple[int, int, int]:
    """Parse '#RGB' or '#RRGGBB' into an (R, G, B) tuple."""
    c = color.strip().lstrip("#")
    if len(c) == 3:
        c = "".join(ch * 2 for ch in c)
    if len(c) != 6:
        raise ValueError(f"Invalid hex color '{color}'. Expected #RGB or #RRGGBB.")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16))


def remove_background(
    cg_image,
    *,
    crop: bool = False,
    mask_only: bool = False,
    bg_color: str | None = None,
    preserve_glow: bool = False,
    glow_low: float = 16.0,
    glow_high: float = 58.0,
    edge_feather: int = 0,
) -> Image.Image:
    """Remove background from a CGImage using Apple's foreground instance mask model.

    When ``preserve_glow=True``, combines the Vision foreground mask with a smoothstep
    luminance key in ``[glow_low, glow_high]`` to retain bright/glowing elements on dark
    backgrounds while keeping solid foreground subjects opaque.

    When ``edge_feather > 0``, tapers alpha smoothly to ``0`` inside the outer
    ``edge_feather`` pixels of all four borders so soft glows never clip sharply.
    """
    if preserve_glow and not (0.0 <= glow_low < glow_high <= 255.0):
        raise ValueError(
            f"Expected 0 <= glow_low < glow_high <= 255, got glow_low={glow_low}, glow_high={glow_high}."
        )
    if edge_feather < 0:
        raise ValueError(f"edge_feather must be >= 0, got {edge_feather}.")
    req = Vision.VNGenerateForegroundInstanceMaskRequest.alloc().init()
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, {})
    ok, err = handler.performRequests_error_([req], None)
    if not ok:
        raise RuntimeError(f"Foreground mask request failed: {err}")

    results = req.results()
    if not results:
        raise RuntimeError("No foreground subject detected in image.")

    obs = results[0]
    instances = obs.allInstances()
    if instances is None or int(instances.count()) == 0:
        raise RuntimeError("No foreground instances found in image.")

    if mask_only:
        pb, mask_err = obs.generateScaledMaskForImageForInstances_fromRequestHandler_error_(
            instances, handler, None
        )
        if pb is None or mask_err is not None:
            raise RuntimeError(f"Failed to generate foreground mask: {mask_err}")
        mask_img = pixelbuffer_to_pil(pb, grayscale=True)
        if crop:
            bbox = mask_img.getbbox()
            if bbox:
                mask_img = mask_img.crop(bbox)
        return mask_img

    if preserve_glow or edge_feather > 0:
        pb, mask_err = obs.generateScaledMaskForImageForInstances_fromRequestHandler_error_(
            instances, handler, None
        )
        if pb is None or mask_err is not None:
            raise RuntimeError(f"Failed to generate foreground mask: {mask_err}")
        mask_img = pixelbuffer_to_pil(pb, grayscale=True)
        src_rgb = _cgimage_to_rgb_pil(cg_image)
        rgba = _apply_glow_and_feather(
            src_rgb,
            mask_img,
            preserve_glow=preserve_glow,
            edge_feather=edge_feather,
            glow_low=glow_low,
            glow_high=glow_high,
        )
        if crop:
            bbox = rgba.getbbox()
            if bbox:
                rgba = rgba.crop(bbox)
    else:
        pb, mask_err = (
            obs.generateMaskedImageOfInstances_fromRequestHandler_croppedToInstancesExtent_error_(
                instances,
                handler,
                bool(crop),
                None,
            )
        )
        if pb is None or mask_err is not None:
            raise RuntimeError(f"Failed to generate masked image: {mask_err}")

        rgba = pixelbuffer_to_pil(pb, grayscale=False)

    if bg_color is not None:
        rgb = parse_hex_color(bg_color)
        canvas = Image.new("RGBA", rgba.size, (*rgb, 255))
        composited = Image.alpha_composite(canvas, rgba)
        return composited.convert("RGB")

    return rgba
