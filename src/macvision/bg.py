"""Foreground subject extraction & background removal via VNGenerateForegroundInstanceMaskRequest."""

from __future__ import annotations

import Vision
from PIL import Image

from .io_utils import pixelbuffer_to_pil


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
) -> Image.Image:
    """Remove background from a CGImage using Apple's foreground instance mask model."""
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
