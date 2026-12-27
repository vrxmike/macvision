"""Animated GIF creation using native macOS ImageIO (CGImageDestination) or optional ffmpeg palettegen."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import Quartz
from Foundation import NSURL
from PIL import Image

from .bg import parse_hex_color, remove_background
from .io_utils import load_image_cgimage, pil_to_cgimage

VALID_TRANSITIONS = ("none", "crossfade", "ken-burns")
VALID_ENGINES = ("native", "ffmpeg")


@dataclass
class GifResult:
    output: str
    engine: str
    transition: str
    source_count: int
    frame_count: int
    width: int
    height: int
    fps: float
    loop: int
    size_bytes: int

    def to_dict(self) -> dict:
        return {
            "output": self.output,
            "engine": self.engine,
            "transition": self.transition,
            "source_count": self.source_count,
            "frame_count": self.frame_count,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "loop": self.loop,
            "size_bytes": self.size_bytes,
        }


def _fit_to_canvas(img: Image.Image, target_size: tuple[int, int], bg_rgba: tuple[int, int, int, int]) -> Image.Image:
    """Contain-fit image inside target_size on top of bg_rgba."""
    tw, th = target_size
    rgba = img.convert("RGBA")
    if rgba.size == target_size:
        canvas = Image.new("RGBA", target_size, bg_rgba)
        return Image.alpha_composite(canvas, rgba)

    rgba.thumbnail((tw, th), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", target_size, bg_rgba)
    x = (tw - rgba.width) // 2
    y = (th - rgba.height) // 2
    canvas.paste(rgba, (x, y), rgba)
    return canvas


def _ken_burns_frames(img: Image.Image, steps: int, zoom: float = 1.15) -> list[Image.Image]:
    """Generate smooth center zoom-in frames for a single still image."""
    w, h = img.size
    steps = max(2, steps)
    frames: list[Image.Image] = []
    for i in range(steps):
        t = i / (steps - 1)
        scale = 1.0 + (zoom - 1.0) * t
        cw = max(1, int(round(w / scale)))
        ch = max(1, int(round(h / scale)))
        x0 = (w - cw) // 2
        y0 = (h - ch) // 2
        cropped = img.crop((x0, y0, x0 + cw, y0 + ch))
        frames.append(cropped.resize((w, h), Image.Resampling.LANCZOS))
    return frames


def _build_frame_sequence(
    sources: Sequence[Image.Image],
    *,
    transition: str,
    transition_frames: int,
) -> list[Image.Image]:
    if not sources:
        raise ValueError("No source images provided.")

    if transition == "none":
        return list(sources)

    if transition == "ken-burns":
        out: list[Image.Image] = []
        for src in sources:
            out.extend(_ken_burns_frames(src, steps=transition_frames))
        return out

    if transition == "crossfade":
        if len(sources) == 1:
            return list(sources)
        out = []
        steps = max(1, transition_frames)
        for idx, cur in enumerate(sources):
            out.append(cur)
            if idx + 1 < len(sources):
                nxt = sources[idx + 1]
                for s in range(1, steps + 1):
                    alpha = s / (steps + 1)
                    out.append(Image.blend(cur, nxt, alpha))
        return out

    raise ValueError(f"Unsupported transition '{transition}'. Expected one of: {', '.join(VALID_TRANSITIONS)}")


def _write_gif_native(
    frames: Sequence[Image.Image],
    output_path: Path,
    *,
    fps: float,
    loop: int,
) -> None:
    """Encode animated GIF natively using macOS ImageIO CGImageDestination."""
    delay_sec = 1.0 / fps
    url = NSURL.fileURLWithPath_(str(output_path))
    dest = Quartz.CGImageDestinationCreateWithURL(
        url,
        "com.compuserve.gif",
        len(frames),
        None,
    )
    if dest is None:
        raise RuntimeError(f"Failed to create ImageIO GIF destination at {output_path}")

    gif_props = {
        Quartz.kCGImagePropertyGIFDictionary: {
            Quartz.kCGImagePropertyGIFLoopCount: int(loop),
        }
    }
    Quartz.CGImageDestinationSetProperties(dest, gif_props)

    frame_props = {
        Quartz.kCGImagePropertyGIFDictionary: {
            Quartz.kCGImagePropertyGIFDelayTime: float(delay_sec),
            Quartz.kCGImagePropertyGIFUnclampedDelayTime: float(delay_sec),
        }
    }
    for frame in frames:
        cg = pil_to_cgimage(frame)
        Quartz.CGImageDestinationAddImage(dest, cg, frame_props)

    if not Quartz.CGImageDestinationFinalize(dest):
        raise RuntimeError(f"ImageIO failed to finalize animated GIF: {output_path}")


def _write_gif_ffmpeg(
    frames: Sequence[Image.Image],
    output_path: Path,
    *,
    fps: float,
    loop: int,
) -> None:
    """Encode animated GIF via ffmpeg two-pass palettegen/paletteuse for optimal dithering."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg not found in PATH. Install with `brew install ffmpeg` or use --engine native.")

    with tempfile.TemporaryDirectory(prefix="macvision-gif-") as tmp:
        tmp_dir = Path(tmp)
        for idx, frame in enumerate(frames):
            frame.convert("RGBA").save(tmp_dir / f"frame_{idx:05d}.png")

        pattern = str(tmp_dir / "frame_%05d.png")
        palette = str(tmp_dir / "palette.png")

        p1 = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-framerate",
                f"{fps:g}",
                "-i",
                pattern,
                "-vf",
                "palettegen=stats_mode=diff",
                palette,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if p1.returncode != 0:
            raise RuntimeError(f"ffmpeg palettegen failed:\n{p1.stderr}")

        p2 = subprocess.run(
            [
                ffmpeg,
                "-y",
                "-framerate",
                f"{fps:g}",
                "-i",
                pattern,
                "-i",
                palette,
                "-lavfi",
                "paletteuse=dither=bayer:bayer_scale=5",
                "-loop",
                str(int(loop)),
                str(output_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if p2.returncode != 0:
            raise RuntimeError(f"ffmpeg paletteuse failed:\n{p2.stderr}")


def create_gif(
    input_paths: Sequence[Path],
    output_path: Path,
    *,
    fps: float = 8.0,
    loop: int = 0,
    width: int | None = None,
    height: int | None = None,
    transition: str = "none",
    transition_frames: int = 6,
    remove_bg: bool = False,
    bg_color: str | None = None,
    engine: str = "native",
) -> GifResult:
    """Convert one or more images into an animated GIF."""
    if not input_paths:
        raise ValueError("At least one input image is required.")
    if fps <= 0:
        raise ValueError("fps must be greater than 0.")
    if loop < 0:
        raise ValueError("loop must be >= 0 (0 means infinite).")

    transition_l = transition.lower()
    if transition_l not in VALID_TRANSITIONS:
        raise ValueError(f"Unsupported transition '{transition}'. Expected: {', '.join(VALID_TRANSITIONS)}")

    engine_l = engine.lower()
    if engine_l not in VALID_ENGINES:
        raise ValueError(f"Unsupported engine '{engine}'. Expected: {', '.join(VALID_ENGINES)}")

    bg_rgba = (*parse_hex_color(bg_color), 255) if bg_color else (0, 0, 0, 0)

    loaded: list[Image.Image] = []
    for p in input_paths:
        if remove_bg:
            cg, _ = load_image_cgimage(p)
            im = remove_background(cg, crop=False, mask_only=False, bg_color=None)
        else:
            with Image.open(p) as raw:
                raw.load()
                im = raw.convert("RGBA")
        loaded.append(im)

    base_w, base_h = loaded[0].size
    if width is not None and height is not None:
        target_size = (int(width), int(height))
    elif width is not None:
        scale = width / max(1, base_w)
        target_size = (int(width), max(1, int(round(base_h * scale))))
    elif height is not None:
        scale = height / max(1, base_h)
        target_size = (max(1, int(round(base_w * scale))), int(height))
    else:
        target_size = (base_w, base_h)

    normalized = [_fit_to_canvas(im, target_size, bg_rgba) for im in loaded]
    frames = _build_frame_sequence(
        normalized,
        transition=transition_l,
        transition_frames=transition_frames,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if engine_l == "native":
        _write_gif_native(frames, output_path, fps=fps, loop=loop)
    else:
        _write_gif_ffmpeg(frames, output_path, fps=fps, loop=loop)

    return GifResult(
        output=str(output_path),
        engine=engine_l,
        transition=transition_l,
        source_count=len(input_paths),
        frame_count=len(frames),
        width=target_size[0],
        height=target_size[1],
        fps=float(fps),
        loop=int(loop),
        size_bytes=output_path.stat().st_size,
    )
