"""Unified CLI entry point for macvision."""

from __future__ import annotations

import csv
import io
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated, Optional

import objc
import typer
import Vision
from rich.console import Console
from rich.table import Table

from . import __version__
from .bg import remove_background
from .dedup import find_duplicate_groups
from .gif import VALID_ENGINES, VALID_TRANSITIONS, create_gif
from .io_utils import collect_inputs, load_cgimages, load_image_cgimage
from .ocr import run_ocr
from .score import score_image
from .tables import extract_tables, table_to_csv, table_to_markdown

app = typer.Typer(
    name="macvision",
    help="Local macOS Apple Vision CLI toolkit (OCR, tables, background removal, perceptual dedup, aesthetic/blur scoring).",
    no_args_is_help=True,
    add_completion=False,
)

stdout_console = Console()
stderr_console = Console(stderr=True)


def _parse_roi(roi_str: str | None) -> tuple[float, float, float, float] | None:
    if not roi_str:
        return None
    parts = [p.strip() for p in roi_str.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter("ROI must be 4 comma-separated floats: x,y,w,h (normalized 0..1)")
    try:
        vals = tuple(float(p) for p in parts)
    except ValueError as exc:
        raise typer.BadParameter(f"Invalid ROI float values: {roi_str}") from exc
    return vals  # type: ignore[return-value]


@app.command("info")
def cmd_info(
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Show macOS environment, chip info, and Apple Vision request availability."""
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    except Exception:
        chip = platform.machine()

    requests = [
        "VNRecognizeTextRequest",
        "VNRecognizeDocumentsRequest",
        "VNGenerateForegroundInstanceMaskRequest",
        "VNGenerateImageFeaturePrintRequest",
        "VNCalculateImageAestheticsScoresRequest",
        "VNImageBlurScoreRequest",
        "VNImageExposureScoreRequest",
    ]
    availability = {name: hasattr(Vision, name) for name in requests}

    payload = {
        "macvision_version": __version__,
        "macos_version": platform.mac_ver()[0],
        "chip": chip,
        "python_version": platform.python_version(),
        "executable": sys.executable,
        "vision_requests": availability,
    }

    if json_out:
        typer.echo(json.dumps(payload, indent=2))
        return

    table = Table(title=f"macvision {__version__} Environment")
    table.add_column("Component", style="cyan")
    table.add_column("Status / Value")
    table.add_row("macOS", payload["macos_version"] or platform.platform())
    table.add_row("Chip", chip)
    table.add_row("Python", payload["python_version"])
    for name, ok in availability.items():
        table.add_row(name, "[green]available[/green]" if ok else "[red]missing[/red]")
    stdout_console.print(table)


@app.command("ocr")
def cmd_ocr(
    paths: Annotated[list[Path], typer.Argument(help="Image or PDF files/directories.")],
    fast: Annotated[bool, typer.Option("--fast", help="Use fast recognition level.")] = False,
    no_autocorrect: Annotated[
        bool,
        typer.Option("--no-autocorrect", help="Disable language correction (recommended for URLs/SKUs)."),
    ] = False,
    custom_word: Annotated[
        Optional[list[str]],
        typer.Option("--custom-word", "-w", help="Custom domain word to boost recognition (repeatable)."),
    ] = None,
    lang: Annotated[
        Optional[list[str]],
        typer.Option("--lang", "-l", help="Recognition language code, e.g. en-US (repeatable)."),
    ] = None,
    roi: Annotated[
        Optional[str],
        typer.Option("--roi", help="Normalized top-left region of interest: x,y,w,h (0..1)."),
    ] = None,
    word_boxes: Annotated[
        bool, typer.Option("--word-boxes", help="Include per-word bounding boxes in JSON output.")
    ] = False,
    pdf_dpi: Annotated[int, typer.Option("--pdf-dpi", help="Render DPI for PDF pages.")] = 200,
    recursive: Annotated[bool, typer.Option("--recursive/--no-recursive")] = True,
    json_out: Annotated[bool, typer.Option("--json", help="Emit structured JSON output.")] = False,
    output: Annotated[Optional[Path], typer.Option("--output", "-o", help="Write output to file.")] = None,
) -> None:
    """Extract text and bounding boxes from images and PDFs using Apple Vision OCR."""
    roi_tuple = _parse_roi(roi)
    files = collect_inputs(paths, recursive=recursive, include_pdfs=True)
    if not files:
        stderr_console.print("[yellow]No supported image or PDF files found.[/yellow]")
        raise typer.Exit(code=1)

    records: list[dict] = []
    text_blocks: list[str] = []

    for fpath in files:
        for page_num, cg, size in load_cgimages(fpath, pdf_dpi=pdf_dpi):
            with objc.autorelease_pool():
                res = run_ocr(
                    cg,
                    size,
                    fast=fast,
                    language_correction=not no_autocorrect,
                    custom_words=custom_word,
                    languages=lang,
                    roi=roi_tuple,
                    word_boxes=word_boxes,
                )
            rec = {"path": str(fpath), **({"page": page_num} if page_num is not None else {}), **res.to_dict()}
            records.append(rec)

            header = f"=== {fpath}" + (f" [page {page_num}]" if page_num is not None else "") + " ==="
            if len(files) > 1 or page_num is not None:
                text_blocks.append(f"{header}\n{res.text}")
            else:
                text_blocks.append(res.text)

    rendered = json.dumps(records, indent=2) if json_out else "\n\n".join(text_blocks)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        stderr_console.print(f"[green]Wrote OCR output to {output}[/green]")
    else:
        typer.echo(rendered)


@app.command("tables")
def cmd_tables(
    paths: Annotated[list[Path], typer.Argument(help="Image or PDF files/directories.")],
    fmt: Annotated[
        str,
        typer.Option("--format", "-f", help="Output format: md, csv, or json."),
    ] = "md",
    autocorrect: Annotated[
        bool, typer.Option("--autocorrect/--no-autocorrect", help="Enable language correction.")
    ] = False,
    pdf_dpi: Annotated[int, typer.Option("--pdf-dpi", help="Render DPI for PDF pages.")] = 200,
    recursive: Annotated[bool, typer.Option("--recursive/--no-recursive")] = True,
    output: Annotated[Optional[Path], typer.Option("--output", "-o", help="Write output to file.")] = None,
) -> None:
    """Extract tables from images and PDFs via VNRecognizeDocumentsRequest + spatial fallback."""
    fmt_l = fmt.lower()
    if fmt_l not in ("md", "csv", "json"):
        raise typer.BadParameter("Format must be one of: md, csv, json")

    files = collect_inputs(paths, recursive=recursive, include_pdfs=True)
    if not files:
        stderr_console.print("[yellow]No supported image or PDF files found.[/yellow]")
        raise typer.Exit(code=1)

    records: list[dict] = []
    chunks: list[str] = []

    for fpath in files:
        for page_num, cg, size in load_cgimages(fpath, pdf_dpi=pdf_dpi):
            with objc.autorelease_pool():
                res = extract_tables(cg, size, language_correction=autocorrect)
            rec = {
                "path": str(fpath),
                **({"page": page_num} if page_num is not None else {}),
                **res.to_dict(),
            }
            records.append(rec)

            label = f"{fpath.name}" + (f" (page {page_num})" if page_num is not None else "")
            if fmt_l == "md":
                if not res.tables:
                    chunks.append(f"<!-- No tables detected in {label} -->")
                else:
                    for idx, tbl in enumerate(res.tables, start=1):
                        chunks.append(
                            f"### {label} — Table {idx} ({tbl.source})\n\n{table_to_markdown(tbl)}"
                        )
            elif fmt_l == "csv":
                for tbl in res.tables:
                    chunks.append(table_to_csv(tbl).rstrip("\n"))

    if fmt_l == "json":
        rendered = json.dumps(records, indent=2)
    else:
        rendered = "\n\n".join(chunks)

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        stderr_console.print(f"[green]Wrote table output to {output}[/green]")
    else:
        typer.echo(rendered)


@app.command("bg")
def cmd_bg(
    paths: Annotated[list[Path], typer.Argument(help="Image files or directories.")],
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output file (single input) or output directory (batch)."),
    ] = None,
    crop: Annotated[bool, typer.Option("--crop", help="Tight-crop to foreground subject bounds.")] = False,
    mask_only: Annotated[
        bool, typer.Option("--mask-only", help="Export grayscale foreground mask instead of RGBA cutout.")
    ] = False,
    bg_color: Annotated[
        Optional[str],
        typer.Option("--bg-color", help="Composite subject onto solid hex color (e.g. '#FFFFFF')."),
    ] = None,
    fmt: Annotated[str, typer.Option("--format", "-f", help="Output format: png or webp.")] = "png",
    recursive: Annotated[bool, typer.Option("--recursive/--no-recursive")] = True,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON summary to stdout.")] = False,
) -> None:
    """Remove image backgrounds using Apple's foreground instance mask model."""
    fmt_l = fmt.lower().lstrip(".")
    if fmt_l not in ("png", "webp"):
        raise typer.BadParameter("Format must be 'png' or 'webp'.")

    files = collect_inputs(paths, recursive=recursive, include_pdfs=False)
    if not files:
        stderr_console.print("[yellow]No supported image files found.[/yellow]")
        raise typer.Exit(code=1)

    single_file_target = (
        output is not None and len(files) == 1 and output.suffix.lower() in (".png", ".webp")
    )
    if output is not None and not single_file_target:
        output.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for fpath in files:
        suffix = "_mask" if mask_only else "_nobg"
        if single_file_target and output is not None:
            out_path = output
        elif output is not None:
            out_path = output / f"{fpath.stem}{suffix}.{fmt_l}"
        else:
            out_path = fpath.with_name(f"{fpath.stem}{suffix}.{fmt_l}")

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with objc.autorelease_pool():
            cg, orig_size = load_image_cgimage(fpath)
            out_img = remove_background(
                cg,
                crop=crop,
                mask_only=mask_only,
                bg_color=bg_color,
            )
            save_kwargs = {"quality": 92, "method": 6} if fmt_l == "webp" else {}
            out_img.save(out_path, **save_kwargs)

        results.append(
            {
                "input": str(fpath),
                "output": str(out_path),
                "orig_size": list(orig_size),
                "output_size": list(out_img.size),
                "mode": out_img.mode,
            }
        )
        if not json_out:
            stderr_console.print(
                f"[green]Saved[/green] {out_path} ({out_img.size[0]}x{out_img.size[1]}, {out_img.mode})"
            )

    if json_out:
        typer.echo(json.dumps(results, indent=2))


@app.command("dedup")
def cmd_dedup(
    paths: Annotated[list[Path], typer.Argument(help="Image files or directories.")],
    threshold: Annotated[
        float,
        typer.Option("--threshold", "-t", help="Max cosine perceptual distance (0.0=identical, default 0.25)."),
    ] = 0.25,
    recursive: Annotated[bool, typer.Option("--recursive/--no-recursive")] = True,
    move_dupes: Annotated[
        Optional[Path],
        typer.Option("--move-dupes", help="Safely move detected duplicates into this directory (never deletes)."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json", help="Emit structured JSON report.")] = False,
) -> None:
    """Find perceptual near-duplicate images using Apple Vision feature prints."""
    files = collect_inputs(paths, recursive=recursive, include_pdfs=False)
    if len(files) < 2:
        stderr_console.print("[yellow]Need at least 2 images to check for duplicates.[/yellow]")
        raise typer.Exit(code=1)

    report = find_duplicate_groups(files, threshold=threshold)

    moved: list[dict] = []
    if move_dupes is not None and report.groups:
        move_dupes.mkdir(parents=True, exist_ok=True)
        for group in report.groups:
            for dupe in group.duplicates:
                src = Path(dupe.path)
                dst = move_dupes / src.name
                counter = 1
                while dst.exists():
                    dst = move_dupes / f"{src.stem}_{counter}{src.suffix}"
                    counter += 1
                shutil.move(str(src), str(dst))
                moved.append({"from": str(src), "to": str(dst)})

    if json_out:
        payload = report.to_dict()
        if moved:
            payload["moved"] = moved
        typer.echo(json.dumps(payload, indent=2))
        return

    stdout_console.print(
        f"Scanned [bold]{report.total_images}[/bold] images (threshold={threshold}): "
        f"[green]{report.unique_count} unique[/green], "
        f"[yellow]{report.duplicate_count} duplicates[/yellow] in {len(report.groups)} group(s)."
    )
    if report.groups:
        table = Table(title="Perceptual Duplicate Groups")
        table.add_column("Group", justify="right")
        table.add_column("Role")
        table.add_column("Distance", justify="right")
        table.add_column("Resolution")
        table.add_column("Path")
        for gi, grp in enumerate(report.groups, start=1):
            table.add_row(
                str(gi),
                "[green]KEEP[/green]",
                "0.0000",
                f"{grp.keep.width}x{grp.keep.height}",
                grp.keep.path,
            )
            for d in grp.duplicates:
                table.add_row(
                    str(gi),
                    "[yellow]DUPE[/yellow]",
                    f"{d.distance:.4f}",
                    f"{d.width}x{d.height}",
                    d.path,
                )
        stdout_console.print(table)
    if moved:
        stderr_console.print(f"[green]Moved {len(moved)} duplicate(s) to {move_dupes}[/green]")


@app.command("score")
def cmd_score(
    paths: Annotated[list[Path], typer.Argument(help="Image files or directories.")],
    sort_by: Annotated[
        str,
        typer.Option("--sort", "-s", help="Sort by: aesthetic, blur, exposure, or path."),
    ] = "aesthetic",
    asc: Annotated[bool, typer.Option("--asc", help="Sort ascending instead of descending.")] = False,
    min_aesthetic: Annotated[
        Optional[float], typer.Option("--min-aesthetic", help="Filter out images below this aesthetic score.")
    ] = None,
    max_blur: Annotated[
        Optional[float], typer.Option("--max-blur", help="Filter out images above this blur score.")
    ] = None,
    exclude_utility: Annotated[
        bool, typer.Option("--exclude-utility", help="Exclude images flagged as utility/screenshots.")
    ] = False,
    fmt: Annotated[str, typer.Option("--format", "-f", help="Output format: table, csv, or json.")] = "table",
    recursive: Annotated[bool, typer.Option("--recursive/--no-recursive")] = True,
    output: Annotated[Optional[Path], typer.Option("--output", "-o", help="Write CSV/JSON output to file.")] = None,
) -> None:
    """Compute aesthetic quality, utility flag, blur, and exposure scores in a single Vision pass."""
    fmt_l = fmt.lower()
    if fmt_l not in ("table", "csv", "json"):
        raise typer.BadParameter("Format must be one of: table, csv, json")

    sort_key_map = {
        "aesthetic": lambda s: s.aesthetic_score if s.aesthetic_score is not None else -999.0,
        "blur": lambda s: s.blur_score if s.blur_score is not None else -999.0,
        "exposure": lambda s: s.exposure_score if s.exposure_score is not None else -999.0,
        "path": lambda s: s.path,
    }
    if sort_by not in sort_key_map:
        raise typer.BadParameter("Sort key must be one of: aesthetic, blur, exposure, path")

    files = collect_inputs(paths, recursive=recursive, include_pdfs=False)
    if not files:
        stderr_console.print("[yellow]No supported image files found.[/yellow]")
        raise typer.Exit(code=1)

    scores = []
    for fpath in files:
        with objc.autorelease_pool():
            cg, size = load_image_cgimage(fpath)
            scores.append(score_image(cg, str(fpath), size))

    if min_aesthetic is not None:
        scores = [s for s in scores if s.aesthetic_score is not None and s.aesthetic_score >= min_aesthetic]
    if max_blur is not None:
        scores = [s for s in scores if s.blur_score is not None and s.blur_score <= max_blur]
    if exclude_utility:
        scores = [s for s in scores if not s.is_utility]

    reverse = not asc if sort_by != "path" else False
    scores.sort(key=sort_key_map[sort_by], reverse=reverse)

    if fmt_l == "json":
        rendered = json.dumps([s.to_dict() for s in scores], indent=2)
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            stderr_console.print(f"[green]Wrote scores to {output}[/green]")
        else:
            typer.echo(rendered)
        return

    if fmt_l == "csv":
        buf = io.StringIO()
        writer = csv.DictWriter(
            buf,
            fieldnames=["path", "width", "height", "aesthetic_score", "is_utility", "blur_score", "exposure_score"],
        )
        writer.writeheader()
        for s in scores:
            writer.writerow(s.to_dict())
        rendered = buf.getvalue()
        if output:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(rendered, encoding="utf-8")
            stderr_console.print(f"[green]Wrote CSV scores to {output}[/green]")
        else:
            typer.echo(rendered.rstrip("\n"))
        return

    table = Table(title=f"Vision Image Scores ({len(scores)} images)")
    table.add_column("Aesthetic", justify="right")
    table.add_column("Utility", justify="center")
    table.add_column("Blur", justify="right")
    table.add_column("Exposure", justify="right")
    table.add_column("Size", justify="right")
    table.add_column("Path")
    for s in scores:
        table.add_row(
            f"{s.aesthetic_score:.3f}" if s.aesthetic_score is not None else "-",
            "yes" if s.is_utility else "no",
            f"{s.blur_score:.3f}" if s.blur_score is not None else "-",
            f"{s.exposure_score:.3f}" if s.exposure_score is not None else "-",
            f"{s.width}x{s.height}",
            s.path,
        )
    stdout_console.print(table)


@app.command("gif")
def cmd_gif(
    paths: Annotated[list[Path], typer.Argument(help="Image files or directories (sorted order).")],
    output: Annotated[
        Optional[Path],
        typer.Option("--output", "-o", help="Output GIF file path."),
    ] = None,
    fps: Annotated[float, typer.Option("--fps", help="Frames per second.")] = 8.0,
    loop: Annotated[int, typer.Option("--loop", help="Loop count (0 = infinite).")] = 0,
    width: Annotated[Optional[int], typer.Option("--width", help="Target output width (preserves aspect ratio).")] = None,
    height: Annotated[Optional[int], typer.Option("--height", help="Target output height (preserves aspect ratio).")] = None,
    transition: Annotated[
        str,
        typer.Option("--transition", "-t", help=f"Transition: {', '.join(VALID_TRANSITIONS)}."),
    ] = "none",
    transition_frames: Annotated[
        int,
        typer.Option("--transition-frames", help="Interpolated frames for crossfade or zoom steps for ken-burns."),
    ] = 6,
    remove_bg: Annotated[
        bool,
        typer.Option("--remove-bg", help="Run Vision background removal on each frame (sticker GIFs)."),
    ] = False,
    bg_color: Annotated[
        Optional[str],
        typer.Option("--bg-color", help="Solid hex background color (e.g. '#FFFFFF')."),
    ] = None,
    engine: Annotated[
        str,
        typer.Option("--engine", "-e", help=f"GIF encoder engine: {', '.join(VALID_ENGINES)}."),
    ] = "native",
    recursive: Annotated[bool, typer.Option("--recursive/--no-recursive")] = True,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON summary to stdout.")] = False,
) -> None:
    """Create an animated GIF from images using native macOS ImageIO or ffmpeg palettegen."""
    files = collect_inputs(paths, recursive=recursive, include_pdfs=False)
    if not files:
        stderr_console.print("[yellow]No supported image files found.[/yellow]")
        raise typer.Exit(code=1)

    out_path = output if output is not None else files[0].with_name(f"{files[0].stem}_animated.gif")
    with objc.autorelease_pool():
        res = create_gif(
            files,
            out_path,
            fps=fps,
            loop=loop,
            width=width,
            height=height,
            transition=transition,
            transition_frames=transition_frames,
            remove_bg=remove_bg,
            bg_color=bg_color,
            engine=engine,
        )

    if json_out:
        typer.echo(json.dumps(res.to_dict(), indent=2))
        return

    stderr_console.print(
        f"[green]Saved[/green] {res.output} "
        f"({res.width}x{res.height}, {res.frame_count} frames @ {res.fps:g} fps, "
        f"engine={res.engine}, transition={res.transition}, {res.size_bytes} bytes)"
    )
