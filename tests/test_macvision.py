"""Automated pytest suite for macvision using self-contained synthetic fixtures."""

from __future__ import annotations

import json
from pathlib import Path

import Quartz
from Foundation import NSURL
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from typer.testing import CliRunner

from macvision.bg import remove_background
from macvision.cli import app
from macvision.dedup import find_duplicate_groups
from macvision.gif import create_gif
from macvision.io_utils import load_cgimages, load_image_cgimage
from macvision.ocr import run_ocr
from macvision.score import score_image
from macvision.tables import extract_tables, table_to_csv, table_to_markdown

runner = CliRunner()


def _load_font(size: int = 28):
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_text_image(path: Path, lines: list[str], size=(700, 220)) -> Path:
    img = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(img)
    font = _load_font(32)
    for i, line in enumerate(lines):
        draw.text((30, 30 + i * 55), line, fill="black", font=font)
    img.save(path)
    return path


def _make_table_image(path: Path, bordered: bool = True) -> Path:
    img = Image.new("RGB", (820, 300), "white")
    draw = ImageDraw.Draw(img)
    font = _load_font(26)
    rows = [
        ["Item", "Qty", "Price"],
        ["Hinge", "10", "$120"],
        ["Handle", "4", "$80"],
    ]
    for r, row in enumerate(rows):
        y0 = 25 + r * 80
        for c, cell in enumerate(row):
            x0 = 25 + c * 255
            if bordered:
                draw.rectangle([x0, y0, x0 + 245, y0 + 70], outline="black", width=2)
            draw.text((x0 + 18, y0 + 20), cell, fill="black", font=font)
    img.save(path)
    return path


def _make_two_page_pdf(path: Path) -> Path:
    """Create a 2-page PDF via Quartz CGPDFContext using rendered PNG pages."""
    p1 = _make_text_image(path.with_name("p1.png"), ["Invoice Page One", "TOTAL $450"])
    p2 = _make_text_image(path.with_name("p2.png"), ["Invoice Page Two", "PAID IN FULL"])

    url = NSURL.fileURLWithPath_(str(path))
    media_box = Quartz.CGRectMake(0, 0, 612, 300)
    pdf_ctx = Quartz.CGPDFContextCreateWithURL(url, media_box, None)
    for img_path in (p1, p2):
        cg, _ = load_image_cgimage(img_path)
        Quartz.CGPDFContextBeginPage(pdf_ctx, None)
        Quartz.CGContextDrawImage(pdf_ctx, media_box, cg)
        Quartz.CGPDFContextEndPage(pdf_ctx)
    Quartz.CGPDFContextClose(pdf_ctx)
    return path


def _make_subject_image(path: Path) -> Path:
    """Create a high-contrast foreground object (mug/bottle-like silhouette) on a clean backdrop."""
    img = Image.new("RGB", (400, 400), (242, 244, 248))
    draw = ImageDraw.Draw(img)
    # Draw a shaded metallic cylinder/cup in the center
    for x in range(130, 270):
        shade = int(45 + 120 * abs((x - 200) / 70.0))
        draw.line([(x, 100), (x, 310)], fill=(shade, shade + 10, shade + 25))
    draw.ellipse([130, 82, 270, 118], fill=(160, 170, 185), outline=(40, 45, 55), width=3)
    draw.ellipse([130, 292, 270, 328], fill=(55, 65, 80), outline=(30, 35, 45), width=2)
    img.save(path)
    return path


def test_ocr_image_and_word_boxes(tmp_path: Path):
    img_path = _make_text_image(
        tmp_path / "sample.png",
        ["Neoglass SS304", "www.example.com"],
    )
    cg, size = load_image_cgimage(img_path)
    res = run_ocr(cg, size, language_correction=False, word_boxes=True)

    assert "Neoglass" in res.text
    assert "example.com" in res.text.lower()
    assert len(res.lines) >= 2
    for ln in res.lines:
        x0, y0, x1, y1 = ln.bbox_px
        assert 0 <= x0 < x1 <= size[0]
        assert 0 <= y0 < y1 <= size[1]
        assert len(ln.words) >= 1


def test_ocr_multipage_pdf(tmp_path: Path):
    pdf_path = _make_two_page_pdf(tmp_path / "doc.pdf")
    pages = list(load_cgimages(pdf_path, pdf_dpi=150))
    assert len(pages) == 2

    texts = []
    for page_num, cg, size in pages:
        assert page_num in (1, 2)
        res = run_ocr(cg, size, language_correction=False)
        texts.append(res.text)

    assert "Page One" in texts[0]
    assert "Page Two" in texts[1]


def test_tables_bordered_and_borderless(tmp_path: Path):
    for bordered in (True, False):
        p = _make_table_image(tmp_path / f"tbl_{bordered}.png", bordered=bordered)
        cg, size = load_image_cgimage(p)
        res = extract_tables(cg, size)
        assert len(res.tables) >= 1
        tbl = res.tables[0]
        assert tbl.num_rows == 3
        assert tbl.num_cols == 3

        md = table_to_markdown(tbl)
        csv_text = table_to_csv(tbl)
        assert "| Item |" in md
        assert "$120" in csv_text


def test_background_removal_modes(tmp_path: Path):
    p = _make_subject_image(tmp_path / "subject.png")
    cg, _ = load_image_cgimage(p)

    rgba = remove_background(cg, crop=False)
    assert rgba.mode == "RGBA"
    alpha_extrema = rgba.getchannel("A").getextrema()
    assert alpha_extrema[0] == 0  # transparent background exists
    assert alpha_extrema[1] > 200  # opaque foreground exists

    cropped = remove_background(cg, crop=True)
    assert cropped.size[0] < rgba.size[0] or cropped.size[1] < rgba.size[1]

    solid = remove_background(cg, bg_color="#FFFFFF")
    assert solid.mode == "RGB"

    mask = remove_background(cg, mask_only=True)
    assert mask.mode == "L"


def test_perceptual_dedup(tmp_path: Path):
    orig = _make_subject_image(tmp_path / "a_orig.png")
    # Create a resized + JPEG-recompressed near-duplicate
    near_dupe = tmp_path / "b_near_dupe.jpg"
    Image.open(orig).resize((320, 320), Image.Resampling.LANCZOS).save(near_dupe, quality=75)

    # Create a completely different image
    distinct = _make_table_image(tmp_path / "c_distinct.png", bordered=True)

    report = find_duplicate_groups([orig, near_dupe, distinct], threshold=0.25)
    assert report.total_images == 3
    assert report.duplicate_count == 1
    assert len(report.groups) == 1
    grp = report.groups[0]
    assert Path(grp.keep.path).name == "a_orig.png"
    assert Path(grp.duplicates[0].path).name == "b_near_dupe.jpg"


def test_aesthetic_blur_exposure_scoring(tmp_path: Path):
    sharp_path = _make_table_image(tmp_path / "sharp.png", bordered=True)
    blur_path = tmp_path / "blur.png"
    Image.open(sharp_path).filter(ImageFilter.GaussianBlur(radius=8)).save(blur_path)

    cg_s, sz_s = load_image_cgimage(sharp_path)
    cg_b, sz_b = load_image_cgimage(blur_path)
    s_sharp = score_image(cg_s, str(sharp_path), sz_s)
    s_blur = score_image(cg_b, str(blur_path), sz_b)

    for s in (s_sharp, s_blur):
        assert s.aesthetic_score is not None
        assert s.blur_score is not None
        assert s.exposure_score is not None
        assert isinstance(s.is_utility, bool)
    assert s_sharp.blur_score != s_blur.blur_score


def test_cli_smoke_all_subcommands(tmp_path: Path):
    # info
    r = runner.invoke(app, ["info", "--json"])
    assert r.exit_code == 0
    info = json.loads(r.stdout)
    assert info["vision_requests"]["VNRecognizeTextRequest"] is True

    # ocr
    txt_img = _make_text_image(tmp_path / "cli_txt.png", ["Hello MacVision"])
    r = runner.invoke(app, ["ocr", str(txt_img), "--json"])
    assert r.exit_code == 0
    ocr_data = json.loads(r.stdout)
    assert "MacVision" in ocr_data[0]["text"]

    # tables
    tbl_img = _make_table_image(tmp_path / "cli_tbl.png")
    r = runner.invoke(app, ["tables", str(tbl_img), "--format", "csv"])
    assert r.exit_code == 0
    assert "Hinge" in r.stdout

    # bg
    subj_img = _make_subject_image(tmp_path / "cli_subj.png")
    out_bg = tmp_path / "cli_subj_out.png"
    r = runner.invoke(app, ["bg", str(subj_img), "--crop", "-o", str(out_bg), "--json"])
    assert r.exit_code == 0
    assert out_bg.exists()

    # dedup
    dupe_img = tmp_path / "cli_subj_copy.jpg"
    Image.open(subj_img).save(dupe_img, quality=80)
    r = runner.invoke(app, ["dedup", str(subj_img), str(dupe_img), "--json"])
    assert r.exit_code == 0
    dedup_data = json.loads(r.stdout)
    assert dedup_data["duplicate_count"] == 1

    # score
    r = runner.invoke(app, ["score", str(subj_img), "--format", "json"])
    assert r.exit_code == 0
    score_data = json.loads(r.stdout)
    assert len(score_data) == 1
    assert score_data[0]["aesthetic_score"] is not None

    # gif
    out_gif = tmp_path / "cli_anim.gif"
    r = runner.invoke(
        app,
        ["gif", str(txt_img), str(subj_img), "-o", str(out_gif), "--transition", "crossfade", "--transition-frames", "2", "--fps", "6", "--json"],
    )
    assert r.exit_code == 0
    gif_data = json.loads(r.stdout)
    assert out_gif.exists()
    assert gif_data["frame_count"] == 4
    with Image.open(out_gif) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) == 4


def test_create_gif_modes(tmp_path: Path):
    f1 = _make_text_image(tmp_path / "g1.png", ["Frame One"], size=(320, 180))
    f2 = _make_subject_image(tmp_path / "g2.png")

    # Native ImageIO with ken-burns
    kb_gif = tmp_path / "ken_burns.gif"
    res_kb = create_gif([f1], kb_gif, fps=10, width=200, transition="ken-burns", transition_frames=4, bg_color="#FFFFFF")
    assert res_kb.frame_count == 4
    assert res_kb.width == 200
    assert res_kb.size_bytes > 0
    with Image.open(kb_gif) as im:
        assert im.format == "GIF"
        assert getattr(im, "n_frames", 1) == 4

    # Optional ffmpeg palettegen path (if installed)
    import shutil
    if shutil.which("ffmpeg"):
        ff_gif = tmp_path / "ffmpeg_out.gif"
        res_ff = create_gif([f1, f2], ff_gif, fps=5, transition="crossfade", transition_frames=2, engine="ffmpeg")
        assert res_ff.engine == "ffmpeg"
        assert res_ff.frame_count == 4
        assert ff_gif.exists()
        with Image.open(ff_gif) as im:
            assert im.format == "GIF"
            assert getattr(im, "n_frames", 1) == 4
