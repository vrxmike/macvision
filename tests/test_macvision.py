"""Automated pytest suite for macvision using self-contained synthetic fixtures."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.parse import urlparse

import pytest
import Quartz
from Foundation import NSURL
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from typer.testing import CliRunner

from macvision.bg import remove_background
from macvision.cli import app
from macvision.dedup import find_duplicate_groups
from macvision.gif import create_gif
from macvision.io_utils import is_url, load_cgimages, load_image_cgimage, resolve_inputs
from macvision.ocr import run_ocr
from macvision.score import score_image
from macvision.screens import rectify_quad, sample_screen_palette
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


def _start_test_http_server(routes: dict[str, tuple[int, str, bytes]]):
    """Start an offline ThreadingHTTPServer on 127.0.0.1:0 serving synthetic routes."""
    hit_counts: dict[str, int] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            req_path = urlparse(self.path).path
            hit_counts[req_path] = hit_counts.get(req_path, 0) + 1
            if req_path not in routes:
                self.send_response(404)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(b"not found")
                return
            status, content_type, body = routes[req_path]
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", hit_counts


def test_url_helpers_and_resolve_inputs_cleanup(tmp_path: Path):
    assert is_url("https://example.com/a.webp") is True
    assert is_url("http://127.0.0.1:8000/img.png?v=1") is True
    assert is_url("ftp://example.com/a.png") is False
    assert is_url("/tmp/local.png") is False
    assert is_url(Path("/tmp/local.png")) is False

    img_path = _make_text_image(tmp_path / "srv.png", ["Remote Test"])
    img_bytes = img_path.read_bytes()

    server, base_url, hits = _start_test_http_server(
        {
            "/article.png": (200, "image/png", img_bytes),
            "/download": (200, "image/png; charset=binary", img_bytes),
            "/page": (200, "text/html", b"<html>nope</html>"),
        }
    )
    try:
        # Extension + query string + dedup + cleanup
        url_ext = f"{base_url}/article.png?v=1"
        temp_paths: list[Path] = []
        with resolve_inputs([url_ext, url_ext], include_pdfs=True) as resolved:
            assert len(resolved) == 1
            item = resolved[0]
            assert item.is_remote is True
            assert item.display == url_ext
            assert item.path.exists()
            assert item.path.suffix == ".png"
            temp_paths.append(item.path)
        assert hits["/article.png"] == 1
        assert not temp_paths[0].exists()

        # Extensionless URL inferred via Content-Type
        url_ct = f"{base_url}/download"
        with resolve_inputs([url_ct], include_pdfs=False) as resolved:
            assert len(resolved) == 1
            assert resolved[0].path.suffix == ".png"

        # Unsupported Content-Type rejected
        with pytest.raises(ValueError, match="Unsupported remote file type"):
            with resolve_inputs([f"{base_url}/page"], include_pdfs=False):
                pass

        # HTTP 404 reported cleanly
        with pytest.raises(RuntimeError, match="HTTP 404"):
            with resolve_inputs([f"{base_url}/missing.png"], include_pdfs=False):
                pass
    finally:
        server.shutdown()
        server.server_close()


def test_cli_url_inputs_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    txt_img = _make_text_image(tmp_path / "remote_txt.png", ["Hello Remote"])
    subj_img = _make_subject_image(tmp_path / "remote_subj.png")

    server, base_url, _ = _start_test_http_server(
        {
            "/txt.png": (200, "image/png", txt_img.read_bytes()),
            "/subj.png": (200, "image/png", subj_img.read_bytes()),
        }
    )
    try:
        txt_url = f"{base_url}/txt.png"
        subj_url = f"{base_url}/subj.png"

        # ocr
        r = runner.invoke(app, ["ocr", txt_url, "--json"])
        assert r.exit_code == 0, r.stderr
        ocr_data = json.loads(r.stdout)
        assert ocr_data[0]["path"] == txt_url
        assert "Hello" in ocr_data[0]["text"]

        # score
        r = runner.invoke(app, ["score", subj_url, "--format", "json"])
        assert r.exit_code == 0, r.stderr
        score_data = json.loads(r.stdout)
        assert score_data[0]["path"] == subj_url
        assert score_data[0]["aesthetic_score"] is not None

        # bg without -o writes to cwd and persists after temp cleanup
        out_dir = tmp_path / "cwd_out"
        out_dir.mkdir()
        monkeypatch.chdir(out_dir)
        r = runner.invoke(app, ["bg", subj_url, "--json"])
        assert r.exit_code == 0, r.stderr
        bg_data = json.loads(r.stdout)
        assert bg_data[0]["input"] == subj_url
        saved_path = Path(bg_data[0]["output"])
        assert saved_path.parent == out_dir
        assert saved_path.exists()

        # missing URL exits with code 1 cleanly (no traceback)
        r = runner.invoke(app, ["ocr", f"{base_url}/does-not-exist.webp"])
        assert r.exit_code == 1
        assert "HTTP 404" in r.stderr
    finally:
        server.shutdown()
        server.server_close()


def test_screens_rectify_and_palette(tmp_path: Path):
    src = tmp_path / "mockup.png"
    img = Image.new("RGB", (600, 400), (8, 12, 14))
    draw = ImageDraw.Draw(img)
    quad = [(120, 80), (460, 100), (440, 320), (100, 290)]
    draw.polygon(quad, fill=(18, 24, 30), outline=(45, 55, 65))
    draw.rectangle([160, 150, 210, 240], fill=(16, 185, 129))
    draw.rectangle([240, 170, 290, 250], fill=(239, 68, 68))
    img.save(src)

    cg, size = load_image_cgimage(src)
    rect = rectify_quad(cg, size, (quad[0], quad[1], quad[2], quad[3]), out_size=(320, 200))
    assert rect.size == (320, 200)
    assert rect.mode == "RGB"

    pal = sample_screen_palette(rect)
    assert pal["screenBg"].startswith("#")
    assert pal["bull"].startswith("#")
    assert pal["bear"].startswith("#")

    # Universal CLI with arbitrary named quads + auto-inferred output size
    overlay = tmp_path / "overlay.png"
    r = runner.invoke(
        app,
        [
            "screens",
            str(src),
            "--quad",
            "tablet=120,80,460,100,440,320,100,290",
            "--quad",
            "badge=20,20,100,20,100,80,20,80",
            "--size",
            "badge=160x120",
            "--debug-overlay",
            str(overlay),
        ],
    )
    assert r.exit_code == 0, r.stderr
    data = json.loads(r.stdout)
    assert set(data["screens"].keys()) == {"tablet", "badge"}
    assert data["screens"]["badge"]["logicalSize"] == {"width": 160, "height": 120}
    assert data["screens"]["tablet"]["logicalSize"]["width"] > 500
    assert overlay.exists()


def test_bg_preserve_glow_and_edge_feather(tmp_path: Path):
    p = _make_subject_image(tmp_path / "glow_subject.png")
    cg, _ = load_image_cgimage(p)
    out = remove_background(
        cg,
        preserve_glow=True,
        glow_low=20.0,
        glow_high=80.0,
        edge_feather=24,
    )
    assert out.mode == "RGBA"
    w, h = out.size
    px = out.load()
    # Outer 1px borders must be strictly alpha == 0
    assert max(px[x, 0][3] for x in range(w)) == 0
    assert max(px[x, h - 1][3] for x in range(w)) == 0
    assert max(px[0, y][3] for y in range(h)) == 0
    assert max(px[w - 1, y][3] for y in range(h)) == 0
    # Center subject remains opaque
    assert px[w // 2, h // 2][3] == 255

    # Invalid bounds raise ValueError cleanly
    with pytest.raises(ValueError, match="glow_low"):
        remove_background(cg, preserve_glow=True, glow_low=90.0, glow_high=40.0)
    with pytest.raises(ValueError, match="edge_feather"):
        remove_background(cg, edge_feather=-4)
