# macvision

A reusable, local macOS CLI toolkit and Python library wrapping Apple's native on-device **Vision** and **Quartz / CoreImage** frameworks.

<p align="center">
  <img src="./socials/macvision-demo.gif" alt="macvision & mac-m2-ai-lab demo on Apple M2" width="100%" />
</p>

Runs 100% locally using Apple's on-device Vision models (which macOS schedules across the Neural Engine, GPU, and CPU) — zero API keys, zero cloud billing, zero PyTorch/OpenCV dependencies, and a small memory footprint (works well on 8 GB Apple Silicon Macs).

> **Full Documentation:** See the [macvision Wiki](https://github.com/vrxmike/macvision/wiki) for complete CLI & Python Library API references, architecture internals, real-world pipelines, testing guides, and troubleshooting.

---

## Capabilities

| Subcommand | Apple Framework API | What It Does |
|---|---|---|
| `macvision info` | `Vision` | Verifies macOS version, chip, Python environment, and Vision request availability |
| `macvision ocr` | `VNRecognizeTextRequest` | Text & bounding-box extraction for images and multi-page PDFs (with word-level boxes, ROI, custom vocabulary) |
| `macvision tables` | `VNRecognizeDocumentsRequest` + spatial fallback | Extracts tables from images and PDFs to Markdown, CSV, or JSON |
| `macvision bg` | `VNGenerateForegroundInstanceMaskRequest` + `CoreImage` | Removes backgrounds into transparent PNG/WebP, tight-cropped cutouts, solid-color composites, or raw masks |
| `macvision dedup` | `VNGenerateImageFeaturePrintRequest` | Perceptual near-duplicate clustering (catches resized/recompressed copies MD5 misses); non-destructive by default |
| `macvision score` | `VNCalculateImageAestheticsScoresRequest` + `VNImageBlurScoreRequest` + `VNImageExposureScoreRequest` | Single-pass aesthetic quality, utility/screenshot flag, blur, and exposure scoring & filtering |
| `macvision gif` | `ImageIO` (`CGImageDestination`) + optional `ffmpeg` | Creates animated GIFs from images with `crossfade`, `ken-burns`, `--remove-bg`, and palettegen dithering |

---

## Requirements & Installation

- **OS:** macOS 14+ (Apple Silicon recommended; tested on **Apple M2, 8 GB RAM, macOS 26.7.3**). Some Vision requests need newer macOS releases; `macvision info` shows which are available. If one is missing, `tables` falls back to spatial clustering, and `score` returns `null` for the unavailable metric.
- **Dependencies:** `pyobjc-framework-Vision`, `pyobjc-framework-Quartz`, `pillow`, `typer`, `rich`
- **Python:** 3.11 – 3.13 (managed automatically by `uv`)
- **Tooling:** [`uv`](https://docs.astral.sh/uv/)

### Global CLI Install (Editable)

Install `macvision` globally so it can be run from any directory:

```bash
uv tool install --python 3.12 --editable .
```

Verify the installation and check which Apple Vision requests are active on your Mac:

```bash
macvision info
```

### Local Development Setup

```bash
cd /path/to/macvision   # your clone of this repository
uv sync --python 3.12 --extra dev
uv run pytest -v
```

---

## Supported Inputs

All commands accept one or more **files**, **directories**, or **`http://` / `https://` URLs** (directories are scanned recursively by default; disable with `--no-recursive`). Results are sorted (within each directory) and de-duplicated by resolved path/URL.

Remote URLs are streamed to a temporary directory that is automatically deleted when the command finishes. File extensions are inferred from the URL path first, then from the HTTP `Content-Type` header if needed. For `bg` and `gif`, when `-o/--output` is omitted on a URL input, the output is written to the current working directory so it persists after cleanup.

> **Errors:** a non-existent path, failed download, or an explicitly passed file/URL with an unsupported extension or `Content-Type` reports an error and exits with code `1`. Unsupported files found *inside* a directory are silently skipped. If no supported files are found, the command prints a warning to `stderr` and exits with code `1` (`dedup` needs at least 2 images).

- **Images:** `.png`, `.jpg`, `.jpeg`, `.webp`, `.heic`, `.heif`, `.tif`, `.tiff`, `.bmp`, `.gif`
- **Documents (`ocr` and `tables` only):** `.pdf` (multi-page PDFs are rendered in-memory via `Quartz.PDFDocument` — no `poppler` required)

---

## Command Reference

### 1. `macvision info`

Check your macOS version, chip, Python runtime, and live Vision framework availability.

```bash
macvision info
macvision info --json
```

---

### 2. `macvision ocr`

Extract text, line bounding boxes, and optional word-level bounding boxes from images or multi-page PDFs.

```bash
macvision ocr <PATHS...> [OPTIONS]
```

**Options:**
| Flag | Default | Description |
|---|---|---|
| `--fast` | `false` | Use `VNRequestTextRecognitionLevelFast` instead of `Accurate` |
| `--no-autocorrect` | `false` | Disable language correction (strongly recommended for URLs, domains, SKUs, and codes) |
| `-w, --custom-word TEXT` | — | Boost recognition of domain-specific words/brands (repeatable) |
| `-l, --lang TEXT` | auto | Explicit language codes, e.g. `-l en-US -l fr-FR` (repeatable; defaults to automatic detection) |
| `--roi x,y,w,h` | full image | Restrict OCR to a normalized top-left region `0..1` (e.g. `0,0,1,0.2` for top 20%) |
| `--word-boxes` | `false` | Include per-word pixel & normalized bounding boxes in `--json` output |
| `--pdf-dpi INT` | `200` | Render DPI for PDF pages |
| `--recursive / --no-recursive` | `true` | Recurse into subdirectories |
| `--json` | `false` | Emit structured JSON to `stdout` |
| `-o, --output PATH` | `stdout` | Save output to a file |

**Examples:**
```bash
# Quick plain-text OCR on a single image
macvision ocr screenshot.png

# OCR directly from an http(s):// URL (downloaded to a temp file and cleaned up automatically)
macvision ocr "https://example.com/article.webp" --no-autocorrect

# Accurate OCR on a scanned PDF without autocorrecting URLs/SKUs
macvision ocr invoice.pdf --no-autocorrect --custom-word SS304 --json -o invoice.json

# Scan only the bottom 25% of every image in a folder for watermark URLs
macvision ocr ./catalog/ --roi 0,0.75,1,0.25 --no-autocorrect --json

# Get word-level pixel coordinates for targeted masking/redaction
macvision ocr card.webp --word-boxes --json
```

**JSON Output Schema:**
```json
[
  {
    "path": "/abs/path/to/image.png",
    "width": 800,
    "height": 800,
    "text": "Line 1\nLine 2",
    "lines": [
      {
        "text": "Line 1",
        "confidence": 1.0,
        "bbox_px": [30, 28, 240, 62],
        "bbox_norm": [0.0375, 0.035, 0.2625, 0.0425],
        "words": [
          { "text": "Line", "bbox_px": [30, 28, 120, 62], "bbox_norm": [0.0375, 0.035, 0.1125, 0.0425] }
        ]
      }
    ]
  }
]
```
*(PDF records also include `"page": 1`, `"page": 2`, etc. All bounding boxes are **top-left origin** `[x0, y0, x1, y1]` in pixels and `[x, y, w, h]` normalized.)*

---

### 3. `macvision tables`

Extract structured tables from images and multi-page PDFs. Uses Apple's `VNRecognizeDocumentsRequest` (`tableRegions`) first. If it is unavailable on your macOS version or finds no tables on a page, `macvision` automatically falls back to OCR plus spatial row/column clustering. Each table's `source` is reported as `vision_document` or `spatial_grid`.

```bash
macvision tables <PATHS...> [OPTIONS]
```

**Options:**
| Flag | Default | Description |
|---|---|---|
| `-f, --format TEXT` | `md` | Output format: `md` (Markdown), `csv`, or `json` |
| `--autocorrect / --no-autocorrect` | `false` | Toggle OCR language correction |
| `--pdf-dpi INT` | `200` | Render DPI for PDF pages |
| `--recursive / --no-recursive` | `true` | Recurse into subdirectories |
| `-o, --output PATH` | `stdout` | Save extracted tables to a file |

With `--format csv`, tables from all pages/files are concatenated, separated by blank lines. With `--format json`, each record contains `path`, optional `page`, `width`, `height`, `transcript`, and `tables` (`source`, `num_rows`, `num_cols`, `rows`).

**Examples:**
```bash
# Extract tables from a PDF as Markdown
macvision tables price-list.pdf --format md

# Export a table screenshot directly to CSV
macvision tables pricing.png --format csv -o pricing.csv

# Structured JSON with full transcript + 2D rows array
macvision tables ./invoices/ --format json -o tables.json
```

---

### 4. `macvision bg`

Remove image backgrounds using Apple's on-device foreground instance segmentation (`VNGenerateForegroundInstanceMaskRequest`) and `CoreImage`.

```bash
macvision bg <PATHS...> [OPTIONS]
```

**Options:**
| Flag | Default | Description |
|---|---|---|
| `-o, --output PATH` | sibling `<stem>_nobg.<format>` (`<stem>_mask.<format>` with `--mask-only`) | Output file (single input whose path ends in `.png`/`.webp`) or output directory (otherwise; created if missing) |
| `--crop` | `false` | Tight-crop output to the foreground subject's bounding box |
| `--mask-only` | `false` | Export grayscale (`L`) foreground mask instead of an RGBA cutout |
| `--bg-color HEX` | transparent | Composite the cutout onto a solid RGB background (`#RGB` or `#RRGGBB`, e.g. `#FFFFFF`). Ignored with `--mask-only` |
| `-f, --format TEXT` | `png` | Output format: `png` or `webp` |
| `--recursive / --no-recursive` | `true` | Recurse into subdirectories |
| `--json` | `false` | Emit JSON summary (`input`, `output`, `orig_size`, `output_size`, `mode`) to `stdout` |

WebP output is saved at quality 92. If no foreground subject is detected in a file, the command stops with an error (in a batch, files already processed are kept).

**Examples:**
```bash
# Transparent cutout tightly cropped around the product
macvision bg hinge.webp --crop -o hinge_nobg.png

# Batch convert a product catalog onto pure white WebP
macvision bg ./products/ -o ./products-white/ --bg-color "#FFFFFF" --format webp

# Export binary foreground mask (useful to protect subjects during inpainting)
macvision bg hero.webp --mask-only -o hero_mask.png
```

---

### 5. `macvision dedup`

Find exact and **perceptual near-duplicate** images (resized, recompressed, minor color/crop differences) using Apple Vision feature print embeddings (unit-normalized) and cosine distance.

**Non-destructive by default:** never deletes files. Images are clustered transitively (if A≈B and B≈C, all three share a group). In each cluster, `macvision` marks the highest-resolution (then largest file size, then earliest path) image as `KEEP`; the rest are listed as duplicates. All pairs are compared, so cost grows quadratically with the number of images.

```bash
macvision dedup <PATHS...> [OPTIONS]
```

**Options:**
| Flag | Default | Description |
|---|---|---|
| `-t, --threshold FLOAT` | `0.25` | Max cosine distance (`0.0` = identical, `~1.0` = unrelated) |
| `--recursive / --no-recursive` | `true` | Recurse into subdirectories |
| `--move-dupes DIR` | — | **Moves** (not copies) duplicates into `DIR`, creating it if needed; name collisions get a `_1`, `_2`… suffix. `KEEP` files are untouched. Nothing is ever deleted |
| `--json` | `false` | Emit structured JSON report (`total_images`, `unique_count`, `duplicate_count`, `threshold`, `groups[].keep`, `groups[].duplicates[]`, plus `moved` when `--move-dupes` is used) |

**Threshold Tuning Guide:**
- `0.00 – 0.05`: Exact duplicates & re-saved/recompressed copies (zero false positives)
- `0.05 – 0.25`: Resized versions, different aspect ratios, or minor watermark edits (default: `0.25`)
- `0.25 – 0.40`: Visually similar shots of the same product/scene from slightly different angles

**Examples:**
```bash
# Report only (no files are moved)
macvision dedup ./catalog/ --threshold 0.05

# Machine-readable JSON report
macvision dedup ./catalog/ --threshold 0.20 --json

# Safely quarantine duplicates into a separate folder
macvision dedup ./catalog/ --threshold 0.05 --move-dupes ./quarantine_dupes/
```

---

### 6. `macvision score`

Score images in a **single batched Vision pass** for aesthetic quality, utility/screenshot classification, blur, and exposure.

```bash
macvision score <PATHS...> [OPTIONS]
```

**Options:**
| Flag | Default | Description |
|---|---|---|
| `-s, --sort TEXT` | `aesthetic` | Sort by: `aesthetic`, `blur`, `exposure`, or `path` |
| `--asc` | `false` | Sort ascending (default is descending for numeric scores; `path` is always ascending). Images with a missing score sort last in descending order |
| `--min-aesthetic FLOAT` | — | Keep only images with `aesthetic_score >= value` |
| `--max-blur FLOAT` | — | Keep only images with `blur_score <= value` |
| `--exclude-utility` | `false` | Filter out images Apple flags as utility (e.g. screenshots, documents) |
| `-f, --format TEXT` | `table` | Output format: `table` (Rich), `csv`, or `json` |
| `--recursive / --no-recursive` | `true` | Recurse into subdirectories |
| `-o, --output PATH` | `stdout` | Write CSV or JSON output to file (ignored for `table` format) |

Output fields: `path`, `width`, `height`, `aesthetic_score`, `is_utility`, `blur_score`, `exposure_score`. A metric is `null` (shown as `-` in the table) if that Vision request is unavailable on your macOS version; images with a `null` value are dropped when filtering on that metric.

**Examples:**
```bash
# Rank a gallery by aesthetic score
macvision score ./gallery/ --sort aesthetic

# Export quality metrics for an entire dataset to CSV
macvision score ./photos/ --format csv -o quality_report.csv

# Filter out screenshots and low-quality photos, returning JSON
macvision score ./uploads/ --min-aesthetic 0.25 --exclude-utility --format json
```

---

## Practical Pipelines & Scripting

Status messages go to `stderr`, while results go to `stdout` (unless `-o/--output` is used), so you can chain `macvision` with `jq` or shell tools when using `--json` (or `--format json`):

```bash
# 1. Audit a folder for any remaining watermark text
macvision ocr ./live-site-images-clean/ --no-autocorrect --json \
  | jq -r '.[] | select(.text | test("ali|glazier|co\\.ke"; "i")) | "\(.path): \(.text)"'

# 2. List only the top 5 highest-aesthetic hero images
macvision score ./gallery/ --sort aesthetic --format json \
  | jq -r '.[:5][] | "\(.aesthetic_score)\t\(.path)"'

# 3. Extract all unique product paths after perceptual deduplication
macvision dedup ./products/ --threshold 0.05 --json \
  | jq -r '.groups[].duplicates[].path'
```

---

## Using `macvision` as a Python Library

You can also import the engines directly inside your own Python scripts:

```python
from pathlib import Path
from macvision.io_utils import load_image_cgimage
from macvision.ocr import run_ocr
from macvision.bg import remove_background
from macvision.score import score_image

cg, size = load_image_cgimage(Path("product.webp"))

ocr_res = run_ocr(cg, size, language_correction=False, word_boxes=True)
print(ocr_res.text)

cutout = remove_background(cg, crop=True, bg_color="#FFFFFF")
cutout.save("product_white.png")

scores = score_image(cg, "product.webp", size)
print(scores.to_dict())
```

---

## Architecture

```text
macvision/
├── pyproject.toml
├── uv.lock
├── README.md
├── src/macvision/
│   ├── __init__.py      # Package version
│   ├── io_utils.py      # Recursive file discovery, CGImage & PDFDocument loading, coordinate & pixelbuffer utils
│   ├── ocr.py           # VNRecognizeTextRequest (lines + word boxes)
│   ├── tables.py        # VNRecognizeDocumentsRequest + spatial grid fallback (md/csv/json)
│   ├── bg.py            # VNGenerateForegroundInstanceMaskRequest + CoreImage RGBA/mask/composite export
│   ├── dedup.py         # VNGenerateImageFeaturePrintRequest + cosine distance + Union-Find clustering
│   ├── score.py         # Single-pass batched Aesthetics + Blur + Exposure scoring
│   └── cli.py           # Unified Typer + Rich CLI
└── tests/
    └── test_macvision.py # Self-contained synthetic pytest suite (run with `uv run pytest -v`)
```

Per-image processing loops wrap Objective-C allocations inside `objc.autorelease_pool()` so `CGImage` and `CVPixelBuffer` memory is reclaimed after each file, keeping RAM usage low on large directories. (`dedup` still keeps one feature-print vector per image in memory.)

---

## Troubleshooting

- **`No foreground subject detected in image` (`macvision bg`)**: Apple's foreground mask model expects a distinguishable subject against a background. Pure text graphics or completely flat images may return no instances.
- **A `tables`/`score` result looks empty or has `-`/`null` values**: your macOS version may lack that Vision request. Run `macvision info` to check.
- **`Input path does not exist` / `Unsupported file type`**: check the path and extension against [Supported Inputs](#supported-inputs); PDFs are accepted only by `ocr` and `tables`.
- **`macvision: command not found`**: Ensure `~/.local/bin` is in your `PATH` (or run `uv tool update-shell`).
- **Upgrading after edits**: Because the global install uses `--editable`, any edits in `src/macvision/` take effect immediately without reinstalling.

## Companion Lab: `mac-m2-ai-lab/`

This repository also includes [`mac-m2-ai-lab/`](mac-m2-ai-lab/), a standalone `uv`-managed Apple M2 native AI, LLM (`FoundationModels.framework`), compute, and video-editing (`VideoToolbox` / `VTFrameProcessor` / `AVFoundation` / `CoreImage`) probe suite.

```bash
cd mac-m2-ai-lab
uv run m2ai run-all --report reports/m2-capabilities.md
```
