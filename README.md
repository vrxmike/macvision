# macvision

A reusable, local macOS CLI toolkit and Python library wrapping Apple's native on-device **Vision** and **Quartz / CoreImage** frameworks.

Runs 100% locally on the **Apple Neural Engine (ANE)** and GPU — zero API keys, zero cloud billing, zero PyTorch/OpenCV bloat, and tiny memory footprint (ideal for 8 GB Apple Silicon Macs).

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

---

## Requirements & Installation

- **OS:** macOS 14+ (Apple Silicon recommended; tested on **Apple M2, 8 GB RAM, macOS 26.7.3**)
- **Python:** 3.11 – 3.13 (managed automatically by `uv`)
- **Tooling:** [`uv`](https://docs.astral.sh/uv/)

### Global CLI Install (Editable)

Install `macvision` globally so it can be run from any directory:

```bash
uv tool install --python 3.12 --editable /Users/stevenomike7gmail.com/mylabs/macvision
```

Verify the installation and check which Apple Vision requests are active on your Mac:

```bash
macvision info
```

### Local Development Setup

```bash
cd /Users/stevenomike7gmail.com/mylabs/macvision
uv sync --python 3.12 --extra dev
uv run pytest -v
```

---

## Supported Inputs

All commands accept one or more **files** or **directories** (directories are scanned recursively by default; disable with `--no-recursive`).

- **Images:** `.png`, `.jpg`, `.jpeg`, `.webp`, `.heic`, `.heif`, `.tif`, `.tiff`, `.bmp`, `.gif`
- **Documents (`ocr` and `tables`):** `.pdf` (multi-page PDFs are rendered in-memory via `Quartz.PDFDocument` — no `poppler` required)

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

Extract structured tables from images and multi-page PDFs. Uses Apple's `VNRecognizeDocumentsRequest` (`tableRegions`) first, and automatically falls back to spatial row/column bounding-box clustering for borderless or minimalist tables.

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
| `-o, --output PATH` | sibling `<stem>_nobg.png` | Output file path (for single input) or output directory (for batch) |
| `--crop` | `false` | Tight-crop output to the foreground subject's bounding box |
| `--mask-only` | `false` | Export grayscale (`L`) foreground mask instead of an RGBA cutout |
| `--bg-color HEX` | transparent | Composite the cutout onto a solid RGB background (e.g. `#FFFFFF` or `#F5F5F5`) |
| `-f, --format TEXT` | `png` | Output format: `png` or `webp` |
| `--recursive / --no-recursive` | `true` | Recurse into subdirectories |
| `--json` | `false` | Emit JSON summary to `stdout` |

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

Find exact and **perceptual near-duplicate** images (resized, recompressed, minor color/crop differences) using Apple Vision's 768-D feature print embeddings and cosine distance.

**Non-destructive by default:** never deletes files. In each duplicate cluster, `macvision` automatically marks the highest-resolution (then largest file size) image as `KEEP`.

```bash
macvision dedup <PATHS...> [OPTIONS]
```

**Options:**
| Flag | Default | Description |
|---|---|---|
| `-t, --threshold FLOAT` | `0.25` | Max cosine distance (`0.0` = identical, `~1.0` = unrelated) |
| `--recursive / --no-recursive` | `true` | Recurse into subdirectories |
| `--move-dupes DIR` | — | Safely move duplicates into `DIR` (preserves originals in `KEEP`) |
| `--json` | `false` | Emit structured JSON report |

**Threshold Tuning Guide:**
- `0.00 – 0.05`: Exact duplicates & re-saved/recompressed copies (zero false positives)
- `0.05 – 0.25`: Resized versions, different aspect ratios, or minor watermark edits (default: `0.25`)
- `0.25 – 0.40`: Visually similar shots of the same product/scene from slightly different angles

**Examples:**
```bash
# Dry-run report on a folder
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
| `--asc` | `false` | Sort ascending (default is descending for numeric scores) |
| `--min-aesthetic FLOAT` | — | Keep only images with `aesthetic_score >= value` |
| `--max-blur FLOAT` | — | Keep only images with `blur_score <= value` |
| `--exclude-utility` | `false` | Filter out utility images (screenshots, receipts, flat text graphics) |
| `-f, --format TEXT` | `table` | Output format: `table` (Rich), `csv`, or `json` |
| `--recursive / --no-recursive` | `true` | Recurse into subdirectories |
| `-o, --output PATH` | `stdout` | Write CSV or JSON output to file |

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

Every command sends logs/status to `stderr` and clean data to `stdout` when `--json` is enabled, so you can chain `macvision` with `jq` or shell tools:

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
    └── test_macvision.py # Self-contained synthetic pytest suite
```

All batch loops wrap Objective-C allocations inside `objc.autorelease_pool()` so `CGImage` and `CVPixelBuffer` memory is reclaimed immediately after each file — keeping RAM flat even on large directories on 8 GB Macs.

---

## Troubleshooting

- **`No foreground subject detected in image` (`macvision bg`)**: Apple's foreground mask model expects a distinguishable subject against a background. Pure text graphics or completely flat images may return no instances.
- **`macvision: command not found`**: Ensure `~/.local/bin` is in your `PATH` (or run `uv tool update-shell`).
- **Upgrading after edits**: Because the global install uses `--editable`, any edits in `/Users/stevenomike7gmail.com/mylabs/macvision/src/macvision/` take effect immediately without reinstalling.
