# `macvision` — X (Twitter) Launch Drafts

> **Repo:** `https://github.com/vrxmike/macvision`  
> **Angle:** Indie builder showcase + technical / dev-focused  
> **Note on character counts:** X counts every URL as **23 characters** (`t.co` shortening). All tweets below are verified ≤280 characters under X's rules.

---

## 1. Single X Post Options (≤280 characters)

### Option A — Indie Builder + Technical Punch
```text
Skip cloud vision APIs & PyTorch — macOS already ships Apple Vision on-device.

I built macvision, a local CLI + Python lib for:
• OCR (images & PDFs)
• Table extraction
• BG removal
• Perceptual dedup
• Quality scoring

Zero API keys. 8GB Mac friendly:
https://github.com/vrxmike/macvision
```

### Option B — Dev / CLI-First
```text
Built macvision: a 100% local macOS CLI & Python lib wrapping Apple's Vision + CoreImage frameworks.

ocr · tables · bg · dedup · score

No PyTorch, OpenCV, Poppler, or cloud APIs. Emits jq-ready JSON on stdout & runs smoothly on an 8GB M2.

https://github.com/vrxmike/macvision
```

---

## 2. Short 4-Tweet Thread Option

### Tweet 1 — Hook + Value Prop *(attach primary visual here)*
```text
You don't need cloud vision APIs or gigabytes of PyTorch/OpenCV on a Mac — macOS already ships Apple's on-device Vision models.

I built macvision: a 100% local CLI toolkit & Python lib wrapping Vision + CoreImage.

Zero API keys. Runs smoothly on an 8GB M2. 🧵👇
```

### Tweet 2 — The 5 Workflows
```text
5 local Vision workflows in one CLI:

• ocr — text + word boxes (images & PDFs, no Poppler)
• tables — tables to Markdown, CSV, or JSON
• bg — cutouts, tight crops, solid BG, or masks
• dedup — perceptual near-duplicate clustering
• score — aesthetics, blur & exposure
```

### Tweet 3 — Built for Real Pipelines
```text
Built for real scripts & pipelines:

• JSON on stdout, logs on stderr → pipe straight into jq
• Importable Python API (run_ocr, remove_background, score_image)
• Native Quartz.PDFDocument rendering
• objc.autorelease_pool() per image to keep RAM low on large folders
```

### Tweet 4 — Install + Repo CTA
```text
Install in one command with uv:
uv tool install --python 3.12 --editable .

Code, full CLI/Python docs & wiki:
https://github.com/vrxmike/macvision

If you build local macOS tooling or image/PDF pipelines, give it a spin — feedback & PRs welcome!
```

---

## 3. Visual Asset Plan

A crisp visual attached to the single post (or Tweet 1 of the thread) will significantly lift engagement.

### Recommended Layout (16:9 — `1600×900` or `1200×675`)
Pick one of these two formats:

1. **Dev-Native Terminal Showcase (Fastest)**
   - Capture a clean dark terminal window (Ghostty / iTerm2 / [Charm Freeze](https://github.com/charmbracelet/freeze) / [Ray.so](https://ray.so)) showing two real commands side by side or stacked:
     - `macvision info` (shows macOS version, Apple Silicon chip, and live Vision requests)
     - `macvision score ./samples/ --sort aesthetic` (renders a colorful Rich table)
2. **2-Panel Split: Terminal + Visual Result (Highest Engagement)**
   - **Left panel:** Clean terminal snippet running:
     ```bash
     macvision bg product.webp --crop -o cutout.png
     macvision tables invoice.pdf --format md
     ```
   - **Right panel:** Before/after transparent cutout (checkerboard background) or the clean Markdown table output.

### Quick Capture Commands
Run these in a fresh terminal tab with a clean prompt before taking your screenshot:

```bash
# 1. Verify environment & Vision framework availability
macvision info

# 2. Show a Rich-formatted scoring table on a small folder of sample images
macvision score ./path/to/samples/ --sort aesthetic

# 3. Show jq-friendly OCR pipeline
macvision ocr ./sample.png --no-autocorrect --json | jq '.[0].lines[:3]'
```

### Framing Checklist
- **Aspect ratio:** `16:9` (avoids awkward cropping in the X timeline preview)
- **Font size:** `16–18px` monospace with generous padding so text is legible on mobile
- **Contrast:** Dark theme (e.g., Catppuccin Mocha / Tokyo Night) with high-contrast Rich table output
- **Privacy:** Confirm no personal paths or sensitive filenames appear in the prompt or JSON output
