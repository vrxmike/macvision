# mac-m2-ai-lab

Zero-external-model-download exploration and benchmark lab for all native AI/LLM capabilities on **Apple M2 (8 GB Unified Memory, macOS 26)**.

## Architecture

- **`swift-probes/`**: Standalone Swift 6 CLI (`m2ai-swift`) linking directly against macOS 26 system frameworks (`FoundationModels`, `CoreML`, `CreateML`, `Metal`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, `Accelerate`, `NaturalLanguage`, `SoundAnalysis`, `Speech`, `Vision`).
- **`src/m2ai/`**: `uv`-managed Python CLI (`m2ai`) that orchestrates probes, audits open-source Apple Silicon runtime readiness (`MLX`, `llama.cpp`, `Ollama`, PyTorch MPS, `coremltools`), calculates 8 GB unified memory LLM budgets, and exports Markdown + JSON reports.

## Quickstart

```bash
cd /Users/stevenomike7gmail.com/mylabs/macvision/mac-m2-ai-lab

# Run full suite and generate reports/m2-capabilities.md + .json
uv run m2ai run-all --report reports/m2-capabilities.md

# Or run individual pillars
uv run m2ai hardware
uv run m2ai llm
uv run m2ai compute
uv run m2ai native-ai
uv run m2ai runtimes
```

## Tests

```bash
uv run pytest
```
