"""Markdown & JSON capability matrix report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def render_markdown_report(combined: dict[str, Any]) -> str:
    """Render a structured Markdown capability & benchmark report."""
    lines: list[str] = []
    ts = combined.get("timestampISO8601", "unknown")
    hw = combined.get("hardware") or {}
    llm = combined.get("llm") or {}
    compute = combined.get("compute") or {}
    native_ai = combined.get("nativeAI") or {}
    runtimes = combined.get("runtimes") or []
    budget = combined.get("memoryBudget") or {}

    lines.append("# Apple M2 Native AI & LLM Capabilities Report")
    lines.append("")
    lines.append(f"- **Generated:** `{ts}`")
    lines.append(f"- **Chip:** `{hw.get('chipBrand', 'Unknown')}` ({hw.get('totalCores', '?')} CPU cores: {hw.get('performanceCores', '?')}P + {hw.get('efficiencyCores', '?')}E)")
    lines.append(f"- **OS:** `{hw.get('osVersion', 'Unknown')}`")
    lines.append(f"- **Unified Memory:** `{hw.get('physicalMemoryGB', '?')} GB` (Metal recommended working set: `{hw.get('recommendedMaxWorkingSetGB', '?')} GB`)")
    lines.append(f"- **Metal GPU:** `{hw.get('metalDeviceName', 'Unknown')}` (Apple8=`{hw.get('supportsApple8Family')}`, Metal3=`{hw.get('supportsMetal3')}`)")
    ane_cores = hw.get("neuralEngineCoreCount")
    lines.append(f"- **Apple Neural Engine:** Detected=`{hw.get('neuralEngineDetected')}` ({ane_cores if ane_cores else '?'} cores)")
    lines.append(f"- **Core ML Compute Devices:** `{', '.join(hw.get('coreMLComputeDevices', []))}`")
    lines.append("")

    # Section 1: Native On-Device LLM (FoundationModels)
    lines.append("## 1. Native On-Device LLM (`FoundationModels.framework`)")
    lines.append("")
    if llm:
        lines.append(f"- **General Model Status:** `{llm.get('generalModelStatus')}` — {llm.get('generalModelReason')}")
        lines.append(f"- **Content Tagging Model Status:** `{llm.get('contentTaggingStatus')}`")
        lines.append("")
        tests = llm.get("tests") or []
        if tests:
            lines.append("| Test | Status | Latency (ms) | TTFT (ms) | Est. tok/s | Output Preview |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | :--- |")
            for t in tests:
                preview = (t.get("outputPreview") or "").replace("\n", " ").replace("|", "\\|")[:100]
                lines.append(
                    f"| {t.get('testName')} | `{t.get('status')}` | {t.get('latencyMs') or '-'} | "
                    f"{t.get('ttftMs') or '-'} | {t.get('approxTokensPerSec') or '-'} | {preview} |"
                )
            lines.append("")
        for note in llm.get("notes") or []:
            lines.append(f"> {note}")
        lines.append("")

    # Section 2: Compute Benchmarks
    lines.append("## 2. M2 Compute Benchmarks (CPU/AMX vs Metal GPU vs Core ML)")
    lines.append("")
    benchmarks = compute.get("benchmarks") or []
    if benchmarks:
        lines.append("| Benchmark | Engine | Precision | Shape | Avg Latency (ms) | Throughput (GFLOPS) |")
        lines.append("| :--- | :--- | :--- | :--- | ---: | ---: |")
        for b in benchmarks:
            gflops = f"{b['throughputGflops']:.1f}" if b.get("throughputGflops") is not None else "-"
            lines.append(
                f"| {b.get('name')} | {b.get('engine')} | {b.get('precision')} | "
                f"`{b.get('shape')}` | {b.get('latencyMs')} | {gflops} |"
            )
        lines.append("")

    # Section 3: Built-in Native AI Frameworks
    lines.append("## 3. Built-In macOS 26 Native AI Frameworks")
    lines.append("")
    caps = native_ai.get("capabilities") or []
    if caps:
        lines.append("| Framework | Capability | Status | Latency (ms) | Summary |")
        lines.append("| :--- | :--- | :--- | ---: | :--- |")
        for c in caps:
            summary = (c.get("summary") or "").replace("|", "\\|")
            lat = c.get("latencyMs") if c.get("latencyMs") is not None else "-"
            lines.append(
                f"| `{c.get('framework')}` | {c.get('capability')} | `{c.get('status')}` | {lat} | {summary} |"
            )
        lines.append("")

    # Section 4: Open-Source Apple Silicon Runtimes
    lines.append("## 4. Open-Source Apple Silicon Runtime Readiness")
    lines.append("")
    if runtimes:
        lines.append("| Runtime | Category | Installed | Detail | Install Command |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        for r in runtimes:
            status = "YES" if r.get("installed") else "NO"
            lines.append(
                f"| {r.get('name')} | {r.get('category')} | `{status}` | {r.get('detail')} | `{r.get('install_hint')}` |"
            )
        lines.append("")

    # Section 5: 8 GB M2 Unified Memory Model Sizing Guide
    lines.append("## 5. 8 GB M2 Local LLM Memory Sizing Guide")
    lines.append("")
    if budget:
        lines.append(f"- **Safe Model + KV Cache Budget:** ~`{budget.get('safe_model_budget_gb')} GB` (out of `{budget.get('physical_memory_gb')} GB` unified RAM)")
        lines.append("")
        lines.append("| Model Class | Quantization | Weights (GB) | Total Est. (GB) | Fits 8 GB M2? | Recommended Engine |")
        lines.append("| :--- | :--- | ---: | ---: | :--- | :--- |")
        for row in budget.get("models") or []:
            lines.append(
                f"| {row['model_class']} | {row['quantization']} | {row['weights_gb']} | "
                f"{row['total_gb']} | **{row['fits_8gb_m2']}** | {row['recommended_engine']} |"
            )
        lines.append("")

    # Section 6: Native Video Editing & Media Engine
    video = combined.get("video") or {}
    if video:
        lines.append("## 6. Native Video Editing & Media Engine (`VideoToolbox` / `AVFoundation` / `CoreImage`)")
        lines.append("")

        codecs = video.get("codecs") or []
        if codecs:
            lines.append("### Hardware Codec Matrix")
            lines.append("")
            lines.append("| Codec | FourCC | HW Decode | HW Encode | SW Encode |")
            lines.append("| :--- | :--- | :--- | :--- | :--- |")
            for c in codecs:
                lines.append(
                    f"| {c.get('codec')} | `{c.get('fourCC')}` | "
                    f"`{'YES' if c.get('hardwareDecode') else 'NO'}` | "
                    f"`{'YES' if c.get('hardwareEncode') else 'NO'}` | "
                    f"`{'YES' if c.get('softwareEncodeAvailable') else 'NO'}` |"
                )
            lines.append("")

        fps_list = video.get("frameProcessors") or []
        if fps_list:
            lines.append("### macOS 26 `VTFrameProcessor` AI Video Features")
            lines.append("")
            lines.append("| Processor | Capability | Supported | Note |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for p in fps_list:
                lines.append(
                    f"| `{p.get('name')}` | {p.get('capability')} | "
                    f"`{'YES' if p.get('supported') else 'NO'}` | {p.get('note')} |"
                )
            lines.append("")

        benches = video.get("benchmarks") or []
        if benches:
            lines.append("### Encode / Decode / Grading / Export Benchmarks")
            lines.append("")
            lines.append("| Benchmark | Resolution | Frames | Avg ms/frame | FPS |")
            lines.append("| :--- | :--- | ---: | ---: | ---: |")
            for b in benches:
                lines.append(
                    f"| {b.get('name')} | `{b.get('resolution')}` | {b.get('frameCount')} | "
                    f"{b.get('avgFrameMs')} | {b.get('fps')} |"
                )
            lines.append("")

        pro_caps = video.get("proVideoCapabilities") or []
        if pro_caps:
            lines.append("### Pro Video & Vision Video AI Capabilities")
            lines.append("")
            lines.append("| Framework | Capability | Status | Latency (ms) | Summary |")
            lines.append("| :--- | :--- | :--- | ---: | :--- |")
            for c in pro_caps:
                summary = (c.get("summary") or "").replace("|", "\\|")
                lat = c.get("latencyMs") if c.get("latencyMs") is not None else "-"
                lines.append(
                    f"| `{c.get('framework')}` | {c.get('capability')} | `{c.get('status')}` | {lat} | {summary} |"
                )
            lines.append("")

        presets = video.get("exportPresets") or []
        if presets:
            lines.append(f"**Key Export Presets (`{len(presets)}`):** " + ", ".join(f"`{p}`" for p in presets))
            lines.append("")

        for note in video.get("notes") or []:
            lines.append(f"> {note}")
        lines.append("")

    return "\n".join(lines)


def write_reports(combined: dict[str, Any], md_path: Path) -> tuple[Path, Path]:
    """Write both Markdown and companion JSON reports."""
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_content = render_markdown_report(combined)
    md_path.write_text(md_content, encoding="utf-8")

    json_path = md_path.with_suffix(".json")
    json_path.write_text(json.dumps(combined, indent=2, sort_keys=True), encoding="utf-8")
    return md_path, json_path
