"""Typer CLI orchestrator for the Apple M2 Native AI & LLM Exploration Lab."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from m2ai.reporter import write_reports
from m2ai.runner import run_swift_probe
from m2ai.runtimes import check_open_source_runtimes, compute_memory_budget

app = typer.Typer(
    name="m2ai",
    help="Zero-download exploration & benchmark lab for Apple M2 native AI/LLM capabilities.",
    no_args_is_help=True,
)
console = Console()


def _print_hardware(hw: dict) -> None:
    table = Table(title="Apple M2 Silicon & Compute Devices")
    table.add_column("Property", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Chip", str(hw.get("chipBrand")))
    table.add_row("OS", str(hw.get("osVersion")))
    table.add_row("CPU Cores", f"{hw.get('totalCores')} ({hw.get('performanceCores')}P + {hw.get('efficiencyCores')}E)")
    table.add_row("Unified Memory", f"{hw.get('physicalMemoryGB')} GB")
    table.add_row("Metal GPU", f"{hw.get('metalDeviceName')} (working set: {hw.get('recommendedMaxWorkingSetGB')} GB)")
    table.add_row("Apple Neural Engine", f"Detected={hw.get('neuralEngineDetected')} ({hw.get('neuralEngineCoreCount')} cores)")
    table.add_row("Core ML Devices", ", ".join(hw.get("coreMLComputeDevices", [])))
    table.add_row("Thermal State", str(hw.get("thermalState")))
    console.print(table)


def _print_llm(llm: dict) -> None:
    console.print(f"\n[bold cyan]FoundationModels.framework[/bold cyan]: [bold]{llm.get('generalModelStatus')}[/bold] — {llm.get('generalModelReason')}")
    tests = llm.get("tests") or []
    if tests:
        table = Table(title="On-Device Apple FoundationModels Live Probes")
        table.add_column("Test", style="cyan")
        table.add_column("Status")
        table.add_column("Latency (ms)", justify="right")
        table.add_column("TTFT (ms)", justify="right")
        table.add_column("Est. tok/s", justify="right")
        table.add_column("Output Preview")
        for t in tests:
            table.add_row(
                str(t.get("testName")),
                str(t.get("status")),
                str(t.get("latencyMs") or "-"),
                str(t.get("ttftMs") or "-"),
                str(t.get("approxTokensPerSec") or "-"),
                (t.get("outputPreview") or "")[:70],
            )
        console.print(table)


def _print_compute(compute: dict) -> None:
    table = Table(title="M2 Synthetic Compute Benchmarks (Zero Downloads)")
    table.add_column("Benchmark", style="cyan")
    table.add_column("Engine", style="magenta")
    table.add_column("Precision")
    table.add_column("Shape")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("GFLOPS", justify="right", style="green")
    for b in compute.get("benchmarks") or []:
        gflops = f"{b['throughputGflops']:.1f}" if b.get("throughputGflops") is not None else "-"
        table.add_row(
            str(b.get("name")),
            str(b.get("engine")),
            str(b.get("precision")),
            str(b.get("shape")),
            str(b.get("latencyMs")),
            gflops,
        )
    console.print(table)


def _print_native_ai(native_ai: dict) -> None:
    table = Table(title="Built-In macOS 26 Native AI Frameworks")
    table.add_column("Framework", style="cyan")
    table.add_column("Status")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Summary")
    for c in native_ai.get("capabilities") or []:
        table.add_row(
            str(c.get("framework")),
            str(c.get("status")),
            str(c.get("latencyMs") if c.get("latencyMs") is not None else "-"),
            str(c.get("summary")),
        )
    console.print(table)


def _print_video(video: dict) -> None:
    codecs = video.get("codecs") or []
    if codecs:
        table = Table(title="Apple M2 Hardware Codec Matrix (VideoToolbox)")
        table.add_column("Codec", style="cyan")
        table.add_column("FourCC")
        table.add_column("HW Decode")
        table.add_column("HW Encode")
        table.add_column("SW Encode")
        for c in codecs:
            table.add_row(
                str(c.get("codec")),
                str(c.get("fourCC")),
                "YES" if c.get("hardwareDecode") else "NO",
                "YES" if c.get("hardwareEncode") else "NO",
                "YES" if c.get("softwareEncodeAvailable") else "NO",
            )
        console.print(table)

    fps_list = video.get("frameProcessors") or []
    if fps_list:
        table = Table(title="macOS 26 VTFrameProcessor AI Video Features")
        table.add_column("Processor", style="cyan")
        table.add_column("Capability")
        table.add_column("Supported")
        for p in fps_list:
            table.add_row(
                str(p.get("name")),
                str(p.get("capability")),
                "YES" if p.get("supported") else "NO",
            )
        console.print(table)

    benches = video.get("benchmarks") or []
    if benches:
        table = Table(title="M2 Video Benchmarks (Zero Downloads)")
        table.add_column("Benchmark", style="cyan")
        table.add_column("Resolution")
        table.add_column("Frames", justify="right")
        table.add_column("Avg ms/frame", justify="right")
        table.add_column("FPS", justify="right", style="green")
        for b in benches:
            table.add_row(
                str(b.get("name")),
                str(b.get("resolution")),
                str(b.get("frameCount")),
                str(b.get("avgFrameMs")),
                str(b.get("fps")),
            )
        console.print(table)

    pro_caps = video.get("proVideoCapabilities") or []
    if pro_caps:
        table = Table(title="Pro Video & Vision Video AI Capabilities")
        table.add_column("Framework", style="cyan")
        table.add_column("Capability")
        table.add_column("Status")
        table.add_column("Latency (ms)", justify="right")
        table.add_column("Summary")
        for c in pro_caps:
            table.add_row(
                str(c.get("framework")),
                str(c.get("capability")),
                str(c.get("status")),
                str(c.get("latencyMs") if c.get("latencyMs") is not None else "-"),
                str(c.get("summary")),
            )
        console.print(table)


@app.command()
def hardware(
    json_output: bool = typer.Option(False, "--json", help="Print raw JSON output"),
    rebuild: bool = typer.Option(False, "--rebuild", help="Force rebuild of Swift binary"),
) -> None:
    """Probe M2 CPU, Metal GPU, Neural Engine, and unified memory."""
    data = run_swift_probe("hardware", rebuild=rebuild)
    if json_output:
        console.print_json(json.dumps(data))
        return
    _print_hardware(data["hardware"])


@app.command()
def llm(
    json_output: bool = typer.Option(False, "--json", help="Print raw JSON output"),
    rebuild: bool = typer.Option(False, "--rebuild", help="Force rebuild of Swift binary"),
) -> None:
    """Probe Apple FoundationModels.framework on-device LLM."""
    data = run_swift_probe("llm", rebuild=rebuild)
    if json_output:
        console.print_json(json.dumps(data))
        return
    _print_llm(data["llm"])


@app.command()
def compute(
    json_output: bool = typer.Option(False, "--json", help="Print raw JSON output"),
    rebuild: bool = typer.Option(False, "--rebuild", help="Force rebuild of Swift binary"),
) -> None:
    """Run Accelerate/AMX, Metal/MPSGraph, and Core ML compute benchmarks."""
    data = run_swift_probe("compute", rebuild=rebuild)
    if json_output:
        console.print_json(json.dumps(data))
        return
    _print_compute(data["compute"])


@app.command("native-ai")
def native_ai(
    json_output: bool = typer.Option(False, "--json", help="Print raw JSON output"),
    rebuild: bool = typer.Option(False, "--rebuild", help="Force rebuild of Swift binary"),
) -> None:
    """Probe NaturalLanguage, Vision, SoundAnalysis, CreateML, Speech, Translation, ImagePlayground."""
    data = run_swift_probe("native-ai", rebuild=rebuild)
    if json_output:
        console.print_json(json.dumps(data))
        return
    _print_native_ai(data["nativeAI"])


@app.command()
def video(
    json_output: bool = typer.Option(False, "--json", help="Print raw JSON output"),
    rebuild: bool = typer.Option(False, "--rebuild", help="Force rebuild of Swift binary"),
) -> None:
    """Probe VideoToolbox codecs, VTFrameProcessor AI, AVFoundation export, and CoreImage grading."""
    data = run_swift_probe("video", rebuild=rebuild)
    if json_output:
        console.print_json(json.dumps(data))
        return
    _print_video(data["video"])


@app.command()
def runtimes(
    json_output: bool = typer.Option(False, "--json", help="Print raw JSON output"),
) -> None:
    """Audit Apple Silicon open-source runtime readiness & 8 GB M2 model sizing."""
    rt = check_open_source_runtimes()
    budget = compute_memory_budget()
    if json_output:
        console.print_json(json.dumps({"runtimes": rt, "memoryBudget": budget}))
        return
    table = Table(title="Open-Source Apple Silicon Runtime Readiness")
    table.add_column("Runtime", style="cyan")
    table.add_column("Installed")
    table.add_column("Detail")
    table.add_column("Install Hint")
    for r in rt:
        table.add_row(r["name"], "YES" if r["installed"] else "NO", r["detail"], r["install_hint"])
    console.print(table)


@app.command("run-all")
def run_all(
    report: Optional[Path] = typer.Option(
        Path("reports/m2-capabilities.md"),
        "--report",
        help="Path to write Markdown (+ companion JSON) capability report",
    ),
    rebuild: bool = typer.Option(False, "--rebuild", help="Force rebuild of Swift binary"),
) -> None:
    """Run all M2 AI/LLM probes, print summary tables, and write Markdown + JSON reports."""
    console.print("[bold]Running full Apple M2 native AI & LLM probe suite...[/bold]")
    data = run_swift_probe("all", rebuild=rebuild)

    hw = data.get("hardware") or {}
    data["runtimes"] = check_open_source_runtimes()
    data["memoryBudget"] = compute_memory_budget(
        physical_memory_gb=float(hw.get("physicalMemoryGB", 8.0)),
        metal_working_set_gb=float(hw.get("recommendedMaxWorkingSetGB", 5.33)),
    )

    _print_hardware(hw)
    _print_llm(data["llm"])
    _print_compute(data["compute"])
    _print_native_ai(data["nativeAI"])
    if data.get("video"):
        _print_video(data["video"])

    if report is not None:
        md_path, json_path = write_reports(data, report)
        console.print(f"\n[bold green]Reports written:[/bold green]\n- {md_path}\n- {json_path}")


if __name__ == "__main__":
    app()
