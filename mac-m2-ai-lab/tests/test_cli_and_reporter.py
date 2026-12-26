"""Unit tests for m2ai runtimes, memory budget, and report generation."""

from pathlib import Path

from m2ai.reporter import render_markdown_report, write_reports
from m2ai.runtimes import check_open_source_runtimes, compute_memory_budget


def test_memory_budget_8gb():
    budget = compute_memory_budget(physical_memory_gb=8.0, metal_working_set_gb=5.33)
    assert budget["physical_memory_gb"] == 8.0
    assert budget["safe_model_budget_gb"] <= 5.33
    assert len(budget["models"]) >= 4
    assert any("FoundationModels" in m["model_class"] for m in budget["models"])


def test_open_source_runtime_checks_structure():
    runtimes = check_open_source_runtimes()
    names = {r["name"] for r in runtimes}
    assert "Apple MLX (mlx)" in names
    assert "llama.cpp (Metal)" in names
    assert "ffmpeg (VideoToolbox)" in names
    assert "HandBrakeCLI (VideoToolbox)" in names
    for r in runtimes:
        assert isinstance(r["installed"], bool)
        assert r["install_hint"]


def test_markdown_and_json_report_writer(tmp_path: Path):
    sample = {
        "timestampISO8601": "2026-12-25T20:00:00Z",
        "hardware": {
            "chipBrand": "Apple M2",
            "osVersion": "Version 26.7.3",
            "totalCores": 8,
            "performanceCores": 4,
            "efficiencyCores": 4,
            "physicalMemoryGB": 8.0,
            "recommendedMaxWorkingSetGB": 5.33,
            "metalDeviceName": "Apple M2",
            "supportsApple8Family": True,
            "supportsMetal3": True,
            "neuralEngineDetected": True,
            "neuralEngineCoreCount": 16,
            "coreMLComputeDevices": ["CPU", "GPU(Apple M2)", "NeuralEngine(16 cores)"],
        },
        "llm": {
            "framework": "FoundationModels.framework",
            "generalModelStatus": "AVAILABLE",
            "generalModelReason": "Ready",
            "contentTaggingStatus": "AVAILABLE",
            "tests": [],
            "notes": ["Zero download"],
        },
        "compute": {
            "benchmarks": [
                {
                    "name": "MPS GEMM (FP16)",
                    "engine": "Metal GPU",
                    "precision": "FP16",
                    "shape": "2048x2048",
                    "latencyMs": 3.5,
                    "throughputGflops": 4900.0,
                }
            ],
            "coreMLUnitComparison": {"cpuOnly": 0.1},
            "notes": [],
        },
        "nativeAI": {
            "capabilities": [
                {
                    "framework": "NaturalLanguage.framework",
                    "capability": "NER & Embeddings",
                    "status": "AVAILABLE",
                    "latencyMs": 12.4,
                    "summary": "Detected en",
                }
            ]
        },
        "video": {
            "codecs": [
                {
                    "codec": "ProRes 422",
                    "fourCC": "apcn",
                    "hardwareDecode": True,
                    "hardwareEncode": True,
                    "softwareEncodeAvailable": True,
                }
            ],
            "frameProcessors": [
                {
                    "name": "VTOpticalFlow",
                    "capability": "Hardware Optical Flow",
                    "supported": True,
                    "note": "Dense motion vectors",
                }
            ],
            "benchmarks": [
                {
                    "name": "VT Encode (HEVC)",
                    "codecOrPipeline": "HEVC",
                    "resolution": "1920x1080",
                    "frameCount": 60,
                    "avgFrameMs": 2.5,
                    "fps": 400.0,
                    "extra": {},
                }
            ],
            "proVideoCapabilities": [
                {
                    "framework": "Cinematic.framework",
                    "capability": "Cinematic Mode",
                    "status": "AVAILABLE",
                    "latencyMs": None,
                    "summary": "Linked",
                }
            ],
            "exportPresets": ["AVAssetExportPresetHEVC1920x1080"],
            "notes": ["Synthetic test"],
        },
        "runtimes": check_open_source_runtimes(),
        "memoryBudget": compute_memory_budget(),
    }

    md = render_markdown_report(sample)
    assert "# Apple M2 Native AI & LLM Capabilities Report" in md
    assert "MPS GEMM (FP16)" in md
    assert "NaturalLanguage.framework" in md
    assert "ProRes 422" in md
    assert "VTFrameProcessor" in md
    assert "VT Encode (HEVC)" in md

    md_path, json_path = write_reports(sample, tmp_path / "report.md")
    assert md_path.exists()
    assert json_path.exists()
