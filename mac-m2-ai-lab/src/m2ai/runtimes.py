"""Non-destructive readiness audit for Apple Silicon open-source AI runtimes & 8 GB M2 sizing."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class RuntimeCheck:
    name: str
    category: str
    installed: bool
    detail: str
    install_hint: str


@dataclass(frozen=True)
class ModelBudgetRow:
    model_class: str
    quantization: str
    weights_gb: float
    kv_cache_and_overhead_gb: float
    total_gb: float
    fits_8gb_m2: str
    recommended_engine: str


def check_open_source_runtimes() -> list[dict[str, Any]]:
    """Inspect whether Apple Silicon open-source AI runtimes are installed locally."""
    checks: list[RuntimeCheck] = []

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"

    def _py_mod(mod: str, name: str, hint: str) -> RuntimeCheck:
        spec = importlib.util.find_spec(mod)
        return RuntimeCheck(
            name=name,
            category="Python Runtime",
            installed=spec is not None,
            detail=f"Found in Python {py_ver}" if spec else f"Not installed in current Python ({py_ver})",
            install_hint=hint,
        )

    def _bin(exe: str, name: str, hint: str) -> RuntimeCheck:
        path = shutil.which(exe)
        return RuntimeCheck(
            name=name,
            category="CLI Runtime",
            installed=path is not None,
            detail=f"Found at {path}" if path else "Not found in PATH",
            install_hint=hint,
        )

    checks.append(_py_mod("mlx", "Apple MLX (mlx)", "uv pip install mlx mlx-lm"))
    checks.append(_py_mod("torch", "PyTorch (MPS backend)", "uv pip install torch"))
    checks.append(_py_mod("coremltools", "Apple coremltools", "uv pip install coremltools"))
    checks.append(_bin("llama-cli", "llama.cpp (Metal)", "brew install llama.cpp"))
    checks.append(_bin("ollama", "Ollama (Metal)", "brew install ollama"))
    checks.append(_bin("ffmpeg", "ffmpeg (VideoToolbox)", "brew install ffmpeg"))
    checks.append(_bin("HandBrakeCLI", "HandBrakeCLI (VideoToolbox)", "brew install handbrake"))
    checks.append(_bin("uv", "uv (Python manager)", "Already installed"))

    return [asdict(c) for c in checks]


def compute_memory_budget(physical_memory_gb: float = 8.0, metal_working_set_gb: float = 5.33) -> dict[str, Any]:
    """Compute realistic local LLM model-fit guidance for an Apple M2 unified-memory budget."""
    safe_headroom_gb = round(min(metal_working_set_gb, physical_memory_gb * 0.65), 2)

    rows = [
        ModelBudgetRow(
            model_class="Apple FoundationModels (~3B)",
            quantization="System-managed (2-bit/4-bit mixed)",
            weights_gb=0.0,
            kv_cache_and_overhead_gb=0.5,
            total_gb=0.5,
            fits_8gb_m2="IDEAL (OS-managed)",
            recommended_engine="FoundationModels.framework (zero download)",
        ),
        ModelBudgetRow(
            model_class="1B–1.5B LLM (e.g. Llama-3.2-1B / Qwen2.5-1.5B)",
            quantization="4-bit (Q4_K_M / MLX 4-bit)",
            weights_gb=1.0,
            kv_cache_and_overhead_gb=0.6,
            total_gb=1.6,
            fits_8gb_m2="YES (fast, plenty of RAM left)",
            recommended_engine="MLX or llama.cpp Metal",
        ),
        ModelBudgetRow(
            model_class="3B–4B LLM (e.g. Qwen3-4B / Llama-3.2-3B / Phi-4-mini)",
            quantization="4-bit (Q4_K_M / MLX 4-bit)",
            weights_gb=2.4,
            kv_cache_and_overhead_gb=1.0,
            total_gb=3.4,
            fits_8gb_m2="YES (sweet spot on 8 GB M2)",
            recommended_engine="MLX or llama.cpp Metal",
        ),
        ModelBudgetRow(
            model_class="7B–8B LLM (e.g. Llama-3.1-8B / Qwen2.5-7B)",
            quantization="4-bit (Q4_K_M / Q4_0)",
            weights_gb=4.7,
            kv_cache_and_overhead_gb=1.1,
            total_gb=5.8,
            fits_8gb_m2="TIGHT (close browsers, short context <=2K)",
            recommended_engine="llama.cpp Metal (Q4_0 / Q3_K_M)",
        ),
        ModelBudgetRow(
            model_class="14B+ LLM",
            quantization="4-bit",
            weights_gb=8.5,
            kv_cache_and_overhead_gb=1.5,
            total_gb=10.0,
            fits_8gb_m2="NO (exceeds 8 GB unified memory)",
            recommended_engine="Requires 16–24 GB+ Mac or cloud API",
        ),
    ]

    return {
        "physical_memory_gb": physical_memory_gb,
        "metal_recommended_working_set_gb": metal_working_set_gb,
        "safe_model_budget_gb": safe_headroom_gb,
        "models": [asdict(r) for r in rows],
    }
