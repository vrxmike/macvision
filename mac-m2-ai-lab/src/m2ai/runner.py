"""Build and execute the Swift 6 native probe binary (m2ai-swift)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SWIFT_DIR = PROJECT_ROOT / "swift-probes"
SWIFT_BINARY = SWIFT_DIR / ".build" / "release" / "m2ai-swift"
SDK_CANDIDATES = [
    Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk"),
    Path("/Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk"),
    Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"),
]

FRAMEWORKS = [
    "Accelerate",
    "Cinematic",
    "CoreImage",
    "CoreMedia",
    "CoreML",
    "CoreVideo",
    "CreateML",
    "FoundationModels",
    "Metal",
    "MetalPerformanceShaders",
    "MetalPerformanceShadersGraph",
    "NaturalLanguage",
    "SoundAnalysis",
    "Speech",
    "VideoToolbox",
    "Vision",
    "CoreGraphics",
    "CoreText",
    "AVFoundation",
]


def select_sdk() -> Path | None:
    for candidate in SDK_CANDIDATES:
        if candidate.exists():
            return candidate
    return None


def build_swift_binary(force: bool = False) -> Path:
    """Compile m2ai-swift using swiftc (zero external SwiftPM dependencies)."""
    if SWIFT_BINARY.exists() and not force:
        return SWIFT_BINARY

    SWIFT_BINARY.parent.mkdir(parents=True, exist_ok=True)
    sources = sorted((SWIFT_DIR / "Sources" / "m2ai-swift").glob("*.swift"))
    if not sources:
        raise FileNotFoundError(f"No Swift source files found in {SWIFT_DIR}")

    cmd = [
        "swiftc",
        "-O",
        "-parse-as-library",
        "-module-cache-path",
        "/tmp/swift-module-cache",
        "-target",
        "arm64-apple-macosx26.0",
    ]
    sdk = select_sdk()
    if sdk is not None:
        cmd.extend(["-sdk", str(sdk)])

    cmd.extend(str(s) for s in sources)
    for fw in FRAMEWORKS:
        cmd.extend(["-framework", fw])
    cmd.extend(["-o", str(SWIFT_BINARY)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"swiftc build failed (exit {proc.returncode}):\n{proc.stderr}")
    return SWIFT_BINARY


def run_swift_probe(command: str, rebuild: bool = False) -> dict[str, Any]:
    """Run a subcommand on m2ai-swift and return parsed JSON."""
    binary = build_swift_binary(force=rebuild)
    proc = subprocess.run(
        [str(binary), command],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"m2ai-swift {command} failed (exit {proc.returncode}):\n{proc.stderr or proc.stdout}"
        )
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Invalid JSON from m2ai-swift {command}: {exc}\nRaw output:\n{proc.stdout[:500]}"
        ) from exc
