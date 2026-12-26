# Apple M2 Native AI & LLM Capabilities Report

- **Generated:** `2026-12-26T17:38:55Z`
- **Chip:** `Apple M2` (8 CPU cores: 4P + 4E)
- **OS:** `Version 26.7.3 (Build 25G342)`
- **Unified Memory:** `8 GB` (Metal recommended working set: `5.33 GB`)
- **Metal GPU:** `Apple M2` (Apple8=`True`, Metal3=`True`)
- **Apple Neural Engine:** Detected=`True` (16 cores)
- **Core ML Compute Devices:** `NeuralEngine(16 cores), GPU(Apple M2), CPU`

## 1. Native On-Device LLM (`FoundationModels.framework`)

- **General Model Status:** `AVAILABLE` — SystemLanguageModel is ready on-device.
- **Content Tagging Model Status:** `AVAILABLE`

| Test | Status | Latency (ms) | TTFT (ms) | Est. tok/s | Output Preview |
| :--- | :--- | ---: | ---: | ---: | :--- |
| Streaming Text Generation | `AVAILABLE` | 7228.7 | 6688 | 7.2 | Unified memory on Apple M2 enables local LLMs to access shared data across the chip's cores, improvi |
| Guided Generation (DynamicGenerationSchema) | `AVAILABLE` | 1216.9 | - | - | {"headline": "Apple M2 Chip for Local AI Workloads", "strengths": ["8GB RAM for efficient multitaski |
| Native Tool Calling | `AVAILABLE` | 771 | - | - | This Mac has 8.0 GB of RAM. |

> FoundationModels.framework provides zero-download access to Apple's system-managed ~3B on-device LLM.
> Uses DynamicGenerationSchema + GeneratedContent so guided JSON generation and Tool calling work even with Command Line Tools (without Xcode's @Generable macro plugin).

## 2. M2 Compute Benchmarks (CPU/AMX vs Metal GPU vs Core ML)

| Benchmark | Engine | Precision | Shape | Avg Latency (ms) | Throughput (GFLOPS) |
| :--- | :--- | :--- | :--- | ---: | ---: |
| Accelerate GEMM (AMX) | CPU + AMX | FP32 | `1024x1024` | 1.74 | 1235.5 |
| Accelerate GEMM (AMX) | CPU + AMX | FP32 | `2048x2048` | 14.23 | 1207.0 |
| MPS GEMM (FP32) | Metal GPU | FP32 | `2048x2048` | 8.12 | 2117.0 |
| MPS GEMM (FP16) | Metal GPU | FP16 | `2048x2048` | 8.27 | 2078.0 |
| MPSGraph Transformer SDPA | Metal GPU | FP16 | `B=1,H=16,S=512,D=64` | 2.03 | 530.2 |
| Core ML Inference (cpuOnly) | CoreML/cpuOnly | Native | `BoostedTree (3 features)` | 0.019 | - |
| Core ML Inference (cpuAndGPU) | CoreML/cpuAndGPU | Native | `BoostedTree (3 features)` | 0.015 | - |
| Core ML Inference (cpuAndNeuralEngine) | CoreML/cpuAndNeuralEngine | Native | `BoostedTree (3 features)` | 0.013 | - |
| Core ML Inference (all) | CoreML/all | Native | `BoostedTree (3 features)` | 0.014 | - |

## 3. Built-In macOS 26 Native AI Frameworks

| Framework | Capability | Status | Latency (ms) | Summary |
| :--- | :--- | :--- | ---: | :--- |
| `NaturalLanguage.framework` | Language ID, NER, Sentiment & On-Device Embeddings | `AVAILABLE` | 199.3 | Detected 'en', entities=[Apple:OrganizationName, Cupertino:PlaceName, Neural Engine:OrganizationName], sentiment=1.0 |
| `Vision.framework` | On-Device OCR & Image FeaturePrint Embeddings | `AVAILABLE` | 938 | OCR='APPLE M2 NEURAL ENGINE 2026' \| FeaturePrint=768-D vector |
| `SoundAnalysis.framework` | Built-in 300+ Sound Classifier (.version1) | `AVAILABLE` | 188.1 | Classified synthetic 440Hz tone -> 'none' (0.0%) across 303 classes |
| `CreateML.framework` | On-Device Model Training (MLBoostedTreeRegressor) | `AVAILABLE` | 13.1 | Trained 300-row boosted tree on-device in 13.1 ms (RMSE=0.9206) |
| `Speech.framework` | On-Device Speech-to-Text (SFSpeechRecognizer & macOS 26 SpeechTranscriber) | `AVAILABLE` | 289.5 | en-US on-device=true \| SFSpeech locales=63 \| SpeechTranscriber locales=30 |
| `Translation.framework` | On-Device Neural Machine Translation | `REQUIRES_APP_BUNDLE` | - | Framework installed on macOS 26; TranslationSession requires a SwiftUI view lifecycle (.translationTask) in a macOS app bundle. |
| `ImagePlayground.framework` | On-Device Generative Image Creation (Apple Intelligence) | `REQUIRES_APP_BUNDLE` | - | Framework installed on macOS 26; ImageCreator requires Apple Intelligence enabled and a signed app bundle context. |

## 4. Open-Source Apple Silicon Runtime Readiness

| Runtime | Category | Installed | Detail | Install Command |
| :--- | :--- | :--- | :--- | :--- |
| Apple MLX (mlx) | Python Runtime | `NO` | Not installed in current Python (3.12.13) | `uv pip install mlx mlx-lm` |
| PyTorch (MPS backend) | Python Runtime | `NO` | Not installed in current Python (3.12.13) | `uv pip install torch` |
| Apple coremltools | Python Runtime | `NO` | Not installed in current Python (3.12.13) | `uv pip install coremltools` |
| llama.cpp (Metal) | CLI Runtime | `NO` | Not found in PATH | `brew install llama.cpp` |
| Ollama (Metal) | CLI Runtime | `NO` | Not found in PATH | `brew install ollama` |
| ffmpeg (VideoToolbox) | CLI Runtime | `YES` | Found at /opt/homebrew/bin/ffmpeg | `brew install ffmpeg` |
| HandBrakeCLI (VideoToolbox) | CLI Runtime | `NO` | Not found in PATH | `brew install handbrake` |
| uv (Python manager) | CLI Runtime | `YES` | Found at /Users/stevenomike7gmail.com/.local/bin/uv | `Already installed` |

## 5. 8 GB M2 Local LLM Memory Sizing Guide

- **Safe Model + KV Cache Budget:** ~`5.2 GB` (out of `8.0 GB` unified RAM)

| Model Class | Quantization | Weights (GB) | Total Est. (GB) | Fits 8 GB M2? | Recommended Engine |
| :--- | :--- | ---: | ---: | :--- | :--- |
| Apple FoundationModels (~3B) | System-managed (2-bit/4-bit mixed) | 0.0 | 0.5 | **IDEAL (OS-managed)** | FoundationModels.framework (zero download) |
| 1B–1.5B LLM (e.g. Llama-3.2-1B / Qwen2.5-1.5B) | 4-bit (Q4_K_M / MLX 4-bit) | 1.0 | 1.6 | **YES (fast, plenty of RAM left)** | MLX or llama.cpp Metal |
| 3B–4B LLM (e.g. Qwen3-4B / Llama-3.2-3B / Phi-4-mini) | 4-bit (Q4_K_M / MLX 4-bit) | 2.4 | 3.4 | **YES (sweet spot on 8 GB M2)** | MLX or llama.cpp Metal |
| 7B–8B LLM (e.g. Llama-3.1-8B / Qwen2.5-7B) | 4-bit (Q4_K_M / Q4_0) | 4.7 | 5.8 | **TIGHT (close browsers, short context <=2K)** | llama.cpp Metal (Q4_0 / Q3_K_M) |
| 14B+ LLM | 4-bit | 8.5 | 10.0 | **NO (exceeds 8 GB unified memory)** | Requires 16–24 GB+ Mac or cloud API |

## 6. Native Video Editing & Media Engine (`VideoToolbox` / `AVFoundation` / `CoreImage`)

### Hardware Codec Matrix

| Codec | FourCC | HW Decode | HW Encode | SW Encode |
| :--- | :--- | :--- | :--- | :--- |
| H.264 | `avc1` | `YES` | `YES` | `YES` |
| HEVC | `hvc1` | `YES` | `YES` | `YES` |
| HEVC with Alpha | `muxa` | `YES` | `YES` | `YES` |
| ProRes 422 Proxy | `apco` | `YES` | `YES` | `YES` |
| ProRes 422 LT | `apcs` | `YES` | `YES` | `YES` |
| ProRes 422 | `apcn` | `YES` | `YES` | `YES` |
| ProRes 422 HQ | `apch` | `YES` | `YES` | `YES` |
| ProRes 4444 | `ap4h` | `YES` | `YES` | `YES` |
| ProRes 4444 XQ | `ap4x` | `YES` | `YES` | `YES` |
| ProRes RAW | `aprn` | `YES` | `NO` | `NO` |
| ProRes RAW HQ | `aprh` | `YES` | `NO` | `NO` |
| AV1 | `av01` | `NO` | `NO` | `NO` |
| VP9 | `vp09` | `NO` | `NO` | `NO` |
| JPEG XL | `jxlc` | `NO` | `NO` | `NO` |

### macOS 26 `VTFrameProcessor` AI Video Features

| Processor | Capability | Supported | Note |
| :--- | :--- | :--- | :--- |
| `VTFrameRateConversion` | AI Frame Interpolation / Slow-Mo | `YES` | Synthesizes intermediate frames for frame-rate conversion |
| `VTLowLatencyFrameInterpolation` | Low-Latency Frame Interpolation | `YES` | Real-time frame interpolation pipeline |
| `VTSuperResolutionScaler` | AI Video Upscaling / Super Resolution | `YES` | ML-assisted video resolution upscaling |
| `VTLowLatencySuperResolutionScaler` | Low-Latency Super Resolution | `YES` | Real-time upscaling pipeline |
| `VTOpticalFlow` | Hardware Optical Flow | `YES` | Dense motion-vector estimation between frames |
| `VTMotionBlur` | Synthetic Motion Blur | `YES` | Motion-compensated shutter blur synthesis |
| `VTTemporalNoiseFilter` | Temporal Noise Reduction | `NO` | Multi-frame temporal denoising filter |

### Encode / Decode / Grading / Export Benchmarks

| Benchmark | Resolution | Frames | Avg ms/frame | FPS |
| :--- | :--- | ---: | ---: | ---: |
| VT Encode (H.264) | `1920x1080` | 60 | 5.28 | 189.4 |
| VT Decode (H.264) | `1920x1080` | 60 | 2.74 | 365 |
| VT Encode (HEVC) | `1920x1080` | 60 | 5.71 | 175.1 |
| VT Decode (HEVC) | `1920x1080` | 60 | 1.76 | 567.3 |
| VT Encode (ProRes 422) | `1920x1080` | 60 | 1.05 | 948.1 |
| VT Decode (ProRes 422) | `1920x1080` | 60 | 1.66 | 601.8 |
| VT Encode (H.264) | `3840x2160` | 60 | 18.56 | 53.9 |
| VT Decode (H.264) | `3840x2160` | 60 | 7.23 | 138.3 |
| VT Encode (HEVC) | `3840x2160` | 60 | 19.97 | 50.1 |
| VT Decode (HEVC) | `3840x2160` | 60 | 8.87 | 112.8 |
| VT Encode (ProRes 422) | `3840x2160` | 60 | 4.13 | 242.2 |
| VT Decode (ProRes 422) | `3840x2160` | 60 | 5.16 | 193.9 |
| CoreImage Metal Grading | `1920x1080` | 60 | 3.63 | 275.8 |
| CoreImage Metal Grading | `3840x2160` | 60 | 14.75 | 67.8 |
| AVExport (HEVC 1080p) | `1920x1080` | 60 | 0.27 | 3690.2 |
| AVExport (ProRes 422) | `1920x1080` | 60 | 2.27 | 439.7 |

### Pro Video & Vision Video AI Capabilities

| Framework | Capability | Status | Latency (ms) | Summary |
| :--- | :--- | :--- | ---: | :--- |
| `CoreImage.framework` | GPU Video Filters & Color Grading | `AVAILABLE` | - | 20 color adjustments, 33 color effects, 11 transitions, 15 blur filters |
| `Vision.framework` | Person Segmentation (Rotoscoping / BG Removal) | `AVAILABLE` | 87.9 | Executed balanced segmentation on 640x360 frame in 87.9 ms |
| `Vision.framework` | Optical Flow (Motion Estimation) | `AVAILABLE` | 166 | Executed optical flow on 640x360 pair in 166.0 ms |
| `Cinematic.framework` | Cinematic Mode Depth / Focus Rendering | `AVAILABLE` | - | Linked & available for programmatic focus/aperture edits on Cinematic-mode assets |
| `VideoToolbox.framework` | ProRes RAW & HDR Per-Frame Metadata APIs | `AVAILABLE` | - | VTRAWProcessingSession, VTHDRPerFrameMetadataGenerationSession, VTPixelRotationSession available in macOS 26 SDK |

**Key Export Presets (`16`):** `AVAssetExportPreset1920x1080`, `AVAssetExportPreset3840x2160`, `AVAssetExportPresetAppleProRes422LPCM`, `AVAssetExportPresetAppleProRes4444LPCM`, `AVAssetExportPresetHEVC1920x1080`, `AVAssetExportPresetHEVC1920x1080WithAlpha`, `AVAssetExportPresetHEVC3840x2160`, `AVAssetExportPresetHEVC3840x2160WithAlpha`, `AVAssetExportPresetHEVC4320x2160`, `AVAssetExportPresetHEVC7680x4320`, `AVAssetExportPresetHEVCHighestQuality`, `AVAssetExportPresetHEVCHighestQualityWithAlpha`, `AVAssetExportPresetMVHEVC1440x1440`, `AVAssetExportPresetMVHEVC4320x4320`, `AVAssetExportPresetMVHEVC7680x7680`, `AVAssetExportPresetMVHEVC960x960`

> Zero-download probe: all encode/decode, color grading, and AVFoundation export tests use synthetic in-memory frames and temporary .mov files cleaned up automatically.
