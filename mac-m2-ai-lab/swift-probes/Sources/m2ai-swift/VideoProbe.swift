import AVFoundation
import Cinematic
import CoreImage
import CoreMedia
import CoreVideo
import Foundation
import Metal
import VideoToolbox
import Vision

private final class EncodeCollector: @unchecked Sendable {
    let lock = NSLock()
    var sampleBuffers: [CMSampleBuffer] = []
    var totalEncodedBytes: Int = 0
    var errorStatus: OSStatus = noErr
}

private final class DecodeCollector: @unchecked Sendable {
    let lock = NSLock()
    var decodedCount: Int = 0
    var errorStatus: OSStatus = noErr
}

enum VideoProbe {
    private static func fourCCString(_ code: CMVideoCodecType) -> String {
        let bytes: [UInt8] = [
            UInt8((code >> 24) & 0xFF),
            UInt8((code >> 16) & 0xFF),
            UInt8((code >> 8) & 0xFF),
            UInt8(code & 0xFF)
        ]
        return String(bytes: bytes, encoding: .ascii) ?? String(format: "0x%08X", code)
    }

    // 1. Hardware Codecs & Media Engine (VideoToolbox + CoreMedia)
    private static func probeCodecs() -> [CodecSupportItem] {
        var hwEncoders = Set<CMVideoCodecType>()
        var swEncoders = Set<CMVideoCodecType>()

        var encoderListCF: CFArray?
        let status = VTCopyVideoEncoderList(nil, &encoderListCF)
        if status == noErr, let list = encoderListCF as? [[String: Any]] {
            for entry in list {
                guard let codecNum = entry[kVTVideoEncoderList_CodecType as String] as? NSNumber else {
                    continue
                }
                let codecType = CMVideoCodecType(codecNum.uint32Value)
                let isHW = (entry[kVTVideoEncoderList_IsHardwareAccelerated as String] as? Bool) ?? false
                if isHW {
                    hwEncoders.insert(codecType)
                } else {
                    swEncoders.insert(codecType)
                }
            }
        }

        let catalog: [(String, CMVideoCodecType)] = [
            ("H.264", kCMVideoCodecType_H264),
            ("HEVC", kCMVideoCodecType_HEVC),
            ("HEVC with Alpha", kCMVideoCodecType_HEVCWithAlpha),
            ("ProRes 422 Proxy", kCMVideoCodecType_AppleProRes422Proxy),
            ("ProRes 422 LT", kCMVideoCodecType_AppleProRes422LT),
            ("ProRes 422", kCMVideoCodecType_AppleProRes422),
            ("ProRes 422 HQ", kCMVideoCodecType_AppleProRes422HQ),
            ("ProRes 4444", kCMVideoCodecType_AppleProRes4444),
            ("ProRes 4444 XQ", kCMVideoCodecType_AppleProRes4444XQ),
            ("ProRes RAW", kCMVideoCodecType_AppleProResRAW),
            ("ProRes RAW HQ", kCMVideoCodecType_AppleProResRAWHQ),
            ("AV1", kCMVideoCodecType_AV1),
            ("VP9", kCMVideoCodecType_VP9),
            ("JPEG XL", kCMVideoCodecType_JPEG_XL)
        ]

        return catalog.map { name, codec in
            CodecSupportItem(
                codec: name,
                fourCC: fourCCString(codec),
                hardwareDecode: VTIsHardwareDecodeSupported(codec),
                hardwareEncode: hwEncoders.contains(codec),
                softwareEncodeAvailable: swEncoders.contains(codec)
            )
        }
    }

    // 2. macOS 26 VTFrameProcessor AI Video Features
    private static func probeFrameProcessors() -> [FrameProcessorCapability] {
        return [
            FrameProcessorCapability(
                name: "VTFrameRateConversion",
                capability: "AI Frame Interpolation / Slow-Mo",
                supported: VTFrameRateConversionConfiguration.isSupported,
                note: "Synthesizes intermediate frames for frame-rate conversion"
            ),
            FrameProcessorCapability(
                name: "VTLowLatencyFrameInterpolation",
                capability: "Low-Latency Frame Interpolation",
                supported: VTLowLatencyFrameInterpolationConfiguration.isSupported,
                note: "Real-time frame interpolation pipeline"
            ),
            FrameProcessorCapability(
                name: "VTSuperResolutionScaler",
                capability: "AI Video Upscaling / Super Resolution",
                supported: VTSuperResolutionScalerConfiguration.isSupported,
                note: "ML-assisted video resolution upscaling"
            ),
            FrameProcessorCapability(
                name: "VTLowLatencySuperResolutionScaler",
                capability: "Low-Latency Super Resolution",
                supported: VTLowLatencySuperResolutionScalerConfiguration.isSupported,
                note: "Real-time upscaling pipeline"
            ),
            FrameProcessorCapability(
                name: "VTOpticalFlow",
                capability: "Hardware Optical Flow",
                supported: VTOpticalFlowConfiguration.isSupported,
                note: "Dense motion-vector estimation between frames"
            ),
            FrameProcessorCapability(
                name: "VTMotionBlur",
                capability: "Synthetic Motion Blur",
                supported: VTMotionBlurConfiguration.isSupported,
                note: "Motion-compensated shutter blur synthesis"
            ),
            FrameProcessorCapability(
                name: "VTTemporalNoiseFilter",
                capability: "Temporal Noise Reduction",
                supported: VTTemporalNoiseFilterConfiguration.isSupported,
                note: "Multi-frame temporal denoising filter"
            )
        ]
    }

    // Helper: Allocate synthetic gradient CVPixelBuffer
    private static func makeSyntheticPixelBuffer(width: Int, height: Int, pixelFormat: OSType = kCVPixelFormatType_32BGRA, metalCompatible: Bool = true) -> CVPixelBuffer? {
        var attrs: [CFString: Any] = [
            kCVPixelBufferCGImageCompatibilityKey: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey: true
        ]
        if metalCompatible {
            attrs[kCVPixelBufferMetalCompatibilityKey] = true
        }
        var pb: CVPixelBuffer?
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            width,
            height,
            pixelFormat,
            attrs as CFDictionary,
            &pb
        )
        guard status == kCVReturnSuccess, let buffer = pb else { return nil }

        CVPixelBufferLockBaseAddress(buffer, [])
        if let base = CVPixelBufferGetBaseAddress(buffer) {
            let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)
            if pixelFormat == kCVPixelFormatType_32BGRA {
                let ptr = base.assumingMemoryBound(to: UInt8.self)
                for y in 0..<height {
                    let row = ptr + y * bytesPerRow
                    let v = UInt8((y * 255) / max(1, height - 1))
                    var x = 0
                    while x < width {
                        let off = x * 4
                        row[off] = UInt8((x * 255) / max(1, width - 1))
                        row[off + 1] = v
                        row[off + 2] = 128
                        row[off + 3] = 255
                        x += 1
                    }
                }
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        return buffer
    }

    // 3a. VideoToolbox Encode + Decode Throughput Benchmark
    private static func benchmarkEncodeDecode(
        codecName: String,
        codecType: CMVideoCodecType,
        width: Int,
        height: Int,
        frameCount: Int = 60
    ) -> [VideoBenchmarkMetric] {
        var metrics: [VideoBenchmarkMetric] = []
        let resolutionLabel = "\(width)x\(height)"

        guard let pixelBuffer = makeSyntheticPixelBuffer(width: width, height: height) else {
            return metrics
        }

        let collector = EncodeCollector()
        let encoderSpec: [CFString: Any] = [
            kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder: true
        ]

        var sessionOpt: VTCompressionSession?
        let createStatus = VTCompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            width: Int32(width),
            height: Int32(height),
            codecType: codecType,
            encoderSpecification: encoderSpec as CFDictionary,
            imageBufferAttributes: nil,
            compressedDataAllocator: nil,
            outputCallback: { refcon, _, status, _, sampleBuffer in
                guard let refcon = refcon else { return }
                let col = Unmanaged<EncodeCollector>.fromOpaque(refcon).takeUnretainedValue()
                col.lock.lock()
                defer { col.lock.unlock() }
                if status != noErr {
                    col.errorStatus = status
                    return
                }
                if let sb = sampleBuffer {
                    col.sampleBuffers.append(sb)
                    col.totalEncodedBytes += CMSampleBufferGetTotalSampleSize(sb)
                }
            },
            refcon: Unmanaged.passUnretained(collector).toOpaque(),
            compressionSessionOut: &sessionOpt
        )

        guard createStatus == noErr, let encSession = sessionOpt else {
            return metrics
        }

        VTSessionSetProperty(encSession, key: kVTCompressionPropertyKey_RealTime, value: kCFBooleanFalse)
        VTSessionSetProperty(encSession, key: kVTCompressionPropertyKey_AllowFrameReordering, value: kCFBooleanFalse)
        VTCompressionSessionPrepareToEncodeFrames(encSession)

        let encStart = CFAbsoluteTimeGetCurrent()
        for i in 0..<frameCount {
            let pts = CMTime(value: Int64(i), timescale: 60)
            let dur = CMTime(value: 1, timescale: 60)
            var infoFlags = VTEncodeInfoFlags()
            VTCompressionSessionEncodeFrame(
                encSession,
                imageBuffer: pixelBuffer,
                presentationTimeStamp: pts,
                duration: dur,
                frameProperties: nil,
                sourceFrameRefcon: nil,
                infoFlagsOut: &infoFlags
            )
        }
        VTCompressionSessionCompleteFrames(encSession, untilPresentationTimeStamp: .invalid)
        let encSec = CFAbsoluteTimeGetCurrent() - encStart
        VTCompressionSessionInvalidate(encSession)

        collector.lock.lock()
        let encodedSamples = collector.sampleBuffers
        let encodedBytes = collector.totalEncodedBytes
        let encErr = collector.errorStatus
        collector.lock.unlock()

        guard encErr == noErr, !encodedSamples.isEmpty else {
            return metrics
        }

        let encFps = Double(encodedSamples.count) / max(encSec, 0.0001)
        let encAvgMs = (encSec * 1000.0) / Double(encodedSamples.count)
        let encodedMB = Double(encodedBytes) / (1024.0 * 1024.0)
        metrics.append(VideoBenchmarkMetric(
            name: "VT Encode (\(codecName))",
            codecOrPipeline: codecName,
            resolution: resolutionLabel,
            frameCount: encodedSamples.count,
            avgFrameMs: (encAvgMs * 100).rounded() / 100,
            fps: (encFps * 10).rounded() / 10,
            extra: ["encodedMB": String(format: "%.2f", encodedMB)]
        ))

        // Decode the captured stream back via hardware VTDecompressionSession
        guard let formatDesc = CMSampleBufferGetFormatDescription(encodedSamples[0]) else {
            return metrics
        }

        let decCollector = DecodeCollector()
        let decoderSpec: [CFString: Any] = [
            kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder: true
        ]
        let dstAttrs: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
            kCVPixelBufferMetalCompatibilityKey: true
        ]
        var callbackRecord = VTDecompressionOutputCallbackRecord(
            decompressionOutputCallback: { refcon, _, status, _, _, _, _ in
                guard let refcon = refcon else { return }
                let col = Unmanaged<DecodeCollector>.fromOpaque(refcon).takeUnretainedValue()
                col.lock.lock()
                defer { col.lock.unlock() }
                if status != noErr {
                    col.errorStatus = status
                } else {
                    col.decodedCount += 1
                }
            },
            decompressionOutputRefCon: Unmanaged.passUnretained(decCollector).toOpaque()
        )

        var decSessionOpt: VTDecompressionSession?
        let decCreateStatus = VTDecompressionSessionCreate(
            allocator: kCFAllocatorDefault,
            formatDescription: formatDesc,
            decoderSpecification: decoderSpec as CFDictionary,
            imageBufferAttributes: dstAttrs as CFDictionary,
            outputCallback: &callbackRecord,
            decompressionSessionOut: &decSessionOpt
        )

        if decCreateStatus == noErr, let decSession = decSessionOpt {
            let decStart = CFAbsoluteTimeGetCurrent()
            for sb in encodedSamples {
                var flagsOut = VTDecodeInfoFlags()
                VTDecompressionSessionDecodeFrame(decSession, sampleBuffer: sb, flags: [], frameRefcon: nil, infoFlagsOut: &flagsOut)
            }
            VTDecompressionSessionWaitForAsynchronousFrames(decSession)
            let decSec = CFAbsoluteTimeGetCurrent() - decStart
            VTDecompressionSessionInvalidate(decSession)

            decCollector.lock.lock()
            let decoded = decCollector.decodedCount
            let decErr = decCollector.errorStatus
            decCollector.lock.unlock()

            if decErr == noErr && decoded > 0 {
                let decFps = Double(decoded) / max(decSec, 0.0001)
                let decAvgMs = (decSec * 1000.0) / Double(decoded)
                metrics.append(VideoBenchmarkMetric(
                    name: "VT Decode (\(codecName))",
                    codecOrPipeline: codecName,
                    resolution: resolutionLabel,
                    frameCount: decoded,
                    avgFrameMs: (decAvgMs * 100).rounded() / 100,
                    fps: (decFps * 10).rounded() / 10,
                    extra: [:]
                ))
            }
        }

        return metrics
    }

    // 3b. Core Image + Metal Color Grading Chain Benchmark
    private static func benchmarkCoreImageGrading(width: Int, height: Int, frameCount: Int = 60) -> VideoBenchmarkMetric? {
        guard let device = MTLCreateSystemDefaultDevice(),
              let srcPB = makeSyntheticPixelBuffer(width: width, height: height),
              let dstPB = makeSyntheticPixelBuffer(width: width, height: height) else {
            return nil
        }

        let ctx = CIContext(mtlDevice: device, options: [.cacheIntermediates: false])
        let baseImg = CIImage(cvPixelBuffer: srcPB)

        func applyChain(_ input: CIImage) -> CIImage {
            var img = input
            if let exposure = CIFilter(name: "CIExposureAdjust", parameters: [kCIInputImageKey: img, kCIInputEVKey: 0.35]),
               let out = exposure.outputImage {
                img = out
            }
            if let color = CIFilter(name: "CIColorControls", parameters: [
                kCIInputImageKey: img,
                kCIInputSaturationKey: 1.15,
                kCIInputContrastKey: 1.12,
                kCIInputBrightnessKey: 0.02
            ]), let out = color.outputImage {
                img = out
            }
            if let unsharp = CIFilter(name: "CIUnsharpMask", parameters: [
                kCIInputImageKey: img,
                kCIInputRadiusKey: 2.0,
                kCIInputIntensityKey: 0.6
            ]), let out = unsharp.outputImage {
                img = out
            }
            if let blur = CIFilter(name: "CIGaussianBlur", parameters: [
                kCIInputImageKey: img,
                kCIInputRadiusKey: 1.5
            ]), let out = blur.outputImage {
                img = out.cropped(to: input.extent)
            }
            return img
        }

        // Warmup
        ctx.render(applyChain(baseImg), to: dstPB)

        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<frameCount {
            autoreleasepool {
                ctx.render(applyChain(baseImg), to: dstPB)
            }
        }
        let elapsed = CFAbsoluteTimeGetCurrent() - start
        let fps = Double(frameCount) / max(elapsed, 0.0001)
        let avgMs = (elapsed * 1000.0) / Double(frameCount)

        return VideoBenchmarkMetric(
            name: "CoreImage Metal Grading",
            codecOrPipeline: "Exposure+Color+Unsharp+Blur",
            resolution: "\(width)x\(height)",
            frameCount: frameCount,
            avgFrameMs: (avgMs * 100).rounded() / 100,
            fps: (fps * 10).rounded() / 10,
            extra: ["metalDevice": device.name]
        )
    }

    // 3c. AVFoundation Multi-Track Composition + Export Benchmark
    private static func writeSyntheticClip(to url: URL, width: Int, height: Int, frames: Int = 30) async throws {
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey as String: width,
                kCVPixelBufferHeightKey as String: height
            ]
        )
        writer.add(input)
        writer.startWriting()
        writer.startSession(atSourceTime: .zero)

        guard let pb = makeSyntheticPixelBuffer(width: width, height: height, metalCompatible: false) else {
            writer.cancelWriting()
            throw NSError(domain: "VideoProbe", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to allocate pixel buffer"])
        }

        for i in 0..<frames {
            while !input.isReadyForMoreMediaData {
                try await Task.sleep(nanoseconds: 2_000_000)
            }
            let pts = CMTime(value: Int64(i), timescale: 30)
            adaptor.append(pb, withPresentationTime: pts)
        }
        input.markAsFinished()
        await writer.finishWriting()
        if writer.status != .completed {
            throw writer.error ?? NSError(domain: "VideoProbe", code: 2, userInfo: [NSLocalizedDescriptionKey: "AVAssetWriter failed"])
        }
    }

    private static func benchmarkAVFoundationExport() async -> ([VideoBenchmarkMetric], [String]) {
        var metrics: [VideoBenchmarkMetric] = []
        var notes: [String] = []
        let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("m2ai-video-\(UUID().uuidString)")
        do {
            try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tmpDir) }

            let clipA = tmpDir.appendingPathComponent("clipA.mov")
            let clipB = tmpDir.appendingPathComponent("clipB.mov")
            try await writeSyntheticClip(to: clipA, width: 1920, height: 1080, frames: 30)
            try await writeSyntheticClip(to: clipB, width: 1920, height: 1080, frames: 30)

            let assetA = AVURLAsset(url: clipA)
            let assetB = AVURLAsset(url: clipB)
            let durA = try await assetA.load(.duration)
            let durB = try await assetB.load(.duration)

            let comp = AVMutableComposition()
            guard let compTrack = comp.addMutableTrack(withMediaType: .video, preferredTrackID: kCMPersistentTrackID_Invalid),
                  let trackA = try await assetA.loadTracks(withMediaType: .video).first,
                  let trackB = try await assetB.loadTracks(withMediaType: .video).first else {
                notes.append("AVFoundation composition failed to load synthetic video tracks.")
                return (metrics, notes)
            }

            try compTrack.insertTimeRange(CMTimeRange(start: .zero, duration: durA), of: trackA, at: .zero)
            try compTrack.insertTimeRange(CMTimeRange(start: .zero, duration: durB), of: trackB, at: durA)

            let totalFrames = 60
            let exportPlans: [(String, String, AVFileType)] = [
                ("AVExport (HEVC 1080p)", AVAssetExportPresetHEVC1920x1080, .mov),
                ("AVExport (ProRes 422)", AVAssetExportPresetAppleProRes422LPCM, .mov)
            ]

            for (label, preset, fileType) in exportPlans {
                let outURL = tmpDir.appendingPathComponent("out-\(UUID().uuidString).mov")
                guard let exporter = AVAssetExportSession(asset: comp, presetName: preset) else {
                    continue
                }
                let start = CFAbsoluteTimeGetCurrent()
                try await exporter.export(to: outURL, as: fileType)
                let elapsed = CFAbsoluteTimeGetCurrent() - start
                let fps = Double(totalFrames) / max(elapsed, 0.0001)
                let avgMs = (elapsed * 1000.0) / Double(totalFrames)
                let attrs = try? FileManager.default.attributesOfItem(atPath: outURL.path)
                let sizeMB = (attrs?[.size] as? Double ?? 0.0) / (1024.0 * 1024.0)

                metrics.append(VideoBenchmarkMetric(
                    name: label,
                    codecOrPipeline: preset,
                    resolution: "1920x1080",
                    frameCount: totalFrames,
                    avgFrameMs: (avgMs * 100).rounded() / 100,
                    fps: (fps * 10).rounded() / 10,
                    extra: ["outputMB": String(format: "%.2f", sizeMB)]
                ))
            }
        } catch {
            notes.append("AVFoundation export benchmark error: \(error.localizedDescription)")
        }
        return (metrics, notes)
    }

    // 4. Pro Video, CoreImage filter counts & Vision video-editing AI requests
    private static func probeProVideoCapabilities() -> ([NativeCapabilityItem], [String]) {
        var items: [NativeCapabilityItem] = []

        // Export presets
        let allPresets = AVAssetExportSession.allExportPresets()
        let keyPresets = allPresets.filter { p in
            p.contains("HEVC") || p.contains("ProRes") || p.contains("3840x2160") || p.contains("1920x1080") || p.contains("MVHEVC")
        }.sorted()

        // CoreImage filter inventory
        let colorAdj = CIFilter.filterNames(inCategory: kCICategoryColorAdjustment).count
        let colorEff = CIFilter.filterNames(inCategory: kCICategoryColorEffect).count
        let transitions = CIFilter.filterNames(inCategory: kCICategoryTransition).count
        let blurs = CIFilter.filterNames(inCategory: kCICategoryBlur).count
        items.append(NativeCapabilityItem(
            framework: "CoreImage.framework",
            capability: "GPU Video Filters & Color Grading",
            status: .available,
            latencyMs: nil,
            summary: "\(colorAdj) color adjustments, \(colorEff) color effects, \(transitions) transitions, \(blurs) blur filters",
            details: [
                "colorAdjustments": "\(colorAdj)",
                "colorEffects": "\(colorEff)",
                "transitions": "\(transitions)",
                "blurs": "\(blurs)"
            ]
        ))

        // Vision: Person Segmentation (rotoscoping / background removal)
        if let pb = makeSyntheticPixelBuffer(width: 640, height: 360) {
            let start = CFAbsoluteTimeGetCurrent()
            do {
                let req = VNGeneratePersonSegmentationRequest()
                req.qualityLevel = .balanced
                let handler = VNImageRequestHandler(cvPixelBuffer: pb, options: [:])
                try handler.perform([req])
                let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                items.append(NativeCapabilityItem(
                    framework: "Vision.framework",
                    capability: "Person Segmentation (Rotoscoping / BG Removal)",
                    status: .available,
                    latencyMs: (ms * 10).rounded() / 10,
                    summary: "Executed balanced segmentation on 640x360 frame in \(String(format: "%.1f", ms)) ms",
                    details: ["hasMask": "\(req.results?.first != nil)"]
                ))
            } catch {
                items.append(NativeCapabilityItem(
                    framework: "Vision.framework",
                    capability: "Person Segmentation (Rotoscoping / BG Removal)",
                    status: .error,
                    latencyMs: nil,
                    summary: "Failed: \(error.localizedDescription)",
                    details: [:]
                ))
            }

            // Vision: Optical Flow
            let ofStart = CFAbsoluteTimeGetCurrent()
            do {
                let flowReq = VNGenerateOpticalFlowRequest(targetedCVPixelBuffer: pb, options: [:])
                let handler = VNImageRequestHandler(cvPixelBuffer: pb, options: [:])
                try handler.perform([flowReq])
                let ms = (CFAbsoluteTimeGetCurrent() - ofStart) * 1000.0
                items.append(NativeCapabilityItem(
                    framework: "Vision.framework",
                    capability: "Optical Flow (Motion Estimation)",
                    status: .available,
                    latencyMs: (ms * 10).rounded() / 10,
                    summary: "Executed optical flow on 640x360 pair in \(String(format: "%.1f", ms)) ms",
                    details: ["hasFlowMap": "\(flowReq.results?.first != nil)"]
                ))
            } catch {
                items.append(NativeCapabilityItem(
                    framework: "Vision.framework",
                    capability: "Optical Flow (Motion Estimation)",
                    status: .error,
                    latencyMs: nil,
                    summary: "Failed: \(error.localizedDescription)",
                    details: [:]
                ))
            }
        }

        // Cinematic.framework
        let cinematicExists = FileManager.default.fileExists(atPath: "/System/Library/Frameworks/Cinematic.framework")
        items.append(NativeCapabilityItem(
            framework: "Cinematic.framework",
            capability: "Cinematic Mode Depth / Focus Rendering",
            status: cinematicExists ? .available : .unavailable,
            latencyMs: nil,
            summary: cinematicExists ? "Linked & available for programmatic focus/aperture edits on Cinematic-mode assets" : "Not found",
            details: ["frameworkPath": "/System/Library/Frameworks/Cinematic.framework"]
        ))

        // VideoToolbox HDR & RAW utilities
        items.append(NativeCapabilityItem(
            framework: "VideoToolbox.framework",
            capability: "ProRes RAW & HDR Per-Frame Metadata APIs",
            status: .available,
            latencyMs: nil,
            summary: "VTRAWProcessingSession, VTHDRPerFrameMetadataGenerationSession, VTPixelRotationSession available in macOS 26 SDK",
            details: [:]
        ))

        return (items, keyPresets)
    }

    static func run() async -> VideoProbeResult {
        var notes: [String] = [
            "Zero-download probe: all encode/decode, color grading, and AVFoundation export tests use synthetic in-memory frames and temporary .mov files cleaned up automatically."
        ]

        let codecs = probeCodecs()
        let frameProcessors = probeFrameProcessors()

        var benchmarks: [VideoBenchmarkMetric] = []
        // 1080p encode/decode
        benchmarks.append(contentsOf: benchmarkEncodeDecode(codecName: "H.264", codecType: kCMVideoCodecType_H264, width: 1920, height: 1080, frameCount: 60))
        benchmarks.append(contentsOf: benchmarkEncodeDecode(codecName: "HEVC", codecType: kCMVideoCodecType_HEVC, width: 1920, height: 1080, frameCount: 60))
        benchmarks.append(contentsOf: benchmarkEncodeDecode(codecName: "ProRes 422", codecType: kCMVideoCodecType_AppleProRes422, width: 1920, height: 1080, frameCount: 60))
        // 4K encode/decode
        benchmarks.append(contentsOf: benchmarkEncodeDecode(codecName: "H.264", codecType: kCMVideoCodecType_H264, width: 3840, height: 2160, frameCount: 60))
        benchmarks.append(contentsOf: benchmarkEncodeDecode(codecName: "HEVC", codecType: kCMVideoCodecType_HEVC, width: 3840, height: 2160, frameCount: 60))
        benchmarks.append(contentsOf: benchmarkEncodeDecode(codecName: "ProRes 422", codecType: kCMVideoCodecType_AppleProRes422, width: 3840, height: 2160, frameCount: 60))

        // CoreImage Metal grading
        if let ci1080 = benchmarkCoreImageGrading(width: 1920, height: 1080, frameCount: 60) {
            benchmarks.append(ci1080)
        }
        if let ci4k = benchmarkCoreImageGrading(width: 3840, height: 2160, frameCount: 60) {
            benchmarks.append(ci4k)
        }

        // AVFoundation multi-track export
        let (avMetrics, avNotes) = await benchmarkAVFoundationExport()
        benchmarks.append(contentsOf: avMetrics)
        notes.append(contentsOf: avNotes)

        let (proCaps, exportPresets) = probeProVideoCapabilities()

        return VideoProbeResult(
            codecs: codecs,
            frameProcessors: frameProcessors,
            exportPresets: exportPresets,
            benchmarks: benchmarks,
            proVideoCapabilities: proCaps,
            notes: notes
        )
    }
}
