import Foundation

enum CapabilityStatus: String, Codable, Sendable {
    case available = "AVAILABLE"
    case unavailable = "UNAVAILABLE"
    case requiresAppBundle = "REQUIRES_APP_BUNDLE"
    case error = "ERROR"
}

struct BenchmarkMetric: Codable, Sendable {
    let name: String
    let engine: String
    let precision: String
    let shape: String
    let latencyMs: Double
    let throughputGflops: Double?
    let extra: [String: String]
}

struct HardwareInfo: Codable, Sendable {
    let chipBrand: String
    let osVersion: String
    let totalCores: Int
    let performanceCores: Int
    let efficiencyCores: Int
    let physicalMemoryBytes: UInt64
    let physicalMemoryGB: Double
    let thermalState: String
    let metalDeviceName: String
    let hasUnifiedMemory: Bool
    let recommendedMaxWorkingSetGB: Double
    let maxBufferLengthGB: Double
    let supportsApple8Family: Bool
    let supportsMetal3: Bool
    let supportsBFloat16: Bool
    let neuralEngineDetected: Bool
    let neuralEngineCoreCount: Int?
    let coreMLComputeDevices: [String]
}

struct LLMTestDetail: Codable, Sendable {
    let testName: String
    let status: CapabilityStatus
    let latencyMs: Double?
    let ttftMs: Double?
    let approxTokensPerSec: Double?
    let outputPreview: String?
    let details: [String: String]
}

struct LLMProbeResult: Codable, Sendable {
    let framework: String
    let generalModelStatus: CapabilityStatus
    let generalModelReason: String
    let contentTaggingStatus: CapabilityStatus
    let tests: [LLMTestDetail]
    let notes: [String]
}

struct ComputeProbeResult: Codable, Sendable {
    let benchmarks: [BenchmarkMetric]
    let coreMLUnitComparison: [String: Double]
    let notes: [String]
}

struct NativeCapabilityItem: Codable, Sendable {
    let framework: String
    let capability: String
    let status: CapabilityStatus
    let latencyMs: Double?
    let summary: String
    let details: [String: String]
}

struct NativeAIProbeResult: Codable, Sendable {
    let capabilities: [NativeCapabilityItem]
}

struct CodecSupportItem: Codable, Sendable {
    let codec: String
    let fourCC: String
    let hardwareDecode: Bool
    let hardwareEncode: Bool
    let softwareEncodeAvailable: Bool
}

struct FrameProcessorCapability: Codable, Sendable {
    let name: String
    let capability: String
    let supported: Bool
    let note: String
}

struct VideoBenchmarkMetric: Codable, Sendable {
    let name: String
    let codecOrPipeline: String
    let resolution: String
    let frameCount: Int
    let avgFrameMs: Double
    let fps: Double
    let extra: [String: String]
}

struct VideoProbeResult: Codable, Sendable {
    let codecs: [CodecSupportItem]
    let frameProcessors: [FrameProcessorCapability]
    let exportPresets: [String]
    let benchmarks: [VideoBenchmarkMetric]
    let proVideoCapabilities: [NativeCapabilityItem]
    let notes: [String]
}

struct FullSwiftReport: Codable, Sendable {
    let timestampISO8601: String
    let hardware: HardwareInfo?
    let llm: LLMProbeResult?
    let compute: ComputeProbeResult?
    let nativeAI: NativeAIProbeResult?
    let video: VideoProbeResult?
}
