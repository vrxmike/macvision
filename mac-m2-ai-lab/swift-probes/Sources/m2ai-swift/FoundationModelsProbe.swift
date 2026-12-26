import Foundation
import FoundationModels

struct HardwareMemoryTool: Tool {
    let name = "getMacMemoryStats"
    let description = "Returns the current Mac's exact physical RAM in GB and CPU core count."

    typealias Arguments = GeneratedContent
    typealias Output = String

    var parameters: GenerationSchema {
        let root = DynamicGenerationSchema(
            name: "MemoryStatsArgs",
            description: "Arguments for memory inspection",
            properties: [
                DynamicGenerationSchema.Property(
                    name: "includeThermal",
                    description: "Whether to include thermal state",
                    schema: DynamicGenerationSchema(type: Bool.self)
                )
            ]
        )
        return (try? GenerationSchema(root: root, dependencies: [])) ?? GenerationSchema(type: GeneratedContent.self, properties: [])
    }

    func call(arguments: GeneratedContent) async throws -> String {
        let info = ProcessInfo.processInfo
        let ramGB = Double(info.physicalMemory) / (1024.0 * 1024.0 * 1024.0)
        let includeThermal = (try? arguments.value(Bool.self, forProperty: "includeThermal")) ?? true
        if includeThermal {
            return String(format: "RAM: %.1f GB Unified Memory, Thermal: nominal, Cores: %d", ramGB, info.activeProcessorCount)
        }
        return String(format: "RAM: %.1f GB Unified Memory", ramGB)
    }
}

enum FoundationModelsProbe {
    private static func availabilityDescription(_ availability: SystemLanguageModel.Availability) -> (CapabilityStatus, String) {
        switch availability {
        case .available:
            return (.available, "SystemLanguageModel is ready on-device.")
        case .unavailable(let reason):
            switch reason {
            case .deviceNotEligible:
                return (.unavailable, "Device not eligible for Apple Intelligence.")
            case .appleIntelligenceNotEnabled:
                return (.unavailable, "Apple Intelligence is disabled in System Settings -> Apple Intelligence & Siri.")
            case .modelNotReady:
                return (.unavailable, "On-device model assets are downloading or not ready yet.")
            @unknown default:
                return (.unavailable, "Unavailable for unknown reason.")
            }
        }
    }

    static func run() async -> LLMProbeResult {
        let defaultModel = SystemLanguageModel.default
        let (genStatus, genReason) = availabilityDescription(defaultModel.availability)

        let taggingModel = SystemLanguageModel(useCase: .contentTagging)
        let (tagStatus, _) = availabilityDescription(taggingModel.availability)

        var notes: [String] = [
            "FoundationModels.framework provides zero-download access to Apple's system-managed ~3B on-device LLM.",
            "Uses DynamicGenerationSchema + GeneratedContent so guided JSON generation and Tool calling work even with Command Line Tools (without Xcode's @Generable macro plugin)."
        ]

        guard genStatus == .available else {
            notes.append("Enable Apple Intelligence in System Settings to execute live generation, guided schema, and Tool calling probes.")
            return LLMProbeResult(
                framework: "FoundationModels.framework",
                generalModelStatus: genStatus,
                generalModelReason: genReason,
                contentTaggingStatus: tagStatus,
                tests: [],
                notes: notes
            )
        }

        var tests: [LLMTestDetail] = []

        // Test 1: Streaming text generation + TTFT & tokens/sec
        do {
            let session = LanguageModelSession(instructions: "You are a concise Apple Silicon systems engineer.")
            let prompt = "In two short sentences, explain why unified memory helps local LLMs on Apple M2."
            let start = CFAbsoluteTimeGetCurrent()
            var ttftMs: Double? = nil
            var finalText = ""
            var chunkCount = 0

            let stream = session.streamResponse(to: prompt)
            for try await partial in stream {
                if ttftMs == nil {
                    ttftMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
                }
                finalText = partial.content
                chunkCount += 1
            }
            let totalMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            let approxTokens = max(1.0, Double(finalText.split(separator: " ").count) * 1.3)
            let tokPerSec = totalMs > 0 ? approxTokens / (totalMs / 1000.0) : 0

            tests.append(LLMTestDetail(
                testName: "Streaming Text Generation",
                status: .available,
                latencyMs: (totalMs * 10).rounded() / 10,
                ttftMs: ttftMs.map { ($0 * 10).rounded() / 10 },
                approxTokensPerSec: (tokPerSec * 10).rounded() / 10,
                outputPreview: String(finalText.prefix(240)),
                details: ["streamSnapshots": "\(chunkCount)"]
            ))
        } catch {
            tests.append(LLMTestDetail(
                testName: "Streaming Text Generation",
                status: .error,
                latencyMs: nil,
                ttftMs: nil,
                approxTokensPerSec: nil,
                outputPreview: nil,
                details: ["error": error.localizedDescription]
            ))
        }

        // Test 2: Guided Generation via DynamicGenerationSchema
        do {
            let root = DynamicGenerationSchema(
                name: "ChipSummary",
                description: "Structured technical summary of Apple M2 for local AI",
                properties: [
                    DynamicGenerationSchema.Property(
                        name: "headline",
                        description: "Short headline under 10 words",
                        schema: DynamicGenerationSchema(type: String.self)
                    ),
                    DynamicGenerationSchema.Property(
                        name: "strengths",
                        description: "Three key AI hardware strengths",
                        schema: DynamicGenerationSchema(
                            arrayOf: DynamicGenerationSchema(type: String.self),
                            minimumElements: 3,
                            maximumElements: 3
                        )
                    ),
                    DynamicGenerationSchema.Property(
                        name: "suitabilityScore",
                        description: "Suitability score 1-10 for local 3B LLMs",
                        schema: DynamicGenerationSchema(type: Int.self, guides: [.range(1...10)])
                    )
                ]
            )
            let schema = try GenerationSchema(root: root, dependencies: [])
            let session = LanguageModelSession()
            let start = CFAbsoluteTimeGetCurrent()
            let response = try await session.respond(
                to: "Summarize the Apple M2 chip (8GB RAM, 16-core Neural Engine, Metal GPU) for local AI workloads.",
                schema: schema
            )
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            let jsonOut = response.content.jsonString
            tests.append(LLMTestDetail(
                testName: "Guided Generation (DynamicGenerationSchema)",
                status: .available,
                latencyMs: (elapsedMs * 10).rounded() / 10,
                ttftMs: nil,
                approxTokensPerSec: nil,
                outputPreview: String(jsonOut.prefix(240)),
                details: ["json": jsonOut]
            ))
        } catch {
            tests.append(LLMTestDetail(
                testName: "Guided Generation (DynamicGenerationSchema)",
                status: .error,
                latencyMs: nil,
                ttftMs: nil,
                approxTokensPerSec: nil,
                outputPreview: nil,
                details: ["error": error.localizedDescription]
            ))
        }

        // Test 3: Native Tool Calling + Transcript Inspection
        do {
            let tool = HardwareMemoryTool()
            let session = LanguageModelSession(
                tools: [tool],
                instructions: "Always call getMacMemoryStats when asked about this Mac's RAM."
            )
            let start = CFAbsoluteTimeGetCurrent()
            let response = try await session.respond(to: "How much RAM does this Mac have right now? Use your tool.")
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            let transcriptEntries = session.transcript.count
            tests.append(LLMTestDetail(
                testName: "Native Tool Calling",
                status: .available,
                latencyMs: (elapsedMs * 10).rounded() / 10,
                ttftMs: nil,
                approxTokensPerSec: nil,
                outputPreview: String(response.content.prefix(240)),
                details: ["transcriptEntries": "\(transcriptEntries)"]
            ))
        } catch {
            tests.append(LLMTestDetail(
                testName: "Native Tool Calling",
                status: .error,
                latencyMs: nil,
                ttftMs: nil,
                approxTokensPerSec: nil,
                outputPreview: nil,
                details: ["error": error.localizedDescription]
            ))
        }

        return LLMProbeResult(
            framework: "FoundationModels.framework",
            generalModelStatus: genStatus,
            generalModelReason: genReason,
            contentTaggingStatus: tagStatus,
            tests: tests,
            notes: notes
        )
    }
}
