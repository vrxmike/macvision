import Foundation

@main
struct M2AISwiftCLI {
    static func main() async {
        let args = Array(CommandLine.arguments.dropFirst())
        let command = args.first ?? "all"

        let formatter = ISO8601DateFormatter()
        let timestamp = formatter.string(from: Date())

        var hw: HardwareInfo? = nil
        var llm: LLMProbeResult? = nil
        var compute: ComputeProbeResult? = nil
        var nativeAI: NativeAIProbeResult? = nil
        var video: VideoProbeResult? = nil

        switch command {
        case "hardware":
            hw = HardwareProbe.run()
        case "llm":
            llm = await FoundationModelsProbe.run()
        case "compute":
            compute = ComputeProbe.run()
        case "native-ai":
            nativeAI = await NativeAIProbe.run()
        case "video":
            video = await VideoProbe.run()
        case "all":
            hw = HardwareProbe.run()
            llm = await FoundationModelsProbe.run()
            compute = ComputeProbe.run()
            nativeAI = await NativeAIProbe.run()
            video = await VideoProbe.run()
        default:
            FileHandle.standardError.write(Data("Usage: m2ai-swift [hardware|llm|compute|native-ai|video|all]\n".utf8))
            exit(2)
        }

        let report = FullSwiftReport(
            timestampISO8601: timestamp,
            hardware: hw,
            llm: llm,
            compute: compute,
            nativeAI: nativeAI,
            video: video
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        do {
            let data = try encoder.encode(report)
            if let json = String(data: data, encoding: .utf8) {
                print(json)
            }
        } catch {
            FileHandle.standardError.write(Data("JSON encoding error: \(error)\n".utf8))
            exit(1)
        }
    }
}
