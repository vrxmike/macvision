// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "m2ai-swift",
    platforms: [
        .macOS("26.0")
    ],
    products: [
        .executable(name: "m2ai-swift", targets: ["m2ai-swift"])
    ],
    targets: [
        .executableTarget(
            name: "m2ai-swift",
            linkerSettings: [
                .linkedFramework("Accelerate"),
                .linkedFramework("Cinematic"),
                .linkedFramework("CoreImage"),
                .linkedFramework("CoreMedia"),
                .linkedFramework("CoreML"),
                .linkedFramework("CoreVideo"),
                .linkedFramework("CreateML"),
                .linkedFramework("FoundationModels"),
                .linkedFramework("Metal"),
                .linkedFramework("MetalPerformanceShaders"),
                .linkedFramework("MetalPerformanceShadersGraph"),
                .linkedFramework("NaturalLanguage"),
                .linkedFramework("SoundAnalysis"),
                .linkedFramework("Speech"),
                .linkedFramework("VideoToolbox"),
                .linkedFramework("Vision"),
                .linkedFramework("CoreGraphics"),
                .linkedFramework("CoreText"),
                .linkedFramework("AVFoundation"),
            ]
        )
    ]
)
