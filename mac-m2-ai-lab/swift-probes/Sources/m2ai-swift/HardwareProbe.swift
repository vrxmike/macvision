import CoreML
import Foundation
import Metal

enum HardwareProbe {
    private static func sysctlString(_ name: String) -> String {
        var size: Int = 0
        guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else {
            return "Unknown"
        }
        var buffer = [CChar](repeating: 0, count: size)
        guard sysctlbyname(name, &buffer, &size, nil, 0) == 0 else {
            return "Unknown"
        }
        let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
        return String(decoding: bytes, as: UTF8.self)
    }

    private static func sysctlInt(_ name: String) -> Int {
        var value: Int32 = 0
        var size = MemoryLayout<Int32>.size
        guard sysctlbyname(name, &value, &size, nil, 0) == 0 else {
            return 0
        }
        return Int(value)
    }

    private static func thermalStateString(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    private static func checkMetalBFloat16Support(device: MTLDevice?) -> Bool {
        guard let device = device else { return false }
        let options = MTLCompileOptions()
        options.languageVersion = .version3_1
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void bf16_probe(device bfloat *out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
            out[id] = bfloat(1.5f) + bfloat(0.5f);
        }
        """
        do {
            let library = try device.makeLibrary(source: source, options: options)
            guard let function = library.makeFunction(name: "bf16_probe") else { return false }
            _ = try device.makeComputePipelineState(function: function)
            return true
        } catch {
            return false
        }
    }

    static func run() -> HardwareInfo {
        let info = ProcessInfo.processInfo
        let brand = sysctlString("machdep.cpu.brand_string")
        let totalCores = sysctlInt("hw.ncpu")
        let pCores = sysctlInt("hw.perflevel0.physicalcpu")
        let eCores = sysctlInt("hw.perflevel1.physicalcpu")
        let memBytes = info.physicalMemory
        let memGB = Double(memBytes) / (1024.0 * 1024.0 * 1024.0)

        let device = MTLCreateSystemDefaultDevice()
        let metalName = device?.name ?? "Unavailable"
        let hasUnified = device?.hasUnifiedMemory ?? false
        let workingSetGB = Double(device?.recommendedMaxWorkingSetSize ?? 0) / (1024.0 * 1024.0 * 1024.0)
        let maxBufferGB = Double(device?.maxBufferLength ?? 0) / (1024.0 * 1024.0 * 1024.0)
        let apple8 = device?.supportsFamily(.apple8) ?? false
        let metal3 = device?.supportsFamily(.metal3) ?? false
        let bfloat16 = checkMetalBFloat16Support(device: device)

        var aneDetected = false
        var aneCores: Int? = nil
        var computeDevices: [String] = []

        for dev in MLComputeDevice.allComputeDevices {
            switch dev {
            case .cpu(_):
                computeDevices.append("CPU")
            case .gpu(let gpuDev):
                computeDevices.append("GPU(\(gpuDev.metalDevice.name))")
            case .neuralEngine(let aneDev):
                aneDetected = true
                aneCores = aneDev.totalCoreCount
                computeDevices.append("NeuralEngine(\(aneDev.totalCoreCount) cores)")
            @unknown default:
                computeDevices.append("Unknown")
            }
        }

        return HardwareInfo(
            chipBrand: brand,
            osVersion: info.operatingSystemVersionString,
            totalCores: totalCores,
            performanceCores: pCores,
            efficiencyCores: eCores,
            physicalMemoryBytes: memBytes,
            physicalMemoryGB: (memGB * 100).rounded() / 100,
            thermalState: thermalStateString(info.thermalState),
            metalDeviceName: metalName,
            hasUnifiedMemory: hasUnified,
            recommendedMaxWorkingSetGB: (workingSetGB * 100).rounded() / 100,
            maxBufferLengthGB: (maxBufferGB * 100).rounded() / 100,
            supportsApple8Family: apple8,
            supportsMetal3: metal3,
            supportsBFloat16: bfloat16,
            neuralEngineDetected: aneDetected,
            neuralEngineCoreCount: aneCores,
            coreMLComputeDevices: computeDevices
        )
    }
}
