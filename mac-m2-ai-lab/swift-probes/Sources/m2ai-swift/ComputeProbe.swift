import Accelerate
import CoreML
import CreateML
import Foundation
import Metal
import MetalPerformanceShaders
import MetalPerformanceShadersGraph

enum ComputeProbe {
    // 1. Accelerate / AMX FP32 Matrix Multiplication
    private static func benchmarkAccelerateGEMM(size n: Int, iterations: Int = 5) -> BenchmarkMetric {
        let count = n * n
        var a = [Float](repeating: 0.01, count: count)
        var b = [Float](repeating: 0.02, count: count)
        var c = [Float](repeating: 0.0, count: count)

        for i in stride(from: 0, to: count, by: 17) {
            a[i] = Float(i % 13) * 0.01
            b[i] = Float(i % 11) * 0.01
        }

        let dim = Int32(n)
        // Warmup
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.0, &a, dim, &b, dim, 0.0, &c, dim)

        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<iterations {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, dim, dim, dim, 1.0, &a, dim, &b, dim, 0.0, &c, dim)
        }
        let avgSec = (CFAbsoluteTimeGetCurrent() - start) / Double(iterations)
        let flops = 2.0 * Double(n) * Double(n) * Double(n)
        let gflops = (flops / avgSec) / 1e9

        return BenchmarkMetric(
            name: "Accelerate GEMM (AMX)",
            engine: "CPU + AMX",
            precision: "FP32",
            shape: "\(n)x\(n)",
            latencyMs: (avgSec * 1000.0 * 100).rounded() / 100,
            throughputGflops: (gflops * 10).rounded() / 10,
            extra: ["checksum": String(format: "%.3f", c[0])]
        )
    }

    // 2. Metal / MPS Matrix Multiplication (FP16 & FP32)
    private static func benchmarkMPSGEMM(size n: Int, useFP16: Bool, iterations: Int = 10) -> BenchmarkMetric? {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            return nil
        }

        let dataType: MPSDataType = useFP16 ? .float16 : .float32
        let elemSize = useFP16 ? 2 : 4
        let rowBytes = n * elemSize
        let totalBytes = n * rowBytes

        guard let bufA = device.makeBuffer(length: totalBytes, options: .storageModeShared),
              let bufB = device.makeBuffer(length: totalBytes, options: .storageModeShared),
              let bufC = device.makeBuffer(length: totalBytes, options: .storageModeShared) else {
            return nil
        }

        if useFP16 {
            let ptrA = bufA.contents().bindMemory(to: UInt16.self, capacity: n * n)
            let ptrB = bufB.contents().bindMemory(to: UInt16.self, capacity: n * n)
            for i in 0..<(n * n) {
                ptrA[i] = 0x3800 // ~0.5 in fp16
                ptrB[i] = 0x3800
            }
        } else {
            let ptrA = bufA.contents().bindMemory(to: Float.self, capacity: n * n)
            let ptrB = bufB.contents().bindMemory(to: Float.self, capacity: n * n)
            for i in 0..<(n * n) {
                ptrA[i] = 0.5
                ptrB[i] = 0.5
            }
        }

        let desc = MPSMatrixDescriptor(rows: n, columns: n, rowBytes: rowBytes, dataType: dataType)
        let matA = MPSMatrix(buffer: bufA, descriptor: desc)
        let matB = MPSMatrix(buffer: bufB, descriptor: desc)
        let matC = MPSMatrix(buffer: bufC, descriptor: desc)
        let matMul = MPSMatrixMultiplication(
            device: device,
            transposeLeft: false,
            transposeRight: false,
            resultRows: n,
            resultColumns: n,
            interiorColumns: n,
            alpha: 1.0,
            beta: 0.0
        )

        // Warmup
        if let cmd = queue.makeCommandBuffer() {
            matMul.encode(commandBuffer: cmd, leftMatrix: matA, rightMatrix: matB, resultMatrix: matC)
            cmd.commit()
            cmd.waitUntilCompleted()
        }

        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<iterations {
            guard let cmd = queue.makeCommandBuffer() else { break }
            matMul.encode(commandBuffer: cmd, leftMatrix: matA, rightMatrix: matB, resultMatrix: matC)
            cmd.commit()
            cmd.waitUntilCompleted()
        }
        let avgSec = (CFAbsoluteTimeGetCurrent() - start) / Double(iterations)
        let flops = 2.0 * Double(n) * Double(n) * Double(n)
        let gflops = (flops / avgSec) / 1e9

        return BenchmarkMetric(
            name: "MPS GEMM (\(useFP16 ? "FP16" : "FP32"))",
            engine: "Metal GPU",
            precision: useFP16 ? "FP16" : "FP32",
            shape: "\(n)x\(n)",
            latencyMs: (avgSec * 1000.0 * 100).rounded() / 100,
            throughputGflops: (gflops * 10).rounded() / 10,
            extra: ["metalAllocatedMB": String(format: "%.1f", Double(device.currentAllocatedSize) / (1024.0 * 1024.0))]
        )
    }

    // 3. MPSGraph Synthetic Transformer Scaled Dot-Product Attention (FP16)
    private static func benchmarkMPSGraphAttention(heads: Int = 16, seqLen: Int = 512, headDim: Int = 64, iterations: Int = 10) -> BenchmarkMetric? {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            return nil
        }

        let graph = MPSGraph()
        let shape: [NSNumber] = [1, NSNumber(value: heads), NSNumber(value: seqLen), NSNumber(value: headDim)]
        let q = graph.placeholder(shape: shape, dataType: .float16, name: "Q")
        let k = graph.placeholder(shape: shape, dataType: .float16, name: "K")
        let v = graph.placeholder(shape: shape, dataType: .float16, name: "V")

        let kT = graph.transposeTensor(k, dimension: 2, withDimension: 3, name: "KT")
        let scores = graph.matrixMultiplication(primary: q, secondary: kT, name: "QKT")
        let scale = graph.constant(1.0 / sqrt(Double(headDim)), dataType: .float16)
        let scaled = graph.multiplication(scores, scale, name: "scaled")
        let weights = graph.softMax(with: scaled, axis: -1, name: "softmax")
        let out = graph.matrixMultiplication(primary: weights, secondary: v, name: "attn_out")

        let elemCount = heads * seqLen * headDim
        let byteCount = elemCount * 2
        let rawData = Data(repeating: 0x38, count: byteCount)
        let tensorData = MPSGraphTensorData(device: MPSGraphDevice(mtlDevice: device), data: rawData, shape: shape, dataType: .float16)
        let feeds: [MPSGraphTensor: MPSGraphTensorData] = [q: tensorData, k: tensorData, v: tensorData]

        // Warmup
        _ = graph.run(with: queue, feeds: feeds, targetTensors: [out], targetOperations: nil)

        let start = CFAbsoluteTimeGetCurrent()
        for _ in 0..<iterations {
            _ = graph.run(with: queue, feeds: feeds, targetTensors: [out], targetOperations: nil)
        }
        let avgSec = (CFAbsoluteTimeGetCurrent() - start) / Double(iterations)
        // 2 matmuls: (H * S * S * D * 2) * 2
        let flops = 4.0 * Double(heads) * Double(seqLen) * Double(seqLen) * Double(headDim)
        let gflops = (flops / avgSec) / 1e9

        return BenchmarkMetric(
            name: "MPSGraph Transformer SDPA",
            engine: "Metal GPU",
            precision: "FP16",
            shape: "B=1,H=\(heads),S=\(seqLen),D=\(headDim)",
            latencyMs: (avgSec * 1000.0 * 100).rounded() / 100,
            throughputGflops: (gflops * 10).rounded() / 10,
            extra: ["ops": "Q@K^T -> scale -> softmax -> @V"]
        )
    }

    // 4. Core ML Compute-Unit Comparison (synthetic CreateML-trained model exported & run on CPU/GPU/ANE)
    private static func benchmarkCoreMLComputeUnits() -> ([BenchmarkMetric], [String: Double], [String]) {
        var metrics: [BenchmarkMetric] = []
        var unitLatencies: [String: Double] = [:]
        var notes: [String] = []

        do {
            // Train a compact synthetic tabular model in memory and export to temp .mlmodel (zero downloads)
            let rowCount = 400
            var f1: [Double] = []
            var f2: [Double] = []
            var f3: [Double] = []
            var target: [Double] = []
            f1.reserveCapacity(rowCount)
            f2.reserveCapacity(rowCount)
            f3.reserveCapacity(rowCount)
            target.reserveCapacity(rowCount)

            for i in 0..<rowCount {
                let x1 = Double(i % 50) * 0.1
                let x2 = sin(Double(i) * 0.05)
                let x3 = cos(Double(i) * 0.03)
                f1.append(x1)
                f2.append(x2)
                f3.append(x3)
                target.append(2.5 * x1 - 1.2 * x2 + 0.8 * x3)
            }

            let table = try MLDataTable(dictionary: [
                "f1": f1,
                "f2": f2,
                "f3": f3,
                "target": target
            ])
            let regressor = try MLBoostedTreeRegressor(trainingData: table, targetColumn: "target")

            let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("m2ai-coreml-\(UUID().uuidString)")
            try FileManager.default.createDirectory(at: tmpDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tmpDir) }

            let mlmodelURL = tmpDir.appendingPathComponent("SyntheticReg.mlmodel")
            try regressor.write(to: mlmodelURL)
            let compiledURL = try MLModel.compileModel(at: mlmodelURL)

            let sampleFeatures = try MLDictionaryFeatureProvider(dictionary: [
                "f1": MLFeatureValue(double: 1.5),
                "f2": MLFeatureValue(double: 0.4),
                "f3": MLFeatureValue(double: -0.2)
            ])

            let units: [(String, MLComputeUnits)] = [
                ("cpuOnly", .cpuOnly),
                ("cpuAndGPU", .cpuAndGPU),
                ("cpuAndNeuralEngine", .cpuAndNeuralEngine),
                ("all", .all)
            ]

            for (label, cu) in units {
                let cfg = MLModelConfiguration()
                cfg.computeUnits = cu
                let model = try MLModel(contentsOf: compiledURL, configuration: cfg)
                _ = try model.prediction(from: sampleFeatures) // warmup

                let iters = 200
                let start = CFAbsoluteTimeGetCurrent()
                for _ in 0..<iters {
                    _ = try model.prediction(from: sampleFeatures)
                }
                let avgMs = ((CFAbsoluteTimeGetCurrent() - start) / Double(iters)) * 1000.0
                let roundedMs = (avgMs * 1000.0).rounded() / 1000.0
                unitLatencies[label] = roundedMs

                metrics.append(BenchmarkMetric(
                    name: "Core ML Inference (\(label))",
                    engine: "CoreML/\(label)",
                    precision: "Native",
                    shape: "BoostedTree (3 features)",
                    latencyMs: roundedMs,
                    throughputGflops: nil,
                    extra: ["iterations": "\(iters)"]
                ))
            }
            notes.append("Core ML synthetic model compiled and benchmarked across cpuOnly, cpuAndGPU, cpuAndNeuralEngine, and all compute units.")
        } catch {
            notes.append("Core ML synthetic compute-unit benchmark failed: \(error.localizedDescription)")
        }

        return (metrics, unitLatencies, notes)
    }

    static func run() -> ComputeProbeResult {
        var benchmarks: [BenchmarkMetric] = []
        var notes: [String] = []

        benchmarks.append(benchmarkAccelerateGEMM(size: 1024, iterations: 5))
        benchmarks.append(benchmarkAccelerateGEMM(size: 2048, iterations: 3))

        if let mpsFP32 = benchmarkMPSGEMM(size: 2048, useFP16: false, iterations: 8) {
            benchmarks.append(mpsFP32)
        }
        if let mpsFP16 = benchmarkMPSGEMM(size: 2048, useFP16: true, iterations: 10) {
            benchmarks.append(mpsFP16)
        }
        if let sdpa = benchmarkMPSGraphAttention(heads: 16, seqLen: 512, headDim: 64, iterations: 10) {
            benchmarks.append(sdpa)
        }

        let (cmlMetrics, unitComparison, cmlNotes) = benchmarkCoreMLComputeUnits()
        benchmarks.append(contentsOf: cmlMetrics)
        notes.append(contentsOf: cmlNotes)

        return ComputeProbeResult(
            benchmarks: benchmarks,
            coreMLUnitComparison: unitComparison,
            notes: notes
        )
    }
}
