import AVFoundation
import CoreGraphics
import CoreText
import CreateML
import Foundation
import NaturalLanguage
import SoundAnalysis
import Speech
import Vision

private final class SoundObserver: NSObject, SNResultsObserving, @unchecked Sendable {
    var topIdentifier: String = "none"
    var topConfidence: Double = 0.0
    var errorMessage: String?

    func request(_ request: SNRequest, didProduce result: SNResult) {
        guard let classificationResult = result as? SNClassificationResult,
              let best = classificationResult.classifications.first else {
            return
        }
        if best.confidence > topConfidence {
            topConfidence = best.confidence
            topIdentifier = best.identifier
        }
    }

    func request(_ request: SNRequest, didFailWithError error: Error) {
        errorMessage = error.localizedDescription
    }
}

enum NativeAIProbe {
    // 1. NaturalLanguage: Language ID, NER/Sentiment Tagger, Word & Sentence Embeddings
    private static func probeNaturalLanguage() -> NativeCapabilityItem {
        let start = CFAbsoluteTimeGetCurrent()
        let sample = "Apple designed the M2 chip in Cupertino with an impressive Neural Engine for fast local AI."

        let recognizer = NLLanguageRecognizer()
        recognizer.processString(sample)
        let lang = recognizer.dominantLanguage?.rawValue ?? "unknown"

        let tagger = NLTagger(tagSchemes: [.nameType, .sentimentScore])
        tagger.string = sample
        var entities: [String] = []
        tagger.enumerateTags(in: sample.startIndex..<sample.endIndex, unit: .word, scheme: .nameType, options: [.omitPunctuation, .omitWhitespace, .joinNames]) { tag, range in
            if let tag = tag, [.personalName, .placeName, .organizationName].contains(tag) {
                entities.append("\(sample[range]):\(tag.rawValue)")
            }
            return true
        }
        let (sentimentTag, _) = tagger.tag(at: sample.startIndex, unit: .paragraph, scheme: .sentimentScore)

        let wordEmb = NLEmbedding.wordEmbedding(for: .english)
        let sentEmb = NLEmbedding.sentenceEmbedding(for: .english)
        let wordDist = wordEmb?.distance(between: "processor", and: "computer")
        let sentDist = sentEmb?.distance(between: "local neural engine inference", and: "on-device machine learning")

        let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
        return NativeCapabilityItem(
            framework: "NaturalLanguage.framework",
            capability: "Language ID, NER, Sentiment & On-Device Embeddings",
            status: .available,
            latencyMs: (ms * 10).rounded() / 10,
            summary: "Detected '\(lang)', entities=[\(entities.joined(separator: ", "))], sentiment=\(sentimentTag?.rawValue ?? "n/a")",
            details: [
                "language": lang,
                "entities": entities.joined(separator: ", "),
                "sentimentScore": sentimentTag?.rawValue ?? "n/a",
                "wordEmbeddingDim": wordEmb.map { "\($0.dimension)" } ?? "unavailable",
                "wordDistance_processor_computer": wordDist.map { String(format: "%.3f", $0) } ?? "n/a",
                "sentenceEmbeddingDim": sentEmb.map { "\($0.dimension)" } ?? "unavailable",
                "sentenceDistance_ai_ml": sentDist.map { String(format: "%.3f", $0) } ?? "n/a"
            ]
        )
    }

    // 2. Vision: Synthetic Text Image -> OCR + Image FeaturePrint Embedding
    private static func probeVision() -> NativeCapabilityItem {
        let start = CFAbsoluteTimeGetCurrent()
        let width = 640
        let height = 160
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let ctx = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else {
            return NativeCapabilityItem(
                framework: "Vision.framework",
                capability: "On-Device OCR & Image FeaturePrint Embeddings",
                status: .error,
                latencyMs: nil,
                summary: "Failed to allocate synthetic CGContext",
                details: [:]
            )
        }

        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))

        let text = "APPLE M2 NEURAL ENGINE 2026" as CFString
        let font = CTFontCreateWithName("Helvetica-Bold" as CFString, 32, nil)
        let attrs: [CFString: Any] = [
            kCTFontAttributeName: font,
            kCTForegroundColorAttributeName: CGColor(red: 0, green: 0, blue: 0, alpha: 1)
        ]
        let attrStr = CFAttributedStringCreate(nil, text, attrs as CFDictionary)!
        let line = CTLineCreateWithAttributedString(attrStr)
        ctx.textPosition = CGPoint(x: 40, y: 65)
        CTLineDraw(line, ctx)

        guard let cgImage = ctx.makeImage() else {
            return NativeCapabilityItem(
                framework: "Vision.framework",
                capability: "On-Device OCR & Image FeaturePrint Embeddings",
                status: .error,
                latencyMs: nil,
                summary: "Failed to render synthetic CGImage",
                details: [:]
            )
        }

        do {
            let ocrReq = VNRecognizeTextRequest()
            ocrReq.recognitionLevel = .accurate
            let fpReq = VNGenerateImageFeaturePrintRequest()

            let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
            try handler.perform([ocrReq, fpReq])

            let recognized = (ocrReq.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: " ")
            let fpElemCount = fpReq.results?.first?.elementCount ?? 0
            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0

            return NativeCapabilityItem(
                framework: "Vision.framework",
                capability: "On-Device OCR & Image FeaturePrint Embeddings",
                status: .available,
                latencyMs: (ms * 10).rounded() / 10,
                summary: "OCR='\(recognized)' | FeaturePrint=\(fpElemCount)-D vector",
                details: [
                    "ocrText": recognized,
                    "featurePrintDimensions": "\(fpElemCount)",
                    "note": "See parent repository (macvision) for extended Vision pipelines"
                ]
            )
        } catch {
            return NativeCapabilityItem(
                framework: "Vision.framework",
                capability: "On-Device OCR & Image FeaturePrint Embeddings",
                status: .error,
                latencyMs: nil,
                summary: "Vision request failed: \(error.localizedDescription)",
                details: [:]
            )
        }
    }

    // 3. SoundAnalysis: Built-in 300+ Sound Classifier on synthetic PCM audio buffer
    private static func probeSoundAnalysis() -> NativeCapabilityItem {
        let start = CFAbsoluteTimeGetCurrent()
        let sampleRate = 16000.0
        let frameCount = AVAudioFrameCount(sampleRate * 1.5)
        guard let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frameCount) else {
            return NativeCapabilityItem(
                framework: "SoundAnalysis.framework",
                capability: "Built-in 300+ Sound Classifier (.version1)",
                status: .error,
                latencyMs: nil,
                summary: "Failed to allocate synthetic PCM buffer",
                details: [:]
            )
        }
        buffer.frameLength = frameCount
        if let channel = buffer.floatChannelData?[0] {
            for i in 0..<Int(frameCount) {
                let t = Double(i) / sampleRate
                channel[i] = Float(0.5 * sin(2.0 * Double.pi * 440.0 * t))
            }
        }

        do {
            let request = try SNClassifySoundRequest(classifierIdentifier: .version1)
            let knownCount = request.knownClassifications.count
            let analyzer = SNAudioStreamAnalyzer(format: format)
            let observer = SoundObserver()
            try analyzer.add(request, withObserver: observer)
            analyzer.analyze(buffer, atAudioFramePosition: 0)
            analyzer.completeAnalysis()

            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            return NativeCapabilityItem(
                framework: "SoundAnalysis.framework",
                capability: "Built-in 300+ Sound Classifier (.version1)",
                status: observer.errorMessage == nil ? .available : .error,
                latencyMs: (ms * 10).rounded() / 10,
                summary: "Classified synthetic 440Hz tone -> '\(observer.topIdentifier)' (\(String(format: "%.1f%%", observer.topConfidence * 100))) across \(knownCount) classes",
                details: [
                    "knownClasses": "\(knownCount)",
                    "topPrediction": observer.topIdentifier,
                    "topConfidence": String(format: "%.3f", observer.topConfidence)
                ]
            )
        } catch {
            return NativeCapabilityItem(
                framework: "SoundAnalysis.framework",
                capability: "Built-in 300+ Sound Classifier (.version1)",
                status: .error,
                latencyMs: nil,
                summary: "SoundAnalysis failed: \(error.localizedDescription)",
                details: [:]
            )
        }
    }

    // 4. CreateML: On-device model training on synthetic tabular dataset
    private static func probeCreateML() -> NativeCapabilityItem {
        let start = CFAbsoluteTimeGetCurrent()
        do {
            let n = 300
            let x1 = (0..<n).map { Double($0) * 0.05 }
            let x2 = (0..<n).map { sin(Double($0) * 0.1) }
            let y = zip(x1, x2).map { 3.0 * $0 - 1.5 * $1 + 0.5 }
            let table = try MLDataTable(dictionary: ["x1": x1, "x2": x2, "y": y])
            let model = try MLBoostedTreeRegressor(trainingData: table, targetColumn: "y")
            let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            let rmse = model.trainingMetrics.rootMeanSquaredError

            return NativeCapabilityItem(
                framework: "CreateML.framework",
                capability: "On-Device Model Training (MLBoostedTreeRegressor)",
                status: .available,
                latencyMs: (ms * 10).rounded() / 10,
                summary: "Trained 300-row boosted tree on-device in \(String(format: "%.1f", ms)) ms (RMSE=\(String(format: "%.4f", rmse)))",
                details: [
                    "rows": "\(n)",
                    "trainingRMSE": String(format: "%.4f", rmse)
                ]
            )
        } catch {
            return NativeCapabilityItem(
                framework: "CreateML.framework",
                capability: "On-Device Model Training (MLBoostedTreeRegressor)",
                status: .error,
                latencyMs: nil,
                summary: "CreateML training failed: \(error.localizedDescription)",
                details: [:]
            )
        }
    }

    // 5. Speech: SFSpeechRecognizer + macOS 26 SpeechTranscriber availability
    private static func probeSpeech() async -> NativeCapabilityItem {
        let start = CFAbsoluteTimeGetCurrent()
        let locales = SFSpeechRecognizer.supportedLocales()
        let enRecognizer = SFSpeechRecognizer(locale: Locale(identifier: "en-US"))
        let onDeviceSupported = enRecognizer?.supportsOnDeviceRecognition ?? false
        let transcriberLocales = await SpeechTranscriber.supportedLocales
        let ms = (CFAbsoluteTimeGetCurrent() - start) * 1000.0

        return NativeCapabilityItem(
            framework: "Speech.framework",
            capability: "On-Device Speech-to-Text (SFSpeechRecognizer & macOS 26 SpeechTranscriber)",
            status: onDeviceSupported ? .available : .requiresAppBundle,
            latencyMs: (ms * 10).rounded() / 10,
            summary: "en-US on-device=\(onDeviceSupported) | SFSpeech locales=\(locales.count) | SpeechTranscriber locales=\(transcriberLocales.count)",
            details: [
                "enUSOnDeviceRecognition": "\(onDeviceSupported)",
                "sfSpeechLocaleCount": "\(locales.count)",
                "speechTranscriberLocaleCount": "\(transcriberLocales.count)",
                "note": "Live audio/mic transcription requires NSSpeechRecognitionUsageDescription in an app bundle or TCC grant."
            ]
        )
    }

    // 6. Translation & ImagePlayground: Framework presence & CLI/App boundary audit
    private static func probeAppBundleFrameworks() -> [NativeCapabilityItem] {
        let fm = FileManager.default
        let translationExists = fm.fileExists(atPath: "/System/Library/Frameworks/Translation.framework")
        let playgroundExists = fm.fileExists(atPath: "/System/Library/Frameworks/ImagePlayground.framework")

        return [
            NativeCapabilityItem(
                framework: "Translation.framework",
                capability: "On-Device Neural Machine Translation",
                status: translationExists ? .requiresAppBundle : .unavailable,
                latencyMs: nil,
                summary: "Framework installed on macOS 26; TranslationSession requires a SwiftUI view lifecycle (.translationTask) in a macOS app bundle.",
                details: ["frameworkPath": "/System/Library/Frameworks/Translation.framework"]
            ),
            NativeCapabilityItem(
                framework: "ImagePlayground.framework",
                capability: "On-Device Generative Image Creation (Apple Intelligence)",
                status: playgroundExists ? .requiresAppBundle : .unavailable,
                latencyMs: nil,
                summary: "Framework installed on macOS 26; ImageCreator requires Apple Intelligence enabled and a signed app bundle context.",
                details: ["frameworkPath": "/System/Library/Frameworks/ImagePlayground.framework"]
            )
        ]
    }

    static func run() async -> NativeAIProbeResult {
        var items: [NativeCapabilityItem] = []
        items.append(probeNaturalLanguage())
        items.append(probeVision())
        items.append(probeSoundAnalysis())
        items.append(probeCreateML())
        items.append(await probeSpeech())
        items.append(contentsOf: probeAppBundleFrameworks())
        return NativeAIProbeResult(capabilities: items)
    }
}
