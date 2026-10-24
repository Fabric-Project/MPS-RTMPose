import CoreML
import CoreVideo
import Foundation
import simd

/// Recovered converted models that did not yet have an MPSGraph port in Fabric.
/// CoreML prediction is synchronous and cannot encode into the caller's Metal command buffer.
/// Finish any GPU writes to the input pixel buffer before calling predict. Keep this model on one owner.
public final class RTMPoseCoreMLModel {
    public enum Variant: String, CaseIterable {
        case bodyTiny = "RTMPoseBodyTiny"
        case faceTiny = "RTMPoseFaceTiny"
        case wholeBodyMedium = "RTMPoseWholeBodyMedium"

        public var keypointCount: Int {
            switch self {
            case .bodyTiny: return 17
            case .faceTiny: return 106
            case .wholeBodyMedium: return 133
            }
        }
        public var inputWidth: Int { self == .faceTiny ? 256 : 192 }
        public var inputHeight: Int { 256 }
    }
    public let variant: Variant
    private let compiledModelURL: URL
    private let model: MLModel

    /// Compilation/loading happens here, once, not per prediction. Retain the initialized model.
    public init(variant: Variant, computeUnits: MLComputeUnits = .cpuAndGPU) throws {
        self.variant = variant
        guard let url = Bundle.module.url(forResource: variant.rawValue, withExtension: "mlpackage", subdirectory: "Models") else {
            throw RTMError("Missing \(variant.rawValue) CoreML package. Ensure Git LFS resources are downloaded.")
        }
        let compiledURL = try MLModel.compileModel(at: url)
        self.compiledModelURL = compiledURL
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        do {
            model = try MLModel(contentsOf: compiledURL, configuration: configuration)
        } catch {
            try? FileManager.default.removeItem(at: compiledURL)
            throw error
        }
    }

    deinit { try? FileManager.default.removeItem(at: compiledModelURL) }

    /// Pixel buffer is already cropped/scaled to this model's input size. Normalization is baked into
    /// the recovered CoreML conversion. Returns crop-local pixels and per-keypoint confidence.
    public func predict(pixelBuffer: CVPixelBuffer) throws -> [(position: simd_float2, confidence: Float)] {
        guard CVPixelBufferGetWidth(pixelBuffer) == variant.inputWidth,
              CVPixelBufferGetHeight(pixelBuffer) == variant.inputHeight else {
            throw RTMError("Incorrect \(variant.rawValue) input size")
        }
        let input = try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: pixelBuffer)])
        let result = try model.prediction(from: input)
        guard let simccX = result.featureValue(for: "simcc_x")?.multiArrayValue,
              let simccY = result.featureValue(for: "simcc_y")?.multiArrayValue else {
            throw RTMError("Missing RTMPose SimCC outputs")
        }
        return SimCCDecoder.decodeAll(simccX: simccX, simccY: simccY, keypointCount: variant.keypointCount)
    }
}
