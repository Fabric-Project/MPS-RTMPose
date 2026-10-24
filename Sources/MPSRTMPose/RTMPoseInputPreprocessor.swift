import Foundation
import Metal
import simd

/// RGB texture -> cropped NCHW Float32 with the recovered model's ImageNet normalization.
/// Region is normalized xywh, bottom-left origin; output row zero is the top of the crop.
public final class RTMPoseInputPreprocessor {
    private struct Uniforms {
        var regionOrigin: simd_float2
        var regionSize: simd_float2
        var textureTransform: simd_float4x4
        var outputSize: simd_uint2
    }
    public let outputWidth: Int
    public let outputHeight: Int
    public var outputBufferLength: Int { 3 * outputWidth * outputHeight * MemoryLayout<Float>.stride }
    private let pipeline: MTLComputePipelineState

    public init(device: MTLDevice, outputWidth: Int, outputHeight: Int) throws {
        guard outputWidth > 0, outputHeight > 0 else { throw RTMError("Invalid RTM input dimensions") }
        self.outputWidth = outputWidth
        self.outputHeight = outputHeight
        guard let url = Bundle.module.url(forResource: "RTMPoseInputPreprocess", withExtension: "metal", subdirectory: "Compute") else {
            throw RTMError("Missing RTM preprocessing shader")
        }
        let source = try String(contentsOf: url, encoding: .utf8)
        let library = try device.makeLibrary(source: source, options: nil)
        guard let function = library.makeFunction(name: "cropScaleAndNormalizePlanarRGB") else {
            throw RTMError("Missing RTM preprocessing function")
        }
        pipeline = try device.makeComputePipelineState(function: function)
    }

    /// Caller supplies invocation-owned storage and determines commit/completion order.
    public func encode(texture: MTLTexture, textureTransform: simd_float4x4 = matrix_identity_float4x4,
                       regionOfInterest: simd_float4 = simd_float4(0, 0, 1, 1),
                       outputBuffer: MTLBuffer, commandBuffer: MTLCommandBuffer) throws {
        guard regionOfInterest.x.isFinite, regionOfInterest.y.isFinite,
              regionOfInterest.z.isFinite, regionOfInterest.w.isFinite,
              regionOfInterest.z > 0, regionOfInterest.w > 0,
              outputBuffer.length >= outputBufferLength,
              outputBuffer.device === commandBuffer.device,
              texture.device === commandBuffer.device,
              pipeline.device === commandBuffer.device else {
            throw RTMError("Invalid RTM crop or invocation storage")
        }
        guard let encoder = commandBuffer.makeComputeCommandEncoder() else {
            throw RTMError("Could not create RTM preprocessing encoder")
        }
        var uniforms = Uniforms(
            regionOrigin: simd_float2(regionOfInterest.x, 1 - regionOfInterest.y - regionOfInterest.w),
            regionSize: simd_float2(regionOfInterest.z, regionOfInterest.w),
            textureTransform: textureTransform,
            outputSize: simd_uint2(UInt32(outputWidth), UInt32(outputHeight)))
        encoder.label = "RTM crop and normalize"
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(texture, index: 0)
        encoder.setBuffer(outputBuffer, offset: 0, index: 0)
        encoder.setBytes(&uniforms, length: MemoryLayout<Uniforms>.stride, index: 1)
        let width = pipeline.threadExecutionWidth
        let height = max(1, min(8, pipeline.maxTotalThreadsPerThreadgroup / width))
        encoder.dispatchThreads(MTLSize(width: outputWidth, height: outputHeight, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: width, height: height, depth: 1))
        encoder.endEncoding()
    }
}
