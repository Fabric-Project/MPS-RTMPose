import Foundation
import Metal
import MetalPerformanceShadersGraph

/// Storage for one invocation. Keep it exclusive until GPU completion and CPU decoding finish.
/// A caller can pool these; the model never advances a ring or silently drops a request.
public final class RTMGraphRequest {
    public let inputBuffer: MTLBuffer
    public let outputBuffers: [MTLBuffer]
    let owner: ObjectIdentifier
    let inputData: [MPSGraphTensorData]
    let outputData: [MPSGraphTensorData]

    init(owner: ObjectIdentifier, device: MTLDevice, inputShape: [NSNumber], outputShapes: [[NSNumber]]) throws {
        self.owner = owner
        func buffer(shape: [NSNumber]) throws -> MTLBuffer {
            let length = shape.reduce(1) { $0 * $1.intValue } * MemoryLayout<Float>.stride
            guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
                throw RTMError("Could not allocate RTM invocation storage (\(length) bytes)")
            }
            return buffer
        }
        inputBuffer = try buffer(shape: inputShape)
        outputBuffers = try outputShapes.map { try buffer(shape: $0) }
        inputData = [MPSGraphTensorData(inputBuffer, shape: inputShape, dataType: .float32)]
        outputData = zip(outputBuffers, outputShapes).map {
            MPSGraphTensorData($0.0, shape: $0.1, dataType: .float32)
        }
    }

    /// Call only after the command buffer has completed successfully. No implicit GPU wait.
    public func readOutputs() -> [[Float]] {
        outputBuffers.map { buffer in
            Array(UnsafeBufferPointer(start: buffer.contents().assumingMemoryBound(to: Float.self),
                                      count: buffer.length / MemoryLayout<Float>.stride))
        }
    }
}
