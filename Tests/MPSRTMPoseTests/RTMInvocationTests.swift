import Foundation
import Metal
import Testing
import simd
@testable import MPSRTMPose

@Suite("RTM package boundaries")
struct RTMInvocationTests {
    @Test("Outstanding requests have independent GPU storage")
    func independentRequests() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { return }
        let model = try RTMDetMPSGraph(model: .person, commandQueue: queue)
        let first = try model.makeRequest()
        let second = try model.makeRequest()
        #expect(first.inputBuffer !== second.inputBuffer)
        #expect(first.outputBuffers.count == 6)
        for index in first.outputBuffers.indices {
            #expect(first.outputBuffers[index] !== second.outputBuffers[index])
        }
    }

    @Test("Top-down crop expands in pixel space and preserves the input center")
    func topDownCrop() {
        let region = simd_float4(0.2, 0.3, 0.2, 0.3)
        let crop = RTMPoseGeometry.topDownCroppedRegion(regionOfInterest: region,
            presentationSize: CGSize(width: 1920, height: 1080), modelInputSize: CGSize(width: 192, height: 256))
        #expect(abs(crop.x + crop.z / 2 - 0.3) < 0.00001)
        #expect(abs(crop.y + crop.w / 2 - 0.45) < 0.00001)
        #expect(abs(crop.z * 1920 / (crop.w * 1080) - 0.75) < 0.00001)
        #expect(crop.z >= region.z && crop.w >= region.w)
    }

    @Test("Raw-array detector decoding uses normalized bottom-left boxes")
    func nativeDecoder() {
        let boxes: [Float] = [4, 4, 4, 4]
        let results = RTMDetDecoder.decode(perLevelScores: [[0.9]], perLevelBoxDistances: [boxes],
            levelSizes: [(1, 1)], strides: [8], inputSize: CGSize(width: 32, height: 32))
        #expect(results.count == 1)
        #expect(results.first?.confidence == 0.9)
        #expect(results.first?.rect.width == 0.25)
    }

    @Test("SimCC slices retain nonzero indices without mixing joints")
    func decoderSlices() {
        let x: [Float] = [0, 10, 0, 0, 0, 0, 10, 0]
        let y: [Float] = [0, 0, 10, 0, 0, 10, 0, 0]
        let decoded = SimCCDecoder.decodeAll(simccX: x, simccY: y, keypointCount: 2)
        #expect(decoded.count == 2)
        #expect(abs(decoded[0].position.x - 0.5) < 0.00001)
        #expect(abs(decoded[1].position.x - 1) < 0.00001)
        #expect(abs(decoded[1].position.y - 0.5) < 0.00001)
    }
}
