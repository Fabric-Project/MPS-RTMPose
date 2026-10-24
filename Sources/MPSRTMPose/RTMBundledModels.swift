import Foundation
import Metal

public enum RTMDetModel: String, CaseIterable {
    case person = "RTMDetPerson"
    case hand = "RTMDetHand"
}

enum RTMBundledResources {
    static func weights(_ name: String) throws -> (binary: URL, manifest: URL) {
        guard let binary = Bundle.module.url(forResource: name + "_weights", withExtension: "bin", subdirectory: "Models"),
              let manifest = Bundle.module.url(forResource: name + "_weights", withExtension: "json", subdirectory: "Models") else {
            throw RTMError("Missing \(name) weights. Ensure Git LFS resources are downloaded.")
        }
        return (binary, manifest)
    }
}

extension RTMDetMPSGraph {
    public convenience init(model: RTMDetModel = .person, commandQueue: MTLCommandQueue) throws {
        let resources = try RTMBundledResources.weights(model.rawValue)
        try self.init(weightsBinaryURL: resources.binary, weightsManifestURL: resources.manifest, commandQueue: commandQueue)
    }
}

extension RTMPoseMPSGraph {
    /// The recovered MPS graph is Hand Medium only (21 image-space keypoints).
    public convenience init(commandQueue: MTLCommandQueue) throws {
        let resources = try RTMBundledResources.weights("RTMPoseHandMedium")
        try self.init(weightsBinaryURL: resources.binary, weightsManifestURL: resources.manifest, commandQueue: commandQueue)
    }
}
