// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "MPS-RTMPose",
    platforms: [.macOS("15.0"), .iOS("18.0"), .visionOS("2.0")],
    products: [.library(name: "MPSRTMPose", targets: ["MPSRTMPose"])],
    targets: [
        .target(name: "MPSRTMPose", resources: [.copy("Models"), .copy("Compute")]),
        .testTarget(name: "MPSRTMPoseTests", dependencies: ["MPSRTMPose"]),
    ],
    swiftLanguageVersions: [.v5]
)
