import Foundation
import simd

/// Explicit top-down crop preparation and image-space projection. No temporal feedback.
public enum RTMPoseGeometry {
    public static func topDownCroppedRegion(regionOfInterest: simd_float4, presentationSize: CGSize, modelInputSize: CGSize, padding: Float = 1.25) -> simd_float4
    {
        let imageWidth = Float(presentationSize.width)
        let imageHeight = Float(presentationSize.height)
        guard imageWidth > 0, imageHeight > 0, modelInputSize.width > 0, modelInputSize.height > 0, padding > 0 else { return regionOfInterest }

        // Aspect ratio must be computed in real pixels, not per-axis
        // normalized units — a non-square source image otherwise skews it.
        let pixelWidth = regionOfInterest.z * imageWidth
        let pixelHeight = regionOfInterest.w * imageHeight
        let centerX = regionOfInterest.x * imageWidth + pixelWidth * 0.5
        let centerY = regionOfInterest.y * imageHeight + pixelHeight * 0.5

        var scaleWidth = pixelWidth * padding
        var scaleHeight = pixelHeight * padding

        let targetAspectRatio = Float(modelInputSize.width) / Float(modelInputSize.height)
        if scaleWidth > scaleHeight * targetAspectRatio
        {
            scaleHeight = scaleWidth / targetAspectRatio
        }
        else
        {
            scaleWidth = scaleHeight * targetAspectRatio
        }

        return simd_float4(
            (centerX - scaleWidth * 0.5) / imageWidth,
            (centerY - scaleHeight * 0.5) / imageHeight,
            scaleWidth / imageWidth,
            scaleHeight / imageHeight
        )
    }

    public static func remapToFullImage(_ decoded: [(position: simd_float2, confidence: Float)], regionOfInterest: simd_float4, modelInputSize: CGSize) -> [simd_float2]
    {
        decoded.map { decoded in
            let normalizedInROITopLeft = simd_float2(
                decoded.position.x / Float(modelInputSize.width),
                decoded.position.y / Float(modelInputSize.height)
            )
            let normalizedInROIBottomLeft = simd_float2(normalizedInROITopLeft.x, 1 - normalizedInROITopLeft.y)
            return simd_float2(
                regionOfInterest.x + normalizedInROIBottomLeft.x * regionOfInterest.z,
                regionOfInterest.y + normalizedInROIBottomLeft.y * regionOfInterest.w
            )
        }
    }

}
