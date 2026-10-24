# MPS-RTMPose

Standalone RTMDet / RTMPose inference recovered from Fabric's pre-extraction implementation. Swift 5 language mode; macOS 15+, iOS 18+, visionOS 2+. No Fabric, Satin, Vision or third-party runtime dependency. Uses Apple's Metal/MPSGraph and, for explicitly named legacy models, CoreML.

## What is actually implemented

| Model | Backend | Output |
| --- | --- | --- |
| RTMDet Nano Person | MPSGraph | Person boxes and scores |
| RTMDet Nano Hand | MPSGraph | Hand boxes and scores |
| RTMPose Hand Medium | MPSGraph | 21 image-space joints and confidence |
| RTMPose Body Tiny | CoreML, recovered conversion | 17 image-space joints and confidence |
| RTMPose Face Tiny | CoreML, recovered conversion | 106 image-space joints and confidence |
| RTMPose Whole Body Medium | CoreML, recovered conversion | 133 image-space joints and confidence |

**Body/Face/Whole Body are not MPSGraph ports.** The original branch had CoreML conversions for those models. This extraction preserves them without claiming GPU-command-buffer support they do not have. These models predict 2D joints, not MediaPipe-style metric 3D world landmarks. Face landmark subgroup tables inherited from the old prototype remain provisional; use the full ordered output until verified against the checkpoint's dataset metadata.

## Install

Use a local Swift package reference to this checkout. Model binaries use Git LFS (`git lfs install`, then `git lfs pull` after cloning). No model downloads happen at runtime.

## MPS execution contract

Create a model once, then make one request per outstanding invocation. Each request owns its input buffer, output buffers and MPS tensor wrappers. Pool requests if useful; reuse only after both GPU completion and CPU readback. A graph execution has one owner; the package does not add worker queues, global caches, locks, frame rings or one-in-flight dropping. Retain model and request through completion.

```swift
import MPSRTMPose
import MetalPerformanceShaders

let model = try RTMDetMPSGraph(model: .person, commandQueue: commandQueue)
let request = try model.makeRequest()

// Append to the caller's real frame command buffer, after its image-producing work.
try model.encode(texture: texture, textureTransform: textureTransform,
                 request: request, commandBuffer: frameCommandBuffer)

// After the caller observes successful GPU completion:
let outputs = request.readOutputs()
let detections = RTMDetDecoder.decode(
    perLevelScores: Array(outputs[0..<3]),
    perLevelBoxDistances: Array(outputs[3..<6]),
    levelSizes: model.levelSizes,
    scoreThreshold: 0.4,
    maxDetections: 8)
```

`frameCommandBuffer` is an `MPSCommandBuffer`. The package never commits, waits, dispatches completions, or changes the caller's graph order. The caller chooses synchronous readback or deferred publication. Buffer content must not be reused until all readers finish.

Detections are normalized `(x, y, width, height)` with bottom-left origin in the requested crop. For full-frame detection they are full-image coordinates. Preprocessing preserves the historical direct crop-to-input resize and ImageNet RGB normalization; it does not silently add letterboxing. If using an input ROI, map decoded boxes through that ROI yourself. Pose cropping is explicit through `RTMPoseGeometry.topDownCroppedRegion`: it pads a detection by 1.25 and expands to the pose input aspect ratio in real pixels. Apply it once. `remapToFullImage` converts crop-local SimCC pixel positions back to normalized bottom-left image coordinates.

## Legacy CoreML execution

`RTMPoseCoreMLModel(variant: .bodyTiny)` loads/compiles once. `predict(pixelBuffer:)` accepts an already-cropped pixel buffer with the documented variant width/height. Its conversion includes normalization. It is synchronous and runs outside the caller's Metal command buffer. **Complete GPU input writes before prediction**; a future Fabric node needs an explicit readback boundary. Do not advertise this backend as a nonblocking graph-ordered MPS encoder.

## Provenance and validation

See [PROVENANCE.md](PROVENANCE.md) and [conversion notes](Tools/ModelConversion/README.md). Weights and architecture operations are recovered unchanged. Historical conversion notes describe prior comparisons; they are not a claim that this extraction passed fresh runtime validation. Decoder tests are recovered; request isolation/crop/native-array tests are added. Builds and tests have not been run for this extraction.

Source code retains Fabric's BSD-3-Clause license. OpenMMLab checkpoint/config provenance is listed in the conversion notes; upstream RTMPose/MMPose and RTMDet/MMDetection are Apache-2.0 projects. See LICENSE-OpenMMLab and NOTICE. This project is not affiliated with or endorsed by OpenMMLab.
