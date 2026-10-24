# Proposed Sight nodes (not implemented in this extraction)

Shared metadata: `.Image(imageType: .Analysis)`, `.Processor`, `.None`. Use registry-ordered typed ports, hydrate ParameterPorts, and apply parameter edits in execute. Model load/compile belongs to lifecycle/setup; retain models on each node. No global cache lookup in execute.

## RTMDet Person Detection / RTMDet Hand Detection

Two named nodes sharing an internal implementation. Keep the model family visible; no unsupported face detector.

- Input: Image, Detection Confidence (0...1, recovered decoder default0.4).
- Settings: Single/Multi; switching port shape happens only in Settings. Multi adds Max Detections (default16).
- Single output: Region (Vector4 xywh, normalized bottom-left), Score, Count.
- Multi output: Regions (Vector4 array), Scores (Float array), Count. Reorder paired values together.
- These are tight boxes, not oriented MediaPipe alignment ROIs. Do not invent a Rotation output.
- No hidden tracking, ID association, stale detection retention or crop scanning initially. Validate per-frame detection before adding those features.
- Encode preprocessing and inference on Fabric's real MPS command buffer. Caller-owned request buffers per outstanding iteration; completion decoding/publishing via Fabric's commandBuffer.addCompletion. Sync waits through the shared renderer boundary, never a separate queue/commit.

## RTMPose Body Landmarks / Hand Landmarks / Face Landmarks / Whole Body Landmarks

- Inputs: Image, Region (raw normalized bottom-left detector bbox; full-frame fallback).
- Outputs: Landmarks (Vector2 array, Fabric unit coordinates), Scores (Float array, aligned by joint), Count (joint count, not number of subjects).
- Topologies: Body COCO17; Hand21; Face106; WholeBody133. Register metadata clearly; MediaPipe indices are different.
- Region -> fixed top-down training crop: padding1.25, expand to model aspect in source pixels, then project results through that exact crop. This is a deterministic spatial transform, never temporal crop feedback. Input Region remains the user's raw box.
- Do not expose `3D Landmarks` or metric-world output: these recovered models are 2D. A user can compose z=0 vectors explicitly if needed.
- WholeBody can later expose Body/Feet/Face/LeftHand/RightHand arrays using the verified133-point ranges; preserve flat output as source of truth. Face subgroup tables in the old code are provisional: do not create named face-region ports until independently verified.
- No smoothing initially. Add an explicit optional stage only after fixed-image/reference parity.

Backend limitation: Hand has an MPS encode path today. Body/Face/WholeBody are recovered CoreML models: synchronous predict cannot be wired to the nonblocking MPS completion path as if it encoded GPU commands. Port these models to MPSGraph before promising the same Sync/Async and Iterator behavior as MediaPipe. An explicitly synchronous bridge must finish preceding GPU input writes first. Do not silently force async nodes to sync or dispatch model prediction outside graph ownership.

## Graph composition

RTMDet Person Detection (Multi) -> Iterator(Count), select Regions[i] -> RTMPose Body Landmarks.Region. Publish the same Image into the Iterator. Array index is a slot, not a persistent person ID. RTMDet Hand Detection similarly feeds Hand Landmarks. This package addition does not register these nodes yet; it makes the runtime and models available to Sight for implementation/review.
