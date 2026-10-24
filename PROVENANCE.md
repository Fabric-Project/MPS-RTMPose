# Provenance

Recovered from Fabric commit `317e56d180575176a30b16708cc3f7d1974918b5` (parent of `e3b70223`, MediaPipe package extraction).

Sources: Fabric/Nodes/Shared/Pose, Fabric/Compute/Pose/RTMPoseInputPreprocess.metal; model resources from Fabric/Models/Pose; conversion tools from Tools/ModelConversion/RTMPose. Source retains Fabric's BSD-3-Clause license. RTMDet/RTMPose originate in OpenMMLab; see conversion README for checkpoint/config URLs. Extracted weights are unchanged.

MPS scope: RTMDet Nano Person/Hand, RTMPose Hand Medium. Body Tiny, Face Tiny and Whole Body Medium were CoreML models, not MPSGraph implementations. They remain explicitly CoreML here. No new numerical parity validation is claimed by this extraction.

Runtime adaptation: FabricImage/Satin dependencies replaced by native Metal texture/transform inputs. Removed hidden commits, one-in-flight drop guard and shared scratch output. The owner allocates per-invocation buffers and schedules readback after GPU completion. Graphs compile at initialization; weight-manifest dictionaries are used only while constructing graphs.
