# CoFLO — Current Architecture

**Binding living-document rule (owner decision):** Central documents are not journals, changelogs, or historical records. They must contain only the currently used framework, currently valid contracts, and active requirements or explicitly unresolved current capabilities. Replace or remove superseded content immediately; never append historical batch summaries, obsolete architectures, rejected candidates, past authorisations, or experimental results as a running record. Preserve those exclusively in append-only worklogs and their referenced frozen evidence. Historical existence does not establish current adoption or implementation authority.

Current owner decision: 2026-12-18. This is the sole canonical architecture document. It describes the current development baseline and binding contracts, not a catalog of experiments.

## Development baseline

CoFLO (Composable Functional Light Transport Operator) at the WL130B development state is the sole transport development baseline. Reusable framework source lives in the root `coflo/` package, with separate geometry, materials, lighting, transport and rendering modules. Scene adapters, training drivers and frozen reproduction sources live in `experiments/`. Reproduce WL130B through `experiments/ecro_hist130b/` using its recorded dependencies and assets. [Package guide](../README.md) · [WL130B reproduction](worklogs/130B_WORKLOG_HISTORICAL_TRANSPORT_INFORMATION_LOSS_REGRESSION.md)

Do not reconstruct the framework from historical candidates, use model86 as a replacement backbone, or initiate a separate integration track. Existing dependencies of the selected implementation are not automatically prohibited; do not replace or add historical mechanisms merely because they exist. Consult history only to solve a concrete current problem. Preserve demonstrated fidelity and obtain owner approval for fundamental architecture changes.

## Physical transport and functional interface

For domain a, the incident field is e_a = s_a + sum_b C_ab(G) b_b, and outgoing response is b_a = S_theta,a[e_a]. S owns intrinsic material/medium response; C owns editable free-space coupling, including exit and re-entry on the same asset. Domain identity is not authoring-object identity. Each path segment has exactly one owner. Direct and coupled incidence share response semantics. At fixed physical state the target response is linear, nonnegative and passive; reciprocity applies where physically appropriate. These are contracts, not universal measured properties.

Preserve joint spatial and directional endpoint information, local frames, physical integration measures, radiance/flux normalization, and side/medium identity. Common semantics do not require uniform basis, storage, neural architecture or resolution. Intermediate fields must preserve information needed by subsequent response operators; a fine terminal readout cannot establish intermediate fidelity.

The current optical implementation uses position/direction/flux atoms, learned boundary response with physical reflection/refraction kinematics, and geometry-dependent internal/external coupling. Its smooth dielectric matched-family fidelity is qualified on sphere/lens fixtures; rough response and camera appearance have scoped evidence. General mesh optical domains and complete path-family coverage are not established. Existing opaque room controls include physical Lambertian state/readout; do not claim general learned opaque response from these controls. General opaque material response, sharp interreflection and area-light qualification are the current development work, not established capabilities.

Camera readout (owner decision of 2026-12-25): the default execution order reads the state at the first camera hit whose response is not a delta distribution (`coflo.rendering.transport_camera.TransportCamera.trace_first` and `render`; entry points `coflo.rendering.first_hit.FirstHitRenderer` and `coflo.transport.scene_state.SceneState.image`). The camera owns the emitters it sees directly or through a chain of delta events, and the order n = 1 as a next-event estimate at the read point; every order from n = 2 on belongs to the Single-flight and Global states. A delta response and a smooth dielectric boundary are continued physically, and so is a lobe narrower than one direction bin of the carrier. The second-hit readout (`trace`, `render(readout="second")`), in which the camera also owns n = 2, is kept for comparison; the glass scene of the playground still uses it, because a caustic read at the first hit has only the resolution of the state's lattice.

A state that is read at the surface point itself is a read state (`coflo.transport.material_readout`): the last response of the composition applies no material pattern on the lattice, and the camera applies the material group and the scale (albedo texture) of its read point. The incident state is smooth where the material is not, so textures and boundaries between materials stay sharp. A variation of the response shape inside one material group is not resolved by this.

Outgoing functional states on the hat-lattice carrier are read by the camera through the assembled (conforming) lumped reconstruction (`coflo.transport.readout`): lattice nodes on a shared patch or direction-bin edge within one carrier face are one degree of freedom, so the read radiance is continuous across address edges, and faces stay separate at creases. Transport operators consume the moments themselves. A learned medium kernel enters transport through `coflo.transport.medium.medium_operator`: the product-form atom kernel uses the atom operator with address-product accumulation. The sphere carrier's pole edges remain unassembled; the patch partition is open work.

Learned response is central to the research contribution. Physical references, oracle capacity controls and physical kinematics are allowed; replacing the required learned transport with explicit physical GI is not. Do not introduce lossy bottlenecks or shape-specific shortcuts for compatibility or economy.

## Parameter and state ownership

Learned intrinsic parameters, geometry-dependent coupling, incident/outgoing state and camera readout have distinct lifecycles. Frozen weights are not proof of valid cached coefficients. Reuse only certified-valid state; update all affected dependencies, including stationary receivers and intervening occluders. Missing validity information requires conservative invalidation or full rebuild. Source changes update the incident field, not the identity of a learned source-specific response.

## Geometry changes and validity

### Transform-invariant patch parameterization (owner contract)

The persistent spatial carrier and the functional transport representation must have a pose-independent surface domain. Under a rigid edit (x' = R x + t), the same material surface point must retain its semantic patch identity, support and functional coordinates: psi_{G'}(R x + t) = psi_G(x). Directional coordinates and local frames must co-transform under R; basis functions, integration measure/node masses and semantic coefficient addresses remain compatible with the same stored coefficients (up to an explicitly defined lossless correspondence). A change in world position or orientation alone must not invalidate the coefficient representation, require repartitioning, or force coefficient reprojection/refitting merely to recover correspondence.

This is the required meaning of the current patch-fitting direction, **not adaptive resolution or mesh-topology segmentation**. Mesh-local, UV, texture-space, object-local spatial or other surface parameterizations are admissible if they meet the contract, including a qualified existing carrier. Patches need not follow mesh edges, seams, triangle boundaries or connectivity boundaries. No particular patch count, allocation rule, basis dimension, chart algorithm or coordinate system is prescribed. UV overlap, chart ambiguity, surface/side/medium ownership and numerical correspondence must be handled where relevant; changing from a world grid to another coordinate system is not by itself proof of validity.

Current default: a mesh surface is partitioned by the UV-informed atlas in its object frame (`coflo.geometry.atlas`; `SurfaceSpec.partition = "atlas"`, `frame = "object"`). The grid partition (`coflo.geometry.mesh`) remains selectable; rectangles, boxes and spheres keep their analytic charts.

Distinguish three independent claims:
- **Representation persistence:** previously stored coefficients still refer to the same physical support and basis after a rigid edit.
- **Transport-value validity:** incident/outgoing coefficients, including post-Single-Flight state, may change when illumination, visibility, coupling, sender state or the actual response operator changes. Reuse only certified-valid values; update affected contributions using the current physical state. A preserved address is not proof of a preserved radiance value.
- **Generator reuse:** learned weights and computed factors are distinct. Geometry-dependent message passing, global context and higher-order dependencies may invalidate otherwise persistent patch-local values; frozen-factor evidence does not establish reuse with the actual updated generator.

The carrier/coupling interface must preserve joint endpoint correspondence and physical integration measures. A selective update must match same-architecture full recomputation at the edited state under the declared numerical and fidelity contract. Evaluate representation-induced invalidation separately from physically necessary invalidation, including stationary receivers and changes of intervening occluders; account for actual coefficient/transport updates and complete lifecycle costs, not only patch-ID retention or relation-ray counts. Preserve structural fidelity. Non-rigid edits, scaling, topology changes and runtime repartitioning require separate correspondence/state-transfer contracts.



Non-rigid edits, scale, topology and self-contact require explicit correspondence and validity contracts; they are not established by rigid-motion evidence.

## Execution and evaluation

Same-architecture full rebuild and selective update must use identical learned parameters, physical inputs and quality requirements. Account for complete lifecycle costs and distinguish state reuse from parameter reuse. Keep path families disjoint, including emission, direct/low-order and higher-order contributions where applicable; do not import a historical LOW/HIGH implementation as a mandatory architecture. Camera readout must not double count ballistic or scattered paths.

The root optical-room interfaces are `coflo.transport.optical_room.solve_optical_room` for camera-independent FIX/BOUNCE receiver-state construction, and `coflo.rendering.optical_room.read_room` and `read_through_dielectric` for independent camera evaluation. The optical-room solver owns source acquisition, dielectric internal transport and external deposition. Scene geometry and fixtures are inputs. The solve and readout use WL130-compatible boundary weights and preserve the receiver-family layout. This extracted path is the canonical framework baseline (implementation a95880c9). Subsequent framework development occurs inside the root `coflo/` package; the package does not import `experiments/`. Camera-independent incident and outgoing state exchange across heterogeneous scene domains remains unqualified.

Reconstruction is an independent, closed research track, not a transport dependency. Any future use is optional post-readout and requires compatibility qualification. Runtime optimization is paused. Current geometry carrier/relation research remains independently owned and must respect the interface above.

See [current roadmap](RESEARCH_ROADMAP.md) and [evaluation contract](BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md). Historical evidence belongs in [worklogs](worklogs/), not this document.
