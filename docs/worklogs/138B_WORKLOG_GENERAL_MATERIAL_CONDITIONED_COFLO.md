# WL138B — Material-conditioned CoFLO and existing-scene requalification

## Starting point and execution graph

The owner selected direct development from the WL130B-era baseline and requested the original WL84, WL101 and WL138 area-light scenes and edits. The repository started at `f95389ae`. The fixed protocol and material acquisition first commit is `c15e352e`. WL138 stays frozen.

At the start of the batch the WL130 opaque wrapper accepted joint incident moments and returned an outgoing spatial-directional field. The existing coupling and projection delivered those values to a 21-probe terminal receiver. There was no subsequent outgoing field in that wrapper. The dielectric path did have repeated response and internal/external coupling of boundary atoms. WL130A combined the room term, emitter visibility, room optical readouts and camera-visible dielectric continuation. WL130B reused those mechanisms for matched path families on its dielectric fixtures. WL138 used the stock Mitsuba camera walker for the local coating fit and a separate point-source continuation for the panel and SSS. Its volume still sampled a physical random walk with fitted coefficients. These are different execution arrangements with different measured support.

## Shared material and transport contract

The candidate preserves the current position and direction carrier and extends the repeated response/coupling seam. `conditioned130.py` provides intrinsic surface actions. `transport138b.py` provides source input, visibility, repeated atom propagation and camera evaluation. The fixture adapter binds original scene assets and material descriptors only. It does not select a transport loop. Mitsuba supplies intersection, visibility and original emitter sampling. The original WL101 geometry adapter supplies its patch address and texture/material slot.

```text
material descriptors → learned intrinsic response coefficients
                                              ↓
camera-side incident atom → evaluate / sample Sθ → outgoing atom
                     ↑                           ↓
       next incident atom ← free-space intersection C(G)
                                                 ↓
                         emission and source connection → radiance AOVs
```

An atom carries a world-space position, unit direction and RGB radiance throughput for adjoint evaluation. Binding maps it to the material-local frame. A surface action evaluates radiance scattering times the projected cosine, integrates over outgoing solid angle, and returns this value divided by the sampled solid-angle density. The native geometric frame accounts for rotation. The unchanged WL101 patch and D01 UV lookups preserve the appearance assignment across rigid edits. The learned coefficients are intrinsic and immutable within a render. Geometry, visibility, incoming and outgoing samples rebuild each time. No world-space patch state or selective cache is reused.

The coating response predicts a full positive RGB slab/conductor transfer field from the 10 physical descriptors. Training solves a regularized generator in standardized descriptor space with linear and Gaussian radial features. A roughness-normalized reciprocal half-angle chart and the analytic outer reflection preserve the narrow peak without quantizing transport rays. The generator uses 40 distinct training descriptors and 11 held descriptors including all three scene materials. The three fixture fields are decoded from the shared predictor. The diffuse term learns the descriptor-to-RGB amplitude of the cosine basis. Glossy transport keeps the known GGX distribution and visible-normal sampling law; the learned joint masking table replaces the projected directional attenuation. The original refracted ER basis and its component selection remain a local surface action. Material coefficients, chart dimensions and sample budgets are in the frozen protocol.

The homogeneous-sphere response uses learned joint first-exit coefficients over boundary location and exterior direction. Local reference random walks generate training targets at several descriptor values; the runtime evaluates the learned descriptor interpolation and samples the resulting joint transfer directly. It never runs an interior collision walk. Known optical-path attenuation remains a separate ballistic atom. The fitted scattered exit kernel owns the entry-to-exit step; the world-space geometry owns continuation. Both have proper measures and one boundary event in WL101 accounting. Scope is a homogeneous index-matched sphere. The fixture-tested runtime does not support mixed finite light/medium MIS. The original WL130B dielectric execution stays separate and unchanged.

## Response evidence before rendering

The coated held directional L2 values for the three fixture materials were 0.402, 0.229 and 0.344 after split correction. The same angular chart and sample protocol with per-material oracle coefficients reduced those errors to 0.0044, 0.0279 and 0.0485. The comparison isolates the principal failure to descriptor-conditioned coefficient prediction on these cases. It does not justify increasing the transport state or substituting individually fitted controls. The independent extra held descriptors reached substantially larger errors. All cases advance to observation under the frozen protocol.

At the original SSS optical thickness 4.8, held joint-bin L2 was 0.0642 raw, 0.0492 corrected, with 0.0412 split noise. The other two held media had corrected errors 0.0553 and 0.0439. These checks measure the joint scattered kernel, with absolute channel-energy errors up to 0.026. Runtime sampling retains continuous directions within the bins. The medium test separately measures the ballistic atom and outgoing joint measure.

In the original dielectric test suite, T1 geometry/scene compatibility, T4 lens ports, T5 frozen checkpoints and T6 lens chain closure passed using the unchanged path. This is a scoped compatibility regression; it was not run as a learned branch of the new candidate.
