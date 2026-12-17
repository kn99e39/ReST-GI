# WL137 CoFLO integration contract

CoFLO composes response-specific state through geometry. At each exterior order, source and flight contributions provide incident state eᵢ. Local response Sᵢ[eᵢ] produces outgoing radiance for a later flight or camera query. The initial program scores O, OO, OOO, DO, ODO and DOO, where O is opaque and D is an optical excursion. The camera may add a separately tagged optical excursion. These words cover a finite part of HIGH.

| Interface | Contract |
| --- | --- |
| Area emitter → opaque | At area-uniform chart points, sample the emitter solid angle and apply RGB radiance, visibility, cosine and inverse PDF. |
| Opaque ports | WL125B positive 7×7 spatial × 3×3 directional irradiance moments, and WL126D 3×3 spatial × 7×7 directional radiance coefficients, both per one of 64 native addresses. |
| Local opaque response | One shared full-angular WL126D FF response for congruent diffuse D01 room patches, with the RGB albedo applied once. The positive analytic Lambert control shares its moment and radiance spaces. |
| Opaque → opaque | Original D01 relation origin, hit endpoints and cosine-weighted quadrature. Read actual sender position and direction, then deposit at the opposite endpoint. |
| Opaque → dielectric | Preserve WL130 area and cosine sampling on the domain boundary. Multiply queried opaque radiance by πA/n to form RGB flux atoms. |
| Optical response | WL130 position, direction, face and side, original learned response, internal free flight, Beer attenuation, TIR and exit-order limits. |
| Dielectric → opaque | Exact first valid room hit. Deposit already-intercepted RGB flux per carrier area and retain the WL130 fine receiver map as a terminal reference. |
| Camera | Reuse WL130A optical throughput, and query the integrated outgoing state at admitted room hits. Store individual optical and opaque families. |

Reuse WL130B archived seeds, masks, estimator and qualified references for the comparison, with new streams for the candidate. Score terminal appearance and additional learned transport independently. Dynamic tests keep weights frozen and compare rebuilt transport to stale transport on the edited camera geometry.

The candidate uses existing D01 scene loading, charts and relation endpoints. The response shares one full angular kernel and batches patches. A dense FP32 576-patch port is 186 MiB; incident accumulation uses FP64. Relation samples, optical exits and training activations carry separate costs. LR3 requires its own material, relation and memory evidence.
