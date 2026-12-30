# Surface patch partition: prior work, how to argue for it, and the ablation

Status: collected 2026-12-29 from a discussion with the owner. The literature part is a survey. The ablation in section 6 is a draft: nothing in it is frozen, scheduled or started, and nothing here changes the partition. The partition itself is
defined by `coflo/geometry/atlas.py` and the [carrier contract](../Architecture.md#transform-invariant-patch-parameterization-owner-contract).

## 1. The question

Where our partition cuts a surface follows from rules with constants that were chosen by hand. For the paper we need either a partition that follows from a criterion, or an argument that the rules are a sound choice. Published work can carry much of
that argument. It cannot carry the choice of our numbers.

## 2. What is a heuristic in our partition, and what is not

| part | nature |
| --- | --- |
| where a surface is cut: creases, flat and curved zones, dominant-normal classes, UV charts, merging of small parts | rules with hand-chosen constants (`AtlasOptions`); no error is minimised and no bound is given |
| patch size | chosen by hand for every scene: 0.25 in LR3, BMW27 and Spaceship (with at most 4,096 patches a surface there), 0.2 in Lego, 0.8 in the Dining Room, in the units of each scene |
| area and measure on a patch | exact for any cut: a poor partition costs resolution, it does not lose light |
| what the partition depends on | the shape and the UV of the object in its rest frame; no light, no pose, no arrangement. A rigid edit never cuts anew |

The constants with the largest reach: a crease from 30 degrees (`crease_deg`; meshes without vertex normals), a triangle counts as curved when the normal turns more than 30 degrees over one patch size (`turn_deg`), parts below a quarter of a patch are
merged or packed (`min_fraction` 0.25), no triangle is tilted more than 75 degrees off its chart's axis (`limit_deg`).

The constants are the defaults in LR3, BMW27, Spaceship and the Dining Room. **Lego is an exception:** it uses `min_fraction` 0.02, because its faces are nearly all smaller than a quarter patch (worklog 144, 4.2). A paper cannot say that all scenes
share one set of constants unless Lego is left out or brought back to it.

## 3. Prior work

*Read* means that the statement was found in the text of the paper; *abstract* that only the abstract or the record was seen. Check every quotation against the original before a submission.

### 3.1 Sources of the argument

| paper | how it divides the surface | what we can take from it | seen |
| --- | --- | --- | --- |
| Willmott, Heckbert, Garland, *Face Cluster Radiosity*, EGWR 1999 ([pdf](https://mgarland.org/papers/fcr.pdf)) | adjacent faces with similar normals are clustered before the solution | the direct precedent for global illumination. The hierarchies "are dependent only on the geometry of the models, and can be reused over multiple instantiations of each model"; the process is "done off-line, and typically only once" | read |
| Garland, Willmott, Heckbert, *Hierarchical Face Clustering on Polygonal Surfaces*, I3D 2001 ([pdf](https://mgarland.org/papers/cluster.pdf)) | merges faces by a cost of planarity, orientation and compact shape | an openly heuristic method is publishable: "a simple greedy procedure", "a simple compactness heuristic". Long thin regions are bad for radiosity: a shadow edge is more likely to cross them | read |
| Ward, Rubinstein, Clear, *A Ray Tracing Solution for Diffuse Interreflection*, SIGGRAPH 1988 ([pdf](https://rose-hulman.edu/Class/csse/csse451/Papers-basic%20ray%20techniques/Ward-A%20ray%20tracing%20solution%20for%20diffuse%20interreflection.pdf)) | says how far a computed irradiance may be used around a point | why size and normal are the two criteria: to first order the irradiance changes by a term in distance over the harmonic mean distance to the surroundings and a term in the angle between the normals | read (scan) |
| Cohen-Steiner, Alliez, Desbrun, *Variational Shape Approximation*, SIGGRAPH 2004 ([pdf](https://people.engr.tamu.edu/schaefer/teaching/689_Fall2006/p905-cohen-steiner.pdf)) | clusters faces to minimise the error of the normals (the L2,1 metric) | why no optimum is claimed: optimal approximation is an NP-hard problem, which is met with heuristics. Also the base of the alternative in section 5 | read |
| Lévy, Petitjean, Ray, Maillot, *Least Squares Conformal Maps*, SIGGRAPH 2002 ([pdf](https://people.engr.tamu.edu/schaefer/teaching/689_Fall2006/p362-levy.pdf)) | charts bounded by sharp edges, found by the angle between normals | constants by hand: 5 % of the detected edges are kept; a chart whose area ratio exceeds 2 is split | read |
| Sander, Wood, Gortler, Snyder, Hoppe, *Multi-Chart Geometry Images*, SGP 2003 ([pdf](https://www.cs.jhu.edu/~misha/ReadingSeminar/Papers/Sander03.pdf)) | Lloyd-style clustering; the cost joins the difference of normals and the distance | the weight between the two is set to 1 for all experiments. Cites Maillot et al. 1993 for charts by buckets of normals, the idea behind our dominant-normal classes | read; Maillot itself not |
| Shamir, *A Survey on Mesh Segmentation Techniques*, CGF 2008 ([pdf](https://www.cs.princeton.edu/courses/archive/fall10/cos526/papers/shamir08.pdf)) | survey | places what we do: "surface-type" segmentation, patches under some criteria, as opposed to parts | read in part |
| Baum, Mann, Smith, Winget, *Making Radiosity Usable*, SIGGRAPH 1991 | automatic preprocessing and meshing of models for radiosity | that a solution depends on how the input is meshed was a topic of its own | abstract |
| Wright, Narkowicz, Kelly, *Lumen*, SIGGRAPH 2022 course ([slides](https://advances.realtimerendering.com/s2022/SIGGRAPH2022-Advances-Lumen-Wright%20et%20al.pdf)) | at mesh import, surfels are clustered by a method "inspired" by k-means into axis-aligned cards, with thresholds and a six-sided fallback | the practice in a current engine. A course, not a reviewed paper | read |

### 3.2 What later papers did that cite these

From the citation lists of OpenAlex for Face Cluster Radiosity, Hierarchical Face Clustering, Variational Shape Approximation and Hanrahan et al. 1991. The lists of Ward 1988 and Sander 2003 could not be had.

| paper (cites) | how it divides the surface | how it treats its constants | seen |
| --- | --- | --- | --- |
| **Dong, Kautz, Theobalt, Seidel, *Interactive Global Illumination Using Implicit Visibility*, Pacific Graphics 2007** ([pdf](https://www.jankautz.com/publications/PG07_ImplicitVis.pdf)) (Hierarchical Face Clustering) | **the segments of the UV texture space are the coarsest units**, with a quadtree of the vertices in each. Made once for an object and reused at run time, in dynamic scenes | says that different methods exist, cites two of them and takes a simple one (Bunnell). Compared with the solution without hierarchy and with path tracing | read |
| Gobbetti, Spanò, Agus, *Hierarchical Higher Order Face Cluster Radiosity*, Eurographics 2003 ([pdf](https://www.crs4.it/vic/data/papers/eg2003-hhofcr.pdf)) (Face Cluster Radiosity) | the greedy method of Garland et al., object by object in a preprocess | taken over | read |
| Lehtinen et al., *A Meshless Hierarchical Representation for Light Transport*, SIGGRAPH 2008 ([pdf](https://people.csail.mit.edu/jaakko/meshless/lehtinen2008siggraph_paper.pdf)) (Face Cluster Radiosity) | no patches: points, spaced by a distance that joins position and normal, denser where other geometry is near | the first radius and the number of levels are "user-specified constants" | read |
| Wang et al., *Factorized Point Based Global Illumination*, CGF 2013 (Variational Shape Approximation) | variational clustering of the receivers | — | abstract |
| Cosin Ayerbe, Patow, *Clustered Voxel Real-Time Global Illumination*, Computers & Graphics 2022 (Face Cluster Radiosity) | clusters of voxels; static geometry | — | abstract |

What they have in common: the division is made once for each object and without the light; an existing method is adopted and cited; its constants are not argued for at length; the evidence is the final image against a reference. In the three that were
read no ablation of the partition's constants was found. That was a search by key words and may have missed one. Most of these papers are more than ten years old: that their practice satisfies a reviewer today is not established.

### 3.3 Papers that took another way

- Hanrahan, Salzman, Aupperle, *A Rapid Hierarchical Radiosity Algorithm*, SIGGRAPH 1991 ([page](https://graphics.stanford.edu/papers/rad/); abstract): patches are subdivided until the form factors keep a given error bound. This depends on the arrangement of the
  surfaces.
- Su et al., *Vertex Features for Neural Global Illumination*, SIGGRAPH Asia 2025 ([arXiv](https://arxiv.org/abs/2508.07852); read in part): faces are subdivided where the training loss is large. This depends on the light and the training.

Neither fits a partition that has to hold while objects and lights move. Saying so is the reason for our choice.

## 4. The argument, and its limits

**Can rest on citations:** that a surface is divided into patches for light transport; that normal and size are the criteria; that a heuristic is used and no optimum claimed; that the division is made once, from the shape alone; that UV segments are used
for it (Dong et al. are the closest precedent, for dynamic scenes).

**Differences to state towards Dong et al.:** their smallest units are the vertices of the mesh, and they report light leaking on coarsely tessellated objects; ours are clipped from the triangles at the borders of a patch, so that the patch size and not the
tessellation sets the resolution. They support deforming objects; we support rigid edits only.

**Cannot rest on citations:** that our numbers (30 degrees, a quarter of a patch, patch sizes from 0.2 to 0.8) are suitable; that our images depend little on them; that a learned generator trained on one partition would do as well on another.

**A question to expect:** why patches at all. Lehtinen et al. present it as an advantage that surfaces need neither meshing nor parameterising. Our reason is the reuse: learned factors, links and states are kept by patch through an edit.

## 5. Alternative: a partition that follows from an error bound (not decided)

For light from far away the irradiance at two points of a patch differs by no more than the difference of their normals times the fluence, whatever the light. Together with the term in distance this suggests to minimise, over partitions into N patches,

    sum over the patches P of   integral over P of ( |n(x) - n_P|^2 + |x - c_P|^2 / l^2 ) dA ,

with n_P and c_P the mean normal and the centre of P and l a length. The normal term is the L2,1 metric of Variational Shape Approximation. The criterion uses the shape alone, as the contract asks.

- It replaces most angles and fractions by two choices: N (or a tolerance) and l. It does not remove every choice, and Lloyd iterations find a good partition, not the best one.
- Its patches are irregular. The lattice on a patch and the joins between patches would have to be reworked, and every generator trained again.
- Without changing the renderer it can serve as a yardstick: the value of this sum for our atlas, for the grid partition and for a minimised partition with the same number of patches.

## 6. Ablation (draft)

**Purpose.** To show how much the images, the frame time and the memory depend on the constants of section 2, and that the error falls as the patches shrink.

| factor | values (current in bold) | priority |
| --- | --- | --- |
| patch size | 2 x, **1 x**, 1/2 x | first |
| angle at which a surface counts as curved (`turn_deg`) | 15, **30**, 60 degrees | first |
| crease angle (`crease_deg`) | 15, **30**, 45 degrees | second |
| merging of small parts (`min_fraction`) | 1/8, **1/4**, 1/2 | second; 0.02 for Lego |
| UV (`use_uv`) | **used**, not used | second |
| partition | **atlas**, grid | second |

One factor is changed at a time. If the argument of section 4 is accepted for the method itself, the two factors of the first priority are the smallest useful set.

- **Kept apart from the training.** The learned state is replaced by the explicit composition of all orders (`explicit_total`, or `Taught` in `experiments/coflo150/teach.py`), so that no setting needs a training. This is a control and no claim about the
  learned method. Two or three settings are then checked with trained generators.
- **Measured:** number of patches; error of the whole image against path tracing (relative L2 in blocks of 8 x 8 pixels, free of noise, with its standard error); frame time and peak memory.
- **Edits:** every setting also with an object moved, an object turned and the light turned, not only as the scene was loaded.
- **Shown:** the patch partition of every setting is rendered beside its image.
- **Where:** LR3 first, on the RTX 5080. Half the patch size gives four times the patches (LR3 28,000) and sixteen times the form factor table (3.2 GB): whether that fits is to be probed first; otherwise steps by the square root of two.
- **To be settled before a run:** what counts as insensitive (a bound on the change of the image error), the scenes, the options of the renderer, the machine. They are frozen before the first confirmatory run and not relaxed afterwards.

## 7. Evidence that exists already

- Patch size, Lego, grid partition (worklog 144, 3.12, development): the light of the third order against path tracing (red, all pixels) goes from 0.91 at size 0.2 to 0.98 at 0.025; on the sand from 0.55 to 0.87, blue from 0.30 to 0.78. Smaller patches bring
  the missing light back. The atlas was not tested in this way.
- `min_fraction`, Lego (worklog 144, 4.2): 0.02 in place of 0.25 gives 2.0 to 3.5 times the patches on four parts. Its effect on the image was not separated there.
- For LR3, BMW27 and the Dining Room no test of the partition's constants was found in worklogs 140, 141, 141A and 150.

## 8. Not done

- Maillot et al. 1993, Baum et al. 1991 and Hanrahan et al. 1991 have not been read in full.
- Citation lists are those of OpenAlex and are not complete.
- Recent neural global illumination was looked at in single papers only (TransGI and Su et al. attach features to vertices, RenderFormer uses triangles as tokens); whether a patch-based one with an ablation of its partition exists is not known.
