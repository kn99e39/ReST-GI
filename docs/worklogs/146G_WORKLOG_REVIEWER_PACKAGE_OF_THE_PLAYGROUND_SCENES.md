# WL146G — Reviewer package of WL146A to WL146F on the Playground scenes

Append-only record. No experiment of its own: the package that shows the images of WL146A to WL146F together.

**Split from WL145 (owner decision, 2026-12-25).** This file holds the addendum to section 22 of the former WL145
record. Its evaluation folder is `evaluation/146G/` (before the split `evaluation/145/playground_scenes/`); that path
is updated in the text, nothing else in it is changed. Section numbers are those of that record: 0 to 10 in WL145, 11
and 12 in WL145A, 13 in WL145B, 14 to 16 in WL146, 17 in WL146A, 18 in WL146B, 19 in WL146C, 20 in WL146D, 21 in
WL146E, 22 in WL146F, the addendum to 22 in WL146G, 23 to 30 in WL147. The table of the split, and what kept its old
name: [WL145](145_WORKLOG_GLOBAL_FACTOR_REUSE_GENERATOR_AND_RELATION_REDESIGN.md).

**Addendum to section 22 (reviewer package, 2026-12-25).** `evaluation/146G/`: `index.html`,
`index.pdf` (30 pages, one figure a page; every page was rendered and looked at), `summary.json`, `manifest.json`.
The page shows the figures of the six section folders of sections 17 to 22 in place and takes its numbers from
their `numbers.json`; built by `experiments/coflo145/report145_playground_scenes.py`.

**Built again (2026-12-25, after the split).** The page reads the figures and numbers of `evaluation/146A/` to
`evaluation/146F/` in place, so it was built again with the new folders and record numbers
(`report145_playground_scenes.py --evaluation evaluation --out evaluation/146G`). Figures and numbers are the same. New
in the text: the record numbers, the line that the commits are pushed, and the note that the reference of `cushion` is
about 0.6 % too bright ([WL146D](146D_WORKLOG_LINK_COUPLING_ON_MESH_SURFACES.md), addendum).

**Built a third time (2026-12-25).** The note on the reference of `cushion` was wrong: the reference of the whole image is
right, and only the one of its direct light was 0.56 % too bright ([WL146D](146D_WORKLOG_LINK_COUPLING_ON_MESH_SURFACES.md),
addendum 2). The page now says so and names the table it touches. Nothing else on the page is changed.
