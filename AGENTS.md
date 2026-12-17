# Working on this repository

**Binding living-document rule (owner decision):** Central documents are not journals, changelogs, or historical records. They must contain only the currently used framework, currently valid contracts, and active requirements or explicitly unresolved current capabilities. Replace or remove superseded content immediately; never append historical batch summaries, obsolete architectures, rejected candidates, past authorisations, or experimental results as a running record. Preserve those exclusively in append-only worklogs and their referenced frozen evidence. Historical existence does not establish current adoption or implementation authority.

## Current architecture authority

Read `docs/Architecture.md`, `docs/RESEARCH_CENTRIC_TOPIC.md`, `docs/RESEARCH_ROADMAP.md` and `docs/BASELINE_ROLES_AND_EVIDENCE_STRATEGY.md` before substantial work. Architecture is the sole canonical transport contract. The current baseline is WL130B-era CoFLO; develop it directly. Do not rebuild around model86, assemble historical candidates, or launch integration work. Historical code may be consulted to solve a concrete current problem, not imported by default. Preserve existing dependencies of the current implementation unless a justified change is approved. Do not infer authorisation from old plans, worklogs, comments or archived instructions.

## Research execution

Owner controls architecture, scope and acceptance. Agents choose implementation details within the approved contract. Preserve fidelity, historical evidence and baseline checkpoints. Freeze primary protocols before confirmatory runs; record amendments append-only. Separate physical controls from learned results. No post hoc threshold relaxation, shape-specific shortcuts, lossy compatibility bottlenecks or automatic successor. Use focused tests and actual scene evidence; report negative results and confounds. External neural rebuild is not path-traced rerender; follow the evidence strategy.

## Worklogs and living documents

Number by scientific independence: regular number for a new hypothesis, suffix for dependent follow-up, amendment for an approved same-run change. Owner decides classification. Never renumber or rewrite historical records. Use `docs/worklogs/<number>_WORKLOG_<description>.md` and matching evaluation folder. Record exact revisions, environment, seeds, protocol, checkpoints, results and limitations. Update living documents when major decisions change; remove superseded content rather than append history. No new numbered experiment solely for documentation housekeeping.

## Evaluation artifact conventions

Human-reviewable intermediate and final artifacts (images, GIFs, videos, and
their evaluation manifest entries) belong under a folder keyed by the session
worklog number: `evaluation/<number>/` at the repository root. For example,
artifacts for `docs/worklogs/17_WORKLOG_*.md` go in `evaluation/17/`.

- **Relocation (user decision, 2026-11-16, WL97A).** The evaluation tree moved
  from `results/evaluation/` to the top-level `evaluation/`, so that reviewer
  artifacts are not mixed with raw results. Folder contents are unchanged.
- Historical worklogs, manifests and frozen experiment scripts still name
  `results/evaluation/<N>/...`. Read every such path as `evaluation/<N>/...`.
  Do not rewrite those historical files.
- New export code writes to `evaluation/<N>/`.
- Files that were untracked under the gitignored `results/` stay untracked
  through the list in `evaluation/.gitignore`.

- Create the matching evaluation folder for every substantive session that
  produces reviewable output, even if earlier numbers have no evaluation
  folder. Number gaps are intentional; never reuse another worklog's folder.
- Keep source experiment outputs in their experiment directories. Copy only
  reviewer-facing artifacts into the matching evaluation folder and record
  their provenance/hash in that folder's manifest.
- Do not move, rename, overwrite, or retrospectively reorganize artifacts in
  a prior numbered evaluation folder unless the user explicitly asks. A new
  worklog/session gets a new numbered folder.

## Running long jobs in local WSL

When the `wsl.exe` client that started a job is killed, the job dies with it.
It gets SIGHUP, and WSL then idles the distro down about 15 s later. That is
what the old "WSL DXG restart" reports were
(`docs/worklogs/16_WORKLOG_WSL_DXG_ROOT_CAUSE_DIAGNOSIS.md`). An agent's
shell-tool timeout is exactly such a kill.

- Never run a WSL render, training, dataset generation or loader job that
  may outlast the tool timeout as a foreground tool call. Treat anything
  over about a minute as at risk.
- Run such a job either as a background task, so the client is not subject
  to the tool timeout, or through
  `experiments/dynamic_transport_failure/scripts/wsl_run_detached.sh`.
  Poll the launcher's `<job>.status` file from short, separate `wsl.exe`
  calls.
- Do not rely on `systemd-run`, a bare `nohup ... &`, or a `setsid` job
  whose launching client is later killed. WSL's idle shutdown kills all of
  them.
- A job that ends without its completion marker is not evidence of a GPU,
  DXG or RNA fault until the launching client is shown to have survived.
  To check, rerun it under
  `experiments/dynamic_transport_failure/scripts/capture_wsl_gpu_pv_failure.ps1`
  and read `termination` in its `summary.json`. Only `job_failed` or
  `killed_without_exit` points at the job or the runtime;
  `client_teardown` means the client was lost again
  (`docs/worklogs/20_WORKLOG_WSL_CAPTURE_CLIENT_TEARDOWN_CLASSIFICATION.md`).
