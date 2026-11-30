"""WL113 (Denoise_Reconstructor) Stage A: upstream integration manifest (read-only; git and recorded hashes only).

Usage: python upstream113.py [out.json]   (default: experiments/ecro_rep113/upstream/manifest113.json)

The synchronization is a path-level source import from ecro_lr3_adapter at UPSTREAM (no merge, no branch operation,
Main untouched). This script re-derives the file list and blob hashes from git, checks that the imported tree equals
the upstream tree and that the shared modules this branch already had are identical, and records the checkpoint
authentication done in Stage A (recorded training manifests on the Main host vs sha256 of the LabServer69 copies).
"""
import json, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UPSTREAM = '57251d1a495888f51beb3d19c49cb16b0296a8ac'      # ecro_lr3_adapter tip at Stage A (WL114C close-out)
DENOISE_BASE = 'a3a34bfe'                                   # Denoise_Reconstructor before the import (WL112 final report)
MERGE_BASE = 'c0daf390aeba0e96e5894fcaed29f624ce584bba'
IMPORTED = ['experiments/ecro_sss112', 'experiments/ecro_sss113', 'experiments/ecro_fd114', 'experiments/ecro_sr115',
            'experiments/ecro_lr3_114a', 'experiments/ecro_lr3_114c']
SHARED_UNCHANGED = ['experiments/ecro86', 'experiments/ecro_material100', 'experiments/ecro_lr3_102']
EXCLUDED = {
    'experiments/ecro_sa116': 'WL116 / WL116A: physical spatio-angular oracle only (J16_8 / CARA8); the CAM learned form was '
                              'never trained. An oracle table is not a deployable learned checkpoint.',
    'experiments/ecro_lr3_114b': 'WL114B: LR3 collapse diagnostic only; imported by nothing.',
    'experiments/ecro_diel_xdt': 'XDT: dielectric decomposition diagnostic and physical oracle; no learned candidate '
                                 '(Stages C / D NOT_RUN by owner instruction).',
    'WL113 (ecro_lr3_adapter) ECRO-L4 CAND': 'depth-6 target (truncation fails full depth); float16 authentication '
                                              'failed in WL114; superseded by the full-depth arms.',
    'docs/ and evaluation/ of ecro_lr3_adapter': 'Main living documents and evidence are not imported (brief: do not '
                                                 'alter Main living docs; branch-local identities preserved).',
}
# Stage A authentication: recorded = checkpoint_sha256 in the training.json on the Main host
# (C:/Projects/ReST-GI/results/..., checkout at UPSTREAM) or in ecro_lr3_adapter evaluation/114C/manifest.json;
# copy = sha256sum on LabServer69 (2026-11-30). All equal.
CHECKPOINTS = {
    'CAR1': dict(role='primary imported candidate (WL115 learned ECRO-CAR, seed 11330001)',
                 recorded_in='Main:results/ecro_sr115/primary/stageC/CAR1/training.json',
                 copy='LabServer69:~/rest_sa116a/repo/results/ecro_sr115/primary/stageC/CAR1/model.pt',
                 sha256='816f5c5da073d2e77f3f5b155a85a7a4b016b6bf17bbb90d32688fde53005b5b', torch='2.8.0+cu128', steps=24000),
    'CAR2': dict(role='seed replicate of CAR1 (seed 11330002)',
                 recorded_in='Main:results/ecro_sr115/primary/stageC/CAR2/training.json',
                 copy='LabServer69:~/rest_sa116a/repo/results/ecro_sr115/primary/stageC/CAR2/model.pt',
                 sha256='9f5d35dae608c260e3c0789efd90688c48a700b46ab2e011666dd43a8f967f56', torch='2.8.0+cu128', steps=24000),
    'B1': dict(role='WL114 dense 4x4 full-depth (matched control of CAR1)',
               recorded_in='Main:results/ecro_fd114/primary/stageC/B1/training.json',
               copy='LabServer69:~/rest_sa116a/repo/results/ecro_fd114/primary/stageC/B1/model.pt',
               sha256='82d6ea8d46fd5734b8d943b43976a24871bd945e23fb0681ce2fa50887ce12b6', torch='2.8.0+cu128', steps=24000),
    'B2': dict(role='WL114 dense 4x4 full-depth (matched control of CAR2)',
               recorded_in='Main:results/ecro_fd114/primary/stageC/B2/training.json',
               copy='LabServer69:~/rest_sa116a/repo/results/ecro_fd114/primary/stageC/B2/model.pt',
               sha256='b0c0ca3149be5e35ee62a72159e4fec8496610db4f14e0a4902b6ad80a0d8eae', torch='2.8.0+cu128', steps=24000),
    'VDEN_F_10202': dict(role='LR3 full-depth (WL114C), practical-scene validation only',
                         recorded_in='ecro_lr3_adapter:evaluation/114C/manifest.json',
                         copy='LabServer69:~/rest_wl114c/results/VDEN/F_10202/model.pt',
                         sha256='3efd1573908151f3704d7775ef662c5714468fb0a40f046e958296e493d758a4'),
    'VDEN_F_10203': dict(role='LR3 full-depth (WL114C); the frozen D2 eligibility miss is in this run',
                         recorded_in='ecro_lr3_adapter:evaluation/114C/manifest.json',
                         copy='LabServer69:~/rest_wl114c/results/VDEN/F_10203/model.pt',
                         sha256='cb785924acb264a779248cf398521b12c532835ee900701457ce36c7b7ca86ed'),
    'VDEN_F_10208': dict(role='LR3 full-depth (WL114C), practical-scene validation only',
                         recorded_in='ecro_lr3_adapter:evaluation/114C/manifest.json',
                         copy='LabServer69:~/rest_wl114c/results/VDEN/F_10208/model.pt',
                         sha256='aaad4ba6cae59b586f1c7b9b0460ed10dc3d3c34d773c5e04aac60b80bc7439f'),
}
HISTORICAL = dict(
    renderer='WL111 frozen ECRO stack (engine_r111 / rt101, Dr.Jit 1.3.1 container on LabServer70)',
    table_sha256_prefix='d7e40954', generator='model86 (WL100 checkpoint 2d9cb580...)',
    high='events 2..5 at the camera-event-2 vertex (depth-truncated), coarse 1,270 patches x 64 bins',
    semantics='native N (WL100 / WL101)', status='historical Denoising Track baseline; preserved and executable')


def git(*a):
    return subprocess.run(['git', '-C', str(REPO), *a], check=True, capture_output=True, text=True).stdout


def tree(rev, paths):
    out = {}
    for line in git('ls-tree', '-r', rev, '--', *paths).splitlines():
        meta, path = line.split('\t', 1)
        out[path] = meta.split()[2]
    return out


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / 'upstream' / 'manifest113.json'
    index = git('write-tree').strip()                        # the index (== HEAD after the sync commit)
    up, here = tree(UPSTREAM, IMPORTED), tree(index, IMPORTED)
    shared_up, shared_here = tree(UPSTREAM, SHARED_UNCHANGED), tree(index, SHARED_UNCHANGED)
    m = dict(
        batch='WL113 (Denoise_Reconstructor)', stage='A', method='path-level source import (git checkout UPSTREAM -- paths); '
        'no merge, cherry-pick or branch operation; ecro_lr3_adapter not modified',
        denoise_base_commit=DENOISE_BASE, upstream_branch='ecro_lr3_adapter', upstream_commit=UPSTREAM,
        merge_base=MERGE_BASE, upstream_last_commit_per_dir={d: git('log', '-1', '--format=%H', UPSTREAM, '--', d).strip()
                                                             for d in IMPORTED},
        imported_files=len(up), imported_blobs=up,
        imported_equals_upstream=here == up,
        shared_modules_identical=shared_up == shared_here, shared_modules=SHARED_UNCHANGED,
        excluded=EXCLUDED, checkpoints=CHECKPOINTS, historical_baseline=HISTORICAL,
        runtime=dict(sss='Mitsuba 3.5.1 / Dr.Jit 0.4.6 (external/8dna26 venv); torch 2.8.0+cu128 at training',
                     lr3='Mitsuba 3.6.4 / Dr.Jit 1.0.5 (pt114a port of pt102 / pt86); torch 2.3.1 at training'),
        data_dependencies=['results/ecro_material100/configs.json', 'results/ecro_fd114/primary (WL114_ROOT)',
                           'results/ecro_sr115/primary/stageC/{CAR1,CAR2}', 'results/ecro_fd114/primary/stageC/{B1,B2}'],
        rollback='git revert <sync commit> (removes exactly the imported directories); historical WL111 / WL112 '
                 'paths never import them',
        reproduce=f'git checkout {UPSTREAM} -- ' + ' '.join(IMPORTED),
        status_note='Every imported candidate is experimental and NOT adopted on ecro_lr3_adapter (Mandatory SSS Gate '
                    'NOT_RESOLVED; WL114 H1 and WL115 H2 INCONCLUSIVE; WL114C recipe NOT ELIGIBLE). The import makes them '
                    'executable here; it does not adopt them.')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1, sort_keys=False) + '\n')
    print(out, len(up), 'files; equal to upstream:', m['imported_equals_upstream'], '; shared identical:',
          m['shared_modules_identical'])


if __name__ == '__main__':
    main()
