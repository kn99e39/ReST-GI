# Detached launcher for coflo_playground/train_glass.py on the local GPU.
# Usage: powershell -File coflo_playground/run_glass_local.ps1 <step> [args]   (step: operators | probe N | supervise)
$ErrorActionPreference = 'Continue'
$root = 'C:\Projects\ReST-GI'
$out = Join-Path $root 'results\coflo_playground\glass'
New-Item -ItemType Directory -Force $out | Out-Null
$py = Join-Path $root 'external\8dna26\.venv-cu128\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$tag = ($args -join '_')
$status = Join-Path $out 'run.status'
Add-Content $status "start $tag $(Get-Date -Format 'MM-dd HH:mm:ss')"
& $py -u -B (Join-Path $root 'coflo_playground\train_glass.py') @args *> (Join-Path $out "run_$tag.log")
Add-Content $status "exit $tag $LASTEXITCODE $(Get-Date -Format 'MM-dd HH:mm:ss')"
