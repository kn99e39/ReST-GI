
param(
    [Parameter(Mandatory)][string]$Primary,
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Package
)
$ErrorActionPreference = 'Stop'
$Primary=(Resolve-Path -LiteralPath $Primary).Path
$watcher=[System.IO.FileSystemWatcher]::new($Primary,'.done-review')
try {
    $watcher.EnableRaisingEvents=$true
    while (-not (Test-Path -LiteralPath (Join-Path $Primary '.done-review'))) {
        $null=$watcher.WaitForChanged([System.IO.WatcherChangeTypes]::Created,60000)
    }
} finally {
    $watcher.Dispose()
}

$extra=Join-Path $Primary 'optimization_sensitivity'
$ref=Join-Path $Primary 'precision'
foreach ($case in 'E2_T0','E2_T1') {
    if (Test-Path -LiteralPath (Join-Path $ref "glossy/$case.json")) {
        continue
    }
    & $Python -u (Join-Path $PSScriptRoot 'glossy125.py') $ref $case --fit-diagnostic
    if ($LASTEXITCODE -ne 0) { throw "WL125 sharp fit diagnostic failed for $case." }
}
& $Python -u (Join-Path $PSScriptRoot 'learn125.py') $extra train --data-root $Primary --seed 2 --cases 32 --validation 8 --min 6144 --max 8192 --block 16 --interval 512
if ($LASTEXITCODE -ne 0) { throw 'WL125 additional CAR2 training failed.' }
& $Python -u (Join-Path $PSScriptRoot 'render125.py') $extra render --seed 2 --res 512 --spp 4096 --tags F4_W0 N5_W0 N8_W0
if ($LASTEXITCODE -ne 0) { throw 'WL125 additional CAR2 render failed.' }
& $Python -u (Join-Path $PSScriptRoot 'render125.py') $extra quality --quality-seeds 2 --tags F4_W0 N5_W0 N8_W0
if ($LASTEXITCODE -ne 0) { throw 'WL125 additional CAR2 evaluation failed.' }
& $Python -u (Join-Path $PSScriptRoot 'review125.py') $Primary $Package
if ($LASTEXITCODE -ne 0) { throw 'WL125 combined reviewer export failed.' }
New-Item -Path (Join-Path $Primary '.done-combined-review') -ItemType File -Force | Out-Null
