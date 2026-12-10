
param(
    [Parameter(Mandatory)][string]$Primary,
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$Package
)

$ErrorActionPreference = 'Stop'
$Primary = (Resolve-Path -LiteralPath $Primary).Path
$stages = Join-Path $Primary 'stages.jsonl'
$watcher = [System.IO.FileSystemWatcher]::new($Primary, 'stages.jsonl')
try {
    $watcher.EnableRaisingEvents = $true
    while (-not (Test-Path -LiteralPath (Join-Path $Primary '.done-image-quality'))) {
        if (Test-Path -LiteralPath $stages) {
            $recent = Get-Content -LiteralPath $stages -Tail 1
            if ($recent -and ($recent | ConvertFrom-Json).status -eq 'failed') {
                throw "Primary runner failed. See $stages."
            }
        }
        $null = $watcher.WaitForChanged([System.IO.WatcherChangeTypes]::Changed, 60000)
    }
} finally {
    $watcher.Dispose()
}

$precision = Join-Path $Primary 'precision'
foreach ($fixture in 'S','LZ') {
    $done = Join-Path $precision "optical/$fixture.json"
    if (Test-Path -LiteralPath $done) {
        continue
    }
    & $Python -u (Join-Path $PSScriptRoot 'optics125.py') $precision $fixture --res 384 --reference 8388608 --source 524288 --object 2048 --room 384
    if ($LASTEXITCODE -ne 0) { throw "WL125 precision diagnostic failed for $fixture." }
}
& $Python -u (Join-Path $PSScriptRoot 'review125.py') $Primary $Package
if ($LASTEXITCODE -ne 0) { throw 'WL125 reviewer export failed.' }
New-Item -Path (Join-Path $Primary '.done-review') -ItemType File -Force | Out-Null
