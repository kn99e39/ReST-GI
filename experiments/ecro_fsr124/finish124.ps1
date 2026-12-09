
param(
    [Parameter(Mandatory)][string]$Primary,
    [Parameter(Mandatory)][string]$Python,
    [Parameter(Mandatory)][string]$StageA,
    [Parameter(Mandatory)][string]$Package
)

$ErrorActionPreference = 'Stop'
$Primary = (Resolve-Path -LiteralPath $Primary).Path
$completion = Join-Path $Primary '.done-quality'
$stages = Join-Path $Primary 'stages.jsonl'
$watcher = [System.IO.FileSystemWatcher]::new($Primary, 'stages.jsonl')

try {
    $watcher.EnableRaisingEvents = $true
    while (-not (Test-Path -LiteralPath $completion)) {
        if (Test-Path -LiteralPath $stages) {
            $line = Get-Content -LiteralPath $stages -Tail 1
            if ($line -and ($line | ConvertFrom-Json).status -eq 'failed') {
                throw "The primary runner stopped. See $stages."
            }
        }
        $null = $watcher.WaitForChanged([System.IO.WatcherChangeTypes]::Changed, 60000)
    }
} finally {
    $watcher.Dispose()
}

& $Python -u (Join-Path $PSScriptRoot 'audit124.py') $Primary
if ($LASTEXITCODE -ne 0) { throw "The same-coordinate audit failed with exit code $LASTEXITCODE." }
& $Python -u (Join-Path $PSScriptRoot 'review124.py') $Primary $StageA $Package
if ($LASTEXITCODE -ne 0) { throw "The review package failed with exit code $LASTEXITCODE." }
New-Item -Path (Join-Path $Primary '.done-review') -ItemType File -Force | Out-Null
