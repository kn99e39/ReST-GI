# CoFLO [playground options]: starts the CoFLO playground, reachable from the tailnet.
# CoFLO --scene near          CoFLO --scene near --no-tailnet          CoFLO -h
$root = Split-Path -Parent $PSScriptRoot
$utf8 = $env:PYTHONUTF8
Push-Location $root
try {
    $env:PYTHONUTF8 = 1
    & "$root\external\8dna26\.venv-cu128\Scripts\python.exe" -u -m coflo_playground --tailnet @args
} finally {
    $env:PYTHONUTF8 = $utf8
    Pop-Location
}
exit $LASTEXITCODE
