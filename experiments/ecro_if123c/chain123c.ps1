param(
    [Parameter(Mandatory=$true)][string]$Root,
    [Parameter(Mandatory=$true)][string]$Freeze
)
$ErrorActionPreference = 'Stop'
$dir = $PSScriptRoot
$python = 'C:\Projects\ReST-GI\external\8dna26\.venv-cu128\Scripts\python.exe'
New-Item -ItemType Directory -Path $Root -Force | Out-Null
$Root = (Resolve-Path -LiteralPath $Root).Path
$state = Join-Path $Root 'chain.status'
$lock = Join-Path $Root 'chain.lock'
$held = [IO.File]::Open($lock, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
$env:RT117_REP_STACK = 'orig'
$env:PYTHONUTF8 = '1'
$env:WL115_DEV = '0'
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
function Note([string]$Label) {
    Add-Content -Encoding utf8 -LiteralPath $state -Value "$(Get-Date -Format s) $Label"
}
function Run-Unit([string]$Name,[string]$Script,[string[]]$Parts) {
    Note "BEGIN $Name"
    & $python -u (Join-Path $dir $Script) @Parts *> (Join-Path $Root "$Name.log")
    if ($LASTEXITCODE -ne 0) { throw "$Name failed, exit $LASTEXITCODE" }
    Note "END $Name"
}
$gpu = $null
try {
    Note "START freeze=$Freeze pid=$PID"
    $gpu = Start-Process -FilePath 'nvidia-smi.exe' -ArgumentList @('--query-gpu=timestamp,utilization.gpu,memory.used,power.draw','--format=csv','-l','3','-f',(Join-Path $Root 'gpu.csv')) -WindowStyle Hidden -PassThru
    Run-Unit 'protocol' 'freeze123c.py' @('check')
    $plan = Get-Content -Raw -LiteralPath (Join-Path $dir 'protocol123c.json') | ConvertFrom-Json
    foreach($job in $plan.jobs) {
        $scene,$ck=$job
        Run-Unit "$($scene)_$ck" 'run123c.py' @($Root,$scene,$ck,'--draws',[string]$plan.sss_samples_per_half)
    }
    Run-Unit 'stageBC' 'gates123c.py' @($Root)
    foreach($job in $plan.jobs) {
        $scene,$ck=$job
        Run-Unit "camera_$($scene)_$ck" 'camera123c.py' @($Root,$scene,$ck)
    }
    Run-Unit 'rigid_metadata' 'rigid123c.py' @($Root)
    Run-Unit 'close_summary' 'gates123c.py' @($Root)
    Note 'DONE'
} catch {
    Note "FAILED $_"
    throw
} finally {
    if($null -ne $gpu -and -not $gpu.HasExited){$gpu.Kill()}
    $held.Dispose()
    Remove-Item -LiteralPath $lock
}
