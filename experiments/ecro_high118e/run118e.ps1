param(
    [string]$BmwPython = 'C:\Users\dna10\AppData\Local\Programs\Python\Python311\python.exe',
    [string]$Lr3Python = 'C:\Projects\TransGI_Reproduction\.venv\Scripts\python.exe',
    [string]$Lr3Xml = 'C:\Projects\bench111\lr3\tgdata\scenes\living-room-3\scene_transgi.xml',
    [string]$Lr3Cameras = 'C:\Projects\rep117\repo\experiments\ecro_rep115\views\lr3_115.json',
    [ValidateSet('all','camera','construction','query','identity','witness')][string]$Phase = 'all',
    [ValidateSet('both','bmw','lr3')][string]$Scene = 'both',
    [int]$Spp = 128,
    [int]$AfterPid = 0
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location -LiteralPath $root
$out = Join-Path $root 'results/ecro_high118e'
$log = Join-Path $out 'logs'
New-Item -ItemType Directory -Force -Path $log | Out-Null
$stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfff')
$status = Join-Path $log "$stamp.status.json"
$exe = 'experiments/ecro_high118e/trace118e.py'
$env:PYTHONUNBUFFERED = '1'

function Write-State([string]$state, [string]$job, [int]$child, [int]$exitCode) {
    @{state=$state; job=$job; launcher_pid=$PID; child_pid=$child; exit_code=$exitCode;
      utc=[DateTime]::UtcNow.ToString('o'); commit=(git rev-parse HEAD)} |
        ConvertTo-Json | Set-Content -LiteralPath "$status.tmp" -Encoding utf8
    Move-Item -LiteralPath "$status.tmp" -Destination $status -Force
}

function Run-Trace([string]$name, [string]$runtime, [string[]]$traceArgs) {
    Write-State 'waiting_for_gpu' $name 0 0
    while ([int]((nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1).Trim()) -lt 3072) {
        Start-Sleep -Seconds 10
    }
    $argsList = @('-B', $exe) + $traceArgs
    if ($Phase -ne 'witness') { $argsList += @('--spp', $Spp) }
    $quoted = ($argsList | ForEach-Object { '"' + $_ + '"' }) -join ' '
    $stdout = Join-Path $log "$stamp.$name.out"
    $stderr = Join-Path $log "$stamp.$name.err"
    $child = Start-Process -FilePath $runtime -ArgumentList $quoted -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    Write-State 'running' $name $child.Id 0
    do {
        $gpu = nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits
        "$($child.Id),$gpu" | Add-Content -LiteralPath (Join-Path $log "$stamp.gpu.csv")
        $exited = $child.WaitForExit(5000)
    } until ($exited)
    if ($child.ExitCode -ne 0) {
        Write-State 'failed' $name $child.Id $child.ExitCode
        exit $child.ExitCode
    }
}

if ($AfterPid -gt 0) {
    Write-State 'waiting_for_prior_job' "$Scene/$Phase" $AfterPid 0
    $prior = Get-Process -Id $AfterPid -ErrorAction SilentlyContinue
    if ($null -ne $prior) { $prior.WaitForExit() }
}
if ($Phase -eq 'witness') {
    $exe = 'experiments/ecro_high118e/witness118e.py'
    if ($Scene -ne 'lr3') {
        Run-Trace 'bmw_witness' $BmwPython @('bmw', 'results/ecro_bmw118b/scene_v2/scene_bmw118b.xml',
            'results/ecro_bmw118b/scene_v2/export_bmw118b.json', 'results/ecro_high118e/bmw')
    }
    if ($Scene -ne 'bmw') {
        Run-Trace 'lr3_witness' $Lr3Python @('lr3', $Lr3Xml, $Lr3Cameras, 'results/ecro_high118e/lr3')
    }
    Write-State 'complete' "$Scene/$Phase" 0 0
    exit 0
}
$phases = if ($Phase -eq 'all') { @('camera', 'construction', 'query') } else { @($Phase) }
foreach ($step in $phases) {
    if ($Scene -ne 'lr3') {
        Run-Trace "bmw_$step" $BmwPython @('bmw', 'results/ecro_bmw118b/scene_v2/scene_bmw118b.xml',
            'results/ecro_bmw118b/scene_v2/export_bmw118b.json', 'results/ecro_high118e/bmw', '--phase', $step,
            '--retained-table', 'results/ecro_learn118d/stageA/amd2/bmw_frames/oracle_table.npz')
    }
    if ($Scene -ne 'bmw') {
        Run-Trace "lr3_$step" $Lr3Python @('lr3', $Lr3Xml, $Lr3Cameras, 'results/ecro_high118e/lr3', '--phase', $step)
    }
}
Write-State 'complete' "$Scene/$Phase" 0 0
