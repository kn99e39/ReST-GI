# WL101J: run live101j.py inside the logged-on user's interactive desktop session.
#
# Why: a process started from a service / SSH session (session 0, e.g. VS Code Remote-SSH or an agent shell) has no visible
# desktop - its window is drawn on an invisible 1024x768 desktop and screen capture fails with ERROR_ACCESS_DENIED.
# A user-level scheduled task with "Interactive only" logon (/IT) starts the viewer in the console session instead.
# No elevation is needed; the task is deleted after the run. A user sitting at the desktop does not need this script:
#     external\8dna26\.venv-cu128\Scripts\python.exe experiments\ecro_live101j\live101j.py [args]
#
# Usage: pwsh launch_interactive101j.ps1 -Tag NAME -ViewerArgs "--seconds 60 --pace 30" [-TimeoutSec 900]
param(
    [Parameter(Mandatory = $true)][string]$Tag,
    [string]$ViewerArgs = "",
    [int]$TimeoutSec = 900
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path
$py = Join-Path $repo 'external\8dna26\.venv-cu128\Scripts\python.exe'
$app = Join-Path $PSScriptRoot 'live101j.py'
$out = Join-Path $repo 'results\ecro_live101j\runs'
New-Item -ItemType Directory -Force $out | Out-Null
$log = Join-Path $out "$Tag.console.log"
$cmd = Join-Path $out "$Tag.launch.cmd"
# /TR is limited to 261 characters: the full command goes into a .cmd wrapper
Set-Content -Encoding ascii $cmd "@echo off`r`ncd /d `"$repo`"`r`n`"$py`" -u `"$app`" --tag $Tag --out `"$out`" $ViewerArgs > `"$log`" 2>&1`r`n"
$task = "ReST-GI_WL101J_$Tag"
schtasks /Create /TN $task /TR "`"$cmd`"" /SC ONCE /ST 23:59 /IT /F | Out-Null
schtasks /Run /TN $task | Out-Null
$t0 = Get-Date
try {
    while ($true) {
        Start-Sleep 5
        $done = (Test-Path $log) -and (Select-String -Path $log -Pattern '^DONE ' -Quiet)
        $q = schtasks /Query /TN $task /FO CSV /NH | ConvertFrom-Csv -Header Name, Next, Status
        if ($done -or ($q.Status -ne 'Running' -and ((Get-Date) - $t0).TotalSeconds -gt 20)) { break }
        if (((Get-Date) - $t0).TotalSeconds -gt $TimeoutSec) { schtasks /End /TN $task | Out-Null; Write-Output "TIMEOUT"; break }
    }
}
finally {
    Start-Sleep 2
    schtasks /Delete /TN $task /F | Out-Null
}
if (Test-Path $log) { Get-Content $log | Where-Object { $_ -notmatch '^0x0000|jitc_llvm' } | Select-Object -Last 8 }
