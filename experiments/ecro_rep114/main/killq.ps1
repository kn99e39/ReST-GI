param([string]$Q)
$p = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'cmd.exe' -and $_.CommandLine -like ('cmd.exe /c "C:\Projects\rep114\job_train.cmd ' + $Q + ' *') }
foreach ($x in $p) { Write-Output ("kill tree " + $x.ProcessId + " " + $x.CommandLine); taskkill /T /F /PID $x.ProcessId | Out-Null }
