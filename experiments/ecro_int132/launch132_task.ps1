# WL132: start a bash script detached through the Windows Task Scheduler (runs under the Schedule service, not under
# a WMI provider host or the Claude session). Added after the 2026-12-15 ~01:37 external kill of WMI-launched chains.
param([Parameter(Mandatory=$true)][string]$Script, [Parameter(Mandatory=$true)][string]$Name)
$bash = 'C:\Program Files\Git\bin\bash.exe'
# conhost --headless: no visible console window that could be closed by hand
$action = New-ScheduledTaskAction -Execute 'C:\Windows\System32\conhost.exe' -Argument "--headless `"$bash`" `"$Script`"" -WorkingDirectory 'C:\Projects\ReST-GI'
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Days 7) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -Hidden
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $Name -Action $action -Settings $settings -Principal $principal -Force | Out-Null
Start-ScheduledTask -TaskName $Name
Start-Sleep -Seconds 3
$t = Get-ScheduledTask -TaskName $Name
Write-Output ("task=" + $Name + " state=" + $t.State)
