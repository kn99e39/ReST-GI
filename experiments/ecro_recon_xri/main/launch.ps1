# XRI: start a .cmd detached from the ssh session (CIM process creation; survives disconnect). Same as WL117's launch.ps1.
param([Parameter(Mandatory=$true)][string]$Cmd, [string]$Dir = 'C:\Projects\recon_xri')
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = "cmd.exe /c `"$Cmd`""; CurrentDirectory = $Dir}
Write-Output ("pid=" + $r.ProcessId + " rc=" + $r.ReturnValue)
