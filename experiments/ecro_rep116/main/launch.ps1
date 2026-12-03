# WL116: start a .cmd detached from the ssh session (WMI/CIM process creation; survives disconnect). Copy of bench111\launch.ps1.
param([Parameter(Mandatory=$true)][string]$Cmd, [string]$Dir = 'C:\Projects\rep116')
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = "cmd.exe /c `"$Cmd`""; CurrentDirectory = $Dir}
Write-Output ("pid=" + $r.ProcessId + " rc=" + $r.ReturnValue)
