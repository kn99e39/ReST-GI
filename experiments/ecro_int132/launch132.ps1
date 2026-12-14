# WL132: start chain132.sh detached from the Claude session (CIM process creation; survives the session / terminal).
param([string]$Script = 'C:\Projects\ReST-GI\experiments\ecro_int132\chain132.sh')
$bash = 'C:\Program Files\Git\bin\bash.exe'
$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{CommandLine = "`"$bash`" `"$Script`""; CurrentDirectory = 'C:\Projects\ReST-GI'}
Write-Output ("pid=" + $r.ProcessId + " rc=" + $r.ReturnValue)
