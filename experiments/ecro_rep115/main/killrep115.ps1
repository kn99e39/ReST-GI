# WL115: stop this batch's job chains (cmd.exe running job_*.cmd / py115.cmd / pyl3.cmd) and their python.exe children.
# Excludes this script's own invocation. Prints what it stops.
$procs = Get-CimInstance Win32_Process | Where-Object {
  $_.CommandLine -and $_.CommandLine -like '*rep115*' -and $_.CommandLine -notlike '*killrep115*' -and
  ($_.Name -eq 'cmd.exe' -or $_.Name -eq 'python.exe')
}
$chain = @($procs | ForEach-Object { $_.ProcessId })
$py = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*_r115.py*' }
$procs = @($procs) + @($py)
foreach ($p in $procs) { Write-Output ("stop " + $p.ProcessId + " " + $p.Name + " " + $p.CommandLine.Substring(0, [Math]::Min(160, $p.CommandLine.Length))) }
foreach ($p in $procs) { Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue }
