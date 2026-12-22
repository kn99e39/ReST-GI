# WL139C full run on the local RTX 5080 (detached; survives the launching session). sss:0, halves 0 then 1.
$ErrorActionPreference = "Continue"
$R = "C:\Projects\ReST-GI"
$O = "$R\results\coflo139c\main"
New-Item -ItemType Directory -Force $O | Out-Null
$env:PYTHONUTF8 = "1"
$env:MEMLOG = "1"
"start $(Get-Date -Format HH:mm:ss)" | Out-File -Encoding ascii "$O\run.status"
foreach ($h in 0, 1) {
  "half $h $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding ascii "$O\run.status"
  & "$R\external\8dna26\.venv-cu128\Scripts\python.exe" -u "$R\experiments\coflo139c\attrib139c.py" run $O view=sss:0 halves=$h launches=128 packets=1048576 p_launches=2048 p_packets=1048576 *>> "$O\run_h$h.log"
  if ($LASTEXITCODE -ne 0) { "fail half $h $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding ascii "$O\run.status"; exit 1 }
}
"exit 0 $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding ascii "$O\run.status"
