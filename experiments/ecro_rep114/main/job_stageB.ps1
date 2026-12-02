# WL114: start Stage B once the 11 development references (CAR1) and their aux records exist (no GPU library loaded while waiting)
$d = 'C:\Projects\rep114\repo\results\ecro_rep114\refs'
$tags = 'F1_W0','F1_W1','F1_W2','F2_W0','F2_W1','F2_W2','F3_W0','F3_W1','F3_W2','SEQ_C_independent_1_W0','SEQ_C_independent_3_W2'
while ($true) {
  $ok = $true
  foreach ($t in $tags) { if (-not (Test-Path "$d\CAR1\$t.npz") -or -not (Test-Path "$d\aux_$t.npz")) { $ok = $false } }
  if ($ok) { break }
  Start-Sleep -Seconds 60
}
cmd.exe /c "C:\Projects\rep114\py114.cmd C:\Projects\rep114\logs\phys.log phys_r114.py"
cmd.exe /c "C:\Projects\rep114\py114.cmd C:\Projects\rep114\logs\stageB.log stageB_r114.py"
Set-Content C:\Projects\rep114\logs\stageB.status DONE
