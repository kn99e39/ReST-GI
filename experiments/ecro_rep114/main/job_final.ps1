# WL114 final evidence chain (no GPU library loaded while waiting): after the last training queue (q5) and the reference job
# finish -> physical-reference identity refresh -> CAR1 quality evaluation (3 shards in parallel) -> CAR2 transfer evaluation
# -> exclusive timing (no other WL114 process) -> analysis.
$L = 'C:\Projects\rep114\logs'
while (-not ((Test-Path "$L\train_q5.status") -and (Test-Path "$L\refs.status"))) { Start-Sleep -Seconds 60 }
cmd.exe /c "C:\Projects\rep114\py114.cmd $L\phys_final.log phys_r114.py"
$p = @()
foreach ($i in 0,1,2) {
  $p += Start-Process -FilePath cmd.exe -ArgumentList "/c C:\Projects\rep114\py114.cmd $L\eval_car1_s$i.log eval_r114.py --car CAR1 --shard $i 3" -PassThru -WindowStyle Hidden
}
$p | Wait-Process
cmd.exe /c "C:\Projects\rep114\py114.cmd $L\eval_car2.log eval_r114.py --car CAR2"
Set-Content "$L\eval.status" DONE
cmd.exe /c "C:\Projects\rep114\py114.cmd $L\timing.log timing_r114.py"
cmd.exe /c "C:\Projects\rep114\py114.cmd $L\analyze.log analyze_r114.py"
Set-Content "$L\final.status" DONE
