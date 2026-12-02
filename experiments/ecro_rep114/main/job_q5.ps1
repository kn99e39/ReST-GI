# WL114: run the remaining R3C realizations one at a time after queue q1 (memory: one R3C beside the reference job)
while (-not (Test-Path C:\Projects\rep114\logs\train_q1.status)) { Start-Sleep -Seconds 60 }
cmd.exe /c "C:\Projects\rep114\job_train.cmd q5 R3C 1 R3C 2 R3C 4 R3C 5"
