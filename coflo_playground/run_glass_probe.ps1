# operators, then a 64-step probe (memory and step time before the full run)
$f = 'C:\Projects\ReST-GI\coflo_playground\run_glass_local.ps1'
& powershell -NoProfile -ExecutionPolicy Bypass -File $f operators
& powershell -NoProfile -ExecutionPolicy Bypass -File $f probe 64
