# Starts a windowed program, waits, saves a PNG of its own window rectangle (not the whole desktop), then stops it.
# Usage: powershell -File capture_window.ps1 -Exe <path> -ArgLine "<args>" -Seconds 40 -Png <out.png>
param([string]$Exe, [string]$ArgLine = "", [int]$Seconds = 40, [string]$Png)
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System; using System.Runtime.InteropServices;
public static class W { [StructLayout(LayoutKind.Sequential)] public struct R { public int L, T, Rt, B; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out R r);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware(); }
"@
[W]::SetProcessDPIAware() | Out-Null
Set-Location (Split-Path $Exe)
$p = Start-Process -FilePath $Exe -ArgumentList $ArgLine -PassThru
Start-Sleep -Seconds $Seconds
if ($p.HasExited) { "exited $($p.ExitCode)"; exit 1 }
$p.Refresh(); $h = $p.MainWindowHandle; [W]::SetForegroundWindow($h) | Out-Null; Start-Sleep -Milliseconds 800
$r = New-Object W+R; [W]::GetWindowRect($h, [ref]$r) | Out-Null
$bmp = New-Object System.Drawing.Bitmap ($r.Rt - $r.L), ($r.B - $r.T); $g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($r.L, $r.T, 0, 0, $bmp.Size); $bmp.Save($Png); $g.Dispose(); $bmp.Dispose()
"alive; saved $Png"; Stop-Process -Id $p.Id -Force
