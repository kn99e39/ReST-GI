# Runs a program and records its OutputDebugString messages (DBWIN protocol, local session) to a file.
# Only the started process's messages are written (other processes' debug output is dropped).
# NRC SDK samples log only through OutputDebugString. No admin needed for the Local\ namespace.
# Usage: powershell -File nrc_capture_debug_output.ps1 -Exe <path> -ArgLine "<args>" -Seconds 30 -Out <log>
param([string]$Exe, [string]$ArgLine = "", [int]$Seconds = 30, [string]$Out)
Add-Type -TypeDefinition @"
using System; using System.IO; using System.Text; using System.Threading; using System.IO.MemoryMappedFiles;
public static class DbWin {
  public static volatile bool Stop; public static volatile int Pid; static Thread T;
  static System.Collections.Generic.List<Tuple<int,string>> Buf = new System.Collections.Generic.List<Tuple<int,string>>(); static string OutPath;
  public static void Start(string o){ OutPath = o; T = new Thread(() => Run(o, 0)); T.IsBackground = true; T.Start(); }
  public static void Join(){ Stop = true; T.Join(); using (var w = new StreamWriter(OutPath, false, Encoding.UTF8)) foreach (var m in Buf) if (m.Item1 == Pid) w.Write(m.Item2); }
  public static void Run(string outPath, int pid) {
    var ready = new EventWaitHandle(false, EventResetMode.AutoReset, "DBWIN_BUFFER_READY");
    var data  = new EventWaitHandle(false, EventResetMode.AutoReset, "DBWIN_DATA_READY");
    using (var mmf = MemoryMappedFile.CreateOrOpen("DBWIN_BUFFER", 4096))
    using (var view = mmf.CreateViewAccessor(0, 4096)) {
      ready.Set();
      while (!Stop) {
        if (data.WaitOne(200)) {
          int p = view.ReadInt32(0); var b = new byte[4092]; view.ReadArray(4, b, 0, 4092);
          int n = Array.IndexOf(b, (byte)0); if (n < 0) n = 4092;
          Buf.Add(Tuple.Create(p, Encoding.UTF8.GetString(b, 0, n)));
          ready.Set();
        }
      }
    }
  }
}
"@
[DbWin]::Start($Out)
Start-Sleep -Milliseconds 300
Set-Location (Split-Path $Exe)
$p = Start-Process -FilePath $Exe -ArgumentList $ArgLine -PassThru
[DbWin]::Pid = $p.Id
$p.WaitForExit($Seconds * 1000) | Out-Null
if (-not $p.HasExited) { "alive after $Seconds s"; Stop-Process -Id $p.Id -Force } else { "exited $($p.ExitCode)" }
Start-Sleep -Milliseconds 500; [DbWin]::Join()
