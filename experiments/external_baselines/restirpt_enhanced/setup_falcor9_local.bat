@echo off
rem Fetch dependencies for Falcor 9.0, which holds the paper author's ReSTIR PT Enhanced (github.com/NVIDIAGameWorks/Falcor @ 9.0).
rem Isolation: packman's package cache goes to a folder of its own instead of the shared default C:\packman-repo, so other Falcor
rem checkouts on this PC are not touched. Everything else stays inside the checkout; no system setting changes.
setlocal
rem The agent shell sets NoDefaultCurrentDirectoryInExePath=1; upstream scripts call siblings by relative name.
set NoDefaultCurrentDirectoryInExePath=
set "PM_PACKAGES_ROOT=C:\Users\dna10\xb_tools\packman-repo-falcor9"
if not exist "%PM_PACKAGES_ROOT%" mkdir "%PM_PACKAGES_ROOT%"
cd /d C:\Projects\ReSTIR_PT_Enhanced_Falcor9
call "C:\Projects\ReSTIR_PT_Enhanced_Falcor9\setup.bat"
exit /b %errorlevel%
