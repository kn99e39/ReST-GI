@echo off
rem Fetch dependencies for the third-party ReSTIR PT Enhanced Falcor 8 tree (github.com/EvanLuo42/ReSTIR-PT-Enhanced).
rem Isolation: packman's package cache goes to a project-specific folder instead of the shared default C:\packman-repo,
rem so other Falcor checkouts on this PC are not touched. Everything else stays inside the checkout; no system setting changes.
setlocal
rem The agent shell sets NoDefaultCurrentDirectoryInExePath=1; upstream scripts call siblings by relative name.
set NoDefaultCurrentDirectoryInExePath=
set "PM_PACKAGES_ROOT=C:\Users\dna10\xb_tools\packman-repo-ptenh"
if not exist "%PM_PACKAGES_ROOT%" mkdir "%PM_PACKAGES_ROOT%"
cd /d C:\Projects\ReSTIR_PT_Enhanced_EvanLuo42
call "C:\Projects\ReSTIR_PT_Enhanced_EvanLuo42\setup.bat"
exit /b %errorlevel%
