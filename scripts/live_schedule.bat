@echo off
chcp 65001 >nul
goto :run

:run
setlocal EnableExtensions DisableDelayedExpansion
if /I "%~1"=="--help" goto :help
if /I "%~1"=="-h" goto :help
set "SCHED_SCRIPT=%~dp0scripts\live_schedule.ps1"
if not exist "%SCHED_SCRIPT%" set "SCHED_SCRIPT=%~dp0live_schedule.ps1"
if not exist "%SCHED_SCRIPT%" (
  echo [error] live_schedule.ps1 not found. 1>&2
  exit /b 2
)
if "%~1"=="" goto :interactive
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCHED_SCRIPT%" %*
exit /b %ERRORLEVEL%

:interactive
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%SCHED_SCRIPT%" enable
set "RC=%ERRORLEVEL%"
echo.
if not "%RC%"=="0" echo [error] schedule setup failed with code %RC%. 1>&2
echo Press any key to close...
pause >nul
exit /b %RC%

:help
echo Usage: live_schedule.bat [enable [-Port 8080] ^| status ^| disable]
echo Default local schedule: 07:00 start, 13:00 graceful restart, 22:00 stop.
echo Edit schedule.json in the package folder to change times, then re-run enable.
exit /b 0
