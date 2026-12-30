@echo off
chcp 65001 >nul
goto :run

:run
setlocal EnableExtensions DisableDelayedExpansion
if /I "%~1"=="--help" goto :help
if /I "%~1"=="-h" goto :help
set "TEST_SCRIPT=%~dp0test_field_local.ps1"
if not exist "%TEST_SCRIPT%" (
  echo [error] test_field_local.ps1 not found. 1>&2
  exit /b 2
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%TEST_SCRIPT%" %*
set "RC=%ERRORLEVEL%"
if defined SWIM_NO_PAUSE exit /b %RC%
echo.
if not "%RC%"=="0" echo [error] local field test exited with code %RC%. 1>&2
echo Press any key to close...
pause >nul
exit /b %RC%

:help
echo Usage: test_field_local.bat [-CamDir DIR] [-Port 8080] [-WithUpload] [-DryRun] [-- extra swim_analyse args]
echo Runs the unpacked dist\swim_analyse package locally against 6-cam 4K raw files.
echo Recordings go to output\_local_field_test\sessions and COS upload is off by default.
exit /b 0
