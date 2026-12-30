@echo off
chcp 65001 >nul
goto :run

:run
setlocal EnableExtensions DisableDelayedExpansion
if /I "%~1"=="--help" goto :help
if /I "%~1"=="-h" goto :help
if "%~1"=="" goto :gui
goto :cli

:gui
set "UI_SCRIPT=%~dp0scripts\update_ui.ps1"
if not exist "%UI_SCRIPT%" set "UI_SCRIPT=%~dp0update_ui.ps1"
if exist "%UI_SCRIPT%" (
  start "" /b powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File "%UI_SCRIPT%"
  exit /b 0
)

:cli
set "UPD_SCRIPT=%~dp0scripts\update_light.ps1"
if not exist "%UPD_SCRIPT%" set "UPD_SCRIPT=%~dp0update_light.ps1"
if not exist "%UPD_SCRIPT%" (
  echo [error] update_light.ps1 not found. 1>&2
  exit /b 2
)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%UPD_SCRIPT%" %*
set "RC=%ERRORLEVEL%"
if defined SWIM_NO_PAUSE exit /b %RC%
echo.
if not "%RC%"=="0" echo [error] update exited with code %RC%. 1>&2
echo Press any key to close...
pause >nul
exit /b %RC%

:help
echo Usage: update_online.bat [-CheckOnly] [-LocalZip PATH] [-Port 8080]
echo Double-click (no arguments) to open the isolated browser update window.
echo Pass -CheckOnly or -LocalZip to run in console mode.
exit /b 0
