@echo off
rem Builds Tizbas.exe into this folder. Needs Blood (https://github.com/anomalyco/blood).
setlocal
cd /d "%~dp0"
if not exist build mkdir build
blood build --release -o build\compiled.exe
if errorlevel 1 goto failed

rem Puts in the icon, the version and what the microphone filter has learned.
for /f "tokens=2 delims=: " %%v in ('findstr /b /c:"    version:" package.blood') do set "VERSION=%%~v"
cd tools\finish
blood build --release -o ..\..\build\finish.exe
if errorlevel 1 goto failed
cd ..\..
build\finish.exe build\compiled.exe build\Tizbas.exe %VERSION%
if errorlevel 1 goto failed

copy /y build\Tizbas.exe Tizbas.exe >nul
if errorlevel 1 (
  echo.
  echo Tizbas.exe is in use. Quit it from its icon in the notification area and try again.
  if not defined TIZBAS_NO_PAUSE pause
  exit /b 1
)
echo.
echo Done: %~dp0Tizbas.exe
exit /b 0

:failed
echo.
echo The build has failed.
if not defined TIZBAS_NO_PAUSE pause
exit /b 1
