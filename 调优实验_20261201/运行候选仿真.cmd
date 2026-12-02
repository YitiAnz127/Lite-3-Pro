@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "WALK_PY=%~dp0..\..\..\.runtime\mini2_walk\Scripts\python.exe"
if not exist "%WALK_PY%" set "WALK_PY=python"
if "%~1"=="" goto example
"%WALK_PY%" -X utf8 -m lite3_terrain.demo %*
goto done
:example
"%WALK_PY%" -X utf8 -m lite3_terrain.demo --stress --case threshold --seed 751001
:done
set "CODE=%ERRORLEVEL%"
popd
if not "%CODE%"=="0" pause
exit /b %CODE%
