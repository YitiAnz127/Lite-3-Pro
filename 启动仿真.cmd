@echo off
setlocal
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
set "WALK_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%WALK_PY%" set "WALK_PY=python"
if not "%~1"=="" goto args
echo 选择场景（回车默认人行道）
echo 1 人行道  2 室内家具  3 门槛  4 缓坡  5 上行路缘  6 行人横穿  7 临边停车  8 逆光失深
set "CASE=sidewalk"
set "CHOICE="
set /p "CHOICE=请输入 1 到 8: "
if "%CHOICE%"=="2" set "CASE=indoor"
if "%CHOICE%"=="3" set "CASE=threshold"
if "%CHOICE%"=="4" set "CASE=ramp"
if "%CHOICE%"=="5" set "CASE=curb"
if "%CHOICE%"=="6" set "CASE=pedestrian"
if "%CHOICE%"=="7" set "CASE=edge"
if "%CHOICE%"=="8" set "CASE=depth_loss"
"%WALK_PY%" -X utf8 -m lite3_terrain.demo --case %CASE%
goto done
:args
"%WALK_PY%" -X utf8 -m lite3_terrain.demo %*
:done
set "CODE=%ERRORLEVEL%"
popd
if not "%CODE%"=="0" pause
exit /b %CODE%

