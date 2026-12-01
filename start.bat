@echo off
setlocal
pushd "%~dp0"

:menu
cls
echo ========================================================
echo   LinkedIn Co-Founder Outreach Launcher
echo   Folder: %CD%
echo ========================================================
echo.
echo   [1] Start Outreach          (outreach.py - 90s timer)
echo   [2] Outreach Dry Run        (outreach.py --dry-run)
echo   [3] Follow-Up Accepted DMs  (follow_up.py)
echo   [4] Withdraw Old Invites    (cleanup_invites.py)
echo   [5] View Outreach Stats     (stats.py)
echo   [6] Edit Config             (config.json)
echo   [0] Exit
echo.
set /p choice=Choose an option [0-6]: 

if "%choice%"=="1" (
    uv run python outreach.py
    pause
    goto menu
)
if "%choice%"=="2" (
    uv run python outreach.py --dry-run
    pause
    goto menu
)
if "%choice%"=="3" (
    uv run python follow_up.py
    pause
    goto menu
)
if "%choice%"=="4" (
    uv run python cleanup_invites.py
    pause
    goto menu
)
if "%choice%"=="5" (
    uv run python stats.py
    pause
    goto menu
)
if "%choice%"=="6" (
    notepad config.json
    goto menu
)
if "%choice%"=="0" (
    popd
    exit /b 0
)

echo Invalid choice. Please enter 0-6.
timeout /t 2 >nul
goto menu
