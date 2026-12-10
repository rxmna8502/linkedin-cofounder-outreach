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
echo   [1] Start Outreach (Config Mode: Connect + Note / InMail)
echo   [2] Start Outreach (Free / Connect-Only Mode, no note)
echo   [3] Outreach Dry Run
echo   [4] Follow-Up Accepted DMs
echo   [5] Comment on Stream Posts (Review Mode)
echo   [6] Withdraw Old Invites
echo   [7] View Outreach Stats
echo   [8] Edit Config (config.json)
echo   [0] Exit
echo.
set /p choice=Choose an option [0-8]: 

if "%choice%"=="1" (
    uv run python outreach.py
    pause
    goto menu
)
if "%choice%"=="2" (
    uv run python outreach.py --connect-only
    pause
    goto menu
)
if "%choice%"=="3" (
    uv run python outreach.py --dry-run
    pause
    goto menu
)
if "%choice%"=="4" (
    uv run python follow_up.py
    pause
    goto menu
)
if "%choice%"=="5" (
    uv run python engage_posts.py
    pause
    goto menu
)
if "%choice%"=="6" (
    uv run python cleanup_invites.py
    pause
    goto menu
)
if "%choice%"=="7" (
    uv run python stats.py
    pause
    goto menu
)
if "%choice%"=="8" (
    notepad config.json
    goto menu
)
if "%choice%"=="0" (
    popd
    exit /b 0
)

echo Invalid choice. Please enter 0-8.
timeout /t 2 >nul
goto menu
