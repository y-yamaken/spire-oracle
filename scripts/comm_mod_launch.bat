@echo off
REM Steam 版 Slay the Spire (CommunicationMod) の config.properties から呼び出す起動ラッパー
REM 例: command=D:\git\slay-the-spire-ai-play\scripts\comm_mod_launch.bat
setlocal
set REPO_ROOT=%~dp0..
set PYTHONPATH=%REPO_ROOT%\src
"%REPO_ROOT%\.venv\Scripts\python.exe" "%REPO_ROOT%\scripts\run_advisor.py" --mode comm --port 8765 %*
