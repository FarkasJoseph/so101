@echo off
rem Double-click to run keys.py in its own minimized window
cd /d "%~dp0"
start "SO-101 keys" /min cmd /k uv run keys.py
