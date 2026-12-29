@echo off
title AI Shorts Generator
cd /d "%~dp0"

echo ==========================================
echo     🎬 AI Shorts Generator - WINDOWS       
echo ==========================================

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python is not installed! Please install Python from python.org and ensure it is added to PATH.
    pause
    exit
)

:: Check if FFmpeg is installed
ffmpeg -version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ FFmpeg is not installed or not in PATH! Please download FFmpeg and add it to your system PATH.
    pause
    exit
)

:: Check if venv exists, if not create and install
if not exist "venv\" (
    echo ⏳ First time setup... Installing requirements ^(This may take a few minutes^)...
    python -m venv venv
    call venv\Scripts\activate.bat
    pip install -r requirements.txt
    echo ✅ Setup Complete!
) else (
    call venv\Scripts\activate.bat
)

echo 🚀 Starting the App...
echo 🌐 The browser will open automatically. Do NOT close this black window!
echo ==========================================

:: Run the app
python app.py
pause
