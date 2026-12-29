#!/bin/bash

# Navigate to the folder where this script is located
cd "$(dirname "$0")"

echo "=========================================="
echo "    🎬 AI Shorts Generator - MAC OS       "
echo "=========================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python is not installed. Please install Python first."
    read -p "Press Enter to exit..."
    exit 1
fi

# Check if FFmpeg is installed
if ! command -v ffmpeg &> /dev/null; then
    echo "⚠️ ffmpeg is missing! Installing via Homebrew..."
    if ! command -v brew &> /dev/null; then
        echo "❌ Homebrew is not installed! We need it to install ffmpeg."
        echo "Please open Terminal and paste this command to install Homebrew:"
        echo '/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"'
        read -p "Press Enter to exit..."
        exit 1
    fi
    brew install ffmpeg
fi

# Setup Virtual Environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "⏳ First time setup... Installing requirements (This may take a few minutes)..."
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    echo "✅ Setup Complete!"
else
    source venv/bin/activate
fi

echo "🚀 Starting the App..."
echo "🌐 The browser will open automatically. Do NOT close this black window!"
echo "=========================================="

# Run the app
python app.py
