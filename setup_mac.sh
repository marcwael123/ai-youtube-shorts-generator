#!/bin/bash

echo "🚀 Starting Setup for Mac..."

# Check if Python3 is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 is not installed. Please install it using: brew install python"
    exit 1
fi

# Check if ffmpeg is installed
if ! command -v ffmpeg &> /dev/null; then
    echo "⚠️ ffmpeg is not installed! Installing via Homebrew..."
    if ! command -v brew &> /dev/null; then
        echo "❌ Homebrew is not installed. Please install it from https://brew.sh first!"
        exit 1
    fi
    brew install ffmpeg
fi

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating Python virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Install requirements
echo "⬇️ Installing Python dependencies..."
pip install -r requirements.txt

echo "✅ Setup Complete!"
echo "▶️ To run the app, just type: ./run_mac.sh"
