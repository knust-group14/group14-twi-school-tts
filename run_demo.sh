#!/usr/bin/env bash
# Run the whole demo on Linux or macOS. On Windows use: python run_demo.py
set -e
cd "$(dirname "$0")"
python3 run_demo.py "$@"
