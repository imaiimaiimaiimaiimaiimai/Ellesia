#!/bin/bash
# Launcher script for Ellesia chat interface

# Unset proxy variables to avoid connection issues
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

# Set up environment
export TINKER_API_KEY="tml-lqfqG5OwFKZ9d2bIYRb6w9GdneRgBFRu4hECpVePtvdSH7q3AAOckTPtmmicK6JpCAAAA"
export PYTHONPATH=/home/imai/Documents/ellesia:$PYTHONPATH

# Run the chat interface
cd /home/imai/Documents/ellesia
python chat_with_ellesia.py
