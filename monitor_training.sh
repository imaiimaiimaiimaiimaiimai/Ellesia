#!/bin/bash
# Real-time training log monitor for Ellesia

LOG_FILE="logs/ellesia-training-v2/logs.log"
CHECKPOINT_FILE="logs/ellesia-training-v2/checkpoints.jsonl"

echo "====================================="
echo "Ellesia Training Monitor"
echo "====================================="
echo ""
echo "Log file: $LOG_FILE"
echo "Checkpoint file: $CHECKPOINT_FILE"
echo ""

# Show last 20 lines of logs
echo "=== Latest Training Logs ==="
tail -n 20 "$LOG_FILE" 2>/dev/null || echo "Log file not yet created"
echo ""

# Show training progress metrics (loss, steps, etc.)
echo "=== Training Metrics ==="
grep -E "(loss|step|epoch|Batch)" "$LOG_FILE" 2>/dev/null | tail -n 10 || echo "No metrics yet"
echo ""

# Check for checkpoints
if [ -f "$CHECKPOINT_FILE" ]; then
    echo "=== Saved Checkpoints ==="
    cat "$CHECKPOINT_FILE"
    echo ""
else
    echo "No checkpoints saved yet"
    echo ""
fi

# Show file sizes
echo "=== Log File Status ==="
ls -lh logs/ellesia-training-v2/*.{log,jsonl} 2>/dev/null || echo "No log files yet"
echo ""

# Continuous monitoring option
if [ "$1" == "--watch" ]; then
    echo "=== Watching logs (Ctrl+C to stop) ==="
    tail -f "$LOG_FILE"
fi
