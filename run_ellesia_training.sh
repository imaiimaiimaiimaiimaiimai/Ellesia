#!/bin/bash
# Training script for Ellesia - Seventh-day Adventist AI Assistant

# Set your Tinker API key
export TINKER_API_KEY="tml-lqfqG5OwFKZ9d2bIYRb6w9GdneRgBFRu4hECpVePtvdSH7q3AAOckTPtmmicK6JpCAAAA"

# Default configuration
MODEL_NAME="gpt-oss/gpt-oss-120b"
DATASET_PATH="data/seventh_day_adventist_dataset.jsonl"
LOG_PATH="./logs/ellesia-training"
LEARNING_RATE="1e-4"
NUM_EPOCHS="3"
LORA_RANK="32"
BATCH_SIZE="256"
WANDB_PROJECT="ellesia-sda-assistant"

# Run training
python -m tinker_cookbook.recipes.ellesia_sda.train \
  --model-name "$MODEL_NAME" \
  --dataset-path "$DATASET_PATH" \
  --log-path "$LOG_PATH" \
  --learning-rate "$LEARNING_RATE" \
  --num-epochs "$NUM_EPOCHS" \
  --lora-rank "$LORA_RANK" \
  --batch-size "$BATCH_SIZE" \
  --wandb-project "$WANDB_PROJECT" \
  --behavior-if-log-dir-exists "overwrite"
