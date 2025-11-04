# Ellesia - Quick Start Guide

Welcome to Ellesia! This guide will help you fine-tune the GPT-OSS 120B model to create your Seventh-day Adventist AI assistant.

## Prerequisites

1. **Tinker API Key**: Sign up at [thinkingmachines.ai/tinker](https://thinkingmachines.ai/tinker) and create an API key from the [console](https://tinker-console.thinkingmachines.ai)
2. **Python 3.11+** installed
3. **Dataset**: 3,875 SDA conversations in `data/seventh_day_adventist_dataset.jsonl`

## Installation

```bash
# Make sure you're in the ellesia directory
cd /home/imai/Documents/ellesia

# Install the package in editable mode (if not already done)
pip install -e .

# Optional: Install WandB for experiment tracking
pip install wandb
```

## Method 1: Quick Start (Simplest)

Run the training script with default settings:

```bash
# Set API key (get yours from https://tinker-console.thinkingmachines.ai)
export TINKER_API_KEY="your-api-key-here"

# Run training
./run_ellesia_training.sh
```

This will:
- Use GPT-OSS 120B model
- Train for 3 epochs
- Use LoRA rank 32
- Save checkpoints every 50 steps
- Log to `./logs/ellesia-training`

## Method 2: Python Command Line

```bash
export TINKER_API_KEY="your-api-key-here"

python -m ellesia.recipes.ellesia_sda.train \
  --model-name gpt-oss/gpt-oss-120b \
  --dataset-path data/seventh_day_adventist_dataset.jsonl \
  --log-path ./logs/ellesia-training \
  --learning-rate 1e-4 \
  --num-epochs 3 \
  --lora-rank 32 \
  --batch-size 256 \
  --wandb-project ellesia-sda-assistant
```

## Method 3: Custom Python Script

Create a custom training script:

```python
import asyncio
from ellesia.recipes.ellesia_sda.config import get_default_config
from ellesia.recipes.ellesia_sda.train import ellesia_main

# Get default configuration
config = get_default_config()

# Customize if needed
config.num_epochs = 5
config.learning_rate = 5e-5
config.log_path = "./my-custom-logs"

# Run training
ellesia_main(config)
```

## Training Configurations

### Quick Test (for testing setup)
```bash
python -m ellesia.recipes.ellesia_sda.train \
  --num-epochs 1 \
  --lora-rank 16 \
  --batch-size 64 \
  --max-length 8192
```

### Default (balanced)
```bash
python -m ellesia.recipes.ellesia_sda.train \
  --num-epochs 3 \
  --lora-rank 32 \
  --batch-size 256
```

### High Quality (production)
```bash
python -m ellesia.recipes.ellesia_sda.train \
  --num-epochs 5 \
  --lora-rank 64 \
  --batch-size 512 \
  --learning-rate 5e-5 \
  --lr-schedule cosine
```

## Monitoring Training

### Local Logs
Training logs are saved to the log path (default: `./logs/ellesia-training/`):
```bash
# View real-time logs
tail -f logs/ellesia-training/*/training.log

# View metrics
cat logs/ellesia-training/*/metrics.jsonl | jq
```

### WandB (Optional)
If you have WandB installed:
```bash
# Login to WandB
wandb login

# Training will automatically log to your WandB project
python -m ellesia.recipes.ellesia_sda.train \
  --wandb-project ellesia-sda-assistant \
  --wandb-name my-first-run
```

## Training Output

Your training will produce:

1. **Checkpoints**: Saved every 50 steps
   - Location: `logs/ellesia-training/<run_name>/checkpoint_<step>/`
   - Contains model weights and optimizer state
   - Can resume training from any checkpoint

2. **Final Model**: Saved at completion
   - Location: `logs/ellesia-training/<run_name>/final/`
   - Ready for inference or further training

3. **Metrics**: Training statistics
   - Training loss (NLL)
   - Learning rate
   - Tokens processed
   - Time per step

## Resuming Training

If training is interrupted, resume from the last checkpoint:

```bash
python -m ellesia.recipes.ellesia_sda.train \
  --load-checkpoint-path logs/ellesia-training/<run_name>/checkpoint_<step>/state
```

## After Training

### Download Weights

Your trained weights are in the log directory:
```bash
ls logs/ellesia-training/<run_name>/final/
```

### Test the Model

Create a simple test script:

```python
import asyncio
import tinker

async def test_ellesia():
    # Create service client
    service_client = tinker.ServiceClient()

    # Load your trained model
    state_path = "logs/ellesia-training/<run_name>/final/state"
    sampling_client = await service_client.create_sampling_client_from_state_async(
        state_path
    )

    # Test conversation
    messages = [
        {
            "role": "system",
            "content": "You are a knowledgeable Seventh-day Adventist church assistant. Provide biblically-grounded answers aligned with SDA theology and the 28 Fundamental Beliefs."
        },
        {
            "role": "user",
            "content": "What does the Bible teach about the Sabbath?"
        }
    ]

    # Generate response
    response = await sampling_client.sample_async(
        messages=messages,
        max_tokens=500,
        temperature=0.7
    )

    print(response)

# Run test
asyncio.run(test_ellesia())
```

## Understanding Training Parameters

### Key Parameters Explained

- **model_name**: `gpt-oss/gpt-oss-120b` - The base model to fine-tune
- **lora_rank**: Controls adapter size (16-64). Higher = more capacity, slower training
- **learning_rate**: How fast the model learns (1e-5 to 1e-4 typical)
- **num_epochs**: How many times to go through the dataset (1-5 typical)
- **batch_size**: Sequences per gradient update (larger = more stable)
- **max_length**: Maximum sequence length in tokens

### Loss Function

The training uses cross-entropy loss (`loss_fn="cross_entropy"`) which is standard for supervised fine-tuning. The loss measures how well the model predicts the target responses in your dataset.

## Troubleshooting

### Issue: API Key Error
```bash
# Make sure API key is set (get yours from https://tinker-console.thinkingmachines.ai)
export TINKER_API_KEY="your-api-key-here"
```

### Issue: Dataset Not Found
```bash
# Check dataset path
ls data/seventh_day_adventist_dataset.jsonl

# Verify you're in the correct directory
pwd  # Should be /home/imai/Documents/ellesia
```

### Issue: Out of Memory
```bash
# Reduce batch size or max length
python -m ellesia.recipes.ellesia_sda.train \
  --batch-size 128 \
  --max-length 8192
```

### Issue: Training Too Slow
```bash
# Increase batch size (if memory allows)
python -m ellesia.recipes.ellesia_sda.train \
  --batch-size 512
```

## Next Steps

1. **Monitor Training**: Watch loss decrease over time
2. **Evaluate**: Test the model on sample SDA questions
3. **Iterate**: Adjust hyperparameters based on results
4. **Deploy**: Export weights for inference
5. **RL Fine-tuning**: Further improve with reinforcement learning (future step)

## Dataset Information

Your dataset contains 3,875 conversations covering:
- SDA doctrine and 28 Fundamental Beliefs
- Biblical interpretation
- Ellen G. White writings
- Church history and practice
- Pastoral guidance

Each conversation follows this format:
```json
{
  "messages": [
    {"role": "system", "content": "You are a knowledgeable Seventh-day Adventist church assistant..."},
    {"role": "user", "content": "Question about SDA theology..."},
    {"role": "assistant", "content": "Detailed biblically-grounded answer..."}
  ]
}
```

## Resources

- **Tinker Documentation**: https://tinker-docs.thinkingmachines.ai/
- **Recipe README**: `ellesia/recipes/ellesia_sda/README.md`
- **Main README**: `README.md`
- **Example Scripts**: `ellesia/recipes/chat_sl/`

## Support

If you encounter issues:
1. Check the logs in `logs/ellesia-training/`
2. Review the Tinker documentation
3. Verify your dataset format matches the examples
4. Ensure your API key is valid

Happy training!
