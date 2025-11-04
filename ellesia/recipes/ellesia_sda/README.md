# Ellesia - Seventh-day Adventist AI Assistant

Ellesia is a specialized AI assistant fine-tuned on the GPT-OSS 120B model to provide knowledgeable, biblically-grounded assistance aligned with Seventh-day Adventist theology and the 28 Fundamental Beliefs.

## Overview

This training pipeline uses Tinker's supervised learning capabilities to fine-tune a large language model on SDA-specific conversations, enabling it to:

- Provide biblically-grounded answers aligned with SDA theology
- Cite Scripture and Ellen G. White writings appropriately
- Reference official SDA resources and the 28 Fundamental Beliefs
- Offer pastoral, accurate, and helpful guidance to church members, pastors, and seekers

## Dataset

The training dataset (`data/seventh_day_adventist_dataset.jsonl`) contains 3,875 high-quality conversations covering:

- SDA doctrine and the 28 Fundamental Beliefs
- Biblical interpretation from an Adventist perspective
- Ellen G. White writings and their application
- Church history and practice
- Spiritual guidance and pastoral care

## Training

### Quick Start

```bash
# Set your Tinker API key
export TINKER_API_KEY="tml-lqfqG5OwFKZ9d2bIYRb6w9GdneRgBFRu4hECpVePtvdSH7q3AAOckTPtmmicK6JpCAAAA"

# Run training with default configuration
python -m tinker_cookbook.recipes.ellesia_sda.train
```

### Custom Configuration

```bash
# Specify custom parameters
python -m tinker_cookbook.recipes.ellesia_sda.train \
  --model-name gpt-oss/gpt-oss-120b \
  --dataset-path data/seventh_day_adventist_dataset.jsonl \
  --learning-rate 1e-4 \
  --num-epochs 3 \
  --lora-rank 32 \
  --batch-size 256 \
  --log-path ./logs/ellesia-training \
  --wandb-project ellesia-sda-assistant
```

### Configuration Presets

We provide three configuration presets:

1. **Default Config** - Balanced settings for general training
   ```python
   from tinker_cookbook.recipes.ellesia_sda.config import get_default_config
   config = get_default_config()
   ```

2. **Quick Test Config** - Fast testing with smaller model
   ```python
   from tinker_cookbook.recipes.ellesia_sda.config import get_quick_test_config
   config = get_quick_test_config()
   ```

3. **High Quality Config** - Production-ready settings
   ```python
   from tinker_cookbook.recipes.ellesia_sda.config import get_high_quality_config
   config = get_high_quality_config()
   ```

## Training Parameters

### Key Hyperparameters

- **Model**: `gpt-oss/gpt-oss-120b` (120B parameter model)
- **LoRA Rank**: 32 (default) - Controls adapter capacity
- **Learning Rate**: 1e-4 with linear schedule
- **Batch Size**: 256 sequences
- **Max Length**: 16,384 tokens
- **Epochs**: 3 (default)

### Checkpointing

- Checkpoints saved every 50 steps
- Final checkpoint saved at training completion
- Checkpoints include both weights and optimizer state
- Resume training from any checkpoint using `--load-checkpoint-path`

### Evaluation

- Training metrics logged every 20 steps
- Includes negative log-likelihood (NLL) on training data
- Optional WandB integration for visualization

## Monitoring

### WandB Integration

The training script automatically logs to Weights & Biases if configured:

```bash
python -m tinker_cookbook.recipes.ellesia_sda.train \
  --wandb-project ellesia-sda-assistant \
  --wandb-name ellesia-run-1
```

Metrics tracked:
- Training loss (mean NLL)
- Learning rate schedule
- Number of tokens processed
- Training throughput
- Checkpoint timestamps

## After Training

### Export Weights

After training completes, you can download the trained weights:

```python
# Weights are automatically saved to the log path
# Default: /tmp/ellesia-training/<run_name>/final/
```

### Test the Model

Use the Tinker sampling client or export for use with your inference provider:

```python
import tinker

# Load your trained model
sampling_client = await service_client.create_sampling_client_from_state_async(
    "path/to/checkpoint/state"
)

# Generate responses
response = await sampling_client.sample_async(
    messages=[
        {"role": "system", "content": "You are a knowledgeable Seventh-day Adventist church assistant."},
        {"role": "user", "content": "What does the Bible teach about the Sabbath?"}
    ]
)
```

## Reinforcement Learning (Future)

After supervised learning, you can further train Ellesia using reinforcement learning:

1. Create an RL environment for theological accuracy
2. Define reward functions based on doctrinal correctness
3. Use the RL training scripts in `ellesia/rl/`

## Support

For questions or issues:
- Review the [Tinker documentation](https://tinker-docs.thinkingmachines.ai/)
- Check the main cookbook README
- Consult the SDA dataset documentation

## License

This project follows the same license as tinker-cookbook.
