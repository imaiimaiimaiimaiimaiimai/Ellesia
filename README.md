<h1 align="center">Ellesia</h1>
<p align="center">
  <strong>AI Assistant for Seventh-day Adventist Ministry</strong>
</p>

<p align="center">
  <a href="#features">Features</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#installation">Installation</a> •
  <a href="#usage">Usage</a> •
  <a href="#training">Training</a> •
  <a href="#contributing">Contributing</a> •
  <a href="#license">License</a>
</p>

---

## Overview

**Ellesia** is a fine-tuned AI assistant designed to provide biblically grounded answers aligned with Seventh-day Adventist theology. Built on the GPT-OSS-120B language model using the [Tinker API](https://thinkingmachines.ai/tinker), Ellesia is trained on 3,875 conversations covering SDA doctrine, Scripture interpretation, Ellen G. White's writings, church history, and pastoral guidance.

The model achieves exceptional performance with a 98.5% improvement in training loss (from 9.013 to 0.140), demonstrating deep understanding of Adventist theological frameworks and the 28 Fundamental Beliefs.

## Features

- **Biblically Grounded Responses**: Answers based on Scripture and SDA theological principles
- **Spirit of Prophecy Integration**: References Ellen G. White's inspired counsel where appropriate
- **Interactive Chat Interface**: Easy-to-use command-line chat for testing and deployment
- **Customizable Training**: Fine-tune on your own theological datasets using Tinker API
- **LoRA-Based Fine-tuning**: Efficient parameter-efficient training for large language models
- **Comprehensive Documentation**: Quick start guides, training recipes, and API references

## Quick Start

### Prerequisites

- Python 3.11 or higher
- Tinker API key ([sign up](https://thinkingmachines.ai/tinker))
- CUDA-capable GPU (for local inference, optional)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ellesia.git
cd ellesia

# Install dependencies
pip install -e .

# Set your Tinker API key
export TINKER_API_KEY="your-api-key-here"
```

### Chat with Ellesia

Once you have a trained model, start an interactive chat session:

```bash
./run_ellesia.sh
```

Or run directly with Python:

```bash
python chat_with_ellesia.py
```

Example conversation:

```
You: What does the Bible teach about the Sabbath?

🤖 Ellesia: The Sabbath is a sacred gift from God, established at creation
(Genesis 2:2-3) and affirmed in the Ten Commandments (Exodus 20:8-11).
It is the seventh day of the week (Saturday), set apart for rest, worship,
and fellowship with God. The Sabbath points to God as Creator and Redeemer...
```

## Usage

### Training Your Own Model

Train Ellesia on your custom dataset:

```bash
# Quick training with default settings
./run_ellesia_training.sh

# Custom training configuration
python -m ellesia.recipes.ellesia_sda.train \
  --model-name gpt-oss/gpt-oss-120b \
  --dataset-path data/seventh_day_adventist_dataset.jsonl \
  --num-epochs 3 \
  --lora-rank 32 \
  --batch-size 256 \
  --learning-rate 1e-4
```

See [ELLESIA_QUICKSTART.md](ELLESIA_QUICKSTART.md) for detailed training instructions.

### Testing the Model

Run tests to verify model performance:

```bash
# Simple test
python test_ellesia_simple.py

# Comprehensive test suite
python test_ellesia.py
```

### Download Trained Weights

Download your fine-tuned model weights:

```bash
python download_weights.py
```

## Training

### Dataset Format

Ellesia expects training data in JSONL format with conversational messages:

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a knowledgeable Seventh-day Adventist church assistant..."
    },
    {
      "role": "user",
      "content": "What are the 28 Fundamental Beliefs?"
    },
    {
      "role": "assistant",
      "content": "The 28 Fundamental Beliefs are the core doctrinal statements..."
    }
  ]
}
```

### Training Configuration

Key hyperparameters for fine-tuning:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_name` | `gpt-oss/gpt-oss-120b` | Base model to fine-tune |
| `lora_rank` | `32` | LoRA adapter rank (16-64) |
| `learning_rate` | `1e-4` | Optimizer learning rate |
| `num_epochs` | `3` | Training epochs |
| `batch_size` | `256` | Sequences per gradient update |
| `max_length` | `8192` | Maximum sequence length |

### Monitoring Training

Training progress is logged to `./logs/ellesia-training/`:

```bash
# View real-time logs
tail -f logs/ellesia-training/*/training.log

# Monitor training metrics
./monitor_training.sh
```

## Project Structure

```
ellesia/
├── ellesia/                    # Main package
│   ├── recipes/
│   │   └── ellesia_sda/       # SDA training recipe
│   │       ├── train.py       # Training script
│   │       ├── config.py      # Configuration
│   │       └── README.md      # Recipe documentation
│   ├── renderers.py           # Chat message renderers
│   ├── tokenizer_utils.py     # Tokenizer utilities
│   └── eval/                  # Evaluation tools
├── data/                      # Training datasets
│   └── seventh_day_adventist_dataset.jsonl
├── logs/                      # Training logs and checkpoints
├── chat_with_ellesia.py       # Interactive chat interface
├── test_ellesia.py            # Model testing suite
├── download_weights.py        # Weight download script
├── ELLESIA_QUICKSTART.md      # Detailed quick start guide
└── README.md                  # This file
```

## Built on Tinker

Ellesia is built using the [Tinker API](https://thinkingmachines.ai/tinker), a powerful training SDK that handles the complexities of distributed training. The codebase is based on the [Tinker Cookbook](https://github.com/thinking-machines-lab/tinker) framework, which provides battle-tested abstractions for fine-tuning large language models.

### Tinker Features Used

- **LoRA Training**: Parameter-efficient fine-tuning with configurable rank
- **Distributed Training**: Automatic parallelization across GPUs
- **Checkpoint Management**: Automatic saving and resumption
- **Sampling Client**: Efficient inference from trained models

For more information about Tinker, see the [official documentation](https://tinker-docs.thinkingmachines.ai/).

## Contributing

We welcome contributions from the Seventh-day Adventist community and the broader open-source community! See [CONTRIBUTING.md](CONTRIBUTING.md) for development guidelines.

### Ways to Contribute

- **Dataset Improvements**: Add more SDA theological conversations
- **Feature Enhancements**: Improve the chat interface or training pipeline
- **Documentation**: Help improve guides and examples
- **Bug Reports**: Report issues or unexpected behavior
- **Testing**: Help test the model on various theological topics

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

## Acknowledgments

- Built with [Tinker API](https://thinkingmachines.ai/tinker) by Thinking Machines
- Based on the [Tinker Cookbook](https://github.com/thinking-machines-lab/tinker) framework
- Powered by GPT-OSS-120B language model
- Inspired by the Seventh-day Adventist Church's commitment to biblical truth and the Spirit of Prophecy

## Support

For questions, issues, or feedback:
- Open an issue on GitHub
- Consult the [Quick Start Guide](ELLESIA_QUICKSTART.md)
- Review the [Tinker Documentation](https://tinker-docs.thinkingmachines.ai/)

---

<p align="center">
  <i>"Sanctify them through thy truth: thy word is truth." - John 17:17</i>
</p>
