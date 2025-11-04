"""
Configuration presets for Ellesia SDA training
"""

from ellesia.recipes.ellesia_sda.train import EllesiaConfig


def get_default_config() -> EllesiaConfig:
    """Default configuration for Ellesia SDA fine-tuning."""
    return EllesiaConfig(
        model_name="gpt-oss/gpt-oss-120b",
        dataset_path="data/seventh_day_adventist_dataset.jsonl",
        learning_rate=1e-4,
        lr_schedule="linear",
        num_epochs=3,
        lora_rank=32,
        batch_size=256,
        max_length=16384,
        save_every=50,
        eval_every=20,
        wandb_project="ellesia-sda-assistant",
    )


def get_quick_test_config() -> EllesiaConfig:
    """Quick test configuration with smaller batch size and fewer epochs."""
    return EllesiaConfig(
        model_name="gpt-oss/gpt-oss-120b",
        dataset_path="data/seventh_day_adventist_dataset.jsonl",
        learning_rate=1e-4,
        lr_schedule="linear",
        num_epochs=1,
        lora_rank=16,  # Smaller rank for faster testing
        batch_size=64,  # Smaller batch for testing
        max_length=8192,  # Shorter sequences for testing
        save_every=20,
        eval_every=10,
        wandb_project="ellesia-sda-assistant-test",
    )


def get_high_quality_config() -> EllesiaConfig:
    """High-quality configuration for production training."""
    return EllesiaConfig(
        model_name="gpt-oss/gpt-oss-120b",
        dataset_path="data/seventh_day_adventist_dataset.jsonl",
        learning_rate=5e-5,  # Lower learning rate for stability
        lr_schedule="cosine",  # Cosine schedule for smoother convergence
        num_epochs=5,  # More epochs for better learning
        lora_rank=64,  # Higher rank for better capacity
        batch_size=512,  # Larger batch for stability
        max_length=16384,
        save_every=100,
        eval_every=50,
        wandb_project="ellesia-sda-assistant-production",
    )
