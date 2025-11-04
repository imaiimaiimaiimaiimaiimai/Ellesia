"""
Training script for Ellesia - Seventh-day Adventist AI Assistant

This script fine-tunes GPT-OSS 120B model on SDA-specific conversations
to create a knowledgeable assistant for church members, pastors, and seekers.
"""

import asyncio
from datetime import datetime

import chz
from ellesia import cli_utils, model_info, renderers
from ellesia.eval.evaluators import EvaluatorBuilder
from ellesia.supervised import train
from ellesia.supervised.data import FromConversationFileBuilder
from ellesia.supervised.types import ChatDatasetBuilderCommonConfig


@chz.chz
class EllesiaConfig:
    # Required parameters
    log_path: str | None = None
    model_name: str = "gpt-oss/gpt-oss-120b"  # GPT-OSS 120B model
    load_checkpoint_path: str | None = None
    dataset_path: str = "data/seventh_day_adventist_dataset.jsonl"

    # Training parameters - Optimized for GPT-OSS-120B
    # Using 2e-3 max LR based on Tinker cookbook recommendations for GPT-OSS
    learning_rate: float = 2e-3  # Increased from 1e-4 for faster convergence
    lr_schedule: str = "linear"  # Linear decay from max_lr to 0
    num_epochs: int = 12  # Increased from 3 for more training steps (~324 total)

    # Model parameters
    lora_rank: int = 32  # Maximum supported rank for openai/gpt-oss-120b
    # Note: Tinker has a max rank limit of 32 for this model

    # Infrastructure parameters
    base_url: str | None = None

    # Checkpointing and evaluation
    save_every: int = 27  # Save every epoch (~27 steps per epoch with batch_size=128)
    eval_every: int = 27   # Evaluate every epoch
    infrequent_eval_every: int = 100

    # Dataset-specific parameters
    renderer_name: str | None = None
    train_on_what: renderers.TrainOnWhat | None = None
    max_length: int | None = 16384  # Maximum sequence length
    batch_size: int = 128  # Reduced from 256 for better gradient quality

    # Logging parameters
    wandb_project: str | None = "ellesia-sda-assistant"
    wandb_name: str | None = None

    behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "ask"


def ellesia_main(config: EllesiaConfig):
    """Main training function for Ellesia SDA assistant."""

    # Build run name
    model_name_short = config.model_name.replace("/", "-")
    date_and_time = datetime.now().strftime("%Y-%m-%d-%H-%M")
    run_name = f"ellesia-sda-{model_name_short}-{config.lora_rank}rank-{config.learning_rate}lr-{config.batch_size}batch-{date_and_time}"

    # Set log path
    if config.log_path is not None:
        log_path = config.log_path
    else:
        log_path = f"/tmp/ellesia-training/{run_name}"

    if config.wandb_name is not None:
        wandb_name = config.wandb_name
    else:
        wandb_name = run_name

    # Check log directory
    cli_utils.check_log_dir(log_path, behavior_if_exists=config.behavior_if_log_dir_exists)

    # Get recommended renderer for the model
    renderer_name = config.renderer_name or model_info.get_recommended_renderer_name(
        config.model_name
    )

    # Build dataset configuration
    common_config = ChatDatasetBuilderCommonConfig(
        model_name_for_tokenizer=config.model_name,
        renderer_name=renderer_name,
        max_length=config.max_length,
        batch_size=config.batch_size,
        train_on_what=config.train_on_what,
    )

    # Create dataset builder from JSONL file
    dataset_builder = FromConversationFileBuilder(
        common_config=common_config,
        file_path=config.dataset_path,
    )

    # Build training configuration
    train_config = train.Config(
        log_path=log_path,
        model_name=config.model_name,
        load_checkpoint_path=config.load_checkpoint_path,
        dataset_builder=dataset_builder,
        evaluator_builders=[],  # Add custom evaluators later if needed
        infrequent_evaluator_builders=[],
        learning_rate=config.learning_rate,
        lr_schedule=config.lr_schedule,
        num_epochs=config.num_epochs,
        base_url=config.base_url,
        wandb_project=config.wandb_project,
        wandb_name=wandb_name,
        lora_rank=config.lora_rank,
        save_every=config.save_every,
        eval_every=config.eval_every,
        infrequent_eval_every=config.infrequent_eval_every,
    )

    # Run training
    asyncio.run(train.main(train_config))


if __name__ == "__main__":
    chz.nested_entrypoint(ellesia_main)
