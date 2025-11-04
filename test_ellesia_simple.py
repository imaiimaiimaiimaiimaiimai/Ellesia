#!/usr/bin/env python3
"""Simple test of the trained Ellesia model with direct text prompts."""

import asyncio
import json
import os
from pathlib import Path

import tinker
from tinker import types


async def test_ellesia():
    """Load and test the trained Ellesia model with simple prompts."""

    # Set up API key
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY environment variable not set")

    # Load checkpoint info from checkpoints.jsonl
    checkpoints_file = Path("./logs/ellesia-training/checkpoints.jsonl")

    if not checkpoints_file.exists():
        raise ValueError(f"Checkpoints file not found at {checkpoints_file}")

    with open(checkpoints_file, 'r') as f:
        checkpoint_info = json.loads(f.read().strip())

    sampler_path = checkpoint_info["sampler_path"]

    print("=" * 80)
    print("Loading Ellesia - Seventh-day Adventist AI Assistant")
    print("=" * 80)
    print(f"Checkpoint: {sampler_path}")
    print()

    # Create service client and sampling client
    service_client = tinker.ServiceClient(api_key=api_key)
    client = service_client.create_sampling_client(model_path=sampler_path)

    # Simple test prompts (using plain text format)
    test_prompts = [
        "Question: Why do Seventh-day Adventists observe the Sabbath on Saturday?\nAnswer:",
        "Question: What is the Seventh-day Adventist perspective on health?\nAnswer:",
        "Question: What is the Second Coming of Christ?\nAnswer:",
    ]

    print("Testing Ellesia with simple prompts...")
    print()

    for i, prompt in enumerate(test_prompts, 1):
        print("=" * 80)
        print(f"Test {i}")
        print("=" * 80)
        print(f"Prompt: {prompt}")
        print()
        print("Response:")
        print("-" * 80)

        try:
            # Set up sampling parameters
            sampling_params = types.SamplingParams(
                max_tokens=256,
                temperature=0.7,
                top_p=0.9,
            )

            # Sample from the model
            response = await client.sample_async(
                prompt=prompt,
                num_samples=1,
                sampling_params=sampling_params
            )

            # Get the generated text
            generated_text = response.sequences[0].text
            print(generated_text)
            print()

        except Exception as e:
            print(f"Error generating response: {e}")
            import traceback
            traceback.print_exc()
            print()

        print()

    print("=" * 80)
    print("Testing complete!")
    print("=" * 80)


if __name__ == "__main__":
    asyncio.run(test_ellesia())
