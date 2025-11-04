#!/usr/bin/env python3
"""Test the trained Ellesia model with SDA theological questions."""

import asyncio
import json
import os
from pathlib import Path

import tinker
from tinker import types
from ellesia import renderers
from ellesia.model_info import get_recommended_renderer_name
from ellesia.tokenizer_utils import get_tokenizer


async def test_ellesia():
    """Load and test the trained Ellesia model."""

    # Set up API key
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY environment variable not set")

    # Load checkpoint info from checkpoints.jsonl (v2 training)
    checkpoints_file = Path("./logs/ellesia-training-v2/checkpoints.jsonl")

    if not checkpoints_file.exists():
        raise ValueError(f"Checkpoints file not found at {checkpoints_file}")

    # Read the final checkpoint (last line in file)
    with open(checkpoints_file, 'r') as f:
        for line in f:
            checkpoint_info = json.loads(line)
        # checkpoint_info now contains the final checkpoint

    sampler_path = checkpoint_info["sampler_path"]

    print("=" * 80)
    print("Loading Ellesia - Seventh-day Adventist AI Assistant")
    print("=" * 80)
    print(f"Checkpoint: {sampler_path}")
    print()

    # Create service client and sampling client
    service_client = tinker.ServiceClient(api_key=api_key)
    client = service_client.create_sampling_client(model_path=sampler_path)

    # Get tokenizer and renderer for GPT-OSS-120B
    # Must use the same renderer as training (gpt_oss_no_sysprompt from config.json)
    base_model = "openai/gpt-oss-120b"
    tokenizer = get_tokenizer(base_model)
    # Use gpt_oss_no_sysprompt renderer to match training configuration
    renderer = renderers.get_renderer("gpt_oss_no_sysprompt", tokenizer)

    # SDA system prompt
    system_prompt = """You are a knowledgeable Seventh-day Adventist church assistant. Your role is to provide biblically grounded answers that align with SDA theology and Ellen G. White's inspired counsel. Always base your responses on Scripture and, where appropriate, reference Spirit of Prophecy writings."""

    # Test questions covering different aspects of SDA theology
    test_questions = [
        {
            "topic": "Sabbath Observance",
            "question": "Why do Seventh-day Adventists observe the Sabbath on Saturday instead of Sunday?"
        },
        {
            "topic": "Health Reform",
            "question": "What is the Seventh-day Adventist perspective on diet and health?"
        },
        {
            "topic": "Fundamental Beliefs",
            "question": "What is the Investigative Judgment and why is it important in SDA theology?"
        },
        {
            "topic": "Law and Grace",
            "question": "How do Seventh-day Adventists understand the relationship between God's law and His grace?"
        },
        {
            "topic": "Second Coming",
            "question": "What does the Bible teach about the Second Coming of Christ?"
        }
    ]

    print("Testing Ellesia with SDA theological questions...")
    print()

    for i, test in enumerate(test_questions, 1):
        print("=" * 80)
        print(f"Test {i}: {test['topic']}")
        print("=" * 80)
        print(f"Question: {test['question']}")
        print()
        print("Response:")
        print("-" * 80)

        # Create messages for the conversation
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": test['question']}
        ]

        try:
            # Build the model input from messages using renderer
            model_input = renderer.build_generation_prompt(messages)

            # Set up sampling parameters
            stop_sequences = renderer.get_stop_sequences()
            sampling_params = types.SamplingParams(
                max_tokens=512,
                temperature=0.7,
                top_p=0.9,
                stop=stop_sequences,
            )

            # Sample from the model
            response = await client.sample_async(
                prompt=model_input,
                num_samples=1,
                sampling_params=sampling_params
            )

            # Parse the response
            parsed_message, parse_success = renderer.parse_response(response.sequences[0].tokens)

            if parse_success:
                assistant_response = parsed_message["content"]
                print(assistant_response)
            else:
                # If parsing failed, just decode the tokens directly
                print(tokenizer.decode(response.sequences[0].tokens))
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
