#!/usr/bin/env python3
"""Interactive chat interface for Ellesia - Seventh-day Adventist AI Assistant."""

import asyncio
import json
import os
from pathlib import Path

import tinker
from tinker import types
from ellesia import renderers
from ellesia.tokenizer_utils import get_tokenizer


async def chat_with_ellesia():
    """Interactive chat session with the trained Ellesia model."""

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
    print("🙏 Welcome to Ellesia - Seventh-day Adventist AI Assistant")
    print("=" * 80)
    print(f"Model: GPT-OSS-120B (Fine-tuned)")
    print(f"Checkpoint: {checkpoint_info['name']} (Epoch {checkpoint_info['epoch']})")
    print(f"Training Loss: 9.013 → 0.140 (98.5% improvement)")
    print()
    print("This AI assistant is trained on SDA theology, Scripture, and")
    print("Ellen G. White's writings to provide biblically grounded answers.")
    print()
    print("Type your questions below. Type 'quit' or 'exit' to end the session.")
    print("=" * 80)
    print()

    # Create service client and sampling client
    service_client = tinker.ServiceClient(api_key=api_key)
    client = service_client.create_sampling_client(model_path=sampler_path)

    # Get tokenizer and renderer for GPT-OSS-120B
    base_model = "openai/gpt-oss-120b"
    tokenizer = get_tokenizer(base_model)
    renderer = renderers.get_renderer("gpt_oss_no_sysprompt", tokenizer)

    # SDA system prompt
    system_prompt = """You are a knowledgeable Seventh-day Adventist church assistant. Your role is to provide biblically grounded answers that align with SDA theology and Ellen G. White's inspired counsel. Always base your responses on Scripture and, where appropriate, reference Spirit of Prophecy writings."""

    # Chat loop
    conversation_history = [{"role": "system", "content": system_prompt}]

    while True:
        # Get user input
        print("\n" + "─" * 80)
        user_input = input("You: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Thank you for using Ellesia. May God bless you!")
            break

        if not user_input:
            continue

        # Add user message to conversation
        conversation_history.append({"role": "user", "content": user_input})

        print("\n🤖 Ellesia: ", end="", flush=True)

        try:
            # Build the model input from messages using renderer
            model_input = renderer.build_generation_prompt(conversation_history)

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
            else:
                # If parsing failed, just decode the tokens directly
                assistant_response = tokenizer.decode(response.sequences[0].tokens)

            # Print the response
            print(assistant_response)

            # Add assistant response to conversation history
            conversation_history.append({"role": "assistant", "content": assistant_response})

        except KeyboardInterrupt:
            print("\n\n👋 Session interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("Please try again.")
            # Remove the last user message if there was an error
            conversation_history.pop()


if __name__ == "__main__":
    print("Loading Ellesia...")
    try:
        asyncio.run(chat_with_ellesia())
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()
