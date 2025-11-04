#!/usr/bin/env python3
"""Download trained Ellesia model weights from Tinker."""

import json
import os
import urllib.request
from pathlib import Path

import tinker

def download_checkpoint(checkpoint_path: str, output_dir: str = "downloaded_weights"):
    """Download checkpoint from Tinker to local directory.

    Args:
        checkpoint_path: Tinker path like "tinker://<id>/sampler_weights/final"
        output_dir: Local directory to save the weights
    """
    # Set up API key
    api_key = os.environ.get("TINKER_API_KEY")
    if not api_key:
        raise ValueError("TINKER_API_KEY environment variable not set")

    print(f"Downloading checkpoint from: {checkpoint_path}")
    print(f"Output directory: {output_dir}")
    print()

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create Tinker client
    sc = tinker.ServiceClient(api_key=api_key)
    rc = sc.create_rest_client()

    # Get download URL
    print("Getting signed download URL from Tinker...")
    future = rc.get_checkpoint_archive_url_from_tinker_path(checkpoint_path)
    checkpoint_archive_url_response = future.result()

    print(f"Download URL obtained (expires: {checkpoint_archive_url_response.expires})")
    print()

    # Download the archive
    archive_filename = output_path / "ellesia_weights.tar"
    print(f"Downloading weights to: {archive_filename}")
    print("This may take a few minutes...")

    urllib.request.urlretrieve(
        checkpoint_archive_url_response.url,
        str(archive_filename)
    )

    print()
    print("✅ Download complete!")
    print(f"📦 Archive saved to: {archive_filename}")
    print(f"📊 File size: {archive_filename.stat().st_size / (1024*1024):.2f} MB")
    print()
    print("To extract the weights:")
    print(f"  cd {output_dir}")
    print(f"  tar -xvf ellesia_weights.tar")
    print()

    return archive_filename


def download_from_logs(log_dir: str = "logs/ellesia-training-v2", checkpoint_name: str = "final"):
    """Download checkpoint by reading from training logs.

    Args:
        log_dir: Path to training log directory
        checkpoint_name: Name of checkpoint to download (e.g., "final", "000351")
    """
    checkpoints_file = Path(log_dir) / "checkpoints.jsonl"

    if not checkpoints_file.exists():
        raise FileNotFoundError(f"Checkpoints file not found: {checkpoints_file}")

    # Read checkpoints file to find the requested checkpoint
    with open(checkpoints_file, 'r') as f:
        for line in f:
            checkpoint = json.loads(line)
            if checkpoint['name'] == checkpoint_name:
                sampler_path = checkpoint['sampler_path']
                print(f"Found checkpoint: {checkpoint_name}")
                print(f"  Epoch: {checkpoint['epoch']}")
                print(f"  Batch: {checkpoint['batch']}")
                print(f"  Path: {sampler_path}")
                print()

                return download_checkpoint(sampler_path)

    raise ValueError(f"Checkpoint '{checkpoint_name}' not found in {checkpoints_file}")


if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("Ellesia Model Weight Downloader")
    print("=" * 60)
    print()

    # Check if specific checkpoint name provided
    checkpoint_name = sys.argv[1] if len(sys.argv) > 1 else "final"

    try:
        # Download from training logs
        archive_path = download_from_logs(
            log_dir="logs/ellesia-training-v2",
            checkpoint_name=checkpoint_name
        )

        print("🎉 Success! Your Ellesia model weights are ready.")
        print()
        print("Next steps:")
        print("1. Extract the archive:")
        print(f"   tar -xvf {archive_path}")
        print()
        print("2. Test the model with:")
        print("   python test_ellesia.py")

    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
