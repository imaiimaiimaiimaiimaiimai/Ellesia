#!/usr/bin/env python3
"""Validate and fix the JSONL dataset."""

import json
import sys

def validate_jsonl(file_path):
    """Validate each line in a JSONL file and report errors."""
    errors = []
    valid_lines = []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                valid_lines.append((line_num, line, data))
            except json.JSONDecodeError as e:
                errors.append({
                    'line_num': line_num,
                    'error': str(e),
                    'line': line,
                    'error_pos': e.pos
                })
                print(f"Error on line {line_num}:")
                print(f"  {e}")
                print(f"  Position: {e.pos}")
                print(f"  Line length: {len(line)}")
                print(f"  Context around error:")
                start = max(0, e.pos - 50)
                end = min(len(line), e.pos + 50)
                print(f"  ...{line[start:end]}...")
                print()

    print(f"\nValidation complete:")
    print(f"  Total lines: {line_num}")
    print(f"  Valid lines: {len(valid_lines)}")
    print(f"  Error lines: {len(errors)}")

    return errors, valid_lines

if __name__ == "__main__":
    file_path = "data/seventh_day_adventist_dataset.jsonl"
    errors, valid_lines = validate_jsonl(file_path)

    if errors:
        print("\nFound errors. Please fix them manually.")
        sys.exit(1)
    else:
        print("\nDataset is valid!")
        sys.exit(0)
