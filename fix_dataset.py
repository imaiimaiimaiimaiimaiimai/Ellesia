#!/usr/bin/env python3
"""Fix the malformed JSONL dataset."""

import json
import sys

def fix_jsonl(input_file, output_file):
    """Fix malformed JSONL by splitting concatenated JSON objects."""
    fixed_count = 0
    total_count = 0

    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:

        for line_num, line in enumerate(infile, 1):
            line = line.strip()
            if not line:
                continue

            total_count += 1

            try:
                # Try to parse as-is
                data = json.loads(line)
                outfile.write(line + '\n')
            except json.JSONDecodeError as e:
                # Line has an error, try to fix it
                print(f"Attempting to fix line {line_num}...")

                # Look for pattern where two JSON objects are concatenated
                # Find where the error occurs
                pos = e.pos

                # Try to find the end of the first JSON object before the error
                # Look backwards from error position for closing brace + newline marker
                search_start = max(0, pos - 100)
                snippet = line[search_start:pos + 100]

                # Common pattern: text ends, then {"messages": starts
                # Try to split at }{"messages":
                if '{"messages":' in line:
                    parts = line.split('{"messages":', 1)
                    if len(parts) == 2:
                        # First part should end with }
                        first_part = parts[0]
                        second_part = '{"messages":' + parts[1]

                        # Try to parse both parts
                        try:
                            json.loads(first_part)
                            json.loads(second_part)
                            # Both valid! Write them as separate lines
                            outfile.write(first_part + '\n')
                            outfile.write(second_part + '\n')
                            fixed_count += 1
                            print(f"  Fixed line {line_num} by splitting into 2 lines")
                            continue
                        except:
                            pass

                # If we couldn't fix it, skip the line
                print(f"  Could not fix line {line_num}, skipping...")
                print(f"  Error: {e}")
                print(f"  Context: ...{line[max(0, pos-50):pos+50]}...")

    print(f"\nProcessed {total_count} lines")
    print(f"Fixed {fixed_count} lines")
    return fixed_count

if __name__ == "__main__":
    input_file = "data/seventh_day_adventist_dataset.jsonl"
    output_file = "data/seventh_day_adventist_dataset_fixed.jsonl"

    fixed = fix_jsonl(input_file, output_file)

    # Now validate the fixed file
    print("\nValidating fixed file...")
    errors = 0
    valid = 0
    with open(output_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
                valid += 1
            except json.JSONDecodeError as e:
                errors += 1
                print(f"Still has error on line {line_num}: {e}")

    print(f"Validation: {valid} valid lines, {errors} errors")

    if errors == 0:
        print("\nSuccess! Moving fixed file to original location...")
        import shutil
        shutil.move(output_file, input_file)
        print("Dataset fixed!")
        sys.exit(0)
    else:
        print("\nStill has errors. Manual intervention needed.")
        sys.exit(1)
