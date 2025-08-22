#!/usr/bin/env python3
"""
Test script for the JSONLDataset implementation.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from benchmark_dataset import AADataset
from transformers import AutoTokenizer

def test_aa_dataset():
    """Test the AADataset with the aa_gen_16k_1k.jsonl file."""
    
    # Initialize the dataset
    dataset_path = "./aa_gen_16k_1k.jsonl"
    dataset = AADataset(dataset_path=dataset_path, random_seed=42)
    
    print(f"Loaded dataset with {len(dataset.data)} entries")
    
    # Load a tokenizer (using a simple one for testing)
    try:
        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    except Exception as e:
        print(f"Warning: Could not load tokenizer: {e}")
        print("Skipping tokenization tests...")
        return
    
    # Generate sample requests
    print("\nGenerating 3 sample requests...")
    samples = dataset.sample(
        tokenizer=tokenizer,
        num_requests=3,
        output_len=100,
        request_id_prefix="test_"
    )
    
    print(f"Generated {len(samples)} sample requests")
    
    # Print details of the first sample
    if samples:
        sample = samples[0]
        print(f"\nFirst sample details:")
        print(f"  Request ID: {sample.request_id}")
        print(f"  Prompt length: {sample.prompt_len}")
        print(f"  Expected output length: {sample.expected_output_len}")
        print(f"  Prompt preview: {sample.prompt[:200]}...")
        
        # Show original data structure for comparison
        if dataset.data:
            original = dataset.data[0]
            input_data = original.get("input", {})
            messages = input_data.get("messages", [])
            print(f"\nOriginal data:")
            print(f"  Number of messages: {len(messages)}")
            if messages:
                print(f"  First message role: {messages[0].get('role', 'N/A')}")
                print(f"  Max tokens: {input_data.get('max_tokens', 'N/A')}")
                print(f"  Temperature: {input_data.get('temperature', 'N/A')}")

if __name__ == "__main__":
    test_aa_dataset()
