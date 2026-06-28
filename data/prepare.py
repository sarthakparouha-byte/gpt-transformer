"""
Data preparation script.
Downloads the TinyShakespeare dataset, trains the BPE tokenizer,
encodes the dataset into tokens, and splits it into training and validation sets.
"""

import os
import requests
import torch
import numpy as np
import sys

# Add parent directory to path so we can import tokenizer
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tokenizer.bpe_tokenizer import BPETokenizer

def prepare_data():
    # 1. Download TinyShakespeare dataset
    data_dir = os.path.dirname(__file__)
    input_file_path = os.path.join(data_dir, 'input.txt')
    
    if not os.path.exists(input_file_path):
        print("Downloading TinyShakespeare dataset...")
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        response = requests.get(url)
        with open(input_file_path, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print("Download complete.")
    else:
        print("TinyShakespeare dataset already exists.")

    # Read the data
    with open(input_file_path, 'r', encoding='utf-8') as f:
        text = f.text if hasattr(f, 'text') else f.read()

    print(f"Total dataset length: {len(text)} characters")

    # 2. Initialize and Train BPE Tokenizer
    # We choose a small vocabulary size of 276 for TinyShakespeare to demonstrate BPE
    # without taking too much time to train. Character level would be 256, so this performs 20 merges.
    vocab_size = 276
    tokenizer = BPETokenizer(vocab_size=vocab_size)
    
    tokenizer.train(text)
    
    # Save the tokenizer model
    tokenizer_dir = os.path.join(os.path.dirname(data_dir), 'tokenizer')
    tokenizer.save(os.path.join(tokenizer_dir, 'tokenizer.json'))

    # 3. Encode the entire text dataset
    print("Encoding the dataset...")
    data = tokenizer.encode(text)
    print(f"Encoded dataset has {len(data)} tokens")
    
    # Verify encoding/decoding works correctly on a small snippet
    sample = text[:100]
    encoded_sample = tokenizer.encode(sample)
    decoded_sample = tokenizer.decode(encoded_sample)
    assert sample == decoded_sample, "Tokenizer decode did not match original text!"

    # 4. Create train and validation splits (90% train, 10% val)
    n = len(data)
    train_data = data[:int(n*0.9)]
    val_data = data[int(n*0.9):]

    # 5. Save the data to binary files for efficient loading during training
    # Using numpy memmap or saving as .bin helps when dealing with larger datasets
    # Here we just save as simple PyTorch tensors or numpy arrays
    
    # Using uint16 since our vocab size is 1024 (fits in 16 bits)
    train_ids = np.array(train_data, dtype=np.uint16)
    val_ids = np.array(val_data, dtype=np.uint16)
    
    train_ids.tofile(os.path.join(data_dir, 'train.bin'))
    val_ids.tofile(os.path.join(data_dir, 'val.bin'))
    print(f"Train set size: {len(train_ids):,} tokens")
    print(f"Validation set size: {len(val_ids):,} tokens")
    print("Data preparation complete.")

if __name__ == '__main__':
    prepare_data()
