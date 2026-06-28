"""
Main entry point for training the GPT model.
Orchestrates data loading, model initialization, and the training loop.
"""

import os
import torch
import numpy as np
import json
import matplotlib.pyplot as plt

# Import components
from training.config import GPTConfig
from model.gpt import GPT
from training.trainer import train

def main():
    # ------------------
    # Setup
    # ------------------
    # Set up random seeds for reproducibility
    torch.manual_seed(1337)
    
    # Check if GPU is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # ------------------
    # Load Data and Tokenizer Vocab Size
    # ------------------
    # Ensure data is prepared
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    train_file = os.path.join(data_dir, 'train.bin')
    val_file = os.path.join(data_dir, 'val.bin')
    tokenizer_file = os.path.join(os.path.dirname(__file__), 'tokenizer', 'tokenizer.json')
    
    if not os.path.exists(train_file) or not os.path.exists(tokenizer_file):
        print("Data or tokenizer not found. Please run 'python data/prepare.py' first.")
        return
        
    # Read vocab size from tokenizer
    with open(tokenizer_file, 'r') as f:
        tok_data = json.load(f)
        vocab_size = tok_data['vocab_size']
        
    print(f"Loaded tokenizer with vocab size: {vocab_size}")
    
    # Load dataset into memory
    # Using np.memmap would be better for huge files, but for TinyShakespeare loading into RAM is fine
    train_data = np.fromfile(train_file, dtype=np.uint16)
    val_data = np.fromfile(val_file, dtype=np.uint16)
    
    def get_batch(split):
        """
        Fetches a random batch of inputs (x) and targets (y) from the dataset.
        Targets are simply the inputs shifted right by one position.
        """
        data = train_data if split == 'train' else val_data
        
        # Randomly choose starting indices for the batch
        # We need to ensure we don't pick an index too close to the end, leaving room for block_size tokens.
        ix = torch.randint(len(data) - config.block_size, (config.batch_size,))
        
        # x is the sequence of tokens from i to i + block_size
        x = torch.stack([torch.from_numpy((data[i:i+config.block_size]).astype(np.int64)) for i in ix])
        
        # y is the sequence of tokens from i+1 to i + 1 + block_size. 
        # This aligns the target token perfectly as the "next token" for each position in x.
        y = torch.stack([torch.from_numpy((data[i+1:i+1+config.block_size]).astype(np.int64)) for i in ix])
        
        # Move data to GPU if available
        if device == 'cuda':
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        else:
            x, y = x.to(device), y.to(device)
            
        return x, y

    # ------------------
    # Initialize Model
    # ------------------
    config = GPTConfig(vocab_size=vocab_size)
    print("Initializing model with config:")
    print(config)
    
    model = GPT(config)
    model.to(device)
    
    # Calculate total number of parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model created. Total parameters: {num_params / 1e6:.2f} M")

    # ------------------
    # Train
    # ------------------
    # Create experiments/results directory
    results_dir = os.path.join(os.path.dirname(__file__), 'experiments', 'results')
    os.makedirs(results_dir, exist_ok=True)
    
    print("Starting training...")
    train_losses, val_losses = train(model, config, get_batch, device, results_dir)
    
    # ------------------
    # Save Loss Curve
    # ------------------
    try:
        train_iters, train_vals = zip(*train_losses)
        val_iters, val_vals = zip(*val_losses)
        
        plt.figure(figsize=(10, 5))
        plt.plot(train_iters, train_vals, label='Train Loss')
        plt.plot(val_iters, val_vals, label='Validation Loss')
        plt.xlabel('Iterations')
        plt.ylabel('Cross-Entropy Loss')
        plt.title('Training and Validation Loss Curve')
        plt.legend()
        plt.grid(True)
        
        plot_path = os.path.join(results_dir, 'loss_curve.png')
        plt.savefig(plot_path)
        print(f"Saved loss curve to {plot_path}")
    except Exception as e:
        print(f"Could not plot loss curve (possibly missing matplotlib in environment): {e}")

if __name__ == '__main__':
    main()
