"""
Evaluation utilities for the GPT model.
"""

import torch
import math

@torch.no_grad() # Disable gradient tracking during evaluation to save memory and compute
def estimate_loss(model, get_batch_fn, eval_iters):
    """
    Evaluates the model on both train and validation sets.
    Returns a dictionary containing average loss and perplexity.
    """
    out = {}
    model.eval() # Set model to evaluation mode (disables dropout, affects batchnorm etc.)
    
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            # Fetch a batch of data
            X, Y = get_batch_fn(split)
            
            # Forward pass to get loss
            _, loss = model(X, Y)
            losses[k] = loss.item()
            
        # Calculate mean loss
        avg_loss = losses.mean().item()
        
        # Calculate Perplexity
        # What is Perplexity?
        # Mathematically, Perplexity is the exponentiation of the Cross-Entropy loss: exp(loss).
        # Intuitively, perplexity measures how "surprised" or "confused" the model is when seeing the data.
        # A perplexity of 10 means that every time the model tries to guess the next token, 
        # it is as confused as if it had to guess from a uniform distribution of 10 equally likely tokens.
        # Why is lower better? Lower perplexity means the model assigns higher probability to the true sequence,
        # indicating it has learned the language patterns well. A perfect model would have a perplexity of 1.0.
        perplexity = math.exp(avg_loss)
        
        out[split] = {
            'loss': avg_loss,
            'perplexity': perplexity
        }
        
    model.train() # Set model back to training mode
    return out
