"""
Training loop for the GPT model.
Implements the optimization process including AdamW, gradient clipping, 
learning rate scheduling, and checkpointing.
"""

import os
import torch
import math
from evaluation.evaluate import estimate_loss

def get_lr(it, config):
    """
    Cosine learning rate schedule with warmup.
    1. Linearly warmup for a few iterations.
    2. Cosine decay down to a minimum learning rate.
    """
    warmup_iters = 100
    lr_decay_iters = config.max_iters
    min_lr = config.learning_rate / 10.0
    
    # 1. Linear warmup
    if it < warmup_iters:
        return config.learning_rate * it / warmup_iters
        
    # 2. If it > lr_decay_iters, return min_lr
    if it > lr_decay_iters:
        return min_lr
        
    # 3. In between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return min_lr + coeff * (config.learning_rate - min_lr)

def train(model, config, get_batch_fn, device, results_dir):
    """
    Main training loop.
    """
    print(f"Starting training on device: {device}")
    
    # Optimizer
    # We use AdamW (Adam with Weight Decay).
    # Weight decay adds a penalty to the weights to keep them small, which prevents overfitting.
    # AdamW correctly decouples weight decay from the gradient update in the Adam optimizer.
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-1)
    
    best_val_loss = float('inf')
    
    # Track losses for plotting later
    train_losses = []
    val_losses = []
    
    for iter in range(config.max_iters):
        
        # 1. Evaluate the model periodically
        if iter % config.eval_interval == 0 or iter == config.max_iters - 1:
            eval_results = estimate_loss(model, get_batch_fn, config.eval_iters)
            
            train_loss = eval_results['train']['loss']
            val_loss = eval_results['val']['loss']
            train_ppl = eval_results['train']['perplexity']
            val_ppl = eval_results['val']['perplexity']
            
            print(f"Step {iter:4d}: "
                  f"Train Loss {train_loss:.4f}, Train PPL {train_ppl:.2f} | "
                  f"Val Loss {val_loss:.4f}, Val PPL {val_ppl:.2f}")
                  
            train_losses.append((iter, train_loss))
            val_losses.append((iter, val_loss))
            
            # Model Checkpointing
            # We save the model if it achieves a new lowest validation loss.
            # This ensures we keep the best generalized model and don't overfit at the very end.
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                checkpoint_path = os.path.join(results_dir, 'best_model.pt')
                torch.save({
                    'iter': iter,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': best_val_loss,
                    'config': config,
                }, checkpoint_path)
                print(f"  --> Saved new best model to {checkpoint_path}")

        # 2. Update learning rate
        lr = get_lr(iter, config)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # 3. Fetch a batch of training data
        X, Y = get_batch_fn('train')
        
        # 4. Forward pass
        # Calculate predictions and loss
        logits, loss = model(X, Y)
        
        # 5. Backward pass
        # Clear the gradients from the previous step. In PyTorch, gradients accumulate by default.
        optimizer.zero_grad(set_to_none=True)
        # Compute the gradients of the loss with respect to all learnable parameters
        loss.backward()
        
        # 6. Gradient Clipping
        # Why clip gradients? In deep networks (especially Transformers and RNNs), the gradients 
        # during backpropagation can sometimes become extremely large ("exploding gradients").
        # This causes the optimizer to take a massive step, completely ruining the model's weights 
        # and causing the loss to shoot up to NaN.
        # Gradient clipping limits the maximum norm of the gradients to a specific value (e.g., 1.0),
        # ensuring training remains stable even when sharp loss surfaces are encountered.
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # 7. Optimizer Step
        # Apply the computed gradients to update the model parameters
        optimizer.step()

    print("Training Complete!")
    return train_losses, val_losses
