"""
Text generation script utilizing the trained GPT model.
Implements temperature sampling.
"""

import torch
import torch.nn.functional as F

@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=1.0, top_k=None):
    """
    Take a conditioning sequence of indices idx (LongTensor of shape (b,t)) and complete
    the sequence max_new_tokens times, feeding the predictions back into the model each time.
    
    Temperature Sampling Explanation:
    What is temperature? It is a hyperparameter that scales the logits before applying softmax.
    Mathematically: probabilities = softmax(logits / temperature).
    
    How it affects output:
    - temperature = 1.0: Default behavior. Softmax calculates normal probabilities.
    - temperature < 1.0 (e.g., 0.5): Makes the distribution sharper. The highest probability tokens 
      become even more likely, and low probability tokens become near zero. The output becomes more 
      focused, predictable, and conservative, but potentially repetitive.
    - temperature > 1.0 (e.g., 2.0): Flattens the distribution. The probabilities of all tokens 
      become closer to each other. The output becomes more random, diverse, and creative, but 
      can also become nonsensical.
    """
    
    # Set model to evaluation mode
    model.eval()
    
    for _ in range(max_new_tokens):
        # The model has a maximum context length (block_size).
        # We must crop the input sequence to only keep the last 'block_size' tokens.
        idx_cond = idx[:, -model.config.block_size:] if idx.size(1) > model.config.block_size else idx
        
        # Forward pass to get predictions for the sequence
        logits, _ = model(idx_cond)
        
        # Focus only on the last time step because we only want to predict the very next token
        # logits shape becomes (Batch, Vocab_Size)
        logits = logits[:, -1, :] 
        
        # Apply temperature scaling
        # We divide the logits by the temperature.
        logits = logits / temperature
        
        # Optionally apply Top-K filtering
        # This prevents the model from generating completely irrelevant tokens by forcing the 
        # probabilities of everything except the top K tokens to 0.
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            # Everything less than the k-th highest value is set to -infinity
            logits[logits < v[:, [-1]]] = -float('Inf')
            
        # Apply softmax to convert logits to probabilities
        probs = F.softmax(logits, dim=-1)
        
        # Sample from the probability distribution
        # multinomial draws a sample based on the probability weights.
        # This is where the actual randomness/generation occurs.
        idx_next = torch.multinomial(probs, num_samples=1) # shape (Batch, 1)
        
        # Append the sampled index to the running sequence
        idx = torch.cat((idx, idx_next), dim=1) # shape (Batch, Time+1)
        
    return idx
