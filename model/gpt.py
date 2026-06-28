"""
The complete GPT model.
Combines token embeddings, positional embeddings, transformer blocks, and the language modeling head.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F
from model.transformer import Block

class GPT(nn.Module):
    """
    The main GPT Language Model.
    
    Architecture Decision:
    We use standard PyTorch nn.Embedding for tokens and positions. The core computation
    is a stack of identical Transformer Blocks. We output logits over the vocabulary.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        assert config.vocab_size > 0, "Vocab size must be set before initializing GPT."

        # ModuleDict allows us to access parameters systematically, e.g., self.transformer.wte
        self.transformer = nn.ModuleDict(dict(
            # Token Embedding: Maps token IDs to continuous vectors of size n_embd
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            
            # Positional Embedding: Transformers have no inherent concept of order (unlike RNNs).
            # We must inject positional information so the model knows where each token is in the sequence.
            # We use learned positional embeddings rather than fixed sinusoidal ones (GPT-style).
            wpe = nn.Embedding(config.block_size, config.n_embd),
            
            # Initial dropout applied after adding token and positional embeddings
            drop = nn.Dropout(config.dropout),
            
            # A stack of 'n_layer' Transformer Decoder blocks
            h = nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            
            # Final Layer Normalization applied before the language modeling head.
            # Required because we use the "Pre-LN" architecture where blocks normalize inputs,
            # so the final output of the stack needs one last normalization.
            ln_f = nn.LayerNorm(config.n_embd),
        ))
        
        # Language Modeling Head
        # A linear layer that projects the final transformer output (n_embd) back to the vocabulary size.
        # This outputs the "logits" (unnormalized raw scores) for each token in the vocabulary.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # Weight Tying (Weight Sharing)
        # The embedding weights and the final output projection weights are often tied.
        # Why Weight Tying? If two words have similar embeddings, they probably mean similar things.
        # Using the same weights to output the probabilities forces the input and output representations 
        # to share the same geometric space, which reduces parameters and often improves performance.
        self.transformer.wte.weight = self.lm_head.weight

        # Initialize all weights properly
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """
        Custom weight initialization.
        Why custom initialization? Standard initializations might lead to variance explosion
        in deep networks with residual connections.
        """
        if isinstance(module, nn.Linear):
            # Use normal distribution with std=0.02 for Linear weights (OpenAI GPT-2 standard)
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                # Initialize biases to 0
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        Forward pass of the model.
        idx: input token indices of shape (Batch, Time)
        targets: target token indices of shape (Batch, Time)
        """
        device = idx.device
        b, t = idx.size()
        
        # Verify sequence length
        assert t <= self.config.block_size, f"Cannot forward sequence of length {t}, block size is {self.config.block_size}"
        
        # Create positional indices: 0, 1, 2, ..., t-1
        pos = torch.arange(0, t, dtype=torch.long, device=device) # shape (t)
        
        # Forward the token and position embeddings
        tok_emb = self.transformer.wte(idx) # shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos) # shape (t, n_embd)
        
        # Add token and positional embeddings together.
        # Broadcasting handles the batch dimension automatically: (b, t, n_embd) + (t, n_embd) -> (b, t, n_embd)
        x = self.transformer.drop(tok_emb + pos_emb)
        
        # Pass through the sequence of transformer blocks
        for block in self.transformer.h:
            x = block(x)
            
        # Apply final layer norm
        x = self.transformer.ln_f(x)
        
        # Apply language modeling head to get logits
        logits = self.lm_head(x) # shape (b, t, vocab_size)
        
        # Calculate loss if targets are provided
        loss = None
        if targets is not None:
            # Cross Entropy Loss expects inputs of shape (Batch, Classes, ...)
            # So we reshape logits to (b*t, vocab_size) and targets to (b*t)
            # This calculates the negative log likelihood of the correct target token given the context.
            logits_reshaped = logits.view(-1, logits.size(-1))
            targets_reshaped = targets.view(-1)
            loss = F.cross_entropy(logits_reshaped, targets_reshaped)
            
        return logits, loss
