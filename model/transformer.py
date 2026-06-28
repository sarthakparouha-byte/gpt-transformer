"""
Implementation of a full Transformer Decoder Block.
"""

import torch
import torch.nn as nn
from model.attention import MultiHeadAttention

class FeedForward(nn.Module):
    """
    A simple multi-layer perceptron (MLP) applied to each position independently.
    
    Why do we need a Feed Forward Network after Attention?
    Self-Attention acts as a routing mechanism to pull relevant information from other tokens.
    However, attention alone only aggregates information linearly. The FeedForward network
    adds non-linearity and complex transformation capabilities to the representations independently 
    at each sequence position, giving the model the ability to "think" about what it just attended to.
    """
    def __init__(self, config):
        super().__init__()
        # In the original Transformer, the hidden size of the FFN is 4 times the embedding dimension.
        # This expansion layer allows the model to map the representation to a higher dimensional space
        # where it is easier to extract non-linear patterns.
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        
        # GELU (Gaussian Error Linear Unit) Activation.
        # Why GELU instead of ReLU? GELU is smoother and has non-zero gradients for negative inputs,
        # which helps prevent "dead neurons" during training. It has been empirically shown to perform
        # better in NLP tasks (used in GPT, BERT, etc.).
        self.gelu = nn.GELU()
        
        # Projection back to the original embedding dimension.
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)
        
        # Dropout for regularization.
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # Apply first linear transformation
        x = self.c_fc(x)
        # Apply non-linear activation
        x = self.gelu(x)
        # Apply second linear transformation
        x = self.c_proj(x)
        # Apply dropout
        x = self.dropout(x)
        return x


class Block(nn.Module):
    """
    A full Transformer Decoder Block.
    It consists of two sub-layers:
    1. Multi-Head Self-Attention
    2. Position-wise Feed-Forward Network
    Each sub-layer is preceded by Layer Normalization and followed by a Residual Connection.
    """
    def __init__(self, config):
        super().__init__()
        # Layer Normalization 1 (applied before attention)
        # LayerNorm normalizes the features for each token independently, ensuring stable training.
        # "Pre-LN" (normalization before the sub-layer) is used here (GPT-2 style) because it has 
        # been shown to be much more stable to train deeply than "Post-LN" (original Transformer).
        self.ln_1 = nn.LayerNorm(config.n_embd)
        
        # Multi-Head Attention Sub-layer
        self.attn = MultiHeadAttention(config)
        
        # Layer Normalization 2 (applied before FFN)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        
        # Feed-Forward Sub-layer
        self.mlp = FeedForward(config)

    def forward(self, x):
        # Sub-layer 1: Multi-Head Attention
        # Residual connection: x = x + Attention(LayerNorm(x))
        # Why Residual Connections? In deep networks, gradients can vanish (become too small) or 
        # explode (become too large) during backpropagation. Residual connections provide a "shortcut" 
        # for the gradient to flow directly backwards without being altered by the non-linear layers.
        # This dramatically eases the training of very deep networks.
        x = x + self.attn(self.ln_1(x))
        
        # Sub-layer 2: Feed-Forward Network
        # Residual connection: x = x + MLP(LayerNorm(x))
        x = x + self.mlp(self.ln_2(x))
        
        return x
