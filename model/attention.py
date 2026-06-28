"""
Implementation of the Multi-Head Self-Attention mechanism from scratch.

Self-attention allows the model to relate different words to each other to compute a representation of a sequence.
"""

import torch
import torch.nn as nn
from torch.nn import functional as F
import math

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention mechanism.
    
    Why Multi-Head Attention instead of Single-Head?
    Single-head attention averages out the different relationships between words into a single vector.
    Multi-head attention allows the model to simultaneously attend to information from different 
    representation subspaces at different positions. For example, one head might track subject-verb 
    relationships, while another tracks positional distance.
    """
    
    def __init__(self, config):
        # Initialize the base Module class
        super().__init__()
        
        # Verify that the embedding dimension is divisible by the number of heads
        # This is required because we split the embedding dimension equally across all heads.
        assert config.n_embd % config.n_head == 0
        
        # Store configuration for use in forward pass
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        
        # Calculate the dimension of each individual head (d_k = d_v = n_embd / n_head)
        self.head_size = config.n_embd // config.n_head
        
        # Linear projection for Query, Key, and Value vectors.
        # Instead of creating three separate linear layers (W_q, W_k, W_v), we create a single 
        # combined linear layer that outputs 3 * n_embd. This is mathematically equivalent but 
        # much more computationally efficient because it computes all three projections in one matrix multiplication.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        
        # Output projection layer (W_o) to project the concatenated attention head outputs back to n_embd.
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        
        # Dropout applied to attention probabilities
        self.attn_dropout = nn.Dropout(config.dropout)
        
        # Dropout applied to the final projected output
        self.resid_dropout = nn.Dropout(config.dropout)
        
        # Causal mask to ensure that the model cannot look ahead into the future.
        # In a left-to-right language model, predicting the t-th token can only depend on tokens 0 to t-1.
        # We use a lower triangular matrix (tril). The register_buffer ensures this mask is saved with the 
        # model state but not updated by the optimizer (it's not a learnable parameter).
        # We create a mask of size (block_size, block_size).
        self.register_buffer("bias", torch.tril(torch.ones(config.block_size, config.block_size))
                                     .view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        # B: Batch size (number of sequences in the batch)
        # T: Sequence length (number of tokens in each sequence)
        # C: Channels or Embedding dimension (n_embd)
        B, T, C = x.size()
        
        # Calculate Query, Key, Value vectors for all heads in a single batch
        # x has shape (B, T, C). c_attn(x) outputs (B, T, 3 * C).
        qkv = self.c_attn(x)
        
        # Split the concatenated qkv vector into its three components: q, k, v
        # Each gets a shape of (B, T, C)
        q, k, v = qkv.split(self.n_embd, dim=2)
        
        # Reshape q, k, v to separate the heads. 
        # Original shape: (B, T, C) -> New shape: (B, T, n_head, head_size)
        # Then transpose to bring n_head to the second dimension: (B, n_head, T, head_size)
        # This groups the calculations by head for efficient batch matrix multiplication.
        k = k.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        q = q.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_size).transpose(1, 2)
        
        # Scaled Dot-Product Attention
        # 1. Compute attention scores: Q * K^T
        # q: (B, n_head, T, head_size)
        # k.transpose(-2, -1): (B, n_head, head_size, T)
        # Matrix multiplication yields att: (B, n_head, T, T)
        # This matrix represents the affinity (attention score) of each token to every other token.
        att = (q @ k.transpose(-2, -1))
        
        # 2. Scale the attention scores by 1 / sqrt(d_k)
        # Why scale? If head_size is large, the dot products grow large in magnitude, 
        # pushing the softmax function into regions where it has extremely small gradients (vanishing gradient).
        # Scaling by 1/sqrt(head_size) keeps the variance of the dot products approximately 1.
        att = att * (1.0 / math.sqrt(k.size(-1)))
        
        # 3. Apply causal masking
        # We fill the upper triangular part of the attention matrix (where bias == 0) with -infinity.
        # When passed through softmax, e^(-inf) becomes 0.
        # This ensures token 't' cannot attend to token 't+1' (the future).
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        
        # 4. Apply Softmax
        # Softmax normalizes the scores along the last dimension so they sum to 1.
        # Now, att represents the attention probabilities.
        att = F.softmax(att, dim=-1)
        
        # Apply dropout to the attention probabilities for regularization
        att = self.attn_dropout(att)
        
        # 5. Multiply attention probabilities by the Value vectors: att * V
        # att: (B, n_head, T, T)
        # v: (B, n_head, T, head_size)
        # Result y: (B, n_head, T, head_size)
        # The output of each head is a weighted sum of the value vectors, weighted by attention probabilities.
        y = att @ v
        
        # Concatenate the outputs from all heads
        # First transpose back to (B, T, n_head, head_size)
        # Then use .contiguous() because transpose changes memory layout, and view() requires contiguous memory.
        # Finally view as (B, T, C) where C = n_head * head_size.
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        
        # Apply the final linear projection (W_o) to mix the concatenated head outputs back into the embedding dimension
        y = self.c_proj(y)
        
        # Apply dropout to the projected output
        y = self.resid_dropout(y)
        
        return y
