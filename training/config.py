"""
Configuration file for the GPT model from scratch.
This file contains all the hyperparameters needed to construct and train the model.
Keeping them centralized helps in easily running experiments.
"""

from dataclasses import dataclass

@dataclass
class GPTConfig:
    # ------------------
    # Data & Training Hyperparameters
    # ------------------
    
    # batch_size defines how many independent sequences will be processed in parallel during training.
    # A larger batch size provides a more accurate estimate of the gradient but requires more memory.
    batch_size: int = 8
    
    # max_iters defines the total number of training iterations (parameter updates).
    max_iters: int = 100
    
    # eval_interval defines how often (in iterations) we evaluate the model on the validation set.
    eval_interval: int = 50
    
    # eval_iters defines how many batches we average over when calculating train/val loss during evaluation.
    # A higher number provides a less noisy estimate of the current loss.
    eval_iters: int = 20
    
    # learning_rate is the initial step size for the optimizer.
    learning_rate: float = 3e-4
    
    # ------------------
    # Model Architecture Hyperparameters
    # ------------------
    
    # block_size (also called context length) is the maximum sequence length the model can process at once.
    # It defines the size of the attention window. Longer block_size allows the model to see more history.
    block_size: int = 64
    
    # n_embd is the embedding dimension. Every token is represented as a vector of this size.
    # It is also the hidden dimension size of the transformer blocks.
    n_embd: int = 128
    
    # n_head is the number of attention heads in the Multi-Head Attention mechanism.
    # Multiple heads allow the model to attend to information from different representation subspaces at different positions.
    # Note: n_embd must be perfectly divisible by n_head.
    n_head: int = 4
    
    # n_layer is the number of sequential Transformer decoder blocks in the network.
    # Deeper networks can learn more complex representations but are harder to train.
    n_layer: int = 4
    
    # dropout rate applied to various parts of the network (embeddings, attention probabilities, residual paths).
    # Dropout acts as regularizer by randomly zeroing out elements, preventing overfitting.
    dropout: float = 0.2
    
    # vocab_size is the total number of unique tokens in our vocabulary.
    # This will be updated dynamically once we build our BPE tokenizer.
    vocab_size: int = -1 
