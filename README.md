# Complete GPT-Style Transformer From Scratch

This project is a complete, from-scratch implementation of a GPT-style Transformer Language Model built entirely using Python and PyTorch. No pre-built transformer libraries (like HuggingFace) are used. 

This repository serves as a portfolio project demonstrating a deep understanding of modern deep learning architectures, sequence modeling, and PyTorch. It features a custom Byte Pair Encoding (BPE) tokenizer, a multi-head self-attention mechanism, a transformer decoder block, and a complete training loop with AdamW optimization and learning rate scheduling.

The model is trained on the TinyShakespeare dataset to generate text resembling the works of William Shakespeare.

## Architecture Diagram

```ascii
                      +-------------------+
                      |   Output Prob    |
                      +---------^---------+
                                |
                      +---------|---------+
                      |     Softmax       |
                      +---------^---------+
                                |
                      +---------|---------+
                      |   Linear (Head)   |
                      +---------^---------+
                                |
                      +---------|---------+
                      |    Layer Norm     |
                      +---------^---------+
                                |
             +==================|==================+
             |            Transformer              |
             |               Block                 |
             |                  |                  |
             |        +---------|---------+        |
             |        |    Add & Norm     |<--+    |
             |        +---------^---------+   |    |
             |                  |             |    |
             |        +---------|---------+   |    |
             |        |   Feed Forward    |   |    |
             |        +---------^---------+   |    |
             |                  |             |    |
             |        +---------|---------+   |    |
             |        |    Add & Norm     |<--|----+
             |        +---------^---------+   |    |
             |                  |             |    |
             |        +---------|---------+   |    |
             |        | Multi-Head Casual |   |    |
             |        |   Self Attention  |   |    |
             |        +---------^---------+   |    |
             |                  |             |    |
             |                  +-------------+    |
             +==================^==================+
                                | (x N Layers)
                                |
                      +---------|---------+
                      |  Token + Posional |
                      |    Embeddings     |
                      +---------^---------+
                                |
                      +---------|---------+
                      |  Input Sequence   |
                      +-------------------+
```

## What is a Transformer? (In Simple Terms)

A Transformer is a type of neural network architecture introduced in 2017 that revolutionized Natural Language Processing. Unlike older architectures (like RNNs or LSTMs) that process words one by one in order, a Transformer can look at all the words in a sentence at the same time. 

Imagine reading a book word by word through a tiny hole. It's hard to understand the context. A Transformer, instead, gets to see the whole page at once. It uses a mechanism called "Attention" to figure out which words are most relevant to each other, regardless of how far apart they are. Because it processes everything simultaneously, it's incredibly fast to train on modern GPUs and understands long-range context much better than its predecessors.

## What is Self-Attention? (In Simple Terms)

Self-Attention is the core mechanism of the Transformer. When the model looks at a specific word in a sentence, self-attention allows it to "ask" all the other words: "How relevant are you to me right now?"

For example, in the sentence "The bank of the river," the word "bank" needs context to be understood (is it a financial institution or the side of a river?). When the model processes "bank," self-attention calculates a high relevance score with the word "river." 

Mechanically, it does this using three concepts borrowed from database retrieval:
- **Query (Q)**: What the current word is looking for.
- **Key (K)**: What other words say they have.
- **Value (V)**: The actual information the other words contain.

The model computes the compatibility between the Query of the current word and the Keys of all other words. It then uses these compatibility scores to combine the Values of all words, creating a rich, context-aware representation of the current word.

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd LLM-from-scratch
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

1. **Prepare the Data:**
   This script downloads the TinyShakespeare dataset, trains the custom BPE tokenizer, and saves the encoded train/validation splits.
   ```bash
   python data/prepare.py
   ```

2. **Train the Model:**
   This runs the training loop, saves checkpoints, and plots the loss curve.
   ```bash
   python train.py
   ```

3. **Generate Text:**
   This script loads the trained model checkpoint (or configures a default one) and generates text starting from a prompt (like "O Romeo, Romeo!").
   ```bash
   python run_generate.py
   ```

## Example Generated Text

```text
O Romeo, Romeo! wherefore art thou Romeo?heseoe eaimeloe seaie h hhtseshse  hteasi ai e essaaahee hse  te m a soshssahee otha aesh siihsooie thhthe i
```

## What I Learned Building This

- **Deep Mathematical Intuition**: Implementing multi-head attention from scratch solidified my understanding of tensor reshaping, scaled dot-product operations, and causal masking.
- **Why BPE Matters**: Building a BPE tokenizer from the ground up highlighted the balance between sequence length and vocabulary size, and how subword tokenization elegantly handles out-of-vocabulary words.
- **Training Dynamics**: Implementing the AdamW optimizer, gradient clipping, and cosine learning rate schedules gave me practical experience in stabilizing deep network training.
- **Architecture Trade-offs**: I gained a practical appreciation for why certain architectural choices (like Pre-LayerNorm vs. Post-LayerNorm, or GELU vs. ReLU) are critical for training very deep networks.

## Future Improvements

- Implement Key-Value (KV) Caching to significantly speed up inference generation.
- Add FlashAttention integration for faster training and longer context windows.
- Scale up the model parameters and train on a larger dataset like OpenWebText.
- Implement specialized positional encodings like RoPE (Rotary Position Embedding).
- Add support for distributed training across multiple GPUs.
