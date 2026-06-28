"""
Byte Pair Encoding (BPE) Tokenizer implementation from scratch.

Why BPE is better than character-level tokenization:
1. Efficiency: Character-level tokenizers force the model to predict every single letter, 
   which requires a very long context window to understand a simple word. BPE compresses frequent 
   character sequences (like "ing", " the ", "tion") into single tokens.
2. Meaningful units: While character-level has no semantic meaning per token, and word-level 
   has an infinite vocabulary problem (out-of-vocabulary), BPE strikes a balance. It splits rare words 
   into subwords, but keeps common words as single tokens.
3. Fixed vocabulary size: BPE allows us to deterministically specify our exact vocabulary size.
"""

from collections import Counter
import json
import os

class BPETokenizer:
    def __init__(self, vocab_size=512):
        """
        vocab_size: the target total number of tokens (including initial bytes/characters).
        """
        self.vocab_size = vocab_size
        self.vocab = {}      # Maps token string/bytes to integer ID
        self.inverse_vocab = {} # Maps integer ID to token string/bytes
        self.merges = {}     # Maps a pair of token IDs to a new token ID

    def _get_stats(self, ids):
        """
        Given a list of integers (token IDs), returns a dictionary of counts of consecutive pairs.
        """
        counts = Counter()
        for pair in zip(ids, ids[1:]):
            counts[pair] += 1
        return counts

    def _merge(self, ids, pair, idx):
        """
        In the list of integers (ids), replace all consecutive occurrences of 'pair' with 'idx'.
        """
        newids = []
        i = 0
        while i < len(ids):
            # If we are not at the very last position and the pair matches
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
                newids.append(idx)
                i += 2 # Skip both tokens since they are merged
            else:
                newids.append(ids[i])
                i += 1
        return newids

    def train(self, text):
        """
        Trains the BPE tokenizer on the provided text, discovering the merge rules.
        """
        print("Training BPE Tokenizer...")
        
        # We start by treating the text as raw UTF-8 bytes to handle all characters gracefully.
        # This gives us a base vocabulary of 256 possible bytes (0 to 255).
        tokens = list(text.encode("utf-8"))
        
        # Our base vocabulary size is 256. 
        # The number of merges we need to perform is target vocab_size - 256.
        num_merges = self.vocab_size - 256
        
        # Initialize vocab with individual bytes
        self.vocab = {bytes([i]): i for i in range(256)}
        
        ids = tokens
        
        for i in range(num_merges):
            # Count frequency of adjacent pairs
            stats = self._get_stats(ids)
            if not stats:
                break # Sequence too short
            
            # Find the most frequent pair
            best_pair = max(stats, key=stats.get)
            
            # Create a new token ID for this pair
            new_idx = 256 + i
            
            # Update the token sequence with the newly merged token
            ids = self._merge(ids, best_pair, new_idx)
            
            # Store the merge rule
            self.merges[best_pair] = new_idx
            
            # Also update the vocabulary string representation (for decoding later)
            # The new token represents the concatenation of the strings of the two merged tokens
            # We will reconstruct inverse_vocab to build these string representations
            
        print(f"BPE Training complete. Total vocabulary size: {256 + len(self.merges)}")
        
        # Reconstruct inverse_vocab mapping integer -> bytes
        self.inverse_vocab = {i: bytes([i]) for i in range(256)}
        for (p0, p1), idx in self.merges.items():
            # The new token's bytes are the bytes of p0 + the bytes of p1
            self.inverse_vocab[idx] = self.inverse_vocab[p0] + self.inverse_vocab[p1]
            
        # Create forward vocab
        self.vocab = {v: k for k, v in self.inverse_vocab.items()}

    def encode(self, text):
        """
        Converts a string of text into a sequence of integer token IDs using learned merges.
        """
        # Start with raw bytes
        tokens = list(text.encode("utf-8"))
        
        # Iteratively apply merges in the order they were learned, 
        # or simply by trying to merge the pairs that are present in our merges dictionary.
        # The optimal way is to always merge the pair that would have the lowest merge index.
        while len(tokens) >= 2:
            stats = self._get_stats(tokens)
            # Find the pair in the sequence that was merged earliest in our training
            # Using dict.get as key, if pair not in merges it returns infinity
            pair = min(stats.keys(), key=lambda p: self.merges.get(p, float("inf")))
            
            if pair not in self.merges:
                break # No more merges can be applied
                
            idx = self.merges[pair]
            tokens = self._merge(tokens, pair, idx)
            
        return tokens

    def decode(self, ids):
        """
        Converts a sequence of integer token IDs back into a text string.
        """
        # Simply look up the byte sequence for each ID and concatenate them
        byte_sequence = b"".join(self.inverse_vocab[idx] for idx in ids)
        
        # Decode UTF-8 bytes to string. We use errors="replace" because some invalid byte 
        # sequences might theoretically be generated, though rare in BPE.
        text = byte_sequence.decode("utf-8", errors="replace")
        return text

    def save(self, filepath):
        """
        Saves the merge rules to a file.
        """
        # JSON expects string keys, so we convert tuples (p0, p1) to string "p0,p1"
        merges_str = {f"{k[0]},{k[1]}": v for k, v in self.merges.items()}
        data = {
            "vocab_size": self.vocab_size,
            "merges": merges_str
        }
        with open(filepath, "w") as f:
            json.dump(data, f)
            
    def load(self, filepath):
        """
        Loads the merge rules from a file.
        """
        with open(filepath, "r") as f:
            data = json.load(f)
            
        self.vocab_size = data["vocab_size"]
        merges_str = data["merges"]
        
        self.merges = {}
        for k_str, v in merges_str.items():
            p0, p1 = map(int, k_str.split(","))
            self.merges[(p0, p1)] = v
            
        self.inverse_vocab = {i: bytes([i]) for i in range(256)}
        for (p0, p1), idx in self.merges.items():
            self.inverse_vocab[idx] = self.inverse_vocab[p0] + self.inverse_vocab[p1]
        self.vocab = {v: k for k, v in self.inverse_vocab.items()}
