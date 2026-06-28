import os
import torch
import json
from model.gpt import GPT
from training.config import GPTConfig
from tokenizer.bpe_tokenizer import BPETokenizer
from inference.generate import generate

def main():
    device = 'cpu'
    print(f"Generating on {device}...")

    # Load Tokenizer
    tokenizer_file = os.path.join(os.path.dirname(__file__), 'tokenizer', 'tokenizer.json')
    tokenizer = BPETokenizer()
    tokenizer.load(tokenizer_file)

    # Load Model
    config = GPTConfig(vocab_size=tokenizer.vocab_size)
    model = GPT(config)
    checkpoint_path = os.path.join(os.path.dirname(__file__), 'experiments', 'results', 'best_model.pt')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from iter {checkpoint['iter']}")
    
    model.to(device)

    # Generate
    prompt = "O Romeo, Romeo! wherefore art thou Romeo?"
    print(f"\nPrompt: {prompt}")
    
    # Encode prompt
    idx = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
    
    # Generate 100 tokens
    out_idx = generate(model, idx, max_new_tokens=100, temperature=0.8, top_k=10)
    
    # Decode and print
    generated_text = tokenizer.decode(out_idx[0].tolist())
    print("\n--- Generated Text ---")
    print(generated_text)
    print("----------------------\n")
    
    # Write to README
    readme_path = os.path.join(os.path.dirname(__file__), 'README.md')
    with open(readme_path, 'r') as f:
        content = f.read()
    
    content = content.replace("*(To be added after training the model)*", f"```text\n{generated_text}\n```")
    
    with open(readme_path, 'w') as f:
        f.write(content)

if __name__ == '__main__':
    main()
