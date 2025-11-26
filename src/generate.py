"""
Text generation script for Tiny-GPT
"""
import torch
import os
from datetime import datetime

from tokenizer import CharTokenizer, WordCharTokenizer, ByteBPETokenizer
from model import TinyGPT
from utils import load_config, load_checkpoint, get_device, set_seed


def generate_text(
    checkpoint_path,
    prompt="",
    max_new_tokens=200,
    temperature=0.8,
    top_k=40,
    repetition_penalty=None,
    num_samples=1,
    seed=None
):
    """
    Generate text from trained model
    
    Args:
        checkpoint_path: Path to model checkpoint
        prompt: Starting text for generation
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature (higher = more random)
        top_k: Top-k sampling parameter
        repetition_penalty: Penalty for repetition (None = use config)
        num_samples: Number of samples to generate
        seed: Random seed for reproducibility
    """
    # Load checkpoint
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    
    # Set seed if specified
    if seed is not None:
        set_seed(seed)
    
    # Get device
    device = get_device(config.get('device', 'cpu'))
    
    # Load tokenizer
    tokenizer_path = os.path.join(
        os.path.dirname(os.path.dirname(checkpoint_path)),
        'data', 'processed', 'tokenizer.pkl'
    )
    
    if not os.path.exists(tokenizer_path):
        # Try alternative path
        tokenizer_path = os.path.join('data', 'processed', 'tokenizer.pkl')
    
    print(f"Loading tokenizer from {tokenizer_path}...")
    # Try to load tokenizer - determine type from saved data
    import pickle
    with open(tokenizer_path, 'rb') as f:
        tokenizer_data = pickle.load(f)
    
    tokenizer_type = tokenizer_data.get('tokenizer_type', 'char')
    if tokenizer_type == 'wordchar':
        min_word_freq = tokenizer_data.get('min_word_freq', 2)
        tokenizer = WordCharTokenizer(min_word_freq=min_word_freq)
        print("  Using WordCharTokenizer")
    elif tokenizer_type == 'bytebpe':
        target_vocab = tokenizer_data.get('target_vocab_size', 1500)
        min_freq = tokenizer_data.get('min_frequency', 2)
        tokenizer = ByteBPETokenizer(vocab_size=target_vocab, min_frequency=min_freq)
        print("  Using ByteBPETokenizer")
    else:
        tokenizer = CharTokenizer()
        print("  Using CharTokenizer")
    
    tokenizer.load(tokenizer_path)
    
    # Initialize model
    print("Initializing model...")
    model = TinyGPT(config['model']).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"\nModel loaded successfully!")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    
    # Get repetition penalty from config if not provided
    if repetition_penalty is None:
        repetition_penalty = config.get('generation', {}).get('repetition_penalty', 1.0)
    
    # Generate samples
    print(f"\nGenerating {num_samples} sample(s)...")
    print(f"Temperature: {temperature}, Top-k: {top_k}, Repetition penalty: {repetition_penalty}")
    print(f"Max new tokens: {max_new_tokens}")
    print("="*80)
    
    samples = []
    
    with torch.no_grad():
        for i in range(num_samples):
            # Encode prompt
            if prompt:
                context = torch.tensor(
                    tokenizer.encode(prompt),
                    dtype=torch.long,
                    device=device
                ).unsqueeze(0)
            else:
                # Start with a random character
                context = torch.tensor(
                    [[torch.randint(0, tokenizer.vocab_size, (1,)).item()]],
                    dtype=torch.long,
                    device=device
                )
            
            # Generate with repetition penalty
            output = model.generate(
                context,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                repetition_penalty=repetition_penalty
            )
            
            # Decode
            generated_text = tokenizer.decode(output[0].tolist())
            samples.append(generated_text)
            
            # Print sample
            print(f"\n{'='*80}")
            print(f"Sample {i+1}:")
            print(f"{'='*80}")
            print(generated_text)
    
    print(f"\n{'='*80}")
    
    return samples


def interactive_generation(checkpoint_path, config_override=None):
    """
    Interactive text generation
    
    Args:
        checkpoint_path: Path to model checkpoint
        config_override: Dictionary with generation config overrides
    """
    # Load config from checkpoint
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']
    
    # Apply overrides
    if config_override:
        config['generation'].update(config_override)
    
    gen_config = config['generation']
    
    print("\n" + "="*80)
    print("Interactive Text Generation")
    print("="*80)
    print("Commands:")
    print("  'quit' or 'q' - Exit")
    print("  'config' - Show current generation config")
    print("  'temp <value>' - Set temperature")
    print("  'topk <value>' - Set top-k")
    print("  'tokens <value>' - Set max new tokens")
    print("="*80 + "\n")
    
    while True:
        prompt = input("\nEnter prompt (or command): ").strip()
        
        if prompt.lower() in ['quit', 'q']:
            print("Goodbye!")
            break
        
        if prompt.lower() == 'config':
            print(f"\nCurrent configuration:")
            print(f"  Temperature: {gen_config['temperature']}")
            print(f"  Top-k: {gen_config['top_k']}")
            print(f"  Max new tokens: {gen_config['max_new_tokens']}")
            continue
        
        if prompt.startswith('temp '):
            try:
                gen_config['temperature'] = float(prompt.split()[1])
                print(f"Temperature set to {gen_config['temperature']}")
            except:
                print("Invalid temperature value")
            continue
        
        if prompt.startswith('topk '):
            try:
                gen_config['top_k'] = int(prompt.split()[1])
                print(f"Top-k set to {gen_config['top_k']}")
            except:
                print("Invalid top-k value")
            continue
        
        if prompt.startswith('tokens '):
            try:
                gen_config['max_new_tokens'] = int(prompt.split()[1])
                print(f"Max new tokens set to {gen_config['max_new_tokens']}")
            except:
                print("Invalid token count")
            continue
        
        # Generate text
        samples = generate_text(
            checkpoint_path,
            prompt=prompt,
            max_new_tokens=gen_config['max_new_tokens'],
            temperature=gen_config['temperature'],
            top_k=gen_config['top_k'],
            repetition_penalty=gen_config.get('repetition_penalty', 1.0),
            num_samples=1
        )


def save_samples(samples, output_dir, prefix="sample"):
    """Save generated samples to file"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for i, sample in enumerate(samples):
        filename = f"{prefix}_{timestamp}_{i+1}.txt"
        filepath = os.path.join(output_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(sample)
        
        print(f"Sample saved to {filepath}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate text with Tiny-GPT")
    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--prompt',
        type=str,
        default="",
        help='Starting prompt for generation'
    )
    parser.add_argument(
        '--max_tokens',
        type=int,
        default=200,
        help='Maximum number of tokens to generate'
    )
    parser.add_argument(
        '--temperature',
        type=float,
        default=0.8,
        help='Sampling temperature'
    )
    parser.add_argument(
        '--top_k',
        type=int,
        default=40,
        help='Top-k sampling parameter'
    )
    parser.add_argument(
        '--repetition_penalty',
        type=float,
        default=None,
        help='Repetition penalty (None = use config value)'
    )
    parser.add_argument(
        '--num_samples',
        type=int,
        default=1,
        help='Number of samples to generate'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=None,
        help='Random seed for reproducibility'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )
    parser.add_argument(
        '--save',
        action='store_true',
        help='Save generated samples to file'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='outputs/samples',
        help='Directory to save samples'
    )
    
    args = parser.parse_args()
    
    if args.interactive:
        interactive_generation(args.checkpoint)
    else:
        samples = generate_text(
            args.checkpoint,
            prompt=args.prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            num_samples=args.num_samples,
            seed=args.seed
        )
        
        if args.save:
            save_samples(samples, args.output_dir)