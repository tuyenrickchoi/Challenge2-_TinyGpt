
import torch
import torch.nn as nn
import os
import time
from pathlib import Path
from tqdm import tqdm

from tokenizer import CharTokenizer, WordCharTokenizer, ByteBPETokenizer
from dataset import prepare_data, get_batch
from model import TinyGPT
from utils import (
    load_config, save_config, set_seed, get_device,
    save_checkpoint, load_checkpoint, cleanup_checkpoints,
    get_lr, format_time, AverageMeter
)


@torch.no_grad()
def estimate_loss(model, data, config, device):
    """Estimate loss on dataset"""
    model.eval()
    losses = []
    
    for _ in range(config['training']['eval_iters']):
        x, y = get_batch(
            data,
            config['model']['block_size'],
            config['training']['batch_size'],
            device
        )
        _, loss = model(x, y)
        losses.append(loss.item())
    
    model.train()
    return sum(losses) / len(losses)


def calculate_perplexity(loss):
    """Calculate perplexity from loss"""
    return torch.exp(torch.tensor(loss)).item()


def train(config_path, resume_from=None):
    """
    Main training function
    
    Args:
        config_path: Path to configuration file
        resume_from: Path to checkpoint to resume from
    """
    # Load configuration
    config = load_config(config_path)
    
    # Set seed
    set_seed(config['seed'])
    
    # Get device
    device = get_device(config['device'])
    
    # Create output directories
    os.makedirs(config['checkpoint']['save_dir'], exist_ok=True)
    os.makedirs(config['output']['samples_dir'], exist_ok=True)
    os.makedirs(config['output']['log_dir'], exist_ok=True)
    
    # Load and prepare data
    print("Loading data...")
    with open(config['data']['raw_path'], 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"Text length: {len(text):,} characters")
    
    # Initialize tokenizer based on config
    tokenizer_type = config['data'].get('tokenizer_type', 'char')
    print(f"\nUsing {tokenizer_type} tokenizer...")
    
    if tokenizer_type == 'wordchar':
        min_word_freq = config['data'].get('tokenizer_min_word_freq', 2)
        tokenizer = WordCharTokenizer(min_word_freq=min_word_freq)
        print(f"  Min word frequency: {min_word_freq}")
    elif tokenizer_type == 'bytebpe':
        target_vocab = config['data'].get('tokenizer_vocab_size', 1500)
        min_freq = config['data'].get('tokenizer_min_pair_freq', 2)
        tokenizer = ByteBPETokenizer(vocab_size=target_vocab, min_frequency=min_freq)
        print(f"  Target vocab size: {target_vocab}")
        print(f"  Min pair frequency: {min_freq}")
    else:
        tokenizer = CharTokenizer()
    
    tokenizer.train(text)
    tokenizer.save(os.path.join(config['data']['processed_path'], 'tokenizer.pkl'))
    
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    
    # Update config with vocab size
    config['model']['vocab_size'] = tokenizer.vocab_size
    
    # Prepare training and validation data
    train_data, val_data = prepare_data(
        text,
        tokenizer,
        config['data']['train_split']
    )
    
    print(f"Train data size: {len(train_data):,} tokens")
    print(f"Val data size: {len(val_data):,} tokens")
    
    # Initialize model
    print("\nInitializing model...")
    model = TinyGPT(config['model']).to(device)
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate'],
        betas=(0.9, 0.95),
        weight_decay=0.1
    )
    
    # Resume from checkpoint if specified
    start_iter = 0
    if resume_from is not None:
        start_iter, _ = load_checkpoint(resume_from, model, optimizer)
    
    # Training loop
    print("\nStarting training...")
    print(f"Max iterations: {config['training']['max_iters']}")
    
    model.train()
    loss_meter = AverageMeter()
    start_time = time.time()
    
    for iteration in range(start_iter, config['training']['max_iters']):
        # Update learning rate
        lr = get_lr(iteration, config)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        
        # Get batch
        x, y = get_batch(
            train_data,
            config['model']['block_size'],
            config['training']['batch_size'],
            device
        )
        
        # Forward pass
        logits, loss = model(x, y)
        
        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        # Gradient clipping
        if config['training']['grad_clip'] > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                config['training']['grad_clip']
            )
        
        optimizer.step()
        
        # Update metrics
        loss_meter.update(loss.item())
        
        # Logging
        if (iteration + 1) % config['training']['log_interval'] == 0:
            elapsed = time.time() - start_time
            print(f"Iter {iteration+1}/{config['training']['max_iters']} | "
                  f"Loss: {loss_meter.avg:.4f} | "
                  f"LR: {lr:.6f} | "
                  f"Time: {format_time(elapsed)}")
            loss_meter.reset()
        
        # Evaluation
        if (iteration + 1) % config['training']['eval_interval'] == 0:
            print("\nEvaluating...")
            train_loss = estimate_loss(model, train_data, config, device)
            val_loss = estimate_loss(model, val_data, config, device)
            
            train_ppl = calculate_perplexity(train_loss)
            val_ppl = calculate_perplexity(val_loss)
            
            print(f"Train Loss: {train_loss:.4f} | Train PPL: {train_ppl:.2f}")
            print(f"Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f}\n")
            
            # Save evaluation results
            eval_path = os.path.join(
                config['output']['log_dir'],
                f'eval_{iteration+1}.txt'
            )
            with open(eval_path, 'w') as f:
                f.write(f"Iteration: {iteration+1}\n")
                f.write(f"Train Loss: {train_loss:.4f}\n")
                f.write(f"Train Perplexity: {train_ppl:.2f}\n")
                f.write(f"Val Loss: {val_loss:.4f}\n")
                f.write(f"Val Perplexity: {val_ppl:.2f}\n")
        
        # Save checkpoint
        if (iteration + 1) % config['checkpoint']['save_interval'] == 0:
            checkpoint_path = os.path.join(
                config['checkpoint']['save_dir'],
                f"checkpoint_{iteration+1}.pt"
            )
            save_checkpoint(
                model, optimizer, config,
                iteration + 1, loss.item(),
                checkpoint_path
            )
            
            # Cleanup old checkpoints
            cleanup_checkpoints(
                config['checkpoint']['save_dir'],
                config['checkpoint']['keep_last_n']
            )
    
    # Save final checkpoint
    final_path = os.path.join(
        config['checkpoint']['save_dir'],
        "checkpoint_final.pt"
    )
    save_checkpoint(
        model, optimizer, config,
        config['training']['max_iters'],
        loss.item(),
        final_path
    )
    
    # Save final config
    save_config(
        config,
        os.path.join(config['checkpoint']['save_dir'], 'config.yaml')
    )
    
    total_time = time.time() - start_time
    print(f"\nTraining completed in {format_time(total_time)}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Tiny-GPT")
    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Path to configuration file'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume from'
    )
    
    args = parser.parse_args()
    
    train(args.config, args.resume)