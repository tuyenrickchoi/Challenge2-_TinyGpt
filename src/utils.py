"""
Utility functions for Tiny-GPT
"""
import torch
import yaml
import os
import random
import numpy as np
from pathlib import Path


def _convert_numeric_strings(obj):
    """Recursively convert string representations of numbers to actual numbers"""
    if isinstance(obj, dict):
        return {k: _convert_numeric_strings(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numeric_strings(item) for item in obj]
    elif isinstance(obj, str):
        # Try to convert string to float or int
        # Only convert if it looks like a number (not a path, name, etc.)
        try:
            # Try float first (handles scientific notation like "3e-4", decimals, etc.)
            float_val = float(obj)
            # If it's actually an integer, return int instead
            if float_val.is_integer():
                return int(float_val)
            return float_val
        except (ValueError, AttributeError):
            # If conversion fails, return original string
            return obj
    else:
        return obj


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    # Convert any string numbers to actual numbers
    config = _convert_numeric_strings(config)
    return config


def save_config(config, save_path):
    """Save configuration to YAML file"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_name='cuda'):
    """Get torch device"""
    if device_name == 'cuda' and torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")
    return device


def count_parameters(model):
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(model, optimizer, config, iteration, loss, save_path):
    """Save model checkpoint"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    checkpoint = {
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
        'loss': loss,
    }
    torch.save(checkpoint, save_path)
    print(f"Checkpoint saved to {save_path}")


def load_checkpoint(checkpoint_path, model, optimizer=None):
    """Load model checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    iteration = checkpoint.get('iteration', 0)
    loss = checkpoint.get('loss', None)
    
    print(f"Checkpoint loaded from {checkpoint_path}")
    print(f"Iteration: {iteration}, Loss: {loss}")
    
    return iteration, loss


def cleanup_checkpoints(checkpoint_dir, keep_last_n=3):
    """Keep only the last N checkpoints"""
    checkpoint_files = sorted(Path(checkpoint_dir).glob("checkpoint_*.pt"))
    
    if len(checkpoint_files) > keep_last_n:
        for ckpt_file in checkpoint_files[:-keep_last_n]:
            ckpt_file.unlink()
            print(f"Removed old checkpoint: {ckpt_file}")


def get_lr(iteration, config):
    """
    Learning rate schedule with warmup and cosine decay
    
    Args:
        iteration: Current iteration
        config: Training configuration
    """
    warmup_iters = config['training']['warmup_iters']
    lr_decay_iters = config['training']['lr_decay_iters']
    learning_rate = config['training']['learning_rate']
    min_lr = config['training']['min_lr']
    
    # Warmup
    if iteration < warmup_iters:
        return learning_rate * iteration / warmup_iters
    
    # Cosine decay
    if iteration > lr_decay_iters:
        return min_lr
    
    decay_ratio = (iteration - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + np.cos(np.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def format_time(seconds):
    """Format seconds to human readable time"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class AverageMeter:
    """Compute and store the average and current value"""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


if __name__ == "__main__":
    # Test utilities
    config = {
        'training': {
            'learning_rate': 3e-4,
            'warmup_iters': 100,
            'lr_decay_iters': 5000,
            'min_lr': 3e-5
        }
    }
    
    # Test learning rate schedule
    for i in [0, 50, 100, 1000, 5000, 6000]:
        lr = get_lr(i, config)
        print(f"Iteration {i}: lr = {lr:.6f}")
    
    # Test average meter
    meter = AverageMeter()
    for i in range(10):
        meter.update(i)
    print(f"\nAverage: {meter.avg}")