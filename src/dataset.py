"""
Dataset utilities for Tiny-GPT
"""
import torch
import numpy as np


def prepare_data(text, tokenizer, train_split=0.9):
    """
    Prepare training and validation data from text
    
    Args:
        text: Raw text string
        tokenizer: Tokenizer instance
        train_split: Fraction of data to use for training (default: 0.9)
    
    Returns:
        train_data: Tensor of token indices for training
        val_data: Tensor of token indices for validation
    """
    # Encode text to token indices
    data = tokenizer.encode(text)
    data = torch.tensor(data, dtype=torch.long)
    
    # Split into train and validation
    n = int(train_split * len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    return train_data, val_data


def get_batch(data, block_size, batch_size, device):
    """
    Get a random batch of data for training
    
    Args:
        data: Tensor of token indices [N]
        block_size: Context length (sequence length)
        batch_size: Number of sequences in batch
        device: Device to place tensors on
    
    Returns:
        x: Input sequences [batch_size, block_size]
        y: Target sequences [batch_size, block_size]
    """
    # Generate random starting indices
    ix = torch.randint(len(data) - block_size, (batch_size,))
    
    # Create sequences
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    
    # Move to device
    x, y = x.to(device), y.to(device)
    
    return x, y


class TextDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset for text data
    """
    
    def __init__(self, data, block_size):
        """
        Args:
            data: Tensor of token indices
            block_size: Context length
        """
        self.data = data
        self.block_size = block_size
    
    def __len__(self):
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx):
        x = self.data[idx:idx+self.block_size]
        y = self.data[idx+1:idx+self.block_size+1]
        return x, y
