"""Transformer block: attention + feed-forward with residuals and LayerNorm.

Filled in during Lesson 08.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
from trash.model.attention import MultiHeadAttention




class FeedForward(nn.Module):
    def __init__(self, C, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(C, 4 * C), nn.GELU(), nn.Linear(4 * C, C), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, C, num_heads, block_size, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(C)
        self.attn = MultiHeadAttention(C, num_heads, block_size)
        self.ln2 = nn.LayerNorm(C)
        self.ffn = FeedForward(C, dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x    