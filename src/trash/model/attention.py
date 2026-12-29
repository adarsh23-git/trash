"""Causal multi-head self-attention.

Filled in during Lesson 07.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- given: your finished Lesson 07 and 08 code (do not change) -------------
class Head(nn.Module):
    def __init__(self, C, head_size, block_size):
        super().__init__()
        self.key = nn.Linear(C, head_size, bias=False)
        self.query = nn.Linear(C, head_size, bias=False)
        self.value = nn.Linear(C, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)
        scores = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)
        scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return weights @ v, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, C, num_heads, block_size):
        super().__init__()
        head_size = C // num_heads
        self.heads = nn.ModuleList([Head(C, head_size, block_size) for _ in range(num_heads)])
        self.proj = nn.Linear(C, C)

    def forward(self, x):
        out = torch.cat([head(x)[0] for head in self.heads], dim=-1)
        return self.proj(out)