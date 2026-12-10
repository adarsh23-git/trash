"""Lesson 08 exercise: the Pre-LN transformer block.

Fill in every TODO, then run:
    python lesson08_exercise.py
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---- given: your finished Lesson 07 attention (do not change) ---------------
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


# ---- your code --------------------------------------------------------------
class FeedForward(nn.Module):
    def __init__(self, C, dropout=0.0):
        super().__init__()
        # TODO 1: self.net = nn.Sequential( Linear(C, 4*C), GELU, Linear(4*C, C), Dropout(dropout) )
        #         keep exactly this order: the checks use self.net[2] as the second Linear layer
        self.net=nn.Sequential(
            nn.Linear(C,4*C),
            nn.GELU(),
            nn.Linear(4*C,C),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # TODO 2: apply self.net
        return self.net(x)


def layer_norm_by_hand(x, eps=1e-5):
    """Normalize over the LAST dimension: (x - mean) / sqrt(var + eps).
    mean = x.mean(dim=-1, keepdim=True);  var = x.var(dim=-1, keepdim=True, unbiased=False)
    No learnable scale or shift here."""
    # TODO 3
    mean=x.mean(dim=-1,keepdim=True)
    var=x.var(dim=-1,keepdim=True,unbiased=False)
    return (x-mean)/torch.sqrt(var+eps)


class Block(nn.Module):
    def __init__(self, C, num_heads, block_size, dropout=0.0):
        super().__init__()
        # TODO 4: self.ln1 = nn.LayerNorm(C)
        #         self.attn = MultiHeadAttention(C, num_heads, block_size)
        #         self.ln2 = nn.LayerNorm(C)
        #         self.ffn  = FeedForward(C, dropout)
        self.ln1=nn.LayerNorm(C)
        self.attn=MultiHeadAttention(C,num_heads,block_size)
        self.ln2=nn.LayerNorm(C)
        self.ffn=FeedForward(C,dropout)

    def forward(self, x):
        """Pre-LN:  x = x + attn(ln1(x));  x = x + ffn(ln2(x));  return x"""
        # TODO 5
        x=x+self.attn(self.ln1(x))
        x=x+self.ffn(self.ln2(x))
        return x


def stack_blocks(num_layers, C, num_heads, block_size):
    """Return nn.Sequential(*[Block(...) for _ in range(num_layers)])"""
    # TODO 6
    return nn.Sequential(*[Block(C,num_heads,block_size) for _ in range(num_layers)])


def run_checks():
    torch.manual_seed(0)
    B, T, C, heads, block_size = 2, 6, 16, 4, 8
    x = torch.randn(B, T, C)

    ffn = FeedForward(C)
    assert ffn(x).shape == (B, T, C)
    assert isinstance(ffn.net[2], nn.Linear) and ffn.net[2].in_features == 4 * C
    print("ok  FeedForward  shape", tuple(ffn(x).shape))

    mine = layer_norm_by_hand(x)
    assert mine.shape == x.shape
    assert torch.allclose(mine, F.layer_norm(x, (C,)), atol=1e-5), "differs from F.layer_norm"
    assert torch.allclose(mine, nn.LayerNorm(C)(x), atol=1e-5), "differs from nn.LayerNorm at initialization"
    assert torch.allclose(mine.mean(dim=-1), torch.zeros(B, T), atol=1e-5)
    print("ok  layer_norm_by_hand matches PyTorch (each token now has mean 0)")

    block = Block(C, heads, block_size)
    y = block(x)
    assert y.shape == (B, T, C), f"block output {tuple(y.shape)}"
    n_params = sum(p.numel() for p in block.parameters())
    assert n_params == 3232, f"expected 3232 parameters (attention 1040 + ffn 2128 + 2 LayerNorms 64), got {n_params}"
    print(f"ok  Block shape {tuple(y.shape)}, {n_params} parameters")

    with torch.no_grad():
        block.attn.proj.weight.zero_()
        block.attn.proj.bias.zero_()
        block.ffn.net[2].weight.zero_()
        block.ffn.net[2].bias.zero_()
    assert torch.allclose(block(x), x, atol=1e-6), "with both sublayers zeroed the block must return x (residual)"
    print("ok  residual connections: zeroed sublayers give back x unchanged")

    stack = stack_blocks(3, C, heads, block_size)
    s = stack(x)
    assert s.shape == (B, T, C)
    assert sum(p.numel() for p in stack.parameters()) == 3 * 3232
    x2 = x.clone()
    x2[:, -1, :] += 10.0
    assert torch.allclose(s[:, :-1], stack(x2)[:, :-1], atol=1e-5), "the future leaked through the stack!"
    print(f"ok  stack of 3 blocks: shape {tuple(s.shape)}, {3 * 3232} parameters, no future leak")

    print("\nAll checks passed. Now answer the questions in lesson08_transformer_block.md")


if __name__ == "__main__":
    run_checks()