"""Lesson 07 exercise: causal self-attention, one head and then several heads.

Fill in every TODO, then run:
    python lesson07_exercise.py
Predict every tensor shape in your head before you run.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Head(nn.Module):
    """One head of causal self-attention."""

    def __init__(self, C, head_size, block_size):
        super().__init__()
        # TODO 1: create three layers  self.key, self.query, self.value = nn.Linear(C, head_size, bias=False)
        #         and register the mask:
        #         self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.key=nn.Linear(C,head_size,bias=False)
        self.query=nn.Linear(C,head_size,bias=False)
        self.value=nn.Linear(C,head_size,bias=False)
        self.register_buffer("tril",torch.tril(torch.ones(block_size,block_size)))

    def forward(self, x):
        """x: (B, T, C). Return (out, weights): out is (B, T, head_size), weights is (B, T, T)."""
        B, T, C = x.shape

        # TODO 2: q, k, v from the three layers, each (B, T, head_size)
        q=self.query(x)
        k=self.key(x)
        v=self.value(x)

        # TODO 3: scores = q @ k.transpose(-2, -1), then multiply by head_size ** -0.5   -> (B, T, T)
        transpose_k=k.transpose(-2,-1)
        scores=q@transpose_k
        scores=scores*(k.shape[-1]**-0.5)

        # TODO 4: hide the future. scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        scores=scores.masked_fill(self.tril[:T,:T]==0,float("-inf"))

        # TODO 5: weights = F.softmax(scores, dim=-1)
        weights=F.softmax(scores,dim=-1)

        # TODO 6: out = weights @ v    -> (B, T, head_size)

        out=weights@v

        return out,weights


class MultiHeadAttention(nn.Module):
    def __init__(self, C, num_heads, block_size):
        super().__init__()
        # TODO 7a: head_size = C // num_heads
        #          self.heads = nn.ModuleList([Head(C, head_size, block_size) for _ in range(num_heads)])
        #          self.proj  = nn.Linear(C, C)
        head_size=C//num_heads
        self.heads=nn.ModuleList([Head(C,head_size,block_size) for _ in range(num_heads)])
        self.proj=nn.Linear(C,C)

    def forward(self, x):
        """x: (B, T, C) -> (B, T, C)"""
        # TODO 7b: outs = [head(x)[0] for head in self.heads]   (keep only the output, not the weights)
        #          join them with torch.cat(outs, dim=-1), then apply self.proj
        outs=[head(x)[0] for head in self.heads]
        outs=torch.cat(outs,dim=-1)
        return(self.proj(outs))
        


def run_checks():
    torch.manual_seed(0)
    B, T, C, block_size = 2, 6, 16, 8

    head = Head(C, 4, block_size)
    x = torch.randn(B, T, C)
    out, w = head(x)
    assert out.shape == (B, T, 4), f"out shape {tuple(out.shape)}"
    assert w.shape == (B, T, T), f"weights shape {tuple(w.shape)}"
    print("ok  Head shapes", tuple(out.shape), tuple(w.shape))

    assert torch.allclose(w.sum(dim=-1), torch.ones(B, T), atol=1e-5), "each weight row must sum to 1"
    future = torch.triu(torch.ones(T, T), diagonal=1).bool()
    assert (w[:, future] == 0).all(), "attention weight on future tokens must be 0"
    print("ok  weights sum to 1 and ignore the future")

    uniform = torch.tril(torch.ones(T, T))
    uniform = (uniform / uniform.sum(dim=1, keepdim=True)).expand(B, T, T)
    assert not torch.allclose(w, uniform, atol=1e-3), "weights should depend on the data, not be plain averages"
    print("ok  weights are content-dependent (not the Lesson 06 average)")

    ref = F.scaled_dot_product_attention(head.query(x), head.key(x), head.value(x), is_causal=True)
    assert torch.allclose(out, ref, atol=1e-5), "your output differs from PyTorch's built-in attention"
    print("ok  matches F.scaled_dot_product_attention")

    x2 = x.clone()
    x2[:, -1, :] += 10.0
    out2, _ = head(x2)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-5), "future leaked into earlier positions!"
    print("ok  changing the last token leaves earlier outputs unchanged")

    mha = MultiHeadAttention(C, 4, block_size)
    y = mha(x)
    assert y.shape == (B, T, C), f"multi-head output {tuple(y.shape)}"
    n_params = sum(p.numel() for p in mha.parameters())
    assert n_params == 1040, f"expected 1040 parameters (4 heads x 192 + projection 272), got {n_params}"
    y2 = mha(x2)
    assert torch.allclose(y[:, :-1], y2[:, :-1], atol=1e-5), "multi-head leaked the future"
    print(f"ok  MultiHeadAttention shape {tuple(y.shape)}, {n_params} parameters, no future leak")

    print("\nAll checks passed. Now answer the questions in lesson07_attention.md")


if __name__ == "__main__":
    run_checks()