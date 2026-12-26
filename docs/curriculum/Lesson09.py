"""Lesson 09 exercise: the full GPT.

Fill in every TODO, then run:
    python lesson09_exercise.py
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


# ---- your code --------------------------------------------------------------
# TODO 1: turn this into a dataclass (put @dataclass on the line above `class`) and give every field
#         a type and a default:
#           vocab_size=756, block_size=64, n_embd=64, n_head=4, n_layer=4, dropout=0.0, tie_weights=False
@dataclass
class GPTConfig:
    vocab_size: int=756
    block_size:int=64
    n_embd:int=64
    n_head:int=4
    n_layer:int =4
    dropout:float=0.0
    tie_weights:bool=False
    

class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        # TODO 2: create these layers (names matter, the checks use them):
        #   self.token_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        #   self.pos_emb   = nn.Embedding(cfg.block_size, cfg.n_embd)
        #   self.blocks    = nn.Sequential(*[Block(cfg.n_embd, cfg.n_head, cfg.block_size, cfg.dropout)
        #                                    for _ in range(cfg.n_layer)])
        #   self.ln_f      = nn.LayerNorm(cfg.n_embd)
        #   self.lm_head   = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # then, if cfg.tie_weights:  self.lm_head.weight = self.token_emb.weight
        # finally apply your init rule to every layer:  self.apply(self._init_weights)
        self.token_emb=nn.Embedding(self.cfg.vocab_size,self.cfg.n_embd)
        self.pos_emb=nn.Embedding(self.cfg.block_size,self.cfg.n_embd)
        self.blocks=nn.Sequential(
            *[Block(self.cfg.n_embd,self.cfg.n_head,self.cfg.block_size,self.cfg.dropout) for _ in range(self.cfg.n_layer)]
        )
        self.ln_f=nn.LayerNorm(self.cfg.n_embd)
        self.lm_head=nn.Linear(self.cfg.n_embd,self.cfg.vocab_size,bias=False)
        if self.cfg.tie_weights:
            self.lm_head.weight=self.token_emb.weight
        

        self.apply(self._init_weights)



    def _init_weights(self, module):
        # TODO 4: if module is an nn.Linear or nn.Embedding:
        #            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        #         and if it is an nn.Linear that has a bias (module.bias is not None):
        #            nn.init.zeros_(module.bias)

        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        """idx: (B, T) long. Return (logits, loss). logits is (B, T, V). loss is None when targets is None.
        Steps:
          B, T = idx.shape
          assert T <= self.cfg.block_size, "sequence longer than block_size"
          tok = self.token_emb(idx)                                   (B, T, C)
          pos = self.pos_emb(torch.arange(T, device=idx.device))      (T, C)
          x = tok + pos
          x = self.blocks(x);  x = self.ln_f(x);  logits = self.lm_head(x)
          loss: reshape logits to (B*T, V) and targets to (B*T) and use F.cross_entropy"""
        # TODO 3
        B,T=idx.shape
        assert T<=self.cfg.block_size,"sequence longer than block_size"
        tok=self.token_emb(idx)
        pos=self.pos_emb(torch.arange(T,device=idx.device))
        x=tok+pos
        x=self.blocks(x)
        x=self.ln_f(x)
        logits=self.lm_head(x)
        loss = None
        if targets is not None:
            B, T, V = logits.shape
            loss = F.cross_entropy(logits.view(B * T, V), targets.view(B * T))
        return logits, loss



def expected_param_count(cfg):
    """Count the parameters with a FORMULA (no model needed). From the lesson:
         token embedding   V * C
         position embedding block_size * C
         blocks            n_layer * (12*C**2 + 10*C)
         final LayerNorm   2 * C
         lm_head           C * V      (subtract V * C if cfg.tie_weights, the shared matrix counts once)"""
    # TODO 5
    V, C = cfg.vocab_size, cfg.n_embd
    total = V*C + cfg.block_size*C + cfg.n_layer*(12*C**2 + 10*C) + 2*C + C*V
    if cfg.tie_weights:
        total -= V*C
    return total


def overfit_one_batch(model, idx, targets, steps, lr):
    """The first sanity test for any model: train on ONE small batch until it memorizes it.
    Use torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0).
    Each step: logits, loss = model(idx, targets) -> opt.zero_grad() -> loss.backward() -> opt.step().
    Return (first_loss, last_loss) as Python floats (the loss on step 0, and on the final step)."""
    # TODO 6
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.0)
    for step in range(steps):
        logits,loss=model(idx,targets)
        if step==0:
            first_loss=loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()

    return first_loss,loss.item()


def run_checks():
    import math

    torch.manual_seed(0)

    d = GPTConfig()
    assert (d.vocab_size, d.block_size, d.n_embd, d.n_head, d.n_layer, d.dropout, d.tie_weights) == (
        756, 64, 64, 4, 4, 0.0, False), "GPTConfig defaults are wrong"
    print("ok  GPTConfig defaults")

    cfg = GPTConfig(vocab_size=34, block_size=16, n_embd=32, n_head=4, n_layer=2)
    model = GPT(cfg)
    idx = torch.randint(0, 34, (2, 10))
    logits, loss = model(idx)
    assert logits.shape == (2, 10, 34), f"logits shape {tuple(logits.shape)}"
    assert loss is None, "loss must be None when no targets are given"
    print("ok  forward without targets:", tuple(logits.shape))

    targets = torch.randint(0, 34, (2, 10))
    _, loss = model(idx, targets)
    assert loss.dim() == 0
    assert abs(loss.item() - math.log(34)) < 0.15, (
        f"starting loss {loss.item():.3f} should be close to ln(V) = {math.log(34):.3f}; check _init_weights")
    std = model.token_emb.weight.std().item()
    assert abs(std - 0.02) < 0.005, f"token embedding std {std:.4f} should be about 0.02"
    print(f"ok  starting loss {loss.item():.3f} (ln V = {math.log(34):.3f}), weight std {std:.3f}")

    n = sum(p.numel() for p in model.parameters())
    assert n == expected_param_count(cfg), f"model has {n}, your formula says {expected_param_count(cfg)}"
    assert n == 27968, f"expected 27968 parameters for this config, got {n}"
    print(f"ok  parameter count {n} matches your formula")

    tied_cfg = GPTConfig(vocab_size=34, block_size=16, n_embd=32, n_head=4, n_layer=2, tie_weights=True)
    tied = GPT(tied_cfg)
    assert tied.lm_head.weight is tied.token_emb.weight, "tie_weights=True must share the weight tensor"
    nt = sum(p.numel() for p in tied.parameters())
    assert nt == 27968 - 34 * 32 == expected_param_count(tied_cfg), f"tied model has {nt} parameters"
    print(f"ok  weight tying saves V*C = {34 * 32} parameters ({nt} total)")

    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % 34
    assert torch.allclose(model(idx)[0][:, :-1], model(idx2)[0][:, :-1], atol=1e-5), "future leaked"
    print("ok  changing the last token leaves earlier logits unchanged")

    raised = False
    try:
        model(torch.zeros(1, cfg.block_size + 1, dtype=torch.long))
    except (AssertionError, IndexError):
        raised = True
    assert raised, "inputs longer than block_size should be rejected"
    print("ok  sequences longer than block_size are rejected")

    small = GPT(GPTConfig(vocab_size=10, block_size=16, n_embd=32, n_head=4, n_layer=2))
    pattern = (torch.arange(16).unsqueeze(0) + torch.arange(4).unsqueeze(1)) % 10
    first, last = overfit_one_batch(small, pattern, (pattern + 1) % 10, steps=200, lr=3e-3)
    assert last < 0.25 * first, f"the model could not memorize one batch: {first:.3f} -> {last:.3f}"
    print(f"ok  overfit one batch: loss {first:.3f} -> {last:.3f}")

    print("\nAll checks passed. Now answer the questions in lesson09_full_gpt.md")


if __name__ == "__main__":
    run_checks()