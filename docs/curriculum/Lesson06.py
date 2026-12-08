"""Lesson 06 exercise: use ALL earlier tokens by averaging, and meet the tril / softmax mask trick.

Fill in every TODO, then run:
    python lesson06_exercise.py
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

TEXT = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.
"""


# ---- given helpers (do not change) ------------------------------------------
def build_vocab(text):
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def unigram_entropy(text):
    """Loss of a model that ignores context completely (just character frequencies)."""
    n = len(text)
    return -sum((text.count(c) / n) * math.log(text.count(c) / n) for c in set(text))


# ---- Part 1: averaging the past ---------------------------------------------
def average_loop(x):
    """x: (T, C). Return out of shape (T, C) where out[t] = mean of x[0..t] (inclusive).
    Use a loop over t, x[:t+1].mean(dim=0), and torch.stack."""
    T=x.shape[0]
    out=[]
    for i in range(T):
        out.append(x[:i+1].mean(dim=0))
    return torch.stack(out)



def average_matrix(x):
    """Same result with NO loop. x: (T, C).
    W = torch.tril(torch.ones(T, T)); divide each row by its sum (keepdim=True); return W @ x"""
    dim=x.shape[0]
    w=torch.tril(torch.ones(dim,dim))
    w=w/w.sum(dim=1,keepdim=True)
    return w@x


def average_softmax(x):
    """Same result again, built the attention way. x: (T, C).
    scores = torch.zeros(T, T); mask = torch.tril(torch.ones(T, T)) == 0
    scores = scores.masked_fill(mask, float('-inf')); W = F.softmax(scores, dim=-1); return W @ x"""
    t=x.shape[0]
    scores=torch.zeros(t,t)
    mask=(torch.tril(torch.ones(t,t))==0)
    scores=scores.masked_fill(mask,float('-inf'))
    w=torch.softmax(scores,dim=-1)
    return w@x


def average_batched(x):
    """x: (B, T, C). Return (B, T, C) using ONE (T, T) weight matrix and a single @.
    Take T from x.shape[1]. Any of the two weight-building methods is fine."""
    T=x.shape[1]
    w=torch.tril(torch.ones(T,T))
    w=w/w.sum(dim=1,keepdim=True)
    return w@x
    

# ---- Part 2: a tiny model that sees the whole past --------------------------
class AvgModel(nn.Module):
    def __init__(self, V, C):
        super().__init__()
        # TODO 5: create self.embed = nn.Embedding(V, C) and self.head = nn.Linear(C, V)
        self.embed=nn.Embedding(V,C)
        self.head=nn.Linear(C,V)


    def forward(self, idx):
        """idx: (B, T) long token ids. Return logits (B, T, V).
        Steps: embed -> average_batched -> head"""
        emb=self.embed(idx)
        avg=average_batched(emb)
        return self.head(avg)


def sequence_loss(logits, targets):
    """logits: (B, T, V), targets: (B, T). Reshape to (B*T, V) and (B*T,) with .view(...)
    and return F.cross_entropy."""
    B=logits.shape[0]
    T=logits.shape[1]
    V=logits.shape[2]
    logits_=logits.view(B*T,V)
    targets_=targets.view(B*T)
    return F.cross_entropy(logits_,targets_)


def train_avg(ids, V, C=16, lr=0.05, steps=300, seed=0):
    """Train AvgModel on the whole text as ONE sequence (batch size 1).
    idx = ids[:-1].unsqueeze(0), targets = ids[1:].unsqueeze(0), both shape (1, T).
    Use torch.manual_seed(seed) before creating the model and torch.optim.AdamW(model.parameters(),
    lr=lr, weight_decay=0.0). Each step: logits -> sequence_loss -> zero_grad -> backward -> step.
    Return (model, start_loss, final_loss): the loss on the very first step and the loss on the last
    step, both as Python floats."""
    idx=ids[:-1].unsqueeze(0)
    targets=ids[1:].unsqueeze(0)
    torch.manual_seed(seed)
    model=AvgModel(V,C)
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.0)
    
    for i in range(steps):
        
        pred=model(idx)
        loss=sequence_loss(pred,targets)
        if i==0:
            start_loss=loss.item()

        opt.zero_grad()

        loss.backward()

        opt.step()

    return model,start_loss,loss.item()
        



def run_checks():
    # Part 1
    x = torch.tensor([[1.0, 0.0], [3.0, 2.0], [5.0, 4.0]])
    expected = torch.tensor([[1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
    assert torch.allclose(average_loop(x), expected), "average_loop wrong"
    print("ok  average_loop")

    torch.manual_seed(0)
    r = torch.randn(6, 4)
    ref = average_loop(r)
    assert torch.allclose(average_matrix(r), ref, atol=1e-5), "average_matrix differs from the loop"
    print("ok  average_matrix")
    assert torch.allclose(average_softmax(r), ref, atol=1e-5), "average_softmax differs from the loop"
    print("ok  average_softmax")

    rb = torch.randn(2, 6, 4)
    out = average_batched(rb)
    assert out.shape == (2, 6, 4)
    assert torch.allclose(out[1], average_loop(rb[1]), atol=1e-5)
    print("ok  average_batched")

    # Part 2
    stoi, itos = build_vocab(TEXT)
    V = len(stoi)
    model = AvgModel(V, 16)
    idx = torch.randint(0, V, (2, 6))
    logits = model(idx)
    assert logits.shape == (2, 6, V), f"logits shape {tuple(logits.shape)}"
    idx2 = idx.clone()
    idx2[:, -1] = (idx2[:, -1] + 1) % V
    assert torch.allclose(logits[:, :-1], model(idx2)[:, :-1], atol=1e-6), "the future leaked into earlier positions!"
    print("ok  AvgModel shapes, and changing the last token does not change earlier outputs")

    zero_loss = sequence_loss(torch.zeros(2, 6, V), torch.randint(0, V, (2, 6)))
    assert abs(zero_loss.item() - math.log(V)) < 1e-5
    print(f"ok  sequence_loss (equal logits give ln(V) = {zero_loss.item():.3f})")

    ids = torch.tensor([stoi[c] for c in TEXT], dtype=torch.long)
    _, start, final = train_avg(ids, V)
    assert start < math.log(V) + 1.0, f"starting loss {start:.3f} should be near ln(V) = {math.log(V):.3f}"
    assert final < start - 0.3, f"loss should fall: {start:.3f} -> {final:.3f}"
    print(f"ok  train_avg  loss {start:.3f} -> {final:.3f}")
    print(f"    reference: ignoring context entirely gives {unigram_entropy(TEXT):.3f}; "
          f"below that means the model really uses the past")

    print("\nAll checks passed. Now answer the questions in lesson06_context_averaging.md")


if __name__ == "__main__":
    run_checks()