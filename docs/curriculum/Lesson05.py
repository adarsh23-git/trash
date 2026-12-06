"""Lesson 05 exercise: a neural bigram model trained with gradient descent.

Fill in every TODO, then run:
    python lesson05_exercise.py
"""
import math

import torch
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


def counting_loss(ids, V):
    """Loss of the counting model WITHOUT smoothing: the best a bigram table can do on this text."""
    counts = torch.zeros(V, V)
    for a, b in zip(ids[:-1].tolist(), ids[1:].tolist()):
        counts[a, b] += 1
    probs = counts / counts.sum(dim=1, keepdim=True).clamp(min=1)
    p = probs[ids[:-1], ids[1:]]
    return -p.log().mean().item()


# ---- your code --------------------------------------------------------------
def init_params(V, seed=0):
    """Return W: a (V, V) tensor of small random numbers (randn * 0.01) with requires_grad=True.
    Use a torch.Generator with manual_seed(seed) so results repeat:
        g = torch.Generator().manual_seed(seed);  torch.randn(V, V, generator=g)"""
    g=torch.Generator().manual_seed(seed)
    w=torch.randn(V,V,generator=g)*0.01
    w.requires_grad_()
    return w


def forward(W, x):
    """x is a 1-D long tensor of token ids (N,). Return the logits (N, V): row x[i] of W for each i."""
    return W[x]


    

def loss_fn(logits, y):
    """Cross-entropy between logits (N, V) and target ids y (N,). Use F.cross_entropy
    (it expects RAW logits, not probabilities)."""
    return F.cross_entropy(logits,y)


def train_sgd(ids, V, lr, steps):
    """Full-batch training with a MANUAL update. x = ids[:-1], y = ids[1:].
    Each step: logits -> loss -> W.grad = None -> backward -> inside torch.no_grad(): W -= lr * W.grad
    Return (W, final_loss as a Python float)."""
    w=init_params(V)
    x=ids[:-1]
    y=ids[1:]

    for _ in range(steps):
        logits=forward(w,x)
        loss=loss_fn(logits,y)
        w.grad=None
        loss.backward()

        with torch.no_grad():
            w-=lr*w.grad

    return w,loss.item()

def train_adamw(ids, V, lr, steps):
    """Same as train_sgd but let an optimizer do the update:
        opt = torch.optim.AdamW([W], lr=lr, weight_decay=0.0)
        each step: logits -> loss -> opt.zero_grad() -> loss.backward() -> opt.step()
    Return (W, final_loss as a Python float)."""
    w=init_params(V)
    x=ids[:-1]
    y=ids[1:]
    opt=torch.optim.AdamW([w],lr=lr,weight_decay=0.0)

    for _ in range(steps):
        logits=forward(w,x)
        loss=loss_fn(logits,y)
        opt.zero_grad()
        loss.backward()

        opt.step()

    return w,loss.item()
    


def train_minibatch(ids, V, lr, steps, batch_size, seed=0):
    """Mini-batch training with AdamW (weight_decay=0.0). Each step, pick `batch_size` random
    positions i in [0, len(ids) - 1) with torch.randint (use a seeded Generator), and train on
    x = ids[i], y = ids[i + 1].  Return W."""
 
    w=init_params(V)
    opt=torch.optim.AdamW([w],lr=lr,weight_decay=0.0)
    g = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        i = torch.randint(0, len(ids) - 1, (3,), generator=g)
        x=ids[i]
        y=ids[i+1]
        logits=forward(w,x)
        loss=loss_fn(logits,y)
        opt.zero_grad()
        loss.backward()

        opt.step()

    return w


def generate(W, start_id, n, seed=0):
    """Return a list of n + 1 token ids. Start from start_id. Each step: softmax the row of W for
    the last token, sample with torch.multinomial(probs, 1, generator=g).item(), append.
    Wrap the loop in `with torch.no_grad():`."""
    g=torch.Generator().manual_seed(seed)
    out=[start_id]

    with torch.no_grad():
        for _ in range(n):
            last=out[-1]

            probs=F.softmax(W[last],dim=-1)
            next_id=torch.multinomial(probs,1,generator=g).item()
            out.append(next_id)

    return out


    


def run_checks():
    stoi, itos = build_vocab(TEXT)
    V = len(stoi)
    ids = torch.tensor([stoi[c] for c in TEXT], dtype=torch.long)
    x, y = ids[:-1], ids[1:]
    best = counting_loss(ids, V)
    print(f"    reference: uniform guess = {math.log(V):.3f}, counting WITHOUT smoothing = {best:.3f}")

    W = init_params(V)
    assert W.shape == (V, V) and W.requires_grad, "W must be (V, V) with requires_grad=True"
    assert W.is_leaf, "scale FIRST, then call .requires_grad_() so W stays a leaf tensor"
    assert W.abs().max().item() < 0.1, "initial weights should be tiny"
    print("ok  init_params")

    logits = forward(W, x)
    assert logits.shape == (len(x), V)
    assert torch.allclose(logits, F.one_hot(x, V).float() @ W, atol=1e-6)
    print("ok  forward (same as one_hot @ W)")

    start = loss_fn(logits, y).item()
    assert abs(start - math.log(V)) < 0.05, f"starting loss {start:.3f} should be about log(V) = {math.log(V):.3f}"
    print(f"ok  loss_fn  starting loss = {start:.3f}")

    _, l_sgd = train_sgd(ids, V, lr=30.0, steps=2000)
    assert l_sgd < best + 0.02, f"SGD loss {l_sgd:.4f} should approach {best:.4f}"
    print(f"ok  train_sgd      final loss = {l_sgd:.4f}")

    Wa, l_adam = train_adamw(ids, V, lr=0.1, steps=500)
    assert l_adam < best + 0.02, f"AdamW loss {l_adam:.4f} should approach {best:.4f}"
    print(f"ok  train_adamw    final loss = {l_adam:.4f}")

    Wm = train_minibatch(ids, V, lr=0.1, steps=2000, batch_size=32)
    l_mb = loss_fn(forward(Wm, x), y).item()
    assert l_mb < best + 0.15, f"mini-batch loss {l_mb:.4f} too high"
    print(f"ok  train_minibatch full-text loss = {l_mb:.4f}")

    out = generate(Wa, stoi["F"], 60, seed=0)
    assert len(out) == 61 and all(0 <= t < V for t in out)
    print("ok  generate:")
    print("   ", repr("".join(itos[t] for t in out)))

    print("\nAll checks passed. Now answer the questions in lesson05_neural_bigram.md")


if __name__ == "__main__":
    run_checks()