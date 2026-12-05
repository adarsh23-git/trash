"""Lesson 04 exercise: softmax, cross-entropy, and the gradient that trains every LLM.

Fill in every TODO, then run:
    python lesson04_exercise.py
"""
import math

import torch
import torch.nn.functional as F


def naive_softmax(logits):
    """softmax over the LAST dimension, straight from the formula:
    exp(z) / sum(exp(z)).  Keep the dimension when summing (keepdim=True)."""
    softmax = torch.exp(logits)
    softmax=softmax/softmax.sum(dim=-1,keepdim=True)
    return softmax


def stable_softmax(logits):
    """Same result as naive_softmax, but first subtract the max of each row
    so exp() can never overflow.
    hint: logits.max(dim=-1, keepdim=True).values"""
    stable_logits=logits-logits.max(dim=-1,keepdim=True).values
    final=naive_softmax(stable_logits)
    return final


def cross_entropy(logits, targets):
    """logits: (N, V) raw scores. targets: (N,) long, the true token id for each row.
    Return the AVERAGE of -log(probability of the true token) as a 0-d tensor.
    Use stable_softmax, then fancy indexing: probs[torch.arange(N), targets]."""
    probs=stable_softmax(logits)
    return -torch.log(probs[torch.arange(logits.shape[0]),targets]).mean()


def manual_gradient(logits, targets):
    """Gradient of the average cross-entropy w.r.t. the logits, WITHOUT autograd:
        (softmax(logits) - one_hot(targets)) / N
    hint: F.one_hot(targets, num_classes=V).float()   Return shape (N, V)."""
    v=logits.shape[1]
    avg_grad=F.one_hot(targets,num_classes=v).float()
    return (stable_softmax(logits)-avg_grad)/logits.shape[0]


def temperature_softmax(logits, temperature):
    """Divide the logits by temperature, then stable softmax."""
    temp=logits/temperature
    return stable_softmax(temp)


def perplexity(loss_value):
    """exp(loss) as a Python float."""
    return math.exp(loss_value)


def run_checks():
    logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 0.5, 0.5]])

    p = naive_softmax(logits)
    assert p.shape == (2, 3)
    assert torch.allclose(p, torch.softmax(logits, dim=-1), atol=1e-6)
    assert torch.allclose(p.sum(dim=-1), torch.ones(2), atol=1e-6)
    print("ok  naive_softmax  first row =", [round(v, 3) for v in p[0].tolist()])

    big = torch.tensor([[1000.0, 1001.0, 1002.0]])
    assert torch.isnan(naive_softmax(big)).any(), "naive softmax should overflow to nan on big logits"
    s = stable_softmax(big)
    assert torch.allclose(s, torch.softmax(big, dim=-1), atol=1e-6)
    assert torch.allclose(stable_softmax(logits), p, atol=1e-6)
    print("ok  stable_softmax (naive gave nan on [1000, 1001, 1002], yours gives",
          [round(v, 3) for v in s[0].tolist()], ")")

    torch.manual_seed(0)
    L = torch.randn(5, 7)
    t = torch.tensor([0, 3, 6, 2, 2])
    mine = cross_entropy(L, t)
    assert torch.allclose(mine, F.cross_entropy(L, t), atol=1e-5), f"{mine} vs {F.cross_entropy(L, t)}"
    uniform = cross_entropy(torch.zeros(4, 10), torch.tensor([1, 2, 3, 4]))
    assert abs(uniform.item() - math.log(10)) < 1e-5, "equal logits should give loss log(V)"
    print(f"ok  cross_entropy  (uniform logits over 10 tokens give {uniform.item():.4f} = log(10))")

    L2 = L.clone().requires_grad_(True)
    F.cross_entropy(L2, t).backward()
    g = manual_gradient(L.clone(), t)
    assert g.shape == (5, 7)
    assert torch.allclose(g, L2.grad, atol=1e-6), "manual gradient must match autograd"
    assert torch.allclose(g.sum(dim=-1), torch.zeros(5), atol=1e-6), "each gradient row sums to 0"
    print("ok  manual_gradient matches autograd (softmax - one_hot)")

    z = torch.tensor([[2.0, 1.0, 0.1]])
    sharp = temperature_softmax(z, 0.1).max().item()
    normal = temperature_softmax(z, 1.0).max().item()
    flat = temperature_softmax(z, 10.0).max().item()
    assert sharp > normal > flat
    print(f"ok  temperature  top probability: T=0.1 -> {sharp:.3f}, T=1 -> {normal:.3f}, T=10 -> {flat:.3f}")

    assert abs(perplexity(math.log(65)) - 65) < 1e-9
    print(f"ok  perplexity   Lesson 01 loss 2.651 -> {perplexity(2.651):.1f} (a pure guess over 34 tokens is 34)")

    print("\nAll checks passed. Now answer the questions in lesson04_softmax_cross_entropy.md")


if __name__ == "__main__":
    run_checks()