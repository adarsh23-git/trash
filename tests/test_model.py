import math

import torch

from trash.config import GPTConfig
from trash.model.gpt import GPT, expected_param_count

CFG = GPTConfig(vocab_size=34, block_size=16, n_embd=32, n_head=4, n_layer=2)


def test_output_shape():
    torch.manual_seed(0)
    model = GPT(CFG)
    logits, loss = model(torch.randint(0, 34, (2, 10)))
    assert logits.shape == (2, 10, 34)
    assert loss is None


def test_initial_loss_is_close_to_ln_vocab():
    torch.manual_seed(0)
    model = GPT(CFG)
    idx = torch.randint(0, 34, (2, 10))
    _, loss = model(idx, torch.randint(0, 34, (2, 10)))
    assert abs(loss.item() - math.log(34)) < 0.15


def test_parameter_count_matches_formula():
    model = GPT(CFG)
    n = sum(p.numel() for p in model.parameters())
    assert n == expected_param_count(CFG) == 27968


def test_weight_tying_shares_one_tensor():
    cfg = GPTConfig(vocab_size=34, block_size=16, n_embd=32, n_head=4, n_layer=2, tie_weights=True)
    model = GPT(cfg)
    assert model.lm_head.weight is model.token_emb.weight
    assert sum(p.numel() for p in model.parameters()) == 27968 - 34 * 32


def test_rejects_sequences_longer_than_block_size():
    model = GPT(CFG)
    too_long = torch.zeros(1, CFG.block_size + 1, dtype=torch.long)
    try:
        model(too_long)
    except (AssertionError, IndexError):
        return
    raise AssertionError("a sequence longer than block_size should be rejected")


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=10, block_size=16, n_embd=32, n_head=4, n_layer=2)
    model = GPT(cfg)
    idx = (torch.arange(16).unsqueeze(0) + torch.arange(4).unsqueeze(1)) % 10
    targets = (idx + 1) % 10
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    first = None
    for step in range(200):
        _, loss = model(idx, targets)
        if step == 0:
            first = loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.25 * first