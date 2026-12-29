import torch

from trash.config import GPTConfig
from trash.model.gpt import GPT


def test_future_tokens_do_not_change_past_outputs():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=34, block_size=16, n_embd=32, n_head=4, n_layer=2)
    model = GPT(cfg)
    idx = torch.randint(0, 34, (2, 10))
    changed = idx.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 34
    before = model(idx)[0][:, :-1]
    after = model(changed)[0][:, :-1]
    assert torch.allclose(before, after, atol=1e-5)