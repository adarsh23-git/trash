"""The full GPT model: embeddings, blocks, language-model head.

Filled in during Lesson 09.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from trash.model.block import Block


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

