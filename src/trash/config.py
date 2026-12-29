"""GPTConfig and TrainConfig dataclasses plus a YAML loader.

Filled in during Lesson 11.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class GPTConfig:
    vocab_size: int=756
    block_size:int=64
    n_embd:int=64
    n_head:int=4
    n_layer:int =4
    dropout:float=0.0
    tie_weights:bool=False
    


