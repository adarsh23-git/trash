# Lesson 09: The Full GPT

Goal: assemble every piece you have built into one working language model, and learn
how to count its parameters and sanity-check it. After this lesson you have the model file for your project.

## The whole model in one picture
```
token ids  (B, T)
   |  token embedding   nn.Embedding(V, C)          -> (B, T, C)   what the token IS
   |  + position embedding nn.Embedding(block_size, C) -> (T, C)    where the token SITS
   v
 x = tok + pos                                       (B, T, C)
   |  N x Block   (attention + feed-forward, Lesson 08)
   |  final LayerNorm
   |  lm_head       nn.Linear(C, V, bias=False)     -> (B, T, V)   logits
   v
 cross-entropy against the next tokens               -> loss
```

## Concepts (brief)

**1. Token embedding.** The lookup table from Lesson 05, but each token gets a vector of C numbers
instead of V logits. These vectors are learned, so similar tokens end up with similar vectors.

**2. Position embedding.** Lesson 06 showed that averaging loses order, and attention on its own has the
same blind spot (it sees a set of vectors, not a sequence). So we give every position `0..block_size-1`
its own learned vector and ADD it to the token vector. Now "a at position 3" differs from "a at position 5".

**3. Stacking blocks.** `n_layer` blocks in a row. Early blocks learn simple patterns, later blocks build on them.

**4. Final LayerNorm.** In the Pre-LN design the residual stream is never normalized by the blocks themselves,
so one more LayerNorm sits right before the output layer.

**5. The language-model head.** `nn.Linear(C, V)` turns each position's vector into V logits.
Softmax and cross-entropy (Lesson 04) work exactly as before.

**6. Every position predicts at once.** Position `t` outputs logits for token `t+1`. Because of the causal mask,
position `t` has only seen tokens `0..t`, so all T positions are valid, separate training examples. One sequence of
length 64 gives 64 predictions for the price of one forward pass. Targets are simply the input shifted by one.

**7. `block_size` is the context length.** The position table has only `block_size` rows, so the model cannot
accept more tokens than that at once.

**8. Weight tying (optional).** The embedding maps token to vector, the head maps vector to token. Making them
share ONE matrix (`lm_head.weight = token_emb.weight`) saves `V x C` parameters and works as well or better.
GPT-2 does this.

**9. Initialization.** All weights from a normal distribution with std 0.02, biases at zero. Then the logits start
tiny, the model starts near uniform, and the starting loss is about `ln(V)`. This is the sanity check from Lesson 05:
if the first loss is far above `ln(V)`, something is wrong.

**10. Where do the parameters live?** For embedding size C, per block: `12*C^2 + 10*C`
(attention `4*C^2 + C`, feed-forward `8*C^2 + 5*C`, two LayerNorms `4*C`). Whole model:
```
token embedding   V * C
position embedding block_size * C
blocks            n_layer * (12*C^2 + 10*C)
final LayerNorm   2 * C
lm_head           C * V          (minus V * C if weights are tied)
```
Parameters grow with `C^2` and `n_layer`; that is why "making the model wider" gets expensive fast.

**11. A config dataclass.** All the sizes live in one object (`GPTConfig`) instead of being hardcoded inside classes.
This is the fix for the problem in your original code, where `num_layers=4` and `num_heads=4` were buried in the classes
and checkpoints did not record them.

**12. Overfit-one-batch test.** The first debugging step for any new model: train on ONE tiny batch for a couple of
hundred steps. A correct model memorizes it and the loss falls to near 0. If it cannot, there is a bug.

## Functions used in this lesson
**`@dataclass`** a decorator placed above a class. You list the fields with types and defaults
(`vocab_size: int = 756`) and Python writes `__init__` for you. Create with `GPTConfig(n_layer=2)`; read with `cfg.n_layer`.

**`nn.Embedding(num, C)`** a learnable table of shape `(num, C)`. Calling it on ids of shape `(B, T)` returns `(B, T, C)`.

**`torch.arange(T, device=idx.device)`** the numbers `0, 1, ..., T-1`, created on the same device (CPU or GPU) as the input.
Feeding them to the position embedding gives the position vectors, shape `(T, C)`.

**Broadcasting `tok + pos`** `(B, T, C) + (T, C)`: PyTorch repeats `pos` for every item in the batch (Lesson 02).

**`logits.view(B * T, V)`, `targets.view(B * T)`, `F.cross_entropy`** the reshape from Lesson 06. In `forward`,
return `loss = None` when no targets are given (generation time) so the same method serves training and inference.

**`self.apply(fn)`** calls `fn(module)` on this module and on every module inside it, recursively.
Perfect for applying one initialization rule to every layer.

**`isinstance(module, nn.Linear)`** True if `module` is a Linear layer. Use it inside `fn` to treat Linear and
Embedding layers differently from the rest.

**`nn.init.normal_(w, mean=0.0, std=0.02)`** fills tensor `w` in place with normal random numbers.
**`nn.init.zeros_(b)`** fills it with zeros. (A trailing underscore means "in place".)

**`p.numel()`** the number of elements in tensor `p`. `sum(p.numel() for p in model.parameters())` counts all
learnable numbers. `parameters()` lists a shared (tied) tensor only once.

**`a.weight = b.weight`** makes two layers use the SAME tensor, which is weight tying.

**`assert condition, "message"`** raises an error with your message if the condition is False. We use it to reject inputs
longer than `block_size`.

## Exercise
Open `lesson09_exercise.py` (Lesson 08 blocks are included as given code). Six TODOs:
1. `GPTConfig`. 2. `GPT.__init__`. 3. `GPT.forward`. 4. The initialization rule. 5. A formula for the parameter count.
6. The overfit-one-batch loop. The checks verify shapes, starting loss near `ln(V)`, that the parameter count matches your
formula exactly, weight tying, no leak from the future, and that the model can memorize a batch.

## Questions (answer in chat, short is fine)
1. Why do we ADD a position embedding to the token embedding? What can the model not do without it?
2. Position `t` of the output predicts which token? Why can all T positions be trained at once without cheating?
3. What shape is `tok + pos`, and which dimension is broadcast?
4. Why should the starting loss be about `ln(V)`, and what would a starting loss of 30 suggest?
5. For C = 32, V = 34, block_size = 16, n_layer = 2, how many parameters are in the token embedding and in the position embedding?
6. What does weight tying do, and how many parameters does it save?