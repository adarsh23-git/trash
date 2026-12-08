# Lesson 07: Causal Self-Attention

Goal: replace the fixed averaging of Lesson 06 with weights the model LEARNS from the data.
This is the central idea of the transformer.

## From Lesson 06 to attention
In Lesson 06 every earlier token got the same weight (`[1/3, 1/3, 1/3]`). In `average_softmax`
the scores were all zeros, so softmax shared the weight equally.

Now ask: what if the scores were NOT all zero? If token `t` computes a score for every earlier
token `s`, and softmax turns those scores into weights, then:
- a high score means "token `s` is very relevant to me", so it gets a big weight,
- a low score means "ignore it".
The mask and softmax stay exactly as you wrote them. Only the scores change: they now come from
the data. Example: the second `i` in "Citi" can learn to look hard at the earlier `C`, `i`, `t`.

## Where do the scores come from? Query, Key, Value
Every token vector `x` (size C) is projected three ways with three learnable linear layers:
- **query** `q = x Wq`: "what am I looking for?"
- **key** `k = x Wk`: "what do I contain, for matching?"
- **value** `v = x Wv`: "what do I give to whoever attends to me?"

Score between token `t` and token `s` = dot product `q_t . k_s` (big when they match).
Then: scale, mask the future, softmax into weights, and take a weighted sum of the VALUES:
```
scores  = q @ k^T / sqrt(head_size)        (B, T, T)
scores  = future positions set to -inf     (B, T, T)
weights = softmax(scores, dim=-1)          (B, T, T)   each row sums to 1
out     = weights @ v                      (B, T, head_size)
```
Compare with Lesson 06: the last line is the same `W @ x`, with `v` in place of `x`.

## Concepts (brief)
**Scaling by `sqrt(head_size)`.** A dot product of two vectors of size H has a spread that grows
with H. Large scores make softmax almost one-hot (one token gets all the weight) and gradients
become tiny. Dividing by `sqrt(H)` keeps the scores at a steady size.

**Causal mask.** Same as Lesson 06: `-inf` above the diagonal so future tokens get exactly 0 weight.

**Head and head_size.** One set of q/k/v projections is one attention HEAD. `head_size` is the
size of q, k and v (it can be smaller than C).

**Multi-head attention.** Run several heads in parallel, each with its own projections, so each can
look for a different pattern (one for the previous letter, one for the start of the word...).
Concatenate their outputs side by side and mix them with one more linear layer.
With `C = 16` and `num_heads = 4`, each head uses `head_size = C / 4 = 4`, and the concatenation
is back to size 16.

**Self-attention.** "Self" because q, k and v all come from the same sequence `x`.

## Shape cheat sheet (B batch, T tokens, C embedding size, H head_size)
```
x                  (B, T, C)
q, k, v            (B, T, H)
q @ k^T            (B, T, H) @ (B, H, T) -> (B, T, T)
weights            (B, T, T)
weights @ v        (B, T, T) @ (B, T, H) -> (B, T, H)
4 heads, cat       4 x (B, T, H) -> (B, T, 4H) = (B, T, C)
projection         (B, T, C)
```

## Functions used in this lesson
**`nn.Linear(C, H, bias=False)`** a learnable matrix of shape `(C, H)`. Applying it to `(B, T, C)`
gives `(B, T, H)`. `bias=False` drops the added constant (attention projections usually skip it).

**`k.transpose(-2, -1)`** swaps the last two dimensions: `(B, T, H)` becomes `(B, H, T)`. Needed so
`q @ k.transpose(-2, -1)` lines up as `(B, T, H) @ (B, H, T)`. Negative numbers count from the end.

**`@` with a batch** multiplies the last two dimensions and treats the first as a batch, so
`(B, T, H) @ (B, H, T)` gives `(B, T, T)`: one T x T score table per item in the batch.

**`k.shape[-1] ** -0.5`** is `1 / sqrt(H)`. `x ** -0.5` means "x to the power minus one half".
`k.shape[-1]` is the size of the last dimension, here H.

**`self.register_buffer("tril", tensor)`** stores a tensor inside the module that is NOT a learnable
parameter, but moves with the model (to GPU) and is saved with it. We use it for the triangular mask.
It does not appear in `model.parameters()`.

**`self.tril[:T, :T]`** slices the top-left T x T corner. The buffer is built once for the largest
sequence (`block_size`), and a shorter input just uses the corner it needs.

**`scores.masked_fill(mask == 0, float("-inf"))`** replaces entries where the mask is 0 (the future)
with `-inf`. After softmax, `exp(-inf) = 0`.

**`F.softmax(scores, dim=-1)`** each row becomes probabilities (Lesson 04).

**`nn.ModuleList([...])`** a list of layers that PyTorch tracks, so their parameters are included
in `model.parameters()`. A plain Python list would silently hide them from the optimizer.

**`torch.cat(list_of_tensors, dim=-1)`** joins tensors along an existing dimension. Four `(B, T, 4)`
tensors joined on `dim=-1` give `(B, T, 16)`.

**`F.scaled_dot_product_attention(q, k, v, is_causal=True)`** PyTorch's built-in version of the whole
recipe above (scores, scale, mask, softmax, weighted sum). We use it ONLY to check your code.

## Exercise
Open `lesson07_exercise.py`. Seven TODOs: the layers of one head, then queries/keys/values, scaled
scores, the mask, softmax, the weighted sum, and finally multi-head attention.
The checks include: output equals PyTorch's built-in attention, no leaks from the future,
and the weights are no longer uniform (the model now chooses where to look).

## Questions (answer in chat, short is fine)
1. In Lesson 06 the scores were all zeros. What changes now, and what stays the same?
2. What do the query, the key and the value each do? Use one sentence for each.
3. Why do we scale by `1 / sqrt(head_size)`? What goes wrong with large scores?
4. In `q @ k.transpose(-2, -1)`, what does the entry at row 5, column 2 of one score table mean? What happens to row 2, column 5 after masking?
5. With `C = 16`, `num_heads = 4`: what is `head_size`, and what is the shape after `torch.cat` of the heads?
6. Why use `register_buffer` for the mask instead of a normal attribute or a parameter?