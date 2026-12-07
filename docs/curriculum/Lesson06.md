# Lesson 06: Context, and Averaging the Past

Goal: let a model use ALL earlier tokens, not just one. We do it with the simplest possible
mechanism, averaging, and in the process meet the exact matrix trick that attention is built on.

## The problem
Your neural bigram (Lesson 05) predicts the next character from the previous one only.
After `Cit` it cannot know it is inside "Citizen", so it wrote `Cititizear`.
We want position `t` to summarize tokens `0..t`, and we must never look at tokens after `t`
(that would be cheating: the model would see the answer).

## The idea: average the past
Each token has a vector of C numbers. The summary at position `t` is the average of the
vectors at positions `0..t`.
```
x = [[1, 0],      position 0
     [3, 2],      position 1
     [5, 4]]      position 2

out[0] = [1, 0]
out[1] = ([1,0] + [3,2]) / 2         = [2, 1]
out[2] = ([1,0] + [3,2] + [5,4]) / 3 = [3, 2]
```
A loop can do this (TODO 1), but loops are slow. Next, the same thing as ONE matrix multiplication.

## The matrix trick
Build a lower-triangular matrix `W` whose rows sum to 1:
```
W = [[1,   0,   0  ],
     [1/2, 1/2, 0  ],
     [1/3, 1/3, 1/3]]
```
Then `W @ x` gives the three averages above. Row `t` of `W` says "how much weight does
position `t` give to each token". The zeros above the diagonal enforce "no peeking at the future".

Three ways to build `W` (you do all three):
1. `tril(ones)` then divide each row by its sum (TODO 2).
2. Start from zeros, put `-inf` where the future is, then softmax each row (TODO 3).
   `exp(-inf) = 0`, so the future gets weight exactly 0 and the rest share the weight equally.
3. Same as 2, but later the zeros become LEARNED scores. That is attention (Lesson 07).

## What this model still cannot do
Averaging throws away ORDER. `[a, b, c]` and `[b, a, c]` have the same average at the last
position. Real models fix this by adding position information (Lesson 09). Averaging also
treats all earlier tokens as equally important; attention will let each token choose.

## Functions used in this lesson

**`torch.ones(T, T)`** makes a T x T tensor of ones. `torch.zeros(T, T)` makes zeros.

**`torch.tril(m)`** ("triangle lower") keeps the lower triangle including the diagonal and sets
everything above it to 0.
```
torch.tril(torch.ones(3, 3))  ->  [[1, 0, 0],
                                   [1, 1, 0],
                                   [1, 1, 1]]
```

**`m.sum(dim=1, keepdim=True)`** adds across each row. `keepdim=True` keeps the result as a
column of shape `(T, 1)` instead of `(T,)`, so `m / m.sum(dim=1, keepdim=True)` divides each row
by its own total (broadcasting, Lesson 02). For the tril matrix above the row sums are 1, 2, 3.

**`x[:t+1]`** slices the first `t + 1` rows (positions 0 to t). **`.mean(dim=0)`** averages
over those rows and returns one vector of shape `(C,)`.

**`torch.stack(list_of_tensors)`** joins a list of same-shaped tensors into one tensor with a
new first dimension. Useful to turn a list of `T` vectors of shape `(C,)` into a `(T, C)` tensor.

**`W @ x`** is matrix multiplication. With `W: (T, T)` and `x: (T, C)` the result is `(T, C)`.
With a batch `x: (B, T, C)`, PyTorch applies the same `W` to every item in the batch and returns
`(B, T, C)` (this is broadcasting for `@`).

**`m.masked_fill(mask, value)`** returns a copy of `m` where every position that is `True` in
`mask` is replaced by `value`.
```
mask = (torch.tril(torch.ones(3, 3)) == 0)    # True ABOVE the diagonal (the future)
scores.masked_fill(mask, float("-inf"))
```
**`float("-inf")`** is negative infinity. After `exp` it becomes exactly 0.

**`F.softmax(m, dim=-1)`** turns each row into probabilities (Lesson 04). Rows that contain
`-inf` give those entries probability 0, and the rest share the weight.

**`nn.Module`** is the base class for every PyTorch model. You write two methods:
- `__init__`: first line must be `super().__init__()`. Create the layers here.
- `forward(self, x)`: compute the output. You run the model by calling it like a function,
  `model(x)`, and PyTorch calls `forward` for you.
`model.parameters()` returns every learnable tensor inside it, ready to hand to an optimizer.

**`nn.Embedding(V, C)`** is the lookup table you built by hand in Lesson 05 (`W[x]`), packaged
as a layer. It holds a `(V, C)` tensor of learnable numbers. Passing token ids of shape `(B, T)`
returns vectors of shape `(B, T, C)`.

**`nn.Linear(C, V)`** is a learnable matrix multiply plus bias: input `(..., C)` becomes output
`(..., V)`. It turns a C-number summary into V logits, one per vocabulary token.

**`x.unsqueeze(0)`** adds a new dimension of size 1 at position 0: shape `(T,)` becomes `(1, T)`.
We use it to turn one long text into a batch of size 1.

**`logits.view(B * T, V)`** reshapes `(B, T, V)` into a 2-D table, because `F.cross_entropy`
wants `(N, V)` logits and `(N,)` targets. Do the same to the targets with `.view(B * T)`.
You will see this exact reshape in the full GPT.

**`F.cross_entropy(logits, targets)`**, `torch.randint`, `torch.optim.AdamW`: as in Lessons 04 and 05.

## Exercise
Open `lesson06_exercise.py`. Eight TODOs:
1. Averaging with a loop. 2. With the tril matrix. 3. With the -inf + softmax mask.
4. With a batch. 5-6. A small model: embedding, then averaging, then a linear layer.
7. The loss for `(B, T, V)` logits. 8. A training loop.
The checks verify the future never leaks: changing the LAST token must not change any earlier output.

## Questions (answer in chat, short is fine)
1. Why must position 1 not use token 2 in its average?
2. For `x` above, what does `W @ x` give for position 1 when `W[1] = [0.5, 0.5, 0]`?
3. Why does `masked_fill(..., -inf)` followed by softmax give weight exactly 0 to future tokens?
4. What is lost when we average? Give a small example with two different orders giving the same result.
5. What shape is `nn.Embedding(34, 16)` applied to ids of shape `(2, 6)`? What shape after `nn.Linear(16, 34)`?
6. Why do we reshape logits to `(B * T, V)` before `F.cross_entropy`?