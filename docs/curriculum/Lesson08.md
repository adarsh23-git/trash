# Lesson 08: The Transformer Block

Goal: assemble attention (Lesson 07) with three more ingredients, a feed-forward network,
residual connections and layer normalization, into the one unit that GPT repeats again and again.

## Communication, then computation
A transformer block does two jobs in sequence:
1. **Attention = communication.** Tokens look at earlier tokens and gather information.
2. **Feed-forward network = computation.** Each token then THINKS about what it gathered,
   on its own, with no interaction between tokens.
GPT is this block stacked 6, 12, 96 times. More blocks = more rounds of communicate-then-think.

## Concepts (brief)

**1. Feed-forward network (FFN).** A small network applied to every token separately:
```
Linear(C -> 4C)  ->  GELU  ->  Linear(4C -> C)  (-> Dropout)
```
It widens the vector 4x (room to compute), applies a nonlinearity, and narrows back to C.
The 4x expansion is the standard choice from the original transformer paper.

**2. Nonlinearity (GELU).** Two Linear layers in a row without something in between collapse into
ONE linear layer (matrix times matrix is a matrix). A nonlinearity between them is what lets the
network learn curved, complicated functions. GELU is a smooth version of ReLU (`max(0, x)`).

**3. Residual (skip) connection.** Instead of `x = f(x)` we write `x = x + f(x)`.
The layer only has to learn a small CORRECTION to what is already there. It also gives gradients a
direct path back through the network, which is what makes 100-layer networks trainable.
If `f` outputs zeros, the block is the identity: it passes `x` through untouched.

**4. Layer normalization.** For each token, take its C numbers and rescale them to mean 0 and
variance 1, then apply a learnable scale and shift:
```
LN(x) = (x - mean) / sqrt(variance + eps) * scale + shift       (mean and variance over the C numbers)
```
Without it, values can drift very large or very small as they pass through many layers, and
training becomes unstable. `eps` (1e-5) just avoids dividing by zero.

**5. Pre-LN vs Post-LN.** Where does LayerNorm go?
```
Post-LN (original 2017 paper):    x = LN(x + attn(x));      x = LN(x + ffn(x))
Pre-LN  (GPT-2 and modern LLMs):  x = x + attn(LN(x));      x = x + ffn(LN(x))
```
Pre-LN keeps the residual path clean (nothing sits on the highway), so it trains more stably.
Your original `stage2/model.py` was Post-LN. This lesson builds the Pre-LN version.

**6. Dropout.** During training, randomly set a fraction `p` of values to zero. It stops the model from
relying on any single value, which reduces overfitting. It is switched OFF at evaluation time
(`model.eval()`), back on with `model.train()`. We default to `0.0` in the exercise so results repeat.

**7. Stacking.** Because a block maps `(B, T, C)` to `(B, T, C)`, blocks chain directly.

## The block in four lines
```
x = x + attention(LayerNorm1(x))     # communicate
x = x + feedforward(LayerNorm2(x))   # think
```
Shape in: `(B, T, C)`. Shape out: `(B, T, C)`. Always.

## Functions used in this lesson
**`nn.Sequential(layer1, layer2, ...)`** runs layers in order, feeding each output to the next.
Indexable: `net[0]` is the first layer. `nn.Sequential(*list_of_layers)` builds one from a Python list
(the `*` unpacks the list into separate arguments).

**`nn.GELU()`** the GELU activation, applied element by element.

**`nn.LayerNorm(C)`** the layer normalization above, with C learnable scales (start at 1) and C learnable
shifts (start at 0), so 2C parameters. It normalizes over the LAST dimension.

**`x.mean(dim=-1, keepdim=True)`** average over the last dimension; `keepdim=True` keeps it as size 1 so
the result `(B, T, 1)` can be subtracted from `x` `(B, T, C)` by broadcasting.

**`x.var(dim=-1, keepdim=True, unbiased=False)`** variance over the last dimension. `unbiased=False`
divides by C, which is what LayerNorm uses (the default divides by C - 1).

**`torch.sqrt(t)`** element-wise square root.

**`nn.Dropout(p)`** zeroes each value with probability `p` while training (and scales the rest up so the
average is unchanged). Does nothing in `eval()` mode.

**`tensor.zero_()`** sets a tensor to zeros in place (the trailing underscore means "in place"). We use it
in a check to switch a layer off and see the residual connection pass `x` straight through.

**`F.layer_norm(x, (C,))`** PyTorch's built-in version without scale/shift, used only to check yours.

## Exercise
Open `lesson08_exercise.py`. Your finished Lesson 07 attention is included as given code.
Six TODOs: the FFN (init and forward), layer norm by hand, the Pre-LN `Block` (init and forward), and
stacking blocks. The checks include: your LayerNorm matches PyTorch's, a block with its sublayers
zeroed returns `x` unchanged (the residual in action), an exact parameter count, and no leak from
the future through several stacked blocks.

## Questions (answer in chat, short is fine)
1. What is the job of attention in a block, and what is the job of the feed-forward network?
2. Why is a nonlinearity (GELU) needed between the two Linear layers?
3. What does `x = x + f(x)` do for training deep networks, and what is the block's output if `f` returns zeros?
4. What does LayerNorm do to each token's vector, and over which dimension?
5. Write the two Pre-LN lines of a block from memory. How is Post-LN different?
6. A block takes `(B, T, C)` in. What shape comes out, and why does that matter for stacking?