# Lesson 05: A Neural Bigram Model

Goal: put Lessons 1 to 4 together into the first model that actually TRAINS.
Same job as Lesson 01 (predict the next character from the previous one), but instead of
counting, we learn the numbers with gradient descent. Every later model, including GPT,
is this recipe with a more powerful middle part.

## The idea
In Lesson 01 the model was a table of probabilities built by counting.
Now the table holds LOGITS (raw scores) and we learn them:

```
W         shape (V, V)     the parameters. Row a = the logits for "what comes after token a"
logits    = W[x]           look up the row of each input token     (N, V)
loss      = cross_entropy(logits, y)                                0-d
```
Then the same loop as Lesson 03: forward, loss, backward, update. Repeat.

## Concepts (brief)

**1. Parameters as a table.** `W` is V x V = 34 x 34 = 1,156 numbers, all learnable.
Mark it `requires_grad=True` so autograd tracks it.

**2. Embedding lookup.** `W[x]` (indexing by token ids) picks one row per input token. It is
mathematically the same as `one_hot(x) @ W`, just much faster. In Lesson 09 this same table
idea becomes the "token embedding".

**3. Initialization.** Start with tiny random numbers (`randn * 0.01`). All logits are nearly
equal, so every token gets about 1/V probability and the starting loss is about `log(V)`.
If your starting loss is far from `log(V)`, something is wrong. Memorize this sanity check.

**4. The training loop.** Exactly Lesson 03, with a matrix instead of a single `w`:
```
logits = W[x]
loss   = F.cross_entropy(logits, y)
W.grad = None
loss.backward()
with torch.no_grad(): W -= lr * W.grad
```

**5. Optimizers.** `torch.optim.AdamW` does the update for you and adapts the step size of
each number separately, so it needs far less tuning than plain SGD. The loop becomes
```
optimizer.zero_grad(); loss.backward(); optimizer.step()
```
AdamW is the standard choice for training transformers.

**6. Mini-batches.** Real datasets are too big to use all at once. Each step, take a random
handful of (input, target) pairs, compute the loss on only those, and update. Noisier, but
each step is cheap, and it still heads downhill.

**7. Generation.** Take the last token, softmax its row of `W`, sample one next token with
`torch.multinomial`, append, repeat. Same as Lesson 01, now with learned numbers.

## A surprise to explain
Your counting model in Lesson 01 scored a loss of 2.651. Your neural model will score about
**1.34**. Lower is better, so is the neural model far smarter? No. Two things are going on:
- **Smoothing cost the counting model a lot.** Adding 1 to every one of the 34 counts, on a
  text this tiny, steals a big share of probability from the pairs that really occur. A
  counting model WITHOUT smoothing scores about 1.337, and training converges to exactly that.
  (You will compute it in the exercise.)
- **The model is memorizing.** 1,156 parameters vs 173 training pairs. It fits THIS text,
  not English in general. To measure real learning we need text the model has never seen.
  That is the train/validation split in Lesson 11.

## What is still missing
This model sees only ONE previous token. Everything else here (loss, loop, optimizer,
generation) stays the same for the rest of the course. We only replace `W[x]` with something
that can look at many earlier tokens: attention.

## Exercise
Open `lesson05_exercise.py`. Seven TODOs: parameters, lookup, loss, a manual SGD loop,
an AdamW loop, a mini-batch loop, and generation.

## Questions (answer in chat, short is fine)
1. What are the parameters of this model, and what shape are they?
2. Why should the starting loss be about `log(V)`, and what would a starting loss of 20 tell you?
3. `W[x]` and `F.one_hot(x, V).float() @ W` give the same result. Why is the first one preferred?
4. Why does the loss drop far below 2.651 even though the model still sees only one previous character?
5. What does AdamW do for you in the training loop compared with your manual `W -= lr * W.grad`?
6. The model reaches loss 1.34 on this text. Why does that NOT prove it has learned English?