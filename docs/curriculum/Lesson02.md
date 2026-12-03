# Lesson 02: Tensors and PyTorch Basics

Goal: get comfortable with the one data structure every LLM is made of, and redo your
Lesson 01 bigram model with it. Same result, far less code.

## Why tensors?
In Lesson 01 you used lists of lists and Python loops. That works for 34 tokens, but a real
model has millions of numbers and does the same operation on all of them at once.
A **tensor** is a grid of numbers that PyTorch can process in bulk (and, from Lesson 3 on,
differentiate automatically).

## Concepts (brief)

**1. Tensor and shape.** A tensor is an n-dimensional grid. Its `shape` says how many items
are along each dimension.
```
torch.tensor([5, 6, 7])             shape (3,)       1-D: a vector
torch.tensor([[1, 2, 3],
              [4, 5, 6]])           shape (2, 3)     2-D: 2 rows, 3 columns
```
Your bigram `counts` table was a (34, 34) tensor in disguise.

**2. dtype.** Every tensor has one number type. Floats (`torch.float32`) are for math,
integers (`torch.long`) are for token ids and indexing.

**3. Creating.** `torch.tensor(list)`, `torch.zeros(r, c)`, `torch.ones(r, c)`,
`torch.arange(n)`, `torch.randn(r, c)`.

**4. Indexing and slicing.** Same idea as lists, with commas for dimensions.
```
x[1, 2]    one element (row 1, column 2)
x[:, 0]    every row, column 0   (first column)
x[-1]      last row
```

**5. Reshape.** Same numbers, new grid shape. `torch.arange(12).reshape(3, 4)`.
The total count must match: 3 x 4 = 12.

**6. Matrix multiplication.** `A @ B` needs `A: (m, n)` and `B: (n, p)`, and gives `(m, p)`.
The inner sizes must match and disappear. Every linear layer in a transformer is this.

**7. Reductions and `dim`.** `x.sum(dim=1)` adds ACROSS columns, giving one number per row.
`keepdim=True` keeps the dimension, so shape `(2, 3)` becomes `(2, 1)` instead of `(2,)`.

**8. Broadcasting.** When shapes differ, PyTorch stretches size-1 dimensions to match.
```
(2, 3) / (2, 1)   ->  each row is divided by its own row total   -> (2, 3)
```
This one line replaces the whole loop in your `to_probs` from Lesson 01.

**9. Fancy indexing.** Index with two tensors to pick many cells at once:
`probs[a_ids, b_ids]` returns `probs[a0][b0], probs[a1][b1], ...`.
This replaces the loop in `average_loss`.

## Exercise
Open `lesson02_exercise.py`. Nine small TODOs. The last two rebuild your bigram model with
tensors, and the final check compares the loss to your Lesson 01 number (2.651).

## Questions (answer in chat, short is fine)
1. What shape does `torch.zeros(3, 4)` have, and what is `x[1, 2]` on it, the row or the column first?
2. `A` has shape `(5, 3)`. What shape must `B` have for `A @ B` to work, and what shape is the result if `B` is `(3, 7)`?
3. For `x` with shape `(2, 3)`, what is the shape of `x.sum(dim=1)` vs `x.sum(dim=1, keepdim=True)`?
4. Why does `x / x.sum(dim=1, keepdim=True)` make every row sum to 1? What would go wrong with `x / x.sum(dim=0, keepdim=True)`?
5. Why do token ids use `torch.long` instead of floats?
6. Bonus: in Lesson 01, which function did fancy indexing replace, and which did broadcasting replace?