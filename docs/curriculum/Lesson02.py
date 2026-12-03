"""Lesson 02 exercise: tensors, then your bigram model again with PyTorch.

Fill in every TODO, then run:
    python lesson02_exercise.py
Predict each shape in your head before you run.
"""
import math

import torch

TEXT = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.
"""


# ---- helpers from Lesson 01 (given, do not change) -------------------------
def build_vocab(text):
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def encode(text, stoi):
    return [stoi[ch] for ch in text]


# ---- Part 1: tensor basics -------------------------------------------------
def make_matrix():
    """Return a float32 tensor [[1, 2, 3], [4, 5, 6]]  (shape 2 x 3)."""
    matrix=torch.tensor(
        [[1,2,3],[4,5,6]],dtype=torch.float32
    )
    return matrix


def make_zeros(rows, cols):
    """Return a float tensor of zeros with shape (rows, cols)."""
    zeros=torch.zeros((rows,cols),dtype=torch.float32)
    return zeros


def get_pieces(x):
    """x is a 2-D tensor. Return a tuple of three things:
    (the element at row 1, column 2), (the first column), (the last row)."""
    elem=x[1,2]
    first_col=x[:,0]
    last_row=x[-1,:]
    return elem, first_col, last_row


def to_grid(v, rows, cols):
    """v is a 1-D tensor with rows * cols numbers. Return it reshaped to (rows, cols)."""
    grid=v.reshape((rows,cols))
    return grid


def multiply(a, b):
    """Return the matrix product of a and b."""
    # c=a@b
    c=torch.matmul(a,b)
    return c


def row_sums(x):
    """Return the sum of each row, keeping the dimension: shape (rows, 1)."""
    sums=torch.sum(x,dim=1,keepdim=True)
    return sums

def normalize_rows(x):
    """Divide every row by its own total so each row sums to 1.
    Use broadcasting with row_sums. NO loops."""
    sums=row_sums(x)
    normalized=x/sums
    return normalized


# ---- Part 2: your bigram model, now with tensors ---------------------------
def bigram_probs(ids, vocab_size, smoothing=1):
    """ids is a 1-D long tensor of token ids.
    Return a (vocab_size, vocab_size) float tensor of next-token probabilities.
    Steps: zero table -> loop over pairs adding 1 -> add smoothing -> normalize rows.
    Reuse normalize_rows."""
    counts=torch.zeros((vocab_size,vocab_size),dtype=torch.float32)
    for i in range(len(ids)-1):
        a=ids[i]
        b=ids[i+1]
        counts[a,b]+=1

    counts+=smoothing
    probs=normalize_rows(counts)

    return probs


def average_loss(ids, probs):
    """Average of -log(probability given to the true next token). Return a Python float.
    NO loops: use fancy indexing  probs[ids[:-1], ids[1:]]  then .log() and .mean()."""
    prob=probs[ids[:-1], ids[1:]]
    avg_loss=-torch.log(prob).mean()
    return avg_loss.item()


def run_checks():
    # Part 1
    m = make_matrix()
    assert m.shape == (2, 3), f"make_matrix shape {tuple(m.shape)}"
    assert m.dtype == torch.float32, f"make_matrix dtype {m.dtype}"
    assert m[1, 2].item() == 6.0
    print("ok  make_matrix")

    z = make_zeros(3, 4)
    assert z.shape == (3, 4) and z.sum().item() == 0.0 and z.dtype.is_floating_point
    print("ok  make_zeros")

    x = torch.arange(12).reshape(3, 4)
    elem, first_col, last_row = get_pieces(x)
    assert int(elem) == 6
    assert first_col.tolist() == [0, 4, 8]
    assert last_row.tolist() == [8, 9, 10, 11]
    print("ok  get_pieces")

    g = to_grid(torch.arange(12), 3, 4)
    assert g.shape == (3, 4) and g[2, 3].item() == 11
    print("ok  to_grid")

    a = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = multiply(a, torch.ones(3, 4))
    assert out.shape == (2, 4)
    assert out[0].tolist() == [6.0] * 4 and out[1].tolist() == [15.0] * 4
    print("ok  multiply")

    rs = row_sums(a)
    assert rs.shape == (2, 1) and rs.flatten().tolist() == [6.0, 15.0]
    print("ok  row_sums")

    n = normalize_rows(a)
    assert n.shape == (2, 3)
    assert torch.allclose(n.sum(dim=1), torch.ones(2), atol=1e-6)
    print("ok  normalize_rows")

    # Part 2
    stoi, itos = build_vocab(TEXT)
    V = len(stoi)
    ids = torch.tensor(encode(TEXT, stoi), dtype=torch.long)
    probs = bigram_probs(ids, V)
    assert probs.shape == (V, V), f"probs shape {tuple(probs.shape)}"
    assert torch.allclose(probs.sum(dim=1), torch.ones(V), atol=1e-5)
    print(f"ok  bigram_probs shape {tuple(probs.shape)}, rows sum to 1")

    loss = average_loss(ids, probs)
    assert isinstance(loss, float), "return a Python float (use .item())"
    print(f"ok  average loss = {loss:.3f}  (Lesson 01 got 2.651)")
    assert abs(loss - 2.6505) < 1e-3, "your loss should match Lesson 01"
    assert loss < math.log(V)

    print("\nAll checks passed. Now answer the questions in lesson02_tensors.md")


if __name__ == "__main__":
    run_checks()