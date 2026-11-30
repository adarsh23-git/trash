"""Lesson 01 exercise: a counting-based bigram language model.

Pure Python, no installs needed. Fill in every TODO, then run:
    python lesson01_exercise.py
"""
import math
import random

TEXT = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.
"""


def build_vocab(text):
    """Return (stoi, itos).
    stoi: dict char -> int, itos: dict int -> char, over the SORTED distinct chars."""
    vocab=sorted(set(text))
    vocab_size=len(vocab)

    stoi={ch:i for i,ch in enumerate(vocab)}
    itos={i:ch for i,ch in enumerate(vocab)}

    return stoi,itos



def encode(text, stoi):
    """Return a list of ints, one per character."""
    
    return [stoi[ch] for ch in text]


def decode(ids, itos):
    """Return the string for a list of ints."""
    return "".join(itos[i] for i in ids)


def count_bigrams(ids, vocab_size):
    """Return counts, a vocab_size x vocab_size list of lists.
    counts[a][b] = how many times token b directly follows token a.
    Hint: zip(ids[:-1], ids[1:]) gives consecutive pairs."""
    n=vocab_size
    counts=[[0 for _ in range(n)] for _ in range(n)]
    for a,b in zip(ids[:-1],ids[1:]):
        counts[a][b]+=1

    return counts


def to_probs(counts, smoothing=1):
    """Return a table of the same shape where each row sums to 1.
    Add `smoothing` to every count first, then divide by the row total."""
    probabilities=[]
    for row in counts:
        add1=[i+smoothing for i in row]
        row_sum=sum(add1)
        prob_row=[i/row_sum for i in add1]

        probabilities.append(prob_row)

    return probabilities


def sample_next(prob_row, rng):
    """Pick one index at random according to the probabilities in prob_row.
    Hint: rng.choices(population, weights=..., k=1)[0]"""

    return rng.choices(range(len(prob_row)),weights=prob_row,k=1)[0]


def generate(start_id, probs, n, rng):
    """Start from start_id, repeatedly sample the next token using only the
    previous token's row of probs. Return a list of n + 1 ids."""

    out=[start_id]
    for i in range(n):
        previous=out[-1]
        row=probs[previous]
        out.append(sample_next(row,rng))

    return out


def average_loss(ids, probs):
    """Average of -log(probs[a][b]) over every consecutive pair (a, b) in ids."""
    total = 0.0
    n = 0
    for a, b in zip(ids[:-1], ids[1:]):
        p = probs[a][b]           # probability the model gave the true next token
        total += -math.log(p)     # surprise for this pair
        n += 1
    return total / n


def run_checks():
    stoi, itos = build_vocab(TEXT)
    V = len(stoi)
    assert list(stoi) == sorted(stoi), "vocab must be sorted"
    print(f"ok  vocab size = {V}")

    ids = encode(TEXT, stoi)
    assert len(ids) == len(TEXT)
    assert decode(ids, itos) == TEXT, "decode(encode(x)) must equal x"
    print("ok  encode/decode round trip")

    counts = count_bigrams(ids, V)
    assert len(counts) == V and all(len(r) == V for r in counts)
    assert sum(sum(r) for r in counts) == len(ids) - 1, "total count must equal number of pairs"
    print("ok  bigram counts")

    probs = to_probs(counts)
    assert all(abs(sum(r) - 1) < 1e-9 for r in probs), "each row must sum to 1"
    assert all(p > 0 for r in probs for p in r), "smoothing should remove zeros"
    print("ok  probabilities")

    rng = random.Random(0)
    out = generate(stoi["F"], probs, 60, rng)
    assert len(out) == 61
    print("ok  generated text:")
    print("   ", repr(decode(out, itos)))

    loss = average_loss(ids, probs)
    uniform = math.log(V)
    print(f"ok  average loss = {loss:.3f}  (uniform guessing = {uniform:.3f})")
    assert loss < uniform, "a trained bigram should beat uniform guessing"

    print("\nAll checks passed. Now answer the questions in lesson01_language_model.md")


if __name__ == "__main__":
    run_checks()