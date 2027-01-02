# Lesson 10: Tokenization with Byte-Pair Encoding (BPE)

Goal: build the tokenizer that real LLMs use, from scratch, in plain Python (no PyTorch needed).
It fills `src/trash/tokenizer/bpe.py` in your project.

## Why not just characters?
Your model so far reads one character per token. That has two costs:
- **Long sequences.** The word "Citizen" costs 7 positions of the model's limited `block_size`.
- **Hard work for the model.** It must learn from scratch that `C-i-t-i-z-e-n` is one thing.
A tokenizer that merges common character groups into single tokens shortens the text, so more of it fits in
the context window, and common words arrive as ready-made pieces.

## Step 1: work on bytes
Text is first converted to UTF-8 **bytes**, integers from 0 to 255. Every possible text, in any language or
with emoji, is a sequence of bytes, so the base vocabulary is exactly 256 tokens and there is never an
"unknown character". (An English letter is 1 byte; `é` is 2 bytes; `☃` is 3.)

## Step 2: the BPE training algorithm
Start with the text as a list of byte ids. Repeat `num_merges` times:
1. Count how often each ADJACENT pair of ids occurs.
2. Take the most frequent pair, say `(101, 32)` ("e" followed by space).
3. Give it a brand-new id (256 for the first merge, 257 for the second, ...).
4. Replace every occurrence of that pair in the text with the new id. Record `pair -> new id`.
The recorded list of merges IS the tokenizer. Final vocabulary size = 256 + number of merges.

Worked example, text `aaabdaaabac` (a=97, b=98, c=99, d=100):
```
ids:  a a a b d a a a b a c
merge 1: (a,a) is most frequent (4x)  -> new id 256:    [256, a, b, d, 256, a, b, a, c]
merge 2: (256,a) and (a,b) both 2x; ties go to the pair seen first -> (256,a)=257:
                                                         [257, b, d, 257, b, a, c]
merge 3: (257,b) 2x -> id 258:                           [258, d, 258, a, c]
```
11 tokens became 5.

## Step 3: encoding new text
Convert to bytes, then apply the merges in the SAME ORDER they were learned (earliest first), because later
merges are built from earlier ones. Loop: look at all adjacent pairs, pick the one with the lowest merge id
among the known merges, merge it, repeat until no known pair is left.

## Step 4: decoding
Build a table `id -> bytes`: ids 0 to 255 are the single bytes; a merged id is the bytes of its two parts joined
(`vocab[256] = vocab[97] + vocab[97] = b"aa"`). Decode = join the bytes of every id, then convert bytes to text.
Property to test: `decode(encode(x)) == x` for ANY text, including text the tokenizer never saw.

## Vocabulary size trade-off
More merges means shorter sequences but a bigger embedding table (`V x C`) and output layer, and rare tokens
that the model sees too seldom to learn. GPT-2 uses about 50,000; small projects use a few hundred to a few thousand.
Your earlier project used 500 merges, a vocabulary of 756.

## Concepts (brief)
- **Compression ratio** = number of bytes / number of tokens. Higher means each token carries more text.
- **Merge rank.** Earlier merges are applied first; the id order is the order.
- **Tie-breaking.** When two pairs have the same count we take the one that appears first (this makes training
  deterministic, so results repeat).
- **Real-world detail you skip here.** GPT-2 first splits text into words with a regex so merges never cross word
  boundaries, e.g. "dog." stays separate from "dog,". We keep it simple and merge across everything.

## Functions used in this lesson
**`text.encode("utf-8")`** turns a string into a `bytes` object. `list(b)` turns bytes into a list of ints 0 to 255.
**`b.decode("utf-8", errors="replace")`** turns bytes back into a string; invalid sequences become `\ufffd` instead
of crashing (useful when a model generates broken bytes).

**`zip(ids, ids[1:])`** pairs each element with the next one: `[1,2,3]` gives `(1,2), (2,3)`.

**`d.get(key, default)`** returns `d[key]` if it exists, else `default` (no error). Counting idiom:
`counts[pair] = counts.get(pair, 0) + 1`.

**Tuples as dict keys.** `(101, 32)` can be a key because tuples are immutable. Lists cannot.

**`max(d, key=d.get)`** the KEY of `d` whose value is largest. On ties it returns the first one in the dict's
insertion order. **`min(d, key=lambda p: ...)`** the key with the smallest `key` function value.
`lambda p: merges.get(p, float("inf"))` ranks a pair by its merge id and treats unknown pairs as infinitely late.

**`float("inf")`** positive infinity; compares greater than every number.

**`while` loop with an index `i`** the `merge` function walks the list with `i`, and steps by 1 or by 2
(skipping the second element of a merged pair).

**`bytes([i])`** the single byte with value `i`. **`b"".join(list_of_bytes)`** concatenates many bytes objects.
`vocab[a] + vocab[b]` also concatenates two.

**`@property`** lets a method be read like an attribute: `tok.vocab_size` (no parentheses).

**`json.dump(obj, file)` / `json.load(file)`** write and read Python lists, dicts, numbers and strings as a text file.
JSON cannot store tuple keys, so we save merges as a list of `[a, b, new_id]` and rebuild the dict when loading.

**`open(path, "w", encoding="utf-8")`** opens a file for writing; use `with open(...) as f:` so it closes itself.

## Exercise
Open `lesson10_exercise.py`. Ten small TODOs: text to bytes, pair counts, merging, training, the vocabulary table,
encode, decode, compression ratio, a `BPETokenizer` class that bundles them, and save/load.
All checks use plain Python, so you can run it without PyTorch.

## Questions (answer in chat, short is fine)
1. Why do we start from bytes instead of characters, and how many tokens are in the base vocabulary?
2. In one sentence, what does one BPE training step do?
3. After training on `aaabdaaabac` with 3 merges, what is the final vocabulary size, and why do later merge ids depend on earlier ones?
4. Why must `encode` apply merges in the order they were learned?
5. What does a higher compression ratio mean for a model with a fixed `block_size`?
6. What is the cost of using a very large vocabulary?