"""Lesson 10 exercise: a byte-level BPE tokenizer in plain Python.

Fill in every TODO, then run:
    python lesson10_exercise.py
No PyTorch needed.
"""
import json
import os
import tempfile

TEXT = """First Citizen:
Before we proceed any further, hear me speak.

All:
Speak, speak.

First Citizen:
You are all resolved rather to die than to famish?

All:
Resolved. resolved.
"""


def text_to_ids(text):
    """Return the UTF-8 bytes of text as a list of ints (0..255).  text.encode("utf-8") then list(...)."""
    # TODO 1
    return list(text.encode("utf-8"))
    


def get_pair_counts(ids):
    """Count adjacent pairs. Return a dict {(a, b): how many times b directly follows a}.
    Example: [1, 2, 1, 2] -> {(1, 2): 2, (2, 1): 1}.   Hint: zip(ids, ids[1:]) and counts.get(pair, 0)"""
    # TODO 2
    counts={}
    for pair in zip(ids,ids[1:]):
        counts[pair]=counts.get(pair,0)+1
    return counts

def merge(ids, pair, new_id):
    """Return a NEW list where every occurrence of `pair` is replaced by new_id.
    Scan left to right with an index i; when ids[i], ids[i+1] equal the pair, append new_id and jump i by 2,
    otherwise append ids[i] and jump by 1. Occurrences do not overlap:
        merge([1, 2, 3, 1, 2], (1, 2), 9) -> [9, 3, 9]
        merge([5, 5, 5], (5, 5), 9)       -> [9, 5]"""
    # TODO 3
    out = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i+1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
    


def train_bpe(text, num_merges):
    """Learn up to num_merges merges. Return a dict {(a, b): new_id} in the order learned.
    ids = text_to_ids(text); for i in range(num_merges):
        counts = get_pair_counts(ids); stop if there are no pairs
        pair = max(counts, key=counts.get)          (ties: the first pair that appears wins)
        stop if counts[pair] < 2                    (merging a pair seen once gains nothing)
        new_id = 256 + i;  ids = merge(ids, pair, new_id);  merges[pair] = new_id"""
    # TODO 4
    merges={}
    ids=text_to_ids(text)
    for i in range(num_merges):
        counts=get_pair_counts(ids)
        if not counts:
            break
        pair = max(counts, key=counts.get)
        if counts[pair]<2:
            break
        
        new_id=256+i

        ids=merge(ids,pair,new_id)
        merges[pair]=new_id

    return merges

def build_vocab(merges):
    """Return {id: bytes}. Ids 0..255 map to the single byte bytes([i]).
    For each (a, b), new_id in merges (in order): vocab[new_id] = vocab[a] + vocab[b]."""
    # TODO 5
    vocab={i:bytes([i]) for i in range(256)}
    for (a,b), new_id in merges.items():
        vocab[new_id]=vocab[a]+vocab[b]

    return vocab


def encode(text, merges):
    """Text -> list of token ids. Start from text_to_ids(text), then loop while len(ids) >= 2:
        counts = get_pair_counts(ids)
        pair = min(counts, key=lambda p: merges.get(p, float("inf")))   (the pair learned EARLIEST)
        if pair not in merges: stop
        ids = merge(ids, pair, merges[pair])"""
    # TODO 6
    ids=text_to_ids(text)
    while len(ids)>=2:
        counts=get_pair_counts(ids)
        pair=min(counts,key=lambda p:merges.get(p,float("inf")))
        if pair not in merges:
            break
        ids=merge(ids,pair,merges[pair])

    return ids


def decode(ids, merges):
    """List of token ids -> text. b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")"""
    # TODO 7
    vocab=build_vocab(merges)
    return b"".join(vocab[i] for i in ids).decode("utf-8",errors="replace")


def compression_ratio(text, merges):
    """(number of bytes in text) / (number of tokens after encode)."""
    # TODO 8
    return len(text_to_ids(text)) / len(encode(text, merges))
    


class BPETokenizer:
    def __init__(self):
        # TODO 9a: self.merges = {}
        self.merges={}

    @property
    def vocab_size(self):
        # TODO 9b: 256 + number of merges
        return 256 + len(self.merges)

    def train(self, text, vocab_size):
        # TODO 9c: self.merges = train_bpe(text, vocab_size - 256)
        self.merges=train_bpe(text,vocab_size-256)

    def encode(self, text):
        # TODO 9d
        return encode(text, self.merges)

    

    def decode(self, ids):
        # TODO 9e
        return decode(ids, self.merges)

    def save(self, path):
        # TODO 10a: write the merges as a JSON list of [a, b, new_id] (in order) with
        #           json.dump(..., f), opening the file with open(path, "w", encoding="utf-8")
        merges_list = [[a, b, new_id] for (a, b), new_id in self.merges.items()]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(merges_list, f)

    def load(self, path):
        # TODO 10b: read the JSON list back and rebuild the dict {(a, b): new_id}
        with open(path, "r", encoding="utf-8") as f:
            merges_list = json.load(f)
        self.merges = {(a, b): new_id for a, b, new_id in merges_list}


def run_checks():
    assert text_to_ids("hi") == [104, 105]
    assert text_to_ids("é") == [195, 169], "é is two bytes in UTF-8"
    print("ok  text_to_ids")

    assert get_pair_counts([104, 101, 108, 108, 111]) == {(104, 101): 1, (101, 108): 1, (108, 108): 1, (108, 111): 1}
    assert get_pair_counts([1, 2, 1, 2]) == {(1, 2): 2, (2, 1): 1}
    print("ok  get_pair_counts")

    assert merge([1, 2, 3, 1, 2], (1, 2), 9) == [9, 3, 9]
    assert merge([5, 5, 5], (5, 5), 9) == [9, 5]
    assert merge([5, 5, 5, 5, 5], (5, 5), 9) == [9, 9, 5]
    assert merge([1, 2, 3], (7, 8), 9) == [1, 2, 3]
    print("ok  merge")

    m = train_bpe("aaabdaaabac", 3)
    assert m == {(97, 97): 256, (256, 97): 257, (257, 98): 258}, f"got {m}"
    print("ok  train_bpe  merges:", m)

    v = build_vocab(m)
    assert v[97] == b"a" and v[256] == b"aa" and v[257] == b"aaa" and v[258] == b"aaab"
    assert len(v) == 256 + 3
    print("ok  build_vocab")

    ids = encode("aaabdaaabac", m)
    assert ids == [258, 100, 258, 97, 99], f"got {ids}"
    assert decode(ids, m) == "aaabdaaabac"
    print("ok  encode / decode on the worked example:", ids)

    merges = train_bpe(TEXT, 30)
    assert len(merges) == 30
    tokens = encode(TEXT, merges)
    assert decode(tokens, merges) == TEXT, "round trip failed on the training text"
    unseen = "héllo wörld ☃ speak"
    assert decode(encode(unseen, merges), merges) == unseen, "round trip failed on unseen text with non-ASCII"
    assert encode("", merges) == [] and decode([], merges) == ""
    print("ok  round trip on training text, unseen text and unicode")

    ratio = compression_ratio(TEXT, merges)
    assert ratio > 1.5, f"compression ratio {ratio:.2f} is too low"
    print(f"ok  compression ratio {ratio:.2f} ({len(TEXT.encode('utf-8'))} bytes -> {len(tokens)} tokens)")

    tok = BPETokenizer()
    tok.train(TEXT, 256 + 20)
    assert tok.vocab_size == 276, f"vocab_size {tok.vocab_size}"
    assert tok.decode(tok.encode(TEXT)) == TEXT
    path = os.path.join(tempfile.mkdtemp(), "tok.json")
    tok.save(path)
    tok2 = BPETokenizer()
    tok2.load(path)
    assert tok2.merges == tok.merges and tok2.encode(TEXT) == tok.encode(TEXT)
    with open(path, encoding="utf-8") as f:
        assert isinstance(json.load(f), list), "save merges as a JSON list"
    print("ok  BPETokenizer train / encode / decode / save / load")

    print("\nAll checks passed. Now answer the questions in lesson10_bpe_tokenizer.md")


if __name__ == "__main__":
    run_checks()