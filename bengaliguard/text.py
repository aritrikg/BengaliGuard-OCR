"""Unicode, CTC vocabularies, and edit distances."""
from __future__ import annotations
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Sequence

BLANK = "<blank>"
UNK = "<unk>"
REPLACEMENT = "\ufffd"

def normalize(text: str) -> str:
    # Preserve punctuation, join controls, digits, inner whitespace. Trim outer annotation whitespace.
    return unicodedata.normalize("NFC", str(text)).strip()

def clusters(text: str) -> list[str]:
    try:
        import regex
    except ImportError as e:
        raise RuntimeError("Install regex==2025.7.33 for Unicode-16 grapheme segmentation.") from e
    return regex.findall(r"\X", normalize(text))

def units(text: str, mode: str) -> list[str]:
    return clusters(text) if mode == "grapheme" else list(normalize(text))

@dataclass
class Vocab:
    tokens: list[str]
    mode: str = "codepoint"

    def __post_init__(self):
        if self.tokens[:2] != [BLANK, UNK] or len(set(self.tokens)) != len(self.tokens):
            raise ValueError("Invalid vocabulary; blank=0, unknown=1.")
        self.index = {v: i for i,v in enumerate(self.tokens)}

    @classmethod
    def build(cls, texts: Iterable[str], mode="codepoint"):
        tokens = {t for x in texts for t in units(x, mode)}
        return cls([BLANK, UNK] + sorted(tokens), mode)

    def encode(self, text):
        return [self.index.get(t, 1) for t in units(text,self.mode)]

    def decode(self, ids: Sequence[int]) -> str:
        return normalize("".join(REPLACEMENT if i == 1 else self.tokens[i]
                                 for i in ids if i != 0))

    def to_dict(self):
        return {"tokens": self.tokens, "mode": self.mode}

    @classmethod
    def from_dict(cls, d):
        return cls(d["tokens"], d["mode"])

def min_ctc_steps(ids: Sequence[int]) -> int:
    return len(ids) + sum(a == b for a,b in zip(ids, ids[1:]))

def collapse_ctc(ids: Iterable[int]) -> tuple[int,...]:
    out=[]; prev=None
    for i in ids:
        if i != prev and i != 0:
            out.append(int(i))
        prev=i
    return tuple(out)

def edit_distance(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a,b=b,a
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):
            nxt.append(min(nxt[-1]+1,row[j]+1,row[j-1]+int(x!=y)))
        row=nxt
    return row[-1]

def disagreement(a: str,b: str) -> float:
    x,y=clusters(a),clusters(b)
    return edit_distance(x,y)/max(1,len(x),len(y))
