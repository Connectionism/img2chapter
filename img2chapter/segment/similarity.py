"""轻量文本相似度：字符 n-gram + TF-IDF 余弦，不依赖 sklearn。

为什么要自己写：分段要在毫秒级对几百个段落反复比较，
用字符二元组即可捕捉"讲的是不是同一件事"，且中英文通用。
"""
from __future__ import annotations

import math
import re
from collections import Counter

_PUNCT_RE = re.compile(r"[\s\W_]+", re.UNICODE)


def normalize_for_grams(text: str) -> str:
    return _PUNCT_RE.sub("", (text or "").lower())


def char_grams(text: str, n: int = 2) -> Counter[str]:
    clean = normalize_for_grams(text)
    if not clean:
        return Counter()
    if len(clean) <= n:
        return Counter([clean])
    return Counter(clean[i : i + n] for i in range(len(clean) - n + 1))


class TextSimilarity:
    """在给定语料上算 idf，然后算两段文字的余弦相似度（0~1）。"""

    def __init__(self, docs: list[str] | None = None, n: int = 2):
        self.n = n
        self._df: Counter[str] = Counter()
        self._doc_count = 0
        if docs:
            self.fit(docs)

    def fit(self, docs: list[str]) -> "TextSimilarity":
        self._df.clear()
        self._doc_count = 0
        for doc in docs:
            grams = set(char_grams(doc, self.n))
            for gram in grams:
                self._df[gram] += 1
            self._doc_count += 1
        return self

    def idf(self, gram: str) -> float:
        return math.log((1 + self._doc_count) / (1 + self._df.get(gram, 0))) + 1.0

    def vector(self, text: str, use_idf: bool = True) -> dict[str, float]:
        grams = char_grams(text, self.n)
        if not grams:
            return {}
        weights: dict[str, float] = {}
        for gram, count in grams.items():
            tf = 1.0 + math.log(count)
            weights[gram] = tf * (self.idf(gram) if use_idf else 1.0)
        norm = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        return {g: w / norm for g, w in weights.items()}

    def similarity(self, left: str, right: str) -> float:
        a = self.vector(left)
        b = self.vector(right)
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        return max(0.0, min(1.0, sum(w * b.get(g, 0.0) for g, w in a.items())))

    def distance(self, left: str, right: str) -> float:
        return 1.0 - self.similarity(left, right)
