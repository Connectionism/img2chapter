"""标题抽取实现：显式标题 > 关键词组合 > 首句。"""
from __future__ import annotations

import re
from typing import Any

from ..models import Block, TitleResult
from ..runtime_env import prepare_jieba
from ..textutil import (
    clean_line,
    dedupe_keywords,
    first_sentence,
    has_cjk,
    strip_numbering,
    strip_trailing_leader,
)
from . import TITLE_EXTRACTORS
from .base import TitleExtractor, fit_title

_ALLOW_POS = ("n", "ns", "nt", "nz", "nr", "vn", "v", "an", "eng")

_STOPWORDS = {
    "我们", "他们", "你们", "这个", "那个", "这些", "那些", "什么", "怎么", "为什么",
    "可以", "进行", "以及", "但是", "因为", "所以", "没有", "已经", "还是", "就是",
    "这样", "那样", "问题", "情况", "工作", "方面", "相关", "要求", "需要", "目前",
    "同时", "通过", "根据", "关于", "对于", "其中", "一个", "一次", "一样", "不会",
    "不能", "不是", "还有", "并且", "而且", "如果", "虽然", "然后", "现在", "之后",
    "之前", "以上", "以下", "之间", "大家", "各位", "各位同事", "有关", "有关方面",
    "提出", "认为", "表示", "指出", "指出问题", "进一步", "继续", "加强", "做好",
    "会议", "会上", "本次", "今天", "昨天", "明天", "本年度", "今年", "去年",
}

_jieba_ready = False


def _jieba():
    global _jieba_ready
    import jieba
    import jieba.analyse

    if not _jieba_ready:
        prepare_jieba(jieba)
        _jieba_ready = True
    return jieba


def _acceptable(word: str) -> bool:
    w = (word or "").strip()
    if len(w) < 2 or w in _STOPWORDS:
        return False
    if re.fullmatch(r"[\d.%]+", w):
        return False
    if re.fullmatch(r"[a-zA-Z]{1,2}", w):
        return False
    return has_cjk(w) or re.fullmatch(r"[a-zA-Z][a-zA-Z\-]{2,}", w) is not None


def _heading_from_blocks(blocks: list[Block], max_len: int = 40) -> str | None:
    for block in blocks[:3]:
        text = clean_line(block.text)
        if not text or len(text) > max_len:
            continue
        if block.heading_cue >= 0.70:
            candidate = strip_trailing_leader(strip_numbering(text))
            if len(candidate) >= 2:
                return candidate
    return None


class _KeywordBase(TitleExtractor):
    method = "tfidf"

    def _keywords(self, text: str, top: int, max_chars: int) -> list[str]:
        try:
            jieba = _jieba()
        except Exception:  # noqa: BLE001 - 没装 jieba 或词典损坏时退回首句
            return []
        try:
            if self.method == "textrank":
                raw = jieba.analyse.textrank(
                    text, topK=top * 4, withWeight=True, allowPOS=_ALLOW_POS
                )
            else:
                raw = jieba.analyse.extract_tags(
                    text, topK=top * 4, withWeight=True, allowPOS=_ALLOW_POS
                )
        except Exception:  # noqa: BLE001 - 词性表缺失等异常时退回无词性过滤
            try:
                raw = jieba.analyse.extract_tags(text, topK=top * 4, withWeight=True)
            except Exception:  # noqa: BLE001
                return []
        words = [w for w, _weight in raw if _acceptable(w)]
        words = dedupe_keywords(words)
        picked: list[str] = []
        length = 0
        for word in words:
            if len(picked) >= top:
                break
            if length + len(word) + 1 > max_chars:
                continue
            picked.append(word)
            length += len(word) + 1
        return picked

    def extract(self, text: str, blocks: list[Block], cfg: Any = None) -> TitleResult:
        max_chars, top = self._limits(cfg)
        heading = _heading_from_blocks(blocks)
        if heading:
            return TitleResult(title=fit_title(heading, max_chars), keywords=[heading], source="heading")
        words = self._keywords(text, top, max_chars)
        if words:
            return TitleResult(
                title=fit_title("·".join(words), max_chars), keywords=words, source=self.method
            )
        sentence = first_sentence(text, max_chars)
        return TitleResult(
            title=fit_title(sentence, max_chars), keywords=[], source="firstline"
        )


@TITLE_EXTRACTORS.register(
    "keyword", aliases=("tfidf",), description="显式标题优先，否则 TF-IDF 关键词组合", order=10
)
class KeywordTitleExtractor(_KeywordBase):
    name = "keyword"
    display_name = "关键词（TF-IDF）"
    method = "tfidf"


@TITLE_EXTRACTORS.register(
    "textrank", aliases=("rank",), description="TextRank 关键词组合", order=20
)
class TextRankTitleExtractor(_KeywordBase):
    name = "textrank"
    display_name = "关键词（TextRank）"
    method = "textrank"


@TITLE_EXTRACTORS.register(
    "firstline", aliases=("first", "sentence"), description="取章内第一句（原样）", order=30
)
class FirstLineTitleExtractor(TitleExtractor):
    name = "firstline"
    display_name = "首句"

    def extract(self, text: str, blocks: list[Block], cfg: Any = None) -> TitleResult:
        max_chars, _ = self._limits(cfg)
        sentence = first_sentence(text, max_chars)
        return TitleResult(title=fit_title(sentence, max_chars), keywords=[], source="firstline")


@TITLE_EXTRACTORS.register(
    "auto", aliases=("default", "mix"), description="标题线索 → 关键词 → 首句（默认）", order=5
)
class AutoTitleExtractor(TitleExtractor):
    name = "auto"
    display_name = "自动（推荐）"

    def __init__(self, **options):
        super().__init__(**options)
        self._keyword = KeywordTitleExtractor()
        self._first = FirstLineTitleExtractor()

    def extract(self, text: str, blocks: list[Block], cfg: Any = None) -> TitleResult:
        result = self._keyword.extract(text, blocks, cfg)
        if result.title and result.source in ("heading", "tfidf"):
            return result
        fallback = self._first.extract(text, blocks, cfg)
        if fallback.title:
            return fallback
        return result
