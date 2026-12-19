"""识别后审查：把"读起来压根不通顺"的字词挑出来，改成词典里更像人话的写法。

与 ``postprocess``（形近字 + 语境）的分工：

* ``postprocess`` 只相信**已知的形近关系**（辩/辨/瓣…），保守但覆盖面有限；
* ``review`` 反过来问一句：**这个 2~4 字的片段根本不像一个词吗？** 如果不像，
  就在词表里找"只差一个字、但高频得多"的词替换掉它。

所以 review 能修掉不在形近字表里的错，例如：

* ``瓣证法`` → ``辩证法``（"瓣证法"不是词，"辩证法"只差一个字且高频）
* ``周未`` → ``周末``、``己经`` → ``已经``、``辩认`` → ``辨认``

它同样坚持**等长替换**（只换字，不增删字），因此行数、每行长度、行与坐标的对应
关系都不变。找不到可信替换的片段不会被硬改，而是记进「审查报告」，留给人工复核。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .postprocess import CONFUSIONS, LexiconCorrector, _is_cjk, _jieba_freq

log = logging.getLogger(__name__)

REPORT_NAME = "审查报告.txt"


def _tokenize(text: str) -> list[tuple[int, int, str]]:
    """jieba 分词并附上每个词在原文里的位置。"""
    import jieba  # noqa: PLC0415

    from .runtime_env import prepare_jieba  # noqa: PLC0415

    prepare_jieba(jieba)
    tokens: list[tuple[int, int, str]] = []
    cursor = 0
    for token in jieba.cut(text):
        if not token:
            continue
        tokens.append((cursor, cursor + len(token), token))
        cursor += len(token)
    if cursor != len(text):  # 分词器没原样回吐时退化为逐字，保证坐标不错位
        return [(index, index + 1, char) for index, char in enumerate(text)]
    return tokens

# 模块级缓存：词表索引构建一次就够了（按 min_freq/max_window 区分）
_INDEX_CACHE: dict[tuple[int, int], dict[tuple[int, int, str], set[str]]] = {}
_VOCAB_CACHE: dict[int, dict[str, float]] = {}


def _find_spec_cache() -> None:
    """占位函数，保持与其它模块一致的导入风格（无副作用）。"""


@dataclass
class ReviewIssue:
    """一处审查修正（或一处"仍存疑"的记录）。"""

    index: int
    original: str
    replaced: str
    reason: str
    score: float
    line_before: str = ""
    line_after: str = ""
    applied: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "line": self.index + 1,
            "original": self.original,
            "replaced": self.replaced,
            "reason": self.reason,
            "score": round(self.score, 2),
        }


class TextReviewer:
    """按词表审查识别结果：只改"不像词"的片段，每页有上限。"""

    def __init__(self, options: dict | None = None, postprocess: dict | None = None) -> None:
        self.options = dict(options or {})
        self.min_freq = int(self.options.get("min_freq", 80))
        self.min_ratio = float(self.options.get("min_ratio", 10.0))
        self.max_window = int(self.options.get("max_window", 4))
        self.max_changes = int(self.options.get("max_changes", 80))
        # 单字词频天然偏高（"瓣"也有 466），单字要更严才当"可信"
        self.single_char_trust = int(self.options.get("single_char_trust", 5000))
        # 只有片段里出现"冷僻到不像正文用字"的字，才敢按形近字改写
        self.rare_char = float(self.options.get("rare_char", 2000))
        self.note_char = float(self.options.get("note_char", 300))
        # 高频词直接可信（条件 / 因此 / 有效 …），不需要形近字或上下文佐证
        self.absolute_strong = float(self.options.get("strong_freq", 1200))
        # 同一页里反复出现的词，天然是这份文档的正确写法（公理 / 恩格斯 …）
        self.doc_counts: dict[str, int] = {}
        self.doc_min_count = int(self.options.get("doc_min_count", 1))

        # 词表：jieba 词频 + 用户词表（词表里的词只做"保护 + 可信词"，不参与替换源）
        lexicon = LexiconCorrector(postprocess or {})
        self.vocab = lexicon._vocab()
        self.lexicon = lexicon
        self.index = _WORD_INDEX(self.min_freq, self.max_window)

    # ------------------------------------------------------------ 候选
    def _candidates(self, window: str, vocab: dict[str, float]) -> list[tuple[str, float, bool]]:
        """列出"与 window 只差一个字"的所有词，按词频从高到低。"""
        size = len(window)
        buckets: set[str] = set()
        for position, char in enumerate(window):
            buckets |= self.index.get((size, position, char), set())
        found: list[tuple[str, float, bool]] = []
        for candidate in buckets:
            if candidate == window:
                continue
            diffs = [(a, b) for a, b in zip(candidate, window) if a != b]
            if len(diffs) != 1:
                continue
            freq = vocab.get(candidate, 0.0)
            if freq < self.min_freq:
                continue
            found.append((candidate, freq, diffs[0][0] in CONFUSIONS.get(diffs[0][1], ())))
        found.sort(key=lambda item: item[1], reverse=True)
        return found

    # ------------------------------------------------------------ 审查
    def review_line(self, text: str, index: int = 0) -> tuple[str, list[ReviewIssue]]:
        if not text:
            return text, []
        vocab = self.vocab
        protected = self.lexicon._protected_positions(text, vocab)
        length = len(text)

        proposals: list[tuple[int, int, str, float]] = []
        suggestions: list[tuple[int, int, str, float]] = []
        tokens = _tokenize(text)
        # 只审查"不像词"的连续片段：每个 token 在词表里都低于 min_freq 才算可疑。
        # 常见字（的/了/是/也…）本身高频，不会被当成错字，避免把"这是"改"这个"。
        i = 0
        while i < len(tokens):
            start_i = i
            rare = []
            while i < len(tokens):
                token = tokens[i][2]
                if not token.strip() or not all(_is_cjk(char) for char in token):
                    break
                # 单字词频天然偏高（"瓣"也有 466），单字要更严才当"可信"
                trust = self.single_char_trust if len(token) == 1 else self.min_freq
                if vocab.get(token, 0.0) >= trust:
                    break
                rare.append(i)
                i += 1
            if rare:
                run_start = tokens[start_i][0]
                run_end = tokens[i - 1][1]
                for begin in range(start_i, i):
                    for finish in range(begin, min(i, begin + self.max_window)):
                        start = tokens[begin][0]
                        end = tokens[finish][1]
                        window = text[start:end]
                        if not (2 <= len(window) <= self.max_window):
                            continue
                        if any(not _is_cjk(char) for char in window):
                            continue
                        if any(protected[start:end]):
                            continue
                        window_freq = vocab.get(window, 0.0)
                        if window_freq >= self.min_freq:
                            continue
                        candidates = self._candidates(window, vocab)
                        if not candidates:
                            continue
                        rare_window = any(vocab.get(char, 0.0) < self.rare_char for char in window)
                        chosen: tuple[int, int, str, float] | None = None
                        acceptable: list[tuple[bool, int, float, str]] = []
                        for candidate, candidate_freq, confusable in candidates[:8]:
                            if candidate_freq < max(self.min_freq, window_freq * self.min_ratio):
                                continue
                            seen_here = self.doc_counts.get(candidate, 0) >= self.doc_min_count
                            # 两类"真凭实据"：
                            # ① 只差一个形近字（周未→周末、瓣证法→辩证法、宏现→宏观）——
                            #    形近表很小很准，这一类可以直接改
                            # ② 本页别处已经这么写，且片段里有冷僻字（突践→实践）
                            # 光"高频"或光"本页出现过"都不够：那样会把 微现 改成 出现、
                            # 因向 改成 因为。宁可只给建议，也不改错。
                            if not (confusable or (rare_window and seen_here)):
                                continue
                            acceptable.append((confusable, self.doc_counts.get(candidate, 0), candidate_freq, candidate))
                        if acceptable:
                            # 形近优先（宏现→宏观，不要 出现），其次"本页用得更多"，最后比词频
                            acceptable.sort(reverse=True)
                            _conf, doc_count, candidate_freq, candidate = acceptable[0]
                            score = math.log(candidate_freq) - math.log(max(1.0, window_freq))
                            if doc_count:
                                score += 0.5 * math.log1p(doc_count)
                            chosen = (start, end, candidate, score)
                        if chosen is not None:
                            proposals.append(chosen)
                        elif (start == run_start and end == run_end) and (
                            confusable or (end - start) >= 3
                        ):
                            # 只对"整段可疑片段"给建议；片段内部的小窗口（新入 之于
                            # 新入职）不给。两字片段还要求形近，否则全是噪音。
                            for candidate, candidate_freq, cand_confusable in candidates[:3]:
                                if (cand_confusable or (end - start) >= 3) and candidate_freq >= self.absolute_strong:
                                    suggestions.append((start, end, candidate, candidate_freq))
                                    break
                i = max(i, start_i + 1)
            else:
                i += 1

        # 先修最长的可疑片段（覆盖最多错字），同长度里再按可信度排
        proposals.sort(key=lambda item: (item[1] - item[0], item[3]), reverse=True)
        taken = [False] * length
        applied: list[tuple[int, int, str, float]] = []
        for start, end, candidate, score in proposals:
            if len(applied) >= self.max_changes:
                break
            if any(taken[start:end]):
                continue
            applied.append((start, end, candidate, score))
            for position in range(start, end):
                taken[position] = True

        # 没被采纳的"高频建议"：只在报告里给人工参考，正文一个字也不动
        honest_suggestions: list[tuple[int, int, str, float]] = []
        for start, end, candidate, candidate_freq in suggestions:
            if any(taken[start:end]):
                continue
            honest_suggestions.append((start, end, candidate, candidate_freq))
            for position in range(start, end):
                taken[position] = True

        if not applied:
            # 一个字都没改，也仍然把"读不通"的片段和建议报出来供人工复核
            issues = self._suggestion_issues(text, index, honest_suggestions)
            issues.extend(self._notes(text, index))
            return text, issues

        applied.sort(key=lambda item: item[0])
        issues: list[ReviewIssue] = []
        out: list[str] = []
        cursor = 0
        for start, end, candidate, score in applied:
            out.append(text[cursor:start])
            out.append(candidate)
            cursor = end
            issues.append(
                ReviewIssue(
                    index=index,
                    original=text[start:end],
                    replaced=candidate,
                    reason=f"「{text[start:end]}」不是词表里的词，改成只差一个字的常用词「{candidate}」",
                    score=score,
                    line_before=text,
                )
            )
        out.append(text[cursor:])
        fixed = "".join(out)
        for issue in issues:
            issue.line_after = fixed

        # 修完仍"整段不像话"的片段，留给人工复核
        issues.extend(self._suggestion_issues(fixed, index, honest_suggestions))
        issues.extend(self._notes(fixed, index))
        return fixed, issues

    def _suggestion_issues(
        self, text: str, index: int, items: Iterable[tuple[int, int, str, float]]
    ) -> list[ReviewIssue]:
        """把"没证据、只是高频更像"的候选写成建议，不修改正文。"""
        issues: list[ReviewIssue] = []
        for start, end, candidate, candidate_freq in items:
            issues.append(
                ReviewIssue(
                    index=index,
                    original=text[start:end],
                    replaced=candidate,
                    reason=f"[建议]「{text[start:end]}」不像词，可能是「{candidate}」，但全文没有别的佐证",
                    score=math.log(max(1.0, candidate_freq)),
                    line_before=text,
                    line_after=text,
                    applied=False,
                )
            )
        return issues

    def _notes(self, text: str, index: int) -> list[ReviewIssue]:
        """把"连词表里都找不到词"的连续汉字串挑出来，交人工复核。"""
        notes: list[ReviewIssue] = []
        unknown: list[str] = []

        def flush() -> None:
            if len(unknown) >= 4:
                chunk = "".join(unknown)
                notes.append(
                    ReviewIssue(
                        index=index,
                        original=chunk,
                        replaced=chunk,
                        reason="整段都不像词表里的词，建议人工复核",
                        score=0.0,
                        line_before=text,
                        line_after=text,
                    )
                )
            unknown.clear()

        def walk(segment: str) -> None:
            position = 0
            while position < len(segment):
                known = 0
                for size in range(min(self.max_window, len(segment) - position), 1, -1):
                    if self.vocab.get(segment[position:position + size], 0.0) >= self.min_freq:
                        known = size
                        break
                if known:
                    flush()
                    position += known
                elif self.vocab.get(segment[position], 0.0) < self.note_char:
                    unknown.append(segment[position])
                    position += 1
                else:
                    # 常见字只是没组成词表里的词，不算"读不通"，别刷报告的屏
                    flush()
                    position += 1

        current: list[str] = []
        for char in text:
            if _is_cjk(char):
                current.append(char)
            else:
                walk("".join(current))
                current.clear()
                flush()
        walk("".join(current))
        flush()
        return notes

    def review_lines(self, texts: Iterable[str]) -> tuple[list[str], list[ReviewIssue]]:
        lines = list(texts)
        self.doc_counts = self._count_document_words(lines)
        fixed: list[str] = []
        issues: list[ReviewIssue] = []
        for index, text in enumerate(lines):
            new_text, found = self.review_line(text, index)
            fixed.append(new_text)
            issues.extend(found)
        self.doc_counts = {}
        return fixed, issues

    def _count_document_words(self, texts: Iterable[str]) -> dict[str, int]:
        """统计本页里"像词"的 token 次数，供"这份文档自己就这么写"的证据使用。"""
        counts: dict[str, int] = {}
        for text in texts:
            for _start, _end, token in _tokenize(text):
                if len(token) >= 2 and all(_is_cjk(char) for char in token):
                    if self.vocab.get(token, 0.0) >= self.min_freq:
                        counts[token] = counts.get(token, 0) + 1
        return counts

    def review_text(self, text: str) -> tuple[str, list[ReviewIssue]]:
        """整段（含换行）审查，保持行数不变。"""
        lines = text.split("\n")
        fixed, issues = self.review_lines(lines)
        return "\n".join(fixed), issues


def _WORD_INDEX(min_freq: int, max_window: int) -> dict[tuple[int, int, str], set[str]]:
    key = (min_freq, max_window)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    vocab = _VOCAB(min_freq)
    index: dict[tuple[int, int, str], set[str]] = {}
    for word in vocab:
        size = len(word)
        if not (2 <= size <= max_window) or not all(_is_cjk(char) for char in word):
            continue
        for position, char in enumerate(word):
            index.setdefault((size, position, char), set()).add(word)
    _INDEX_CACHE[key] = index
    return index


def _VOCAB(min_freq: int) -> dict[str, float]:
    cached = _VOCAB_CACHE.get(min_freq)
    if cached is not None:
        return cached
    vocab = _jieba_freq()
    filtered = {word: freq for word, freq in vocab.items() if freq >= min_freq}
    _VOCAB_CACHE[min_freq] = filtered
    return filtered


def write_report(job_dir: Path, issues: list[ReviewIssue], source: str = "") -> Path | None:
    """把审查结果追加写入「审查报告.txt」；写不了只记日志，不影响主流程。"""
    try:
        target = Path(job_dir) / REPORT_NAME
        if not target.parent.is_dir():
            # 任务目录都没建起来（多半是更早的步骤已失败），报告属于可选产物，静默跳过
            return None
        lines: list[str] = []
        if source:
            lines.append(f"=== {source} ===")
        for issue in issues:
            if not issue.applied:
                lines.append(f"[建议] {issue.original or '(整行)'} → {issue.replaced}（{issue.reason}）")
            elif issue.original == issue.replaced:
                lines.append(f"[需复核] {issue.reason}：{issue.original}")
            else:
                lines.append(f"{issue.original} → {issue.replaced}（{issue.reason}）")
        lines.append("")
        with target.open("a", encoding="utf-8-sig") as handle:
            handle.write("\n".join(lines) + "\n")
        return target
    except OSError as exc:  # pragma: no cover - 报告只是辅助信息
        log.warning("审查报告写入失败：%s", exc)
        return None
