"""识别结果的后处理：利用词典与上下文，修正"瓣证法 → 辩证法"这类形近误识。

为什么不能只靠 OCR：单字识别只看局部像素，模糊、反光、印章遮挡时会把
形近字认错；而这类错误几乎都是"词内错字"——错字本身不在词典里，正确
写法却是高频词，于是"上下文（邻字组合）"就成了最强的纠错信号。

策略（保守优先，宁可不改也不改错）：
  1. 只在纯汉字的滑动窗口内考虑（英文、数字、标点一律不碰）；
  2. 窗口本身是词典里的词 → 认为正确，跳过；
  3. 只把**一个字**换成形近候选（见 CONFUSIONS）；
  4. 替换后必须成为词典词，且词频足够高（min_freq）、且显著高于原词频
     （min_ratio）——避免把生僻但正确的专名改坏；
  5. 相邻位置不同时改，防止"改两处把词改没了"。

正则边界是刻意留的：`LexiconCorrector` 是唯一实现，后续想接语言模型/
领域词表，照 registry 再加一个 `Corrector` 即可，主流程不用动。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .registry import Registry
from .runtime_env import prepare_jieba

log = logging.getLogger(__name__)


class Corrector:
    """纠错器接口：correct(text) 返回 (新文本, 修改列表)。不允许改变长度。"""

    name = "base"
    display_name = "基础"

    def __init__(self, options: dict | None = None) -> None:
        self.options = dict(options or {})

    def correct(self, text: str) -> tuple[str, list[dict[str, object]]]:
        return text, []


CORRECTORS: Registry["Corrector"] = Registry("纠错器")


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
    )


# 形近 / 常被 OCR 混淆的字组：**同组互换**，只用于"替换后成词"的校验
_CONFUSION_GROUPS: tuple[str, ...] = (
    "辩辨瓣辫",
    "现观",
    "己已巳",
    "未末",
    "戌戍戊",
    "侯候",
    "即既",
    "拔拨",
    "折拆析",
    "祟崇",
    "囱囟",
    "兔免",
    "亳毫",
    "治冶",
    "洒酒",
    "睛晴",
    "耍要",
    "茶荼",
    "土士",
    "日曰",
    "千干于",
    "由甲申",
    "刺剌",
    "夕歹",
    "贝见",
    "今令",
    "处外",
    "人入八",
    "又叉",
    "刀力",
    "工厂广疒",
    "木本术米",
    "史吏",
    "白自",
    "目日且",
    "田由甲",
    "类娄",
    "育盲",
    "概慨",
    "增赠",
    "摸模",
    "慢漫",
    "睛晴",
    "析折",
    "殖植",
    "仿访",
    "绕饶",
    "姆母",
    "腊蜡",
    "籍藉",
)


def _build_confusions() -> dict[str, tuple[str, ...]]:
    table: dict[str, list[str]] = {}
    for group in _CONFUSION_GROUPS:
        for char in group:
            for other in group:
                if other == char:
                    continue
                bucket = table.setdefault(char, [])
                if other not in bucket:
                    bucket.append(other)
    return {char: tuple(alts) for char, alts in table.items()}


CONFUSIONS = _build_confusions()

_FREQ_CACHE: dict[str, float] | None = None


def configure_jieba(userdict_paths=None) -> None:
    """登记 jieba 用户词典，并让词频缓存失效（下次纠错时重新加载）。

    词典路径来自配置 ``postprocess.userdicts``；相对路径按程序根目录解析。
    """
    global _FREQ_CACHE
    from .runtime_env import set_userdicts  # noqa: PLC0415 - 避免循环导入

    set_userdicts(userdict_paths or [])
    _FREQ_CACHE = None


def _jieba_freq() -> dict[str, float]:
    """jieba 词典的词频表（词 → 频次）。取不到就返回空表，纠错自动降级为"不纠"。"""
    global _FREQ_CACHE
    if _FREQ_CACHE is not None:
        return _FREQ_CACHE
    try:
        import jieba  # noqa: PLC0415

        prepare_jieba(jieba)
        jieba.initialize()
        _FREQ_CACHE = {str(word): float(freq) for word, freq in jieba.dt.FREQ.items()}
    except Exception as exc:  # noqa: BLE001 - 纠错是增强项，失败不能影响主流程
        log.warning("无法加载 jieba 词频，上下文纠错已跳过：%s", exc)
        _FREQ_CACHE = {}
    return _FREQ_CACHE


@CORRECTORS.register(
    "lexicon",
    description="词典 + 形近混淆集纠错（本地，零联网）",
    order=10,
)
class LexiconCorrector(Corrector):
    """用 jieba 词频 + 形近字表，把"词内错字"改回高频正确词。"""

    name = "lexicon"
    display_name = "词典纠错"

    def __init__(self, options: dict | None = None) -> None:
        super().__init__(options)
        self.min_freq = float(self.options.get("min_freq", 80))
        self.min_ratio = float(self.options.get("min_ratio", 8.0))
        self.max_window = int(self.options.get("max_window", 4))
        configure_jieba(self.options.get("userdicts"))
        self._custom = self._load_lexicon()

    # ---------- 词表 ----------
    def _load_lexicon(self) -> dict[str, float]:
        words: dict[str, float] = {}
        for word in self.options.get("lexicon") or []:
            text = str(word).strip()
            if text:
                words[text] = 1e9
        path = str(self.options.get("lexicon_file") or "").strip()
        if path:
            target = Path(path)
            if not target.is_absolute():
                target = Path(__file__).resolve().parent.parent / target
            if target.is_file():
                try:
                    for line in target.read_text(encoding="utf-8-sig").splitlines():
                        text = line.strip()
                        if text and not text.startswith("#"):
                            words[text] = 1e9
                except OSError as exc:  # pragma: no cover - 读不到只记日志
                    log.warning("自定义词表读取失败 %s：%s", target, exc)
        return words

    def _vocab(self) -> dict[str, float]:
        if self._custom:
            merged = dict(_jieba_freq())
            merged.update(self._custom)
            return merged
        return _jieba_freq()

    # ---------- 纠错 ----------
    def _proposals(self, text: str, vocab: dict[str, float]) -> list[tuple[int, str, str, float]]:
        found: list[tuple[int, str, str, float]] = []
        length = len(text)
        for start in range(length):
            if not _is_cjk(text[start]):
                continue
            for size in range(2, self.max_window + 1):
                end = start + size
                if end > length:
                    break
                window = text[start:end]
                if any(not _is_cjk(char) for char in window):
                    break
                window_freq = vocab.get(window, 0.0)
                if window_freq >= self.min_freq:
                    continue  # 本身就是常用词，认为识别正确
                for offset, char in enumerate(window):
                    for alt in CONFUSIONS.get(char, ()):
                        variant = window[:offset] + alt + window[offset + 1 :]
                        variant_freq = vocab.get(variant, 0.0)
                        if variant_freq < self.min_freq:
                            continue
                        if variant_freq < window_freq * self.min_ratio:
                            continue
                        found.append((start + offset, alt, variant, variant_freq))
        return found

    def _protected_positions(self, text: str, vocab: dict[str, float]) -> list[bool]:
        """被词典里的词覆盖的位置不参与替换：宁可漏改，也不能把正确的词改坏。"""
        protected = [False] * len(text)
        index = 0
        length = len(text)
        while index < length:
            matched = 0
            for size in range(min(self.max_window, length - index), 1, -1):
                if vocab.get(text[index : index + size], 0.0) >= self.min_freq:
                    matched = size
                    break
            if matched:
                for offset in range(index, index + matched):
                    protected[offset] = True
                index += matched
            else:
                index += 1
        return protected

    def correct(self, text: str) -> tuple[str, list[dict[str, object]]]:
        if not text or not any(_is_cjk(char) for char in text):
            return text, []
        vocab = self._vocab()
        if not vocab:
            return text, []

        protected = self._protected_positions(text, vocab)
        best: dict[int, tuple[str, str, float]] = {}
        for position, alt, word, freq in self._proposals(text, vocab):
            if 0 <= position < len(protected) and protected[position]:
                continue
            current = best.get(position)
            if current is None or freq > current[2]:
                best[position] = (alt, word, freq)

        chars = list(text)
        applied: list[int] = []
        edits: list[dict[str, object]] = []
        for position, (alt, word, freq) in sorted(best.items(), key=lambda item: -item[1][2]):
            if any(abs(position - used) <= 1 for used in applied):
                continue  # 相邻两处一起改容易把词改坏，只保留更可信的一处
            applied.append(position)
            edits.append(
                {
                    "index": position,
                    "from": text[position],
                    "to": alt,
                    "word": word,
                    "freq": int(freq),
                }
            )
            chars[position] = alt
        return "".join(chars), edits


@CORRECTORS.register(
    "context",
    description="上下文纠错：整页分词后按语境重打分，修正跨字误识（本地，零联网）",
    order=5,
)
class ContextCorrector(LexiconCorrector):
    """在整段文字上纠错：不只看"这个词像不像词"，还看它在句子里合不合理。

    与 ``lexicon`` 的区别：

    * 候选不限于一个字的替换——可以把被 OCR 拆开的相邻字重新合词（``己`` + ``经`` → ``已经``）；
    * 打分是**整词的语境分**：词频 + 该词与前后词在本页共现的频率（同一页反复出现的词更可信）；
    * 一次只在"最可疑"的位置上改，且要求分数增益超过 ``min_gain``，宁可不改。

    仍然坚持**等长替换**：只换字、不增删字，行数与每行长度不变，"行 ← 坐标"对应关系不破。
    """

    name = "context"
    display_name = "上下文纠错"
    # 词典词只用于"保护"，不参与"候选"：否则会把正文里本来正确的写法
    # 也拽向词表里的那个词，出现"越纠越错"。
    _LEXICON_WEIGHT_LIMIT = 1e8

    def __init__(self, options: dict | None = None) -> None:
        super().__init__(options)
        self.min_gain = float(self.options.get("min_gain", 0.5))
        self.max_changes = int(self.options.get("max_changes", 60))
        self.bigram_weight = float(self.options.get("bigram_weight", 0.6))

    # ---------- 工具 ----------
    @staticmethod
    def _segment(text: str) -> list[str]:
        import jieba  # noqa: PLC0415

        prepare_jieba(jieba)
        return [token for token in jieba.cut(text) if token]

    def _bigrams(self, tokens: list[str]) -> dict[tuple[str, str], int]:
        counts: dict[tuple[str, str], int] = {}
        for left, right in zip(tokens, tokens[1:]):
            if not left.strip() or not right.strip() or "\n" in (left, right):
                continue
            counts[(left, right)] = counts.get((left, right), 0) + 1
        return counts

    def _score(
        self,
        word: str,
        vocab: dict[str, float],
        bigrams: dict[tuple[str, str], int],
        prev_word: str,
        next_word: str,
    ) -> float:
        import math  # noqa: PLC0415

        freq = max(1.0, float(vocab.get(word, 0.0)))
        score = math.log(freq)
        if self.bigram_weight:
            score += self.bigram_weight * math.log1p(bigrams.get((prev_word, word), 0))
            score += self.bigram_weight * math.log1p(bigrams.get((word, next_word), 0))
        return score

    def _candidates(
        self,
        span: str,
        vocab: dict[str, float],
        bigrams: dict[tuple[str, str], int],
        prev_word: str,
        next_word: str,
    ) -> list[tuple[str, float, str, float]]:
        """返回 (候选词, 增益, 原写法, 候选词频)。"""
        found: list[tuple[str, float, str, float]] = []
        base = self._score(span, vocab, bigrams, prev_word, next_word)
        for position, char in enumerate(span):
            for alt in CONFUSIONS.get(char, ()):
                variant = span[:position] + alt + span[position + 1 :]
                freq = vocab.get(variant, 0.0)
                if freq < self.min_freq:
                    continue
                gain = self._score(variant, vocab, bigrams, prev_word, next_word) - base
                if gain > 0:
                    found.append((variant, gain, span, freq))
        return found

    # ---------- 主流程 ----------
    def correct(self, text: str) -> tuple[str, list[dict[str, object]]]:
        if not text or not any(_is_cjk(char) for char in text):
            return text, []
        vocab = self._vocab()
        if not vocab:
            return text, []

        try:
            tokens = self._segment(text)
        except Exception:  # noqa: BLE001 - 分词不可用时退回单字级纠错
            return super().correct(text)

        bigrams = self._bigrams(tokens)
        offsets: list[int] = []
        cursor = 0
        for token in tokens:
            offsets.append(cursor)
            cursor += len(token)
        protected = self._protected_positions(text, vocab)
        # 候选只用"普通词表"，词典词交给 protected 保护
        plain_vocab = {word: freq for word, freq in vocab.items() if freq < self._LEXICON_WEIGHT_LIMIT}
        edits: list[dict[str, object]] = []
        changed = 0
        index = 0
        while index < len(tokens) and changed < self.max_changes:
            token = tokens[index]
            if not token.strip() or "\n" in token or not all(_is_cjk(c) for c in token):
                index += 1
                continue
            # 词典词（专业术语）整体跳过，避免被"更像常用词"的候选改坏
            if any(protected[pos] for pos in range(offsets[index], offsets[index] + len(token))):
                index += 1
                continue
            # 常用词且不含易混字：认为识别正确，直接跳过（自定义词表也走这条，天然被保护）
            if vocab.get(token, 0.0) >= self.min_freq and not any(c in CONFUSIONS for c in token):
                index += 1
                continue

            best: tuple[int, str, float, str] | None = None  # (span_end, variant, gain, span_text)
            for width in range(1, self.max_window + 1):
                end = index + width
                if end > len(tokens):
                    break
                span_tokens = tokens[index:end]
                if any("\n" in t or not t.strip() for t in span_tokens):
                    break
                span = "".join(span_tokens)
                if len(span) > self.max_window or not all(_is_cjk(c) for c in span):
                    break
                prev_word = tokens[index - 1] if index > 0 else ""
                next_word = tokens[end] if end < len(tokens) else ""
                for variant, gain, original, _freq in self._candidates(
                    span, plain_vocab, bigrams, prev_word, next_word
                ):
                    if best is None or gain > best[2]:
                        best = (end, variant, gain, original)

            if best is not None and best[2] >= self.min_gain:
                end, variant, gain, original = best
                tokens[index:end] = [variant]
                edits.append(
                    {"from": original, "to": variant, "word": variant, "gain": round(gain, 2)}
                )
                changed += 1
                index += 1
            else:
                index += 1

        return "".join(tokens), edits


@CORRECTORS.register("off", description="关闭纠错", order=90)
class NullCorrector(Corrector):
    name = "off"
    display_name = "不纠错"


def select_corrector(name: str = "lexicon", options: dict | None = None) -> Corrector:
    """按名字取纠错器；名字写错时退回"不纠错"，不让整条流水线失败。"""
    try:
        entry = CORRECTORS.entry(name)
    except Exception:  # noqa: BLE001 - 配置写错不应该毁掉整次任务
        return NullCorrector(options)
    return entry.cls(options)  # type: ignore[return-value]


def correct_lines(
    texts: list[str], corrector: Corrector | None
) -> tuple[list[str], list[dict[str, object]]]:
    """整页一起纠错（利用跨行上下文），再按行还原。

    替换是 1:1 的字符替换，所以行数、每行长度都不变；一旦发现对不上就
    原样返回，绝不破坏"行 ← 坐标"的对应关系。
    """
    if corrector is None or not texts:
        return list(texts), []
    joined = "\n".join(texts)
    fixed, edits = corrector.correct(joined)
    parts = fixed.split("\n")
    if len(parts) != len(texts):
        return list(texts), []
    return parts, edits
