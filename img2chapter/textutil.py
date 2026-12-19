"""文本工具：中英混排拼接、标题线索、文件名净化、全角数字规整等。"""
from __future__ import annotations

import re
import unicodedata

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
CJK_PUNCT = "，。、；：？！“”‘’（）《》〈〉【】〔〕…—～·「」『』／·"
SENT_END = "。！？；：!?;:.…）)」』”"  # 句末标点（含右括号、右引号）

_FULLWIDTH_MAP = {}
for _start, _end in ((0xFF10, 0xFF19), (0xFF21, 0xFF3A), (0xFF41, 0xFF5A)):
    for _code in range(_start, _end + 1):
        _FULLWIDTH_MAP[_code] = _code - 0xFEE0

_HEAD_PATTERNS: list[tuple[re.Pattern[str], float, str]] = [
    (re.compile(r"^第\s*[一二三四五六七八九十百千零〇两\d]+\s*[章节篇部卷回讲]"), 1.00, "第N章"),
    (re.compile(r"^(总则|目录|前言|序言|引言|摘要|结论|结语|后记|附录|致谢|参考文献)\s*$"), 0.95, "固定标题"),
    (re.compile(r"^[一二三四五六七八九十]{1,3}\s*[、．.]"), 0.92, "一、"),
    (re.compile(r"^[（(]\s*[一二三四五六七八九十]{1,3}\s*[）)]"), 0.90, "（一）"),
    (re.compile(r"^(附录|附件|附表|附图)\s*[\d一二三四五六七八九十]*"), 0.88, "附录"),
    (re.compile(r"^[（(]\s*\d{1,2}\s*[）)]"), 0.55, "(1)"),
    (re.compile(r"^\d{1,2}\s*[、．.]\s*\S"), 0.50, "1."),
    (re.compile(r"^[A-Za-z][、．.)]\s"), 0.45, "A."),
    (re.compile(r"^[一二三四五六七八九十]{1,2}是[，、]"), 0.30, "分述"),
]

_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def is_cjk_char(ch: str) -> bool:
    return bool(ch) and bool(CJK_RE.match(ch))


def visible_len(text: str) -> int:
    return len(text or "")


def normalize_width(text: str) -> str:
    """全角数字/字母 → 半角（中文标点保持原样）。"""
    if not text:
        return ""
    return text.translate(_FULLWIDTH_MAP)


def clean_line(text: str) -> str:
    text = (text or "").replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def ends_sentence(text: str) -> bool:
    text = (text or "").rstrip()
    if not text:
        return False
    return text[-1] in SENT_END


def smart_join(left: str, right: str) -> str:
    """把同一段落的两行拼起来：中文之间不空格，英文单词之间空格。"""
    a = (left or "").rstrip()
    b = (right or "").lstrip()
    if not a:
        return b
    if not b:
        return a
    last, first = a[-1], b[0]
    if is_cjk_char(last) or is_cjk_char(first) or last in CJK_PUNCT or first in CJK_PUNCT:
        return a + b
    if last.isalnum() and first.isalnum():
        return a + " " + b
    return a + b


def heading_strength(text: str, max_len: int = 40) -> tuple[float, str]:
    """返回 (0~1 的标题线索强度, 线索名称)。"""
    t = clean_line(text)
    if not t:
        return 0.0, ""
    for pattern, weight, label in _HEAD_PATTERNS:
        if pattern.search(t):
            return weight, label
    if len(t) > max_len:
        return 0.0, ""
    if len(t) <= 18 and has_cjk(t) and not ends_sentence(t) and not t.endswith(("，", "、", "：", ":")):
        return 0.35, "短标题行"
    return 0.0, ""


def split_sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[。！？!?；;])", text)
    return [p.strip() for p in parts if p.strip()]


def first_sentence(text: str, limit: int = 40) -> str:
    for sent in split_sentences(text):
        if len(sent) >= 4:
            return sent[:limit].rstrip("，。、；：,;:")
    return (text or "").strip()[:limit].rstrip("，。、；：,;:")


_NUMBERING_RE = re.compile(
    r"^\s*(第\s*[一二三四五六七八九十百千零〇两\d]+\s*[章节篇部卷回讲]"
    r"|[一二三四五六七八九十]{1,3}\s*[、．.]"
    r"|[（(]\s*[一二三四五六七八九十]{1,3}\s*[）)]"
    r"|[（(]\s*\d{1,2}\s*[）)]"
    r"|\d{1,2}\s*[、．.]"
    r"|[A-Za-z][、．.)])\s*"
)


def strip_numbering(text: str) -> str:
    """去掉标题前的编号，便于生成干净的文件名（编号另由文件名前缀承担）。"""
    cleaned = _NUMBERING_RE.sub("", (text or "").strip(), count=1).strip()
    return cleaned or (text or "").strip()


def sanitize_filename(name: str, max_len: int = 60, fallback: str = "未命名") -> str:
    name = normalize_width(name or "")
    name = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", name)
    name = re.sub(r"[\x00-\x1f]", "", name)
    name = re.sub(r"\s+", " ", name).strip(" .")
    name = re.sub(r"_+", "_", name).strip(" _.-·")
    if not name:
        return fallback
    if name.upper().split(".")[0] in _RESERVED_NAMES:
        name = "_" + name
    return name[:max_len].strip(" .") or fallback


class NameAllocator:
    """生成互不重复的文件名（大小写不敏感，兼容 Windows）。"""

    def __init__(self) -> None:
        self._used: set[str] = set()

    def allocate(self, name: str) -> str:
        base, dot, ext = name.partition(".")
        candidate = name
        n = 2
        while candidate.lower() in self._used:
            candidate = f"{base}_{n}{dot}{ext}"
            n += 1
        self._used.add(candidate.lower())
        return candidate


def look_like_page_no(text: str) -> bool:
    t = (text or "").strip()
    if not t:
        return False
    if re.fullmatch(r"[-—\s]*\d{1,4}[-—\s]*", t):
        return True
    if re.fullmatch(r"\d{1,4}\s*/\s*\d{1,4}", t):
        return True
    if re.fullmatch(r"第\s*\d{1,4}\s*页(\s*共\s*\d{1,4}\s*页)?", t):
        return True
    if re.fullmatch(r"[-—\s]*[Pp]age\s*\d{1,4}[-—\s]*", t):
        return True
    return False


def strip_trailing_leader(text: str) -> str:
    """去掉目录行的点线与页码：'第一章 概述 ........ 3' → '第一章 概述'。"""
    t = re.sub(r"[.．·…\-—_]{3,}\s*\d{1,4}\s*$", "", text or "")
    t = re.sub(r"\s{2,}\d{1,4}\s*$", "", t)
    return t.strip()


def dedupe_keywords(words: list[str], limit: int = 0) -> list[str]:
    """去掉被更长关键词包含的短词，保持原顺序。"""
    kept: list[str] = []
    for word in words:
        w = (word or "").strip()
        if not w:
            continue
        if any(w != k and w in k for k in kept):
            continue
        if any(k != w and k in w and len(k) < len(w) for k in kept):
            kept = [k for k in kept if not (k in w and len(k) < len(w))]
        if w not in kept:
            kept.append(w)
    return kept[:limit] if limit else kept


def width_ratio(text: str) -> float:
    """中文按 2、其余按 1 计宽，用于等宽显示/截断。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in text or "")


# 插入符/方向符/孤立的 OCR 杂符：只清除"明显是扫描痕迹"的那些，
# 不碰正文里真正用到的数学符号（例如 x^2、A|B）。
_INSERT_MARKS = "‸⌃˄﹀^"
_DIRECTION_MARKS = "⟲⟳↻↺↶↷⤾⤿"
_JUNK_CHARS = "|¦~`´"
_CJK = "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"

_INSERT_BETWEEN_CJK = re.compile(rf"(?<=[{_CJK}])\s*[{_INSERT_MARKS}]\s*(?=[{_CJK}])")
_INSERT_BEFORE_DIGIT = re.compile(rf"(?<=[{_CJK}])\s*[\^‸⌃˄]\s*(?=\d)")
_INSERT_ALONE = re.compile(rf"(?:(?<=\s)|^)[{_INSERT_MARKS}](?=\s|$)")
_DIRECTION_ALONE = re.compile(rf"^\s*[{_DIRECTION_MARKS}]+\s*$|(?:(?<=\s))[{_DIRECTION_MARKS}]+(?=\s)")
_JUNK_EDGE = re.compile(rf"^\s*[{_JUNK_CHARS}\s]+|[{_JUNK_CHARS}\s]+$")


def _merge_spaced_cjk(text: str) -> str:
    """OCR 常把中文字逐字拆开加空格（"本 地 上 传"），合并回去。

    但"姓名 张三""第 3 章 财务部"这种**词间**空格是有意义的，不能一律吃掉：
    只有当整行被空格切成很多单个汉字时，才判定为拆字噪声。
    """
    parts = text.split(" ")
    if len(parts) < 4:
        return text
    singles = sum(1 for part in parts if len(part) == 1 and CJK_RE.match(part))
    cjk_chars = sum(1 for ch in text if CJK_RE.match(ch))
    if singles >= max(3, cjk_chars // 2):
        return "".join(parts)
    return text


def clean_symbol_noise(text: str) -> str:
    """清理扫描件常见符号噪声，避免它们混进正文。

    - 汉字之间的"插入符"（^、‸、⌃）是校对/扫描标记，直接去掉；
    - 行首行尾孤立的 | ¦ ~ ` 是纸张边缘阴影，去掉；
    - 整行只有 ⟲ ⟳ ↻ 之类的"请旋转"方向符，整行丢弃；
    - OCR 常在汉字之间插空格（"本 地 上 传"），合并掉；
    - 正文里的 x^2、A|B、~ 等非孤立符号保持原样。
    """
    if not text:
        return ""
    text = text.replace("\u00a0", " ").replace("\u3000", " ")
    if _DIRECTION_ALONE.fullmatch(text):
        return ""
    text = _INSERT_BETWEEN_CJK.sub("", text)
    text = _INSERT_BEFORE_DIGIT.sub("", text)
    text = _INSERT_ALONE.sub(" ", text)
    text = _DIRECTION_ALONE.sub(" ", text)
    text = _merge_spaced_cjk(text)
    text = _JUNK_EDGE.sub("", text)
    return text.strip()

