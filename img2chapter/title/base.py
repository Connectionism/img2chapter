"""标题抽取抽象。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from ..models import Block, TitleResult


class TitleExtractor(ABC):
    """从一章的正文里提炼标题 + 关键词。"""

    name = "base"
    display_name = "基础标题抽取"

    def __init__(self, **options: Any) -> None:
        self.options: dict[str, Any] = dict(options)

    @abstractmethod
    def extract(self, text: str, blocks: list[Block], cfg: Any = None) -> TitleResult:
        ...

    # ---------- 公共参数 ----------
    def _limits(self, cfg: Any) -> tuple[int, int]:
        max_chars = int(cfg.get("title.max_chars", 30)) if cfg else 30
        top = int(cfg.get("title.top_keywords", 4)) if cfg else 4
        return max(8, max_chars), max(1, top)


def fit_title(text: str, max_chars: int) -> str:
    """按 "·" 分段截断，尽量不切碎词。"""
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    parts = text.split("·")
    out = ""
    for part in parts:
        candidate = part if not out else out + "·" + part
        if len(candidate) > max_chars:
            break
        out = candidate
    if out:
        return out
    return text[:max_chars].rstrip("·-—_ ")
