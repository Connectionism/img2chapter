"""标题抽取注册表。"""
from __future__ import annotations

from typing import Any

from ..models import Block, TitleResult
from ..registry import Registry
from .base import TitleExtractor

TITLE_EXTRACTORS: Registry[TitleExtractor] = Registry("标题抽取器")

from . import extractors  # noqa: E402,F401


def title_infos() -> list[dict[str, Any]]:
    return [
        {
            "name": entry.name,
            "display": getattr(entry.cls, "display_name", entry.name),
            "description": entry.description,
        }
        for entry in TITLE_EXTRACTORS.available()
    ]


def extract_title(text: str, blocks: list[Block], cfg: Any, name: str | None = None) -> TitleResult:
    engine_name = name or (cfg.get("title.engine", "auto") if cfg else "auto")
    options = dict(cfg.get("title.options") or {}) if cfg else {}
    extractor = TITLE_EXTRACTORS.create(engine_name, **options)
    result = extractor.extract(text, blocks, cfg)
    if not result.title.strip():
        result = TitleResult(title="未命名", keywords=[], source="fallback")
    return result


__all__ = ["TITLE_EXTRACTORS", "TitleExtractor", "extract_title", "title_infos"]
