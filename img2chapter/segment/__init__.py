"""分段器注册表。

新增分段策略：在 ``segment/`` 下新建模块，继承 :class:`Segmenter`，
用 ``@SEGMENTERS.register("名字")`` 装饰，并在下面 import 一行。
界面与 CLI 会自动出现该选项。
"""
from __future__ import annotations

from typing import Any

from ..models import Block
from ..registry import Registry
from .base import DocContext, Segmenter

SEGMENTERS: Registry[Segmenter] = Registry("分段器")

from . import fixed_window, heuristic, topic_shift  # noqa: E402,F401


def segmenter_infos() -> list[dict[str, Any]]:
    return [
        {
            "name": entry.name,
            "display": getattr(entry.cls, "display_name", entry.name),
            "description": entry.description,
        }
        for entry in SEGMENTERS.available()
    ]


def segment_blocks(
    blocks: list[Block],
    cfg: Any,
    job_id: str = "",
    name: str | None = None,
) -> tuple[list[tuple[int, int]], DocContext]:
    engine_name = name or (cfg.get("segment.engine", "heuristic") if cfg else "heuristic")
    options = dict(cfg.get("segment.options") or {}) if cfg else {}
    segmenter = SEGMENTERS.create(engine_name, **options)
    ctx = DocContext(config=cfg, job_id=job_id)
    ctx.resolved_engine = engine_name  # 供清单记录真实使用的策略
    ctx.total_chars = sum(b.chars for b in blocks)
    ranges = segmenter.segment(blocks, ctx)
    return ranges, ctx


__all__ = ["SEGMENTERS", "DocContext", "Segmenter", "segment_blocks", "segmenter_infos"]
