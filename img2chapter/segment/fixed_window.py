"""固定窗口分段：最简单、最可预测的兜底策略（不看内容）。"""
from __future__ import annotations

from ..models import Block
from . import SEGMENTERS
from .base import DocContext, Segmenter


@SEGMENTERS.register(
    "fixed_window",
    aliases=("window", "fixed"),
    description="按字数硬切（兜底/对照用）",
    order=30,
)
class FixedWindowSegmenter(Segmenter):
    name = "fixed_window"
    display_name = "固定字数"

    def segment(self, blocks: list[Block], ctx: DocContext) -> list[tuple[int, int]]:
        if not blocks:
            return []
        cfg = ctx.config
        target = int(self.options.get("chars") or (cfg.get("segment.max_chars", 2600) if cfg else 2600))
        target = max(50, target)
        ranges: list[tuple[int, int]] = []
        start = 0
        acc = 0
        for i, block in enumerate(blocks):
            if acc >= target and i > start:
                ranges.append((start, i))
                start = i
                acc = 0
            acc += block.chars
        ranges.append((start, len(blocks)))
        return ranges
