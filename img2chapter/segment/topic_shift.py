"""纯主题漂移分段：完全不看标题、不看版式，只看"话锋何时转"。

适合整篇没有任何小标题、排版也高度一致的长文。
使用 TextTiling 的思路：在相邻窗口的相似度曲线上找"谷底"作为切点。
"""
from __future__ import annotations

from ..models import Block, Boundary
from . import SEGMENTERS
from .base import DocContext, Segmenter, clamp
from .similarity import TextSimilarity


@SEGMENTERS.register(
    "topic_shift",
    aliases=("topicshift", "shift"),
    description="只看主题漂移（无标题长文适用）",
    order=20,
)
class TopicShiftSegmenter(Segmenter):
    name = "topic_shift"
    display_name = "主题漂移"

    def __init__(self, **options):
        super().__init__(**options)
        self.smoothing = int(self.options.get("smoothing", 1))

    def segment(self, blocks: list[Block], ctx: DocContext) -> list[tuple[int, int]]:
        n = len(blocks)
        if n == 0:
            return []
        cfg = ctx.config
        min_chars = int(cfg.get("segment.min_chars", 150)) if cfg else 150
        max_chars = int(cfg.get("segment.max_chars", 2600)) if cfg else 2600
        threshold = float(cfg.get("segment.threshold", 0.55)) if cfg else 0.55
        window_chars = int(cfg.get("segment.window_chars", 260)) if cfg else 260

        sim = TextSimilarity([b.text for b in blocks])
        raw = [0.0] * n
        for i in range(1, n):
            before = "\n".join(b.text for b in blocks[max(0, i - 3) : i])[-window_chars:]
            after = "\n".join(b.text for b in blocks[i : i + 3])[:window_chars]
            shift = 1.0 - sim.similarity(before, after)
            raw[i] = shift

        # 局部峰值 + 归一化，抑制整体噪声
        smoothed = [0.0] * n
        for i in range(1, n):
            lo = max(1, i - self.smoothing)
            hi = min(n - 1, i + self.smoothing)
            window = raw[lo : hi + 1] or [raw[i]]
            smoothed[i] = sum(window) / len(window)
        top = max(smoothed) or 1.0
        scores = [clamp(value / top) for value in smoothed]
        for i in range(1, n):
            if scores[i] < scores[max(1, i - 1)] or scores[i] < scores[min(n - 1, i + 1)]:
                scores[i] = min(scores[i], scores[i] * 0.75)

        ctx.boundaries = [
            Boundary(index=i, score=scores[i], reasons=[f"主题漂移 {raw[i]:.2f}"])
            for i in range(1, n)
        ]
        ranges = self.apply_length_constraints(blocks, scores, min_chars, max_chars, threshold)
        cut_set = {start for start, _ in ranges[1:]}
        for boundary in ctx.boundaries:
            boundary.cut = boundary.index in cut_set
        return ranges
