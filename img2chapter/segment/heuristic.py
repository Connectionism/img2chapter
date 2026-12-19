"""启发式分段：标题线索 + 段间距 + 主题漂移 + 翻页，加权打分。

这是默认分段器。它不要求文档有显式章节号——即使整篇都是流水文字，
也会在"话题变了"的地方切开，并用字数上下限兜住碎片与巨型章节。
每个边界都会记录得分和理由（segment.debug=true 时写入清单），方便调参。
"""
from __future__ import annotations

from ..models import Block, Boundary
from ..textutil import ends_sentence
from . import SEGMENTERS
from .base import DocContext, Segmenter, clamp
from .similarity import TextSimilarity

DEFAULT_WEIGHTS = {
    "heading": 0.55,   # 显式标题线索（一、二、第一章…）
    "gap": 0.16,       # 段间空白明显变大
    "shift": 0.24,     # 前后文主题相似度骤降
    "page": 0.05,      # 另起一页
}


@SEGMENTERS.register(
    "heuristic",
    aliases=("default", "rule"),
    description="标题线索 + 段距 + 主题漂移（默认）",
    order=10,
)
class HeuristicSegmenter(Segmenter):
    name = "heuristic"
    display_name = "启发式（推荐）"

    def __init__(self, **options):
        super().__init__(**options)
        weights = dict(DEFAULT_WEIGHTS)
        weights.update(self.options.get("weights") or {})
        self.weights = weights
        self.shift_mid = float(self.options.get("shift_mid", 0.35))
        self.shift_span = float(self.options.get("shift_span", 0.45))
        self.gap_mid = float(self.options.get("gap_mid", 1.25))
        self.gap_span = float(self.options.get("gap_span", 1.1))

    # ---------- 打分 ----------
    def _window(self, blocks: list[Block], start: int, end: int, size: int, from_end: bool) -> str:
        chunks: list[str] = []
        total = 0
        indices = range(end - 1, start - 1, -1) if from_end else range(start, end)
        for idx in indices:
            text = blocks[idx].text
            chunks.append(text)
            total += len(text)
            if total >= size and len(chunks) >= 2:
                break
        joined = "\n".join(reversed(chunks)) if from_end else "\n".join(chunks)
        return joined[-size:] if from_end else joined[:size]

    def boundary_score(
        self,
        blocks: list[Block],
        index: int,
        sim: TextSimilarity,
        window_chars: int,
    ) -> tuple[float, list[str], bool]:
        block = blocks[index]
        prev = blocks[index - 1]
        reasons: list[str] = []

        heading = block.heading_cue
        if heading > 0:
            reasons.append(f"标题线索 {block.heading_label} {heading:.2f}")
        if block.centered and block.chars <= 24:
            heading = max(heading, 0.70)
            reasons.append("居中短行 0.70")
        if block.chars <= 20 and not ends_sentence(block.text) and heading < 0.5:
            heading = max(heading, 0.40)
            reasons.append("短行无句号 0.40")

        gap = clamp((block.gap_before - self.gap_mid) / self.gap_span)
        if gap > 0:
            reasons.append(f"段距 {block.gap_before:.2f} 行 → {gap:.2f}")

        before = self._window(blocks, max(0, index - 6), index, window_chars, from_end=True)
        after = self._window(blocks, index, min(len(blocks), index + 6), window_chars, from_end=False)
        similarity = sim.similarity(before, after)
        shift = clamp((1.0 - similarity - self.shift_mid) / self.shift_span)
        if shift > 0:
            reasons.append(f"主题相似度 {similarity:.2f} → {shift:.2f}")

        page = 0.0
        if block.page != prev.page:
            page = 1.0
            reasons.append("另起一页")

        score = (
            self.weights["heading"] * heading
            + self.weights["gap"] * gap
            + self.weights["shift"] * shift
            + self.weights["page"] * page
        )
        strong = heading >= 0.90
        return clamp(score), reasons, strong

    # ---------- 主流程 ----------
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
        scores = [0.0] * n
        strong = [False] * n
        reasons_all: list[list[str]] = [[] for _ in range(n)]
        for i in range(1, n):
            score, reasons, is_strong = self.boundary_score(blocks, i, sim, window_chars)
            scores[i] = score
            strong[i] = is_strong
            reasons_all[i] = reasons

        # 相对化：不同文档的"段落感"强弱差别很大，用文档自身的峰值做参照，
        # 让同一套阈值在密集排版和稀疏排版上都成立。峰值太弱说明整篇语气均匀，
        # 不做任何硬切，交给字数上下限处理。
        raw_peak = max(scores) if scores else 0.0
        floor = float(self.options.get("relative_floor", 0.18))
        if raw_peak >= floor:
            scores = [clamp(score / raw_peak) for score in scores]
            for i in range(1, n):
                reasons_all[i] = reasons_all[i] + [f"相对强度 {scores[i]:.2f}"]

        boundaries = [
            Boundary(index=i, score=scores[i], reasons=reasons_all[i]) for i in range(1, n)
        ]
        ctx.boundaries = boundaries

        ranges = self.apply_length_constraints(
            blocks, scores, min_chars, max_chars, threshold, strong_cut=strong
        )
        cut_set = {start for start, _ in ranges[1:]}
        for boundary in boundaries:
            boundary.cut = boundary.index in cut_set
        return ranges
