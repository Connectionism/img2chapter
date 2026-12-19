"""分段器抽象：输入段落列表，输出章节区间 [(start_block, end_block), ...]。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..models import Block, Boundary


@dataclass
class DocContext:
    config: Any = None
    job_id: str = ""
    warnings: list[str] = field(default_factory=list)
    boundaries: list[Boundary] = field(default_factory=list)
    total_chars: int = 0


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


class Segmenter(ABC):
    """分段器基类。

    只要求实现 :meth:`boundary_scores` 或 :meth:`segment`。
    通用的"最少/最多字数约束"在 :meth:`apply_length_constraints` 中，
    子类直接复用即可。
    """

    name = "base"
    display_name = "基础分段器"

    def __init__(self, **options: Any) -> None:
        self.options: dict[str, Any] = dict(options)

    @abstractmethod
    def segment(self, blocks: list[Block], ctx: DocContext) -> list[tuple[int, int]]:
        """返回左闭右开的段落区间列表。"""

    # ---------- 公共工具 ----------
    def chars_between(self, blocks: list[Block], start: int, end: int) -> int:
        return sum(b.chars for b in blocks[max(0, start) : max(0, end)])

    def apply_length_constraints(
        self,
        blocks: list[Block],
        scores: list[float],
        min_chars: int,
        max_chars: int,
        threshold: float,
        strong_cut: list[bool] | None = None,
    ) -> list[tuple[int, int]]:
        """按边界得分切分，同时保证每章长度落在 [min_chars, max_chars]。"""
        n = len(blocks)
        if n == 0:
            return []
        strong_cut = strong_cut or [False] * n
        prefixes = [0]
        for block in blocks:
            prefixes.append(prefixes[-1] + block.chars)

        cuts: list[int] = [0]
        start = 0
        i = 1
        guard = 0
        while i < n and guard < n * 4:
            guard += 1
            acc = prefixes[i] - prefixes[start]
            if acc > max_chars:
                lo = start + 1
                # 在满足最小字数的一段里挑得分最高的边界
                minimum = min(min_chars, max(1, max_chars // 4))
                while lo < i and prefixes[lo] - prefixes[start] < minimum:
                    lo += 1
                hi = i
                best = lo
                best_score = -1.0
                for k in range(lo, hi + 1):
                    candidate = scores[k] if k < n else 0.0
                    if candidate > best_score:
                        best_score = candidate
                        best = k
                if best <= start:
                    best = i
                cuts.append(best)
                start = best
                i = best + 1
                continue
            need = min_chars
            if strong_cut[i]:
                need = max(40, int(min_chars * 0.4))
            if acc >= need and scores[i] >= threshold:
                cuts.append(i)
                start = i
            i += 1
        if cuts[-1] != n:
            cuts.append(n)

        ranges = [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]
        # 尾段/中间过短的小节并入前一节，避免出现只有一两行的碎片
        merged: list[tuple[int, int]] = []
        for seg in ranges:
            if not merged:
                merged.append(seg)
                continue
            size = prefixes[seg[1]] - prefixes[seg[0]]
            if size < max(40, min_chars // 3) and seg[1] - seg[0] <= 2:
                merged[-1] = (merged[-1][0], seg[1])
            else:
                merged.append(seg)
        return merged
