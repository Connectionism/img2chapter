"""版面还原：OCR 行 → 视觉行 → 自然段。

只做与"阅读顺序/分段"有关的事，不碰章节逻辑，方便单独替换。
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from ..models import Block, BBox, OcrLine, OcrPage
from ..textutil import (
    clean_line,
    has_cjk,
    heading_strength,
    look_like_page_no,
    normalize_width,
    smart_join,
)


@dataclass
class VisualLine:
    text: str
    bbox: BBox
    page: int
    height: float
    center_x: float
    page_width: float

    @property
    def gap_candidate(self) -> float:
        return self.bbox[1]


def _height(box: BBox | None) -> float:
    return (box[3] - box[1]) if box else 0.0


def _center(box: BBox | None) -> float:
    return ((box[0] + box[2]) / 2.0) if box else 0.0


def sort_lines(lines: list[OcrLine]) -> list[OcrLine]:
    return sorted(
        lines,
        key=lambda l: (l.page, l.bbox[1] if l.bbox else 0.0, l.bbox[0] if l.bbox else 0.0),
    )


def group_visual_lines(lines: list[OcrLine], page_width: float = 0.0) -> list[VisualLine]:
    """同一 y 带上的碎块合成一行（同一行被 OCR 切成多段的情况）。"""
    result: list[VisualLine] = []
    bucket: list[OcrLine] = []

    def flush() -> None:
        if not bucket:
            return
        ordered = sorted(bucket, key=lambda l: l.bbox[0] if l.bbox else 0.0)
        text = ""
        for item in ordered:
            text = smart_join(text, item.text) if text else item.text
        boxes = [l.bbox for l in ordered if l.bbox]
        if boxes:
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes)
            x1 = max(b[2] for b in boxes)
            y1 = max(b[3] for b in boxes)
            bbox: BBox = (x0, y0, x1, y1)
        else:
            bbox = (0.0, 0.0, 0.0, 0.0)
        result.append(
            VisualLine(
                text=text.strip(),
                bbox=bbox,
                page=ordered[0].page,
                height=_height(bbox),
                center_x=_center(bbox),
                page_width=page_width,
            )
        )
        bucket.clear()

    def same_row(a: OcrLine, b: OcrLine) -> bool:
        if not a.bbox or not b.bbox:
            return False
        ha, hb = _height(a.bbox), _height(b.bbox)
        overlap = min(a.bbox[3], b.bbox[3]) - max(a.bbox[1], b.bbox[1])
        return overlap > 0.5 * max(1.0, min(ha, hb))

    for line in sort_lines(lines):
        if not line.bbox:
            flush()
            result.append(
                VisualLine(line.text, (0.0, 0.0, 0.0, 0.0), line.page, 0.0, 0.0, page_width)
            )
            continue
        if bucket and not same_row(bucket[-1], line):
            flush()
        bucket.append(line)
    flush()
    return result


def _normalize_stage(pages: list[OcrPage], cfg) -> list[VisualLine]:
    width = max([p.width for p in pages if p.width] or [0])
    visual: list[VisualLine] = []
    for page in pages:
        page_lines = [l for l in page.lines if _keep_line(l, cfg)]
        visual.extend(group_visual_lines(page_lines, page_width=page.width or width))
    return visual


def _keep_line(line: OcrLine, cfg) -> bool:
    text = clean_line(line.text)
    if not text:
        return False
    if cfg.get("layout.normalize_width", True):
        text = normalize_width(text)
    line.text = text
    if len(text) <= 1 and not has_cjk(text):
        return False
    if look_like_page_no(text) and len(text) <= 12:
        return False
    return True


def _drop_running_headers(visual: list[VisualLine], pages: list[OcrPage], cfg) -> list[VisualLine]:
    """丢弃在多页同一位置重复出现的页眉页脚（含页码行）。"""
    if not cfg.get("layout.drop_running_headers", True):
        return visual
    band = float(cfg.get("layout.header_band", 0.12) or 0.0)
    if band <= 0:
        return visual
    heights = {p.page: p.height for p in pages if p.height}
    if not heights:
        return visual

    seen: dict[str, set[int]] = {}
    for line in visual:
        if not line.bbox or line.page not in heights:
            continue
        h = heights[line.page] or 1.0
        y = line.bbox[1]
        if y < h * band or y > h * (1 - band):
            seen.setdefault(line.text, set()).add(line.page)

    repeated = {text for text, pageset in seen.items() if len(pageset) >= 2}
    if not repeated:
        return visual
    kept: list[VisualLine] = []
    for line in visual:
        if not line.bbox or line.page not in heights:
            kept.append(line)
            continue
        h = heights[line.page] or 1.0
        y = line.bbox[1]
        in_band = y < h * band or y > h * (1 - band)
        if in_band and line.text in repeated:
            continue
        kept.append(line)
    return kept


def build_blocks(pages: list[OcrPage], cfg) -> list[Block]:
    """核心：把每页的 OCR 行还原成自然段列表（保持阅读顺序）。"""
    visual = _normalize_stage(pages, cfg)
    visual = _drop_running_headers(visual, pages, cfg)
    if not visual:
        return []

    heights = [v.height for v in visual if v.height > 0]
    line_h = median(heights) if heights else 20.0
    para_gap_ratio = float(cfg.get("layout.paragraph_gap", 1.25))

    blocks: list[Block] = []
    current: list[VisualLine] = []

    def flush_block() -> None:
        if not current:
            return
        text = ""
        for item in current:
            text = smart_join(text, item.text) if text else item.text
        text = clean_line(text)
        if not text:
            current.clear()
            return
        boxes = [item.bbox for item in current]
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[2] for b in boxes)
        y1 = max(b[3] for b in boxes)
        strength, label = heading_strength(text)
        blocks.append(
            Block(
                text=text,
                page=current[0].page,
                pages=sorted({item.page for item in current}),
                bbox=(x0, y0, x1, y1),
                line_count=len(current),
                centered=_is_centered(current),
                heading_cue=strength,
                heading_label=label,
                gap_before=1.0,
            )
        )
        current.clear()

    prev: VisualLine | None = None
    for line in visual:
        if not current:
            current.append(line)
        else:
            new_para = False
            if line.page != current[-1].page:
                new_para = True  # 跨页一律断开，避免把页眉页脚粘进正文
            elif prev is not None and prev.bbox and line.bbox:
                gap = line.bbox[1] - prev.bbox[3]
                if gap > line_h * (para_gap_ratio - 1.0) + line_h * 0.6:
                    new_para = True
                elif gap < -line_h * 0.8:
                    new_para = True
            if not new_para and line.height and line.height > line_h * 1.45 and len(line.text) <= 24:
                new_para = True  # 明显更大的字号，通常是标题
            if new_para:
                flush_block()
                current.append(line)
            else:
                current.append(line)
        prev = line
    flush_block()

    # 段落间距：用上一段末行与本段首行的空白估算
    _annotate_gaps(blocks, visual, line_h)
    return [b for b in blocks if b.text]


def _is_centered(lines: list[VisualLine]) -> bool:
    if not lines or len(lines) > 2:
        return False
    widths = [l.page_width for l in lines if l.page_width]
    if not widths:
        return False
    page_w = widths[0]
    if page_w <= 0:
        return False
    centers = [l.center_x for l in lines if l.bbox]
    if not centers:
        return False
    center = sum(centers) / len(centers)
    box_w = max(l.bbox[2] for l in lines) - min(l.bbox[0] for l in lines)
    return abs(center - page_w / 2) < page_w * 0.05 and box_w < page_w * 0.8


def _annotate_gaps(blocks: list[Block], visual: list[VisualLine], line_h: float) -> None:
    if not blocks or line_h <= 0:
        return
    prev_bottom = None
    prev_page = None
    for block in blocks:
        if prev_bottom is not None and block.bbox and prev_page == block.page:
            gap = block.bbox[1] - prev_bottom
            block.gap_before = max(1.0, gap / line_h)
        else:
            block.gap_before = 1.0
        if block.bbox:
            prev_bottom = block.bbox[3]
            prev_page = block.page


def blocks_to_text(blocks: list[Block]) -> str:
    return "\n\n".join(b.text for b in blocks)


__all__ = ["VisualLine", "build_blocks", "group_visual_lines", "sort_lines", "blocks_to_text"]
