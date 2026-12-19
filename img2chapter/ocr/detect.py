"""文本行检测：TrOCR 是"识别器"，不做检测，所以先把图片切成文本行。

三种策略（``ocr.options.detector``）：

- ``auto``：有 rapidocr 就用它的检测器，没有就退回内置投影法；
- ``rapidocr``：只用 RapidOCR 的文字检测（不跑识别），适合复杂版面；
- ``projection``：纯 numpy 的灰度投影法，零依赖，适合扫描件/书页这类白底黑字；
- ``none``：不切分，把整张图当成一行（图片本身就是一行文字时用）。

所有函数返回原图像素坐标的 ``(x0, y0, x1, y1)``，顺序为自然阅读顺序。
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from ..models import BBox

DETECTOR_CHOICES: tuple[str, ...] = ("auto", "rapidocr", "projection", "none")
_BOX = tuple[float, float, float, float]

_rapid_detector: object | None = None
_rapid_failed = False


# ---------------------------------------------------------------- 基础图像处理
def to_gray(image: np.ndarray) -> np.ndarray:
    """BGR / 灰度 → 灰度 float32。"""
    if image.ndim == 2:
        return image.astype(np.float32)
    if image.shape[2] == 1:
        return image[:, :, 0].astype(np.float32)
    bgr = image[:, :, :3].astype(np.float32)
    return bgr[:, :, 0] * 0.114 + bgr[:, :, 1] * 0.587 + bgr[:, :, 2] * 0.299


def otsu_threshold(gray: np.ndarray) -> float:
    """经典 Otsu，返回最佳前景/背景分界灰度。"""
    values = np.clip(gray, 0, 255).astype(np.uint8)
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 128.0
    levels = np.arange(256, dtype=np.float64)
    weight_bg = np.cumsum(hist)
    weight_fg = total - weight_bg
    mean_bg = np.cumsum(hist * levels)
    total_mean = mean_bg[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_bg = np.where(weight_bg > 0, mean_bg / weight_bg, 0.0)
        mean_fg = np.where(weight_fg > 0, (total_mean - np.cumsum(hist * levels)) / weight_fg, 0.0)
        between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    between = np.nan_to_num(between)
    return float(np.argmax(between))


def _frame_pixels(gray: np.ndarray, ratio: float = 0.06) -> np.ndarray:
    """取图像四周的一圈像素：几乎所有文档照片/扫描件的边缘都是"纸"。"""
    height, width = gray.shape[:2]
    band = max(1, int(min(height, width) * ratio))
    return np.concatenate(
        [
            gray[:band, :].ravel(),
            gray[height - band :, :].ravel(),
            gray[:, :band].ravel(),
            gray[:, width - band :].ravel(),
        ]
    )


def background_level(gray: np.ndarray) -> float:
    """估计"纸"的灰度。

    优先看图像边缘：文档页边几乎总是空白纸，比"深色占比过半"可靠得多
    ——密排页墨迹能占到八成，靠占比会把白缝当墨迹，整页糊成一条。
    边缘不干净（桌面、阴影、裁切到正文）时退回分位数估计。
    """
    frame = _frame_pixels(gray)
    if float(frame.std()) <= 45.0:
        return float(np.median(frame))
    low, high = np.percentile(gray, (2, 98))
    if float(gray.mean()) < 128.0:
        return float(low)
    return float(high)


def ink_mask(gray: np.ndarray, background: float | None = None) -> np.ndarray:
    """墨迹 = 离背景色足够远（双向，兼容深底白字）。

    对比度自适应：对比度低的老照片用更小的阈值，避免整页判成空白。
    """
    low, high = np.percentile(gray, (2, 98))
    contrast = float(max(1.0, high - low))
    delta = max(22.0, 0.30 * contrast)
    bg = background_level(gray) if background is None else float(background)
    return np.abs(gray - bg) > delta


def _runs(active: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """把布尔序列里连续 True 的区间找出来，返回 [start, end) 列表。"""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, flag in enumerate(active):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            if index - start >= min_len:
                runs.append((start, index))
            start = None
    if start is not None and len(active) - start >= min_len:
        runs.append((start, len(active)))
    return runs


def _merge_runs(runs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    if not runs:
        return []
    merged = [list(runs[0])]
    for start, end in runs[1:]:
        if start - merged[-1][1] <= gap:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(int(a), int(b)) for a, b in merged]


def _median(values: list[int], default: float = 0.0) -> float:
    return float(np.median(values)) if values else default


# ---------------------------------------------------------------- 版面自适应
def content_bbox(image: np.ndarray, pad_ratio: float = 0.02) -> tuple[int, int, int, int]:
    """返回有墨迹的紧包围盒 (x0, y0, x1, y1)。

    实拍照片四周常有大片桌面/阴影，先裁掉再投影，否则整页宽度会把
    "行"稀释到阈值以下，出现"明明有字却切不出行"。
    """
    gray = to_gray(image)
    ink = ink_mask(gray)
    height, width = ink.shape[:2]
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return 0, 0, width, height
    pad = int(max(2, min(height, width) * pad_ratio))
    return (
        max(0, int(cols[0]) - pad),
        max(0, int(rows[0]) - pad),
        min(width, int(cols[-1]) + 1 + pad),
        min(height, int(rows[-1]) + 1 + pad),
    )


def estimate_line_height(image: np.ndarray, max_side: int = 1200) -> float:
    """估计"一行字"在**原图**里有多高（像素），用于判断分辨率够不够。"""
    if image is None or getattr(image, "size", 0) == 0:
        return 0.0
    height, width = image.shape[:2]
    long_side = max(height, width)
    step = max(1, int(round(long_side / float(max_side)))) if long_side > max_side else 1
    sample = image[::step, ::step]
    ink = ink_mask(to_gray(sample))
    if not ink.any():
        return 0.0
    row_ink = ink.sum(axis=1)
    active = row_ink > max(1, ink.shape[1] * 0.002)
    runs = _runs(active, min_len=2)
    heights = [end - start for start, end in runs]
    if not heights:
        return 0.0
    return float(np.median(heights)) * step


def _split_band(
    band: tuple[int, int], row_ink: np.ndarray, min_height: int, depth: int = 0
) -> list[tuple[int, int]]:
    """把"粘在一起的多行"按投影谷底切开——密集排版的救星。"""
    y0, y1 = band
    if depth >= 3 or (y1 - y0) < max(6, int(min_height * 1.8)):
        return [band]
    profile = row_ink[y0:y1]
    peak = float(profile.max())
    if peak <= 0:
        return [band]
    holes = profile < peak * 0.3
    pieces = _runs(~holes, min_len=max(2, int(min_height * 0.5)))
    if len(pieces) <= 1:
        return [band]
    refined: list[tuple[int, int]] = []
    for start, end in pieces:
        if end - start < max(4, int(min_height * 0.6)):
            continue
        refined.extend(_split_band((y0 + int(start), y0 + int(end)), row_ink, min_height, depth + 1))
    return refined if len(refined) > 1 else [band]


# ---------------------------------------------------------------- 投影法
def projection_boxes(
    image: np.ndarray,
    min_height: int = 6,
    paragraph_gap_ratio: float = 0.35,
    word_gap_ratio: float = 0.75,
    trim_margins: bool = True,
) -> list[BBox]:
    """灰度投影切行：先找文本带（密集处再按谷底拆开），再在带内按列切词块。"""
    gray = to_gray(image)
    background = background_level(gray)  # 在整图上估背景，裁边后用同一基准，避免密排页自评出错
    height, width = gray.shape[:2]
    if height < 4 or width < 4:
        return []
    offset_x = offset_y = 0
    if trim_margins:
        x0, y0, x1, y1 = content_bbox(image)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            gray = gray[y0:y1, x0:x1]
            offset_x, offset_y = x0, y0
    ink = ink_mask(gray, background)
    content_h, content_w = ink.shape[:2]
    if ink.sum() < max(8, int(content_h * content_w * 0.0005)):
        return []

    row_ink = ink.sum(axis=1).astype(np.float32)
    row_active = row_ink > max(1.5, content_w * 0.002)
    bands = _runs(row_active, min_len=max(2, min_height // 2))
    if not bands:
        return []
    heights = [end - start for start, end in bands]
    line_ref = max(4.0, _median(heights, 12.0))
    bands = _merge_runs(bands, gap=int(max(2, line_ref * paragraph_gap_ratio)))

    # 行距极密时相邻行会被并成一条大带，按谷底逐层拆回单行（最多 3 轮）
    for _ in range(3):
        refined: list[tuple[int, int]] = []
        changed = False
        for band in bands:
            if (band[1] - band[0]) > line_ref * 2.2:
                pieces = _split_band(band, row_ink, int(line_ref))
                if len(pieces) > 1:
                    changed = True
                refined.extend(pieces)
            else:
                refined.append(band)
        bands = refined
        if not changed:
            break

    boxes: list[BBox] = []
    for y0, y1 in bands:
        band_height = y1 - y0
        if band_height < max(2, min_height // 2):
            continue
        column_ink = ink[y0:y1].sum(axis=0)
        column_active = column_ink > max(1.0, band_height * 0.06)
        segments = _runs(column_active)
        if not segments:
            continue
        segments = _merge_runs(segments, gap=int(max(3, band_height * word_gap_ratio)))
        for x0, x1 in segments:
            if x1 - x0 < 2:
                continue
            # 被墨迹填满的"整块"是照片/色块，不是文字行：文字行内部总有大量纸白
            fill = float(ink[y0:y1, x0:x1].mean())
            if fill > 0.92 and band_height >= max(8.0, line_ref * 1.2):
                continue
            boxes.append(
                (
                    float(x0 + offset_x),
                    float(y0 + offset_y),
                    float(x1 + offset_x),
                    float(y1 + offset_y),
                )
            )
    return boxes


# ---------------------------------------------------------------- RapidOCR 检测器
def _rapid_text_detector():
    global _rapid_detector, _rapid_failed
    if _rapid_detector is not None or _rapid_failed:
        return _rapid_detector
    try:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError:
            from rapidocr import RapidOCR  # type: ignore
        _rapid_detector = RapidOCR()
    except Exception:  # noqa: BLE001 - 没装/加载失败都退回投影法
        _rapid_failed = True
        _rapid_detector = None
    return _rapid_detector


def rapidocr_boxes(image: np.ndarray) -> list[BBox]:
    """只调用 RapidOCR 的检测分支（不识别），拿行框。"""
    engine = _rapid_text_detector()
    if engine is None:
        return []
    try:
        payload = engine.text_detector(image)  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return []
    return _boxes_from_detection(payload)


def _boxes_from_detection(payload: object) -> list[BBox]:
    boxes: list[BBox] = []
    data = payload
    if isinstance(payload, tuple) and payload:
        data = payload[0]
    if data is None:
        return boxes
    if hasattr(data, "tolist"):
        try:
            data = data.tolist()
        except Exception:  # noqa: BLE001
            return boxes
    if not isinstance(data, list):
        return boxes
    for item in data:
        points = item
        if isinstance(item, (list, tuple)) and len(item) == 2:
            points = item[0]
        if hasattr(points, "tolist"):
            try:
                points = points.tolist()
            except Exception:  # noqa: BLE001
                continue
        if not isinstance(points, (list, tuple)) or len(points) < 2:
            continue
        xs, ys = [], []
        for point in points:
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                xs.append(float(point[0]))
                ys.append(float(point[1]))
        if len(xs) >= 2:
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


# ---------------------------------------------------------------- 排序 / 裁剪
def sort_reading_order(boxes: Iterable[BBox], tolerance_ratio: float = 0.6) -> list[BBox]:
    """多栏版面也尽量按"先上后下、同一行先左后右"排。"""
    items = [tuple(float(v) for v in box) for box in boxes]
    if len(items) <= 1:
        return items  # type: ignore[return-value]
    heights = [item[3] - item[1] for item in items]
    tolerance = max(4.0, _median(heights, 16.0) * tolerance_ratio)
    items.sort(key=lambda item: (item[1], item[0]))

    rows: list[list[tuple[float, float, float, float]]] = []
    for box in items:
        center = (box[1] + box[3]) / 2
        if rows:
            last = rows[-1]
            last_center = sum((b[1] + b[3]) / 2 for b in last) / len(last)
            if abs(center - last_center) <= tolerance:
                last.append(box)
                continue
        rows.append([box])
    ordered: list[BBox] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda item: item[0]))
    return ordered


def pad_box(box: BBox, pad: int, width: int, height: int) -> BBox:
    x0, y0, x1, y1 = box
    return (
        float(max(0, x0 - pad)),
        float(max(0, y0 - pad)),
        float(min(width, x1 + pad)),
        float(min(height, y1 + pad)),
    )


def crop_box(image: np.ndarray, box: BBox, pad: int = 0) -> np.ndarray:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = pad_box(box, pad, width, height)
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    if x1 <= x0 or y1 <= y0:
        return image[0:0, 0:0]
    return image[y0:y1, x0:x1]


def detect_lines(image: np.ndarray, mode: str = "auto") -> list[BBox]:
    """按策略返回文本行框。auto 优先用 RapidOCR 检测器，失败退回投影法。"""
    mode = (mode or "auto").strip().lower()
    if mode == "none":
        return []
    if mode == "projection":
        return sort_reading_order(projection_boxes(image))
    if mode == "rapidocr":
        boxes = rapidocr_boxes(image)
        return sort_reading_order(boxes or projection_boxes(image))
    boxes = rapidocr_boxes(image)
    if not boxes:
        boxes = projection_boxes(image)
    return sort_reading_order(boxes)
