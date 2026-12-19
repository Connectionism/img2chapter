"""按"字"切图：把整页手写稿切成一个个单字小图（数据集制作 / 单字识别共用）。

:mod:`img2chapter.ocr.detect` 只切到"行"，手写稿还得再往下切到"字"。手写体的三个麻烦：

1. 字与字之间常常只隔几个像素，甚至粘在一起；
2. 偏旁部首是分离的墨块，不能被当成两个字；
3. 格线、页边距、噪点会混进来。

做法：墨迹掩码 → 去横/竖格线 → 整页纠偏 → 水平投影切行 → 行内竖直投影切字
→ 用"中位字宽"合并碎片 / 拆开粘连 → 贴着墨迹裁紧。

装了 opencv 就用自适应阈值（更抗阴影、逆光），没装则退回 :mod:`detect` 的全局阈值，
两种路径结果一致，只是阈值细节不同。

    from img2chapter.ocr.chars import segment_chars, crop_char
    seg = segment_chars(page)              # seg.image 可能是纠偏后的图
    for char in seg.boxes:
        crop = crop_char(seg.image, char.box, pad=4)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from ..models import BBox
from .detect import background_level, crop_box, ink_mask, to_gray

__all__ = [
    "CharBox",
    "CharSegmentation",
    "segment_chars",
    "crop_char",
    "segment_and_crop",
    "describe_segmentation",
]


@dataclass
class CharBox:
    """一个字的紧贴墨迹外框（坐标基于 :class:`CharSegmentation.image`）。"""

    box: BBox
    line: int = 0
    index: int = 0
    ink: int = 0

    @property
    def width(self) -> float:
        return float(self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])

    def as_dict(self) -> dict[str, Any]:
        return {
            "box": [round(float(v), 1) for v in self.box],
            "line": int(self.line),
            "index": int(self.index),
            "ink": int(self.ink),
        }


@dataclass
class CharSegmentation:
    """一页的切字结果。``image`` 是实际用于切图的图（纠偏后可能与输入不同）。"""

    boxes: list[CharBox] = field(default_factory=list)
    image: np.ndarray | None = None
    skew: float = 0.0
    line_count: int = 0
    params: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.boxes)


# ------------------------------------------------------------------ 基础工具
def _runs(mask: Any) -> list[tuple[int, int]]:
    """一维布尔序列里连续 True 的区间。"""
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def _merge_runs(runs: Iterable[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """把间隔不超过 ``gap`` 的区间并起来（同一个字的两个偏旁）。"""
    merged: list[tuple[int, int]] = []
    for start, end in runs:
        if merged and start - merged[-1][1] <= gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def _tight_box(ink: np.ndarray, x0: int, x1: int, y0: int, y1: int) -> tuple[tuple[int, int, int, int], int] | None:
    """在 ``ink`` 的指定区域里找最紧的墨迹外框，返回 (局部框, 墨迹像素数)。"""
    sub = ink[y0:y1, x0:x1]
    if sub.size == 0:
        return None
    rows = np.flatnonzero(sub.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(sub.any(axis=0))
    if cols.size == 0:
        return None
    return (
        (x0 + int(cols[0]), y0 + int(rows[0]), x0 + int(cols[-1]) + 1, y0 + int(rows[-1]) + 1),
        int(sub.sum()),
    )


def _smooth(values: np.ndarray, size: int = 5) -> np.ndarray:
    if values.size == 0 or size <= 1:
        return values
    kernel = np.ones(int(size), dtype=np.float64) / float(size)
    return np.convolve(values.astype(np.float64), kernel, mode="same")


# ------------------------------------------------------------------ 墨迹掩码
def _has_cv2() -> bool:
    try:
        import cv2  # noqa: F401,PLC0415
    except Exception:  # noqa: BLE001 - 没装 opencv 也要能用
        return False
    return True


def _ink_mask(gray: np.ndarray, background: float) -> np.ndarray:
    """墨迹二值图（True = 有墨）。有 opencv 时叠加自适应阈值，抗阴影。"""
    base = ink_mask(gray, background)
    if not _has_cv2():
        return base
    import cv2  # noqa: PLC0415

    side = max(15, int(min(gray.shape[:2]) / 20)) | 1
    try:
        adaptive = (
            cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                int(side),
                8,
            )
            > 0
        )
    except Exception:  # noqa: BLE001 - 图片过小时直接退回全局阈值
        return base
    merged = np.logical_and(base, adaptive)
    # 自适应阈值偶尔把浅笔画吃掉，出现"少一半"就整个退回全局阈值
    if int(merged.sum()) < 0.25 * int(base.sum()):
        return base
    return _drop_specks(merged, min_area=4)


def _drop_specks(mask: np.ndarray, min_area: int = 4) -> np.ndarray:
    if not _has_cv2():
        return mask
    import cv2  # noqa: PLC0415

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return mask
    sizes = stats[:, cv2.CC_STAT_AREA]
    keep = np.zeros(count, dtype=bool)
    keep[1:] = sizes[1:] >= max(1, int(min_area))
    return keep[labels]


def _remove_rules_gray(gray: np.ndarray, max_lines: int = 60) -> tuple[np.ndarray, int]:
    """在灰度图上用霍夫直线找"横贯页面"的格线/表格线并涂成背景色。

    为什么不直接在二值图上删：照片里的格线常常很淡，旋转插值后灰度被抬到阈值
    附近，二值化时断成一截一截的，按行投影根本凑不满一行。霍夫找的是几何直线，
    对浓淡不敏感。字符里的横笔最多一个字宽，远短于 ``minLineLength``，不会被误删。
    """
    if not _has_cv2():
        return gray, 0
    import cv2  # noqa: PLC0415

    height, width = gray.shape[:2]
    if max(height, width) < 200:
        return gray, 0
    try:
        edges = cv2.Canny(gray, 40, 120, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            1,
            np.pi / 180.0,
            threshold=80,
            minLineLength=int(0.45 * width),
            maxLineGap=max(4, int(0.012 * width)),
        )
    except Exception:  # noqa: BLE001 - 霍夫失败就当没有格线
        return gray, 0
    if lines is None or len(lines) == 0:
        return gray, 0
    background = int(round(float(background_level(gray))))
    contrast = max(1.0, float(background) - float(np.percentile(gray, 2)))
    limit = float(background) - 0.18 * contrast
    cleaned = gray.copy()
    count = 0
    for raw in np.asarray(lines).reshape(-1, 4)[:max_lines]:
        x1, y1, x2, y2 = (int(v) for v in raw)
        dx, dy = abs(x2 - x1), abs(y2 - y1)
        horizontal = dy <= max(2, int(0.04 * dx))
        vertical = dx <= max(2, int(0.04 * dy))
        if not (horizontal or vertical):
            continue
        # 只有"连续不断"的线才是格线：文字里的横笔被字与字之间的空隙打断，
        # 霍夫靠 maxLineGap 能把这些空隙连起来，于是会在字中间拉出一条假线。
        left, right = max(0, min(x1, x2)), min(width, max(x1, x2) + 1)
        top, bottom = max(0, min(y1, y2)), min(height, max(y1, y2) + 1)
        if horizontal:
            span = gray[max(0, top - 1):top + 2, left:right]
            covered = float((span.min(axis=0) < limit).mean()) if span.size else 0.0
        else:
            span = gray[top:bottom, max(0, left - 1):left + 2]
            covered = float((span.min(axis=1) < limit).mean()) if span.size else 0.0
        if covered < 0.85:
            continue
        cv2.line(cleaned, (x1, y1), (x2, y2), background, 3)
        count += 1
    return cleaned, count


def _remove_rules(ink: np.ndarray) -> tuple[np.ndarray, int]:
    """去掉整页的横格线 / 竖线，返回 (去线后的墨迹, 去掉的像素数)。

    思路是"横着开运算"：只有连续长度超过半个字宽的横向墨条才会被保留下来，
    再把它从墨迹里减掉。旋转后一条 1 像素的格线会在纵向糊成 3~4 行，
    形态学开运算照样能整条取出来；而字里的横笔（一个字的宽度）比核短，不会被误删。
    """
    height, width = ink.shape[:2]
    if height < 8 or width < 8:
        return ink, 0
    if not _has_cv2():
        return _remove_rules_projection(ink)
    import cv2  # noqa: PLC0415

    binary = ink.astype(np.uint8)
    total = int(binary.sum())
    if total < 50:
        return ink, 0
    # 核长取到半页宽：一页只有两三个大字时，字的横笔也能长到 200 像素，
    # 只有"横贯大半页"的细条才是格线，不能被当格线删掉。
    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, int(0.50 * width)), 1)),
    )
    vertical = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, int(0.50 * height)))),
    )
    candidates = np.logical_or(horizontal > 0, vertical > 0).astype(np.uint8)
    # 只删"细"的候选：格线通常 1~4 像素厚，字的笔画比这粗，留下的笔锋不能被切掉。
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, 8, cv2.CV_32S)
    thin = np.zeros_like(candidates)
    for index in range(1, int(count)):
        x, y, w, h, _area = (int(v) for v in stats[index][:5])
        if h <= 4 and w >= 0.30 * width:
            thin[y:y + h, x:x + w] |= candidates[y:y + h, x:x + w]
        elif w <= 4 and h >= 0.30 * height:
            thin[y:y + h, x:x + w] |= candidates[y:y + h, x:x + w]
    lines = thin > 0
    removed = int(np.logical_and(lines, ink).sum())
    # 减掉太多说明"把大号字当格线了"，宁可不去线
    if removed == 0 or removed > 0.35 * total:
        return ink, 0
    return np.logical_and(ink, np.logical_not(lines)), removed


def _remove_rules_projection(ink: np.ndarray) -> tuple[np.ndarray, int]:
    """没有 opencv 时的退路：整行/整列几乎全是墨就当格线（先上下各扩一行再判定）。"""
    height, width = ink.shape[:2]
    removed = 0
    grown = ink | np.roll(ink, 1, axis=0) | np.roll(ink, -1, axis=0)
    rows = grown.sum(axis=1).astype(np.float64) / float(width)
    hot = rows > 0.55
    mask = np.zeros_like(ink)
    for start, end in _runs(hot):
        mask[start:end, :] = True
        removed += int(ink[start:end, :].sum())
    ink = np.logical_and(ink, np.logical_not(mask))
    grown = ink | np.roll(ink, 1, axis=1) | np.roll(ink, -1, axis=1)
    cols = grown.sum(axis=0).astype(np.float64) / float(height)
    hot = cols > 0.55
    mask = np.zeros_like(ink)
    for start, end in _runs(hot):
        mask[:, start:end] = True
        removed += int(ink[:, start:end].sum())
    return np.logical_and(ink, np.logical_not(mask)), removed


# ------------------------------------------------------------------ 纠偏
def _denoise(gray: np.ndarray) -> np.ndarray:
    """中值滤波去掉孤立噪点。手机照片的 ISO 噪点在归一化时会被放大，先压一遍。"""
    if not _has_cv2():
        return gray
    import cv2  # noqa: PLC0415

    if min(gray.shape[:2]) < 32:
        return gray
    try:
        return cv2.medianBlur(gray, 3)
    except Exception:  # noqa: BLE001
        return gray


def _estimate_glyph_height(gray: np.ndarray) -> float:
    """粗估"一个字大概多高"：优先量连通域，估不出来再退回行投影。

    这个值用来定背景估计的核大小。阴影+旋转会让"暗行"连成一大片，行投影会把
    整页当成一行（核跟着变巨大，归一化就失效了）；而一个字的连通域再受阴影影响，
    高度也不会被拉成整页。
    """
    height, width = gray.shape[:2]
    if height < 40 or width < 40:
        return 0.0
    try:
        bg = background_level(gray)
        contrast = max(1.0, bg - float(np.percentile(gray, 2)))
    except Exception:  # noqa: BLE001
        return 0.0

    if _has_cv2():
        try:
            import cv2  # noqa: PLC0415

            binary = (gray < bg - 0.30 * contrast).astype(np.uint8)
            count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
                binary, 8, cv2.CV_32S
            )
            heights = [
                int(stats[index][3])
                for index in range(1, int(count))
                if int(stats[index][4]) >= 20
            ]
            heights = [h for h in heights if 4 <= h <= 0.30 * height]
            if heights:
                return float(np.median(heights))
        except Exception:  # noqa: BLE001
            pass

    try:
        dark_rows = (gray < bg - 0.25 * contrast).sum(axis=1) > max(2, 0.01 * width)
    except Exception:  # noqa: BLE001
        return 0.0
    lengths: list[int] = []
    start = -1
    for index, flag in enumerate(dark_rows.tolist() + [False]):
        if flag and start < 0:
            start = index
        elif not flag and start >= 0:
            lengths.append(index - start)
            start = -1
    lengths = [n for n in lengths if n >= 4]
    if not lengths:
        return 0.0
    return float(np.median(lengths))


def _paper_kernel_size(height: int, width: int, glyph: float) -> int:
    """背景估计核：要比一个字大得多，才能在字内部也看到周围的纸色。

    核太小 → 字内部估出来的"纸色"就是墨色，归一化把笔画抹平，行内碎成横条；
    核太大 → 只是退化成"全页最亮"，渐变校正变弱，但不会伤字。所以宁大勿小。
    """
    smallest = min(height, width)
    if glyph > 0:
        size = int(round(2.0 * glyph))
    else:
        size = max(31, smallest // 4)
    size = max(21, min(size, max(21, smallest // 2)))
    return size | 1


def _normalize_background(gray: np.ndarray) -> np.ndarray:
    """把纸面亮度拉平：用大核"取最大值"估纸色，再按纸色归一化。

    手机拍的纸面几乎总有明暗渐变（一边亮一边暗）和阴影。全局阈值在这种图上会把
    暗的一侧整片判成墨迹，行投影直接糊成一团。归一化之后就只剩下"比周围纸色暗"的
    笔画，全局阈值可以照用。没有 opencv 时原样返回。
    """
    if not _has_cv2():
        return gray
    import cv2  # noqa: PLC0415

    height, width = gray.shape[:2]
    if max(height, width) < 120:
        return gray
    glyph = _estimate_glyph_height(gray)
    size = _paper_kernel_size(height, width, glyph)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    try:
        # 用膨胀（取邻域最大值）估纸色：字再密也会被周围更亮的纸色盖住。
        # 之前用闭运算，笔画一多就会把行与行之间也一起"闭合"成暗区，
        # 归一化后整段文字被抹掉（大图上尤其明显）。
        paper = cv2.dilate(gray, kernel)
        paper = cv2.GaussianBlur(paper, (5, 5), 0)
        # 纸色为 0 的极暗区会让除法出 inf/NaN，NaN 之后所有比较都为假，
        # 整页的墨迹掩膜会莫名其妙变空。先把分母抬到 8 以上。
        np.maximum(paper, 8.0, out=paper)
        normalized = cv2.divide(gray, paper, scale=255.0)
    except Exception:  # noqa: BLE001 - 归一化失败就退回原图
        return gray
    normalized = np.nan_to_num(normalized, nan=255.0, posinf=255.0, neginf=0.0)
    return np.clip(normalized, 0, 255).astype(np.uint8)


def _projection_score(ink_f: np.ndarray, angle: float) -> float:
    """把墨迹图旋转 angle 度后，行投影的平方和（行越齐、字越集中，值越大）。"""
    import cv2  # noqa: PLC0415

    h, w = ink_f.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(angle), 1.0)
    rotated = cv2.warpAffine(ink_f, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    rows = rotated.sum(axis=1, dtype=np.float64)
    # 归一化掉"转得越多、留在画布里的墨越少"的影响
    total = float(rows.sum())
    if total <= 0:
        return -1.0
    return float(np.square(rows).sum()) / (total * total)


def _search_angle(ink_f: np.ndarray, angles: "np.ndarray") -> float:
    best_angle, best_score = 0.0, -1.0
    for angle in angles:
        score = _projection_score(ink_f, float(angle))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle


def _estimate_skew(image: np.ndarray, max_skew: float = 15.0) -> float:
    """按"旋转后行投影最尖锐"估计倾角。

    两级搜索：先 1 度一档扫 ±15 度，再在最优点 ±1 度内 0.1 度一档细化。
    以前只有 ±8 度、0.5 度一档，手机拍歪 10 度以上就完全转不回来，
    残差 0.4 度也足以让行内的字互相糊在一起。
    """
    if max_skew <= 0.5 or not _has_cv2():
        return 0.0
    import cv2  # noqa: PLC0415

    height, width = image.shape[:2]
    if max(height, width) < 200:
        return 0.0
    scale = 700.0 / float(max(height, width))
    small = cv2.resize(
        image, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA
    )
    small_gray = _normalize_background(to_gray(small))
    small_ink = ink_mask(small_gray, background_level(small_gray)).astype(np.float32)
    if float(small_ink.sum()) < 200:
        return 0.0

    coarse = _search_angle(small_ink, np.arange(-max_skew, max_skew + 1e-6, 1.0))
    fine_angles = np.arange(coarse - 1.0, coarse + 1.0001, 0.1)
    fine = _search_angle(small_ink, fine_angles)
    # 两级结果取更好的那个（投影打分本身可比，同一张图同一尺度）
    best = fine if _projection_score(small_ink, fine) >= _projection_score(small_ink, coarse) else coarse
    return float(best) if abs(best) >= 0.2 else 0.0


def _rotate(image: np.ndarray, angle: float, *, nearest: bool = False) -> np.ndarray:
    """绕中心旋转（尺寸不变，空白处填背景色）。"""
    if abs(angle) < 0.01 or not _has_cv2():
        return image
    import cv2  # noqa: PLC0415

    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), float(angle), 1.0)
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    if nearest:
        return cv2.warpAffine(image, matrix, (width, height), flags=flags, borderValue=0)
    border = int(round(float(background_level(to_gray(image)))))
    value: Any = (border, border, border) if image.ndim == 3 else border
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=flags,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=value,
    )


# ------------------------------------------------------------------ 切行
def _line_bands(ink: np.ndarray, min_height_ratio: float = 0.30) -> list[tuple[int, int]]:
    height, width = ink.shape[:2]
    rows = ink.sum(axis=1)
    threshold = max(2, int(width * 0.004))
    runs = _runs(rows >= threshold)
    if not runs:
        return []
    heights = [end - start for start, end in runs]
    median_h = float(np.median(heights)) if heights else 1.0
    runs = _merge_runs(runs, gap=max(2, int(0.12 * median_h)))
    heights = [end - start for start, end in runs]
    median_h = float(np.median(heights)) if heights else 1.0
    floor = max(4, int(min_height_ratio * median_h))
    return [(start, end) for start, end in runs if end - start >= floor]


# ------------------------------------------------------------------ 切字
def _split_wide(
    ink: np.ndarray,
    band_y: tuple[int, int],
    run: tuple[int, int],
    parts: int,
) -> list[tuple[int, int]]:
    """把粘连的宽墨块按列投影的"谷"切成 ``parts`` 段。"""
    x0, x1 = run
    y0, y1 = band_y
    band = ink[y0:y1, x0:x1]
    cols = _smooth(band.sum(axis=0).astype(np.float64), 5)
    width = x1 - x0
    cuts: list[int] = []
    for i in range(1, parts):
        expected = int(round(width * i / parts))
        half = max(2, int(round(width / parts * 0.28)))
        low = max(1, expected - half)
        high = min(width - 1, expected + half)
        if high <= low:
            cuts.append(expected)
            continue
        window = cols[low:high]
        pick = int(low + int(np.argmin(window))) if window.size else expected
        if cuts and pick - cuts[-1] < max(1, int(width / parts * 0.35)):
            pick = cuts[-1] + max(1, int(width / parts * 0.35))
        cuts.append(min(pick, width - 1))
    bounds = [0] + sorted(c for c in cuts if 0 < c < width) + [width]
    merged: list[tuple[int, int]] = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        if end - start < 2:
            continue
        merged.append((x0 + start, x0 + end))
    return merged or [run]


def _merge_fragments(
    ink: np.ndarray,
    band_y: tuple[int, int],
    runs: list[tuple[int, int]],
    pitch: float,
) -> list[tuple[int, int]]:
    """把偏旁碎片并回整字。

    汉字里"日/月/忄"这类偏旁是分离的墨块，宽度只有整字的三四成，但高度跟整字一样。
    反复挑最窄的一块，并到间隙更小的那一侧（合并后不能超过 1.3 个字宽）。
    标点（顿号、句号）又矮又窄，不参与合并，单独留成一张图。
    """
    y0, y1 = band_y
    band_h = max(1, y1 - y0)
    limit = max(2, int(round(0.20 * band_h)))
    items: list[list[Any]] = [[a, b, False] for a, b in runs]  # [x0, x1, 已锁定]

    for _ in range(len(items) * 2):
        candidate: tuple[float, int] | None = None
        for i, (a, b, locked) in enumerate(items):
            if locked or (b - a) >= 0.55 * pitch:
                continue
            tight = _tight_box(ink, a, b, y0, y1)
            if tight is None:
                continue
            height = tight[0][3] - tight[0][1]
            if height < 0.50 * pitch:  # 矮小的多是标点，宁可留单
                continue
            score = 0.55 * pitch - (b - a)
            if candidate is None or score > candidate[0]:
                candidate = (score, i)
        if candidate is None:
            break

        index = candidate[1]
        a, b, _ = items[index]
        sides: list[tuple[int, int]] = []
        if index > 0:
            gap = a - items[index - 1][1]
            if gap <= limit:
                sides.append((gap, index - 1))
        if index + 1 < len(items):
            gap = items[index + 1][0] - b
            if gap <= limit:
                sides.append((gap, index + 1))
        merged = False
        for _, other in sorted(sides):
            left, right = items[other][0], items[other][1]
            width = max(right, b) - min(left, a)
            if width <= 1.30 * pitch:
                items[other] = [min(left, a), max(right, b), False]
                items.pop(index)
                merged = True
                break
        if not merged:
            items[index][2] = True  # 邻居太远或并起来太宽：保持独立
    return [(int(a), int(b)) for a, b, _ in items]


def _char_runs(
    ink: np.ndarray,
    band_y: tuple[int, int],
    gap_ratio: float,
    split_ratio: float,
) -> list[tuple[int, int]]:
    y0, y1 = band_y
    band_h = max(1, y1 - y0)
    band = ink[y0:y1]
    cols = band.sum(axis=0)
    threshold = max(1, int(band_h * 0.02))
    runs = _runs(cols >= threshold)
    if not runs:
        return []
    runs = _merge_runs(runs, gap=max(1, int(band_h * gap_ratio)))

    # 去掉页码 / 图钉之类贴着页边的细长墨块
    width = ink.shape[1]
    runs = [
        (a, b)
        for a, b in runs
        if not (b - a > 0.8 * width and band_h < 12)
    ]
    if not runs:
        return []

    # 格线残渣：又薄又长的横条（比两三个字还长）不是字，会污染字宽估计。
    # "一"这种扁字只有一个字宽，不会被误删。
    def _thin_long(run: tuple[int, int]) -> bool:
        tight = _tight_box(ink, run[0], run[1], y0, y1)
        if tight is None:
            return True
        (x0, ty0, x1, ty1), _ = tight
        return (ty1 - ty0) <= max(2, int(0.15 * band_h)) and (x1 - x0) > max(
            120, int(2.5 * band_h)
        )

    runs = [run for run in runs if not _thin_long(run)]

    # 字宽用"墨块高度中位数"来估：偏旁碎片的高度跟整字一样，宽度却只有三四成，
    # 所以用宽度中位数会严重低估字宽，导致把一个字拆成两半。
    # 只统计"够高"的墨块：格线残渣往往只有一两个像素高，混进中位数会把字宽砍半。
    heights: list[float] = []
    for a, b in runs:
        tight = _tight_box(ink, a, b, y0, y1)
        if tight is None:
            continue
        height = float(tight[0][3] - tight[0][1])
        if height >= 0.5 * band_h:
            heights.append(height)
    pitch = float(np.median(heights)) if heights else float(band_h)
    pitch = max(6.0, pitch)

    runs = _merge_fragments(ink, band_y, runs, pitch)

    # 粘连：宽得明显超过一个字 → 按字宽等比拆开（"一"这类扁字不拆）
    out: list[tuple[int, int]] = []
    for a, b in runs:
        width = b - a
        tight = _tight_box(ink, a, b, y0, y1)
        tight_h = 0 if tight is None else tight[0][3] - tight[0][1]
        parts = int(round(width / max(1.0, pitch)))
        if (
            width > split_ratio * pitch
            and tight_h >= 0.55 * band_h
            and 2 <= parts <= 24
        ):
            out.extend(_split_wide(ink, (y0, y1), (a, b), parts))
        else:
            out.append((a, b))
    return out


# ------------------------------------------------------------------ 墨块分析（先看连通域，再分行、分字）
#
# 纯投影法的软肋是"行距很小、字与字贴着"的密排手写稿：行与行的暗行连成一片，
# 整页塌成一两条横带，再切就只能切出两三个大块。这里改成先做连通域：
# 偏旁、笔画往往各自成块但水平位置重叠（三/川/心），相邻两个字之间一般有缝，
# 所以"按水平位置聚块 → 按竖直位置聚行"比单纯投影稳得多。


@dataclass
class _Blob:
    x0: int
    y0: int
    x1: int
    y1: int
    area: int

    @property
    def width(self) -> int:
        return self.x1 - self.x0

    @property
    def height(self) -> int:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0


def _components(mask: np.ndarray) -> list[_Blob] | None:
    """把墨迹掩码拆成连通域；没有 opencv 就返回 ``None``（调用方退回投影法）。"""
    try:
        import cv2  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - 没有 opencv 属于正常情况
        return None
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, 8, cv2.CV_32S)
    blobs: list[_Blob] = []
    for index in range(1, int(count)):
        x, y, w, h, area = (int(v) for v in stats[index][:5])
        if area <= 0 or w <= 0 or h <= 0:
            continue
        blobs.append(_Blob(x, y, x + w, y + h, area))
    return blobs


def _percentile(values: Iterable[float], q: float, default: float) -> float:
    array = np.asarray([float(v) for v in values if v > 0], dtype=float)
    if array.size == 0:
        return float(default)
    return float(np.percentile(array, q))


def _weighted_percentile(
    values: Sequence[float], weights: Sequence[float], q: float, default: float
) -> float:
    """按"墨迹面积"加权的分位数：笔画碎片面积小，字的主体面积大。"""
    pairs = sorted(
        (float(v), float(w)) for v, w in zip(values, weights) if v > 0 and w > 0
    )
    total = sum(w for _, w in pairs)
    if not pairs or total <= 0:
        return float(default)
    target = (q / 100.0) * total
    acc = 0.0
    for value, weight in pairs:
        acc += weight
        if acc >= target:
            return value
    return pairs[-1][0]


def _mode_height(heights: Sequence[float], page_h: int) -> float:
    """高度直方图的众数（取众数这一档和两侧各一档做加权平均，抵掉 2px 抖动）。"""
    if not heights:
        return 0.0
    bin_width = max(2.0, 0.02 * float(page_h))
    bins: dict[int, int] = {}
    for value in heights:
        index = int(value // bin_width)
        bins[index] = bins.get(index, 0) + 1
    peak = max(bins, key=lambda key: bins[key])
    total = 0
    weighted = 0.0
    for index in (peak - 1, peak, peak + 1):
        count = bins.get(index, 0)
        total += count
        weighted += count * (index + 0.5) * bin_width
    return weighted / float(total) if total else 0.0


def _estimate_glyph(blobs: Sequence[_Blob], page_h: int, page_w: int) -> tuple[float, float]:
    """估一个字大概多高、多宽（像素）。

    用"高度直方图的众数"取字高：笔画碎片堆在几个像素的位置、标题堆在一百多
    像素的位置，正文全在一个窄区间里——众数正是"这一页最多的那种字"。按面积
    加权会被大字带偏，取中位数又会被碎片带偏，只有众数两头都不怕。
    """
    usable = [
        b for b in blobs
        if b.area >= 3
        and b.height >= 3
        and not (b.width > 0.7 * page_w and b.height > 0.5 * page_h)
    ]
    if not usable:
        usable = [b for b in blobs if b.area >= 3] or list(blobs)
    heights = [float(b.height) for b in usable if b.height <= 0.5 * page_h]
    # 取 75 分位：碎片（笔画被切出来的小块）都比整字矮，落在下面 3/4；
    # 大字标题只占少数，压不到 75 分位上来。
    glyph_h = float(np.percentile(heights, 75)) if heights else max(8.0, page_h / 40.0)
    glyph_h = min(max(glyph_h, 6.0), 0.6 * page_h)
    widths = [
        b.width for b in usable
        if 2 <= b.width <= 0.6 * page_w and 0.6 * glyph_h <= b.height <= 1.5 * glyph_h
    ]
    glyph_w = float(np.median(widths)) if widths else glyph_h * 0.85
    glyph_w = min(max(glyph_w, glyph_h * 0.55), glyph_h * 1.15)
    return glyph_h, glyph_w


class _Line:
    __slots__ = ("y0", "y1", "blobs")

    def __init__(self, blob: _Blob) -> None:
        self.y0 = blob.y0
        self.y1 = blob.y1
        self.blobs: list[_Blob] = [blob]

    def add(self, blob: _Blob) -> None:
        self.blobs.append(blob)
        self.y0 = min(self.y0, blob.y0)
        self.y1 = max(self.y1, blob.y1)

    @property
    def cy(self) -> float:
        """行的竖直中心（用整行的上下边界算，比成员中心更稳）。"""
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> int:
        return self.y1 - self.y0


def _group_lines(blobs: Sequence[_Blob], glyph_h: float) -> list[_Line]:
    """按竖直位置把墨块归到行上。

    主判据是"离行中心够近"（0.5 个字高以内），避免行距小的密排稿串行；上下
    出头、落款的笔画靠"竖直投影重叠"补回来。
    """
    tol = max(3.0, 0.5 * glyph_h)
    window = tol * 1.5
    lines: list[_Line] = []
    for blob in sorted(blobs, key=lambda b: b.cy):
        best: _Line | None = None
        best_delta = 0.0
        for line in lines:
            delta = abs(blob.cy - line.cy)
            if delta > window:
                continue
            overlap = min(blob.y1, line.y1) - max(blob.y0, line.y0)
            close_enough = delta <= tol
            # 大小差一倍以上的两块不按重叠合并：否则大标题会把紧贴在它下面的
            # 正文行整行吞进来，整页就变成"一行三个字"。
            by_size = min(blob.height, line.height) / max(1.0, max(blob.height, line.height))
            overlapping = overlap >= 0.55 * min(blob.height, line.height) and by_size >= 0.45
            if not (close_enough or overlapping):
                continue
            if best is None or delta < best_delta:
                best, best_delta = line, delta
        if best is None:
            lines.append(_Line(blob))
        else:
            best.add(blob)
    lines.sort(key=lambda line: line.cy)
    return lines


def _band_from_line(line: "_Line", page_h: int, pad: float) -> tuple[int, int]:
    """把一行的竖直跨度稍微放宽，交给行内投影去切字。"""
    margin = int(round(max(1.0, pad)))
    return max(0, line.y0 - margin), min(page_h, line.y1 + margin)


def _local_size(
    blobs: Sequence[_Blob], x0: float, x1: float, default: float
) -> float:
    """这一小段位置上的字号：取横向与之相交的墨块高度的中位数。

    同一页乃至同一行里字号可能差好几倍（大标题、批注、着重号），用全页字格去
    判断"该不该合并两块/该不该切开"必然出错，所以按位置取局部字号。
    """
    heights = [float(blob.height) for blob in blobs if blob.x1 >= x0 and blob.x0 <= x1]
    if not heights:
        return max(3.0, default)
    # 用最高的那个部件，不用中位数：一个字常由好几块组成（"地"的土与也、
    # "霜"的雨与相），中位数会被矮的部件拉低，正常字就会被判成"太宽要切开"。
    return max(3.0, max(heights))


def _merge_runs_local(
    blobs: Sequence[_Blob],
    runs: Sequence[tuple[int, int]],
    default: float,
    *,
    gap_factor: float = 0.55,
    width_cap: float = 1.30,
) -> list[tuple[int, int]]:
    """把被笔画缝切断的同一个字拼回去，拼的时候只看"这一段自己的字号"。"""
    merged: list[tuple[int, int]] = []
    for run in runs:
        if merged:
            previous = merged[-1]
            gap = run[0] - previous[1]
            local = _local_size(blobs, previous[1] - 2, run[0] + 2, default)
            if gap <= max(2.0, gap_factor * local) and (run[1] - previous[0]) <= width_cap * local:
                merged[-1] = (previous[0], run[1])
                continue
        merged.append(run)
    return merged


def _blob_clusters(
    blobs: Sequence[_Blob],
    *,
    width_cap: float = 1.15,
    gap_ratio: float = 0.28,
) -> list[tuple[float, float, float, float, float]]:
    """把同一行里属于同一个字的墨块聚成一簇，返回 (x0, x1, y0, y1, size)。

    判据全部用**局部字号**（簇内最高的块），不用全页/整行的字格。这样同一行里
    30px 和 90px 的字混排时，两个 30px 的字不会因为"合起来还没 90px 宽"被并成
    一个框；反过来一个 90px 字的偏旁也不会被拆开。
    """
    clusters: list[list[float]] = []  # [x0, x1, y0, y1, size]
    for blob in sorted(blobs, key=lambda item: item.x0):
        best: int | None = None
        best_gap = 0.0
        for index, cluster in enumerate(clusters):
            cluster_w = cluster[1] - cluster[0]
            size_h = max(cluster[4], float(blob.height))
            # 上下叠放的部件（"不"的一横一撇与底下两点、"春"的"日"）横向必然重叠，
            # 判据换成"竖直方向的缝"，否则会被当成两个字。
            overlap_x = min(float(blob.x1), cluster[1]) - max(float(blob.x0), cluster[0])
            stacked = overlap_x > 0 and overlap_x >= 0.5 * min(float(blob.width), cluster_w)
            if stacked:
                # 拼起来之后这段字的整体高度才是"字号"，用单个部件的高度会把拼好的字
                # 再切回去（"不"上下两截各占一半字高）。
                span_v = max(cluster[3], float(blob.y1)) - min(cluster[2], float(blob.y0))
                vgap = max(float(blob.y0) - cluster[3], cluster[2] - float(blob.y1))
                if vgap > max(2.0, 0.35 * span_v):
                    continue
                if (blob.x1 - cluster[0]) > 1.30 * span_v:
                    continue
                gap = vgap
            else:
                gap = float(blob.x0) - cluster[1]
                if gap > max(2.0, gap_ratio * size_h):
                    continue
                if (blob.x1 - cluster[0]) > width_cap * size_h:
                    continue
            center = (cluster[2] + cluster[3]) / 2.0
            if abs(blob.cy - center) > 0.75 * size_h:
                continue
            if best is None or gap < best_gap:
                best, best_gap = index, gap
        if best is None:
            clusters.append(
                [
                    float(blob.x0),
                    float(blob.x1),
                    float(blob.y0),
                    float(blob.y1),
                    float(blob.height),
                ]
            )
            continue
        cluster = clusters[best]
        cluster[0] = min(cluster[0], float(blob.x0))
        cluster[1] = max(cluster[1], float(blob.x1))
        cluster[2] = min(cluster[2], float(blob.y0))
        cluster[3] = max(cluster[3], float(blob.y1))
        # size 用"这部分字的整体高度"而不是单个部件的高度：上下叠放的部件各自
        # 只有半个字高，按部件算会把已经拼好的字又切成两半。
        cluster[4] = max(cluster[4], float(blob.height), cluster[3] - cluster[2])
    return [(c[0], c[1], c[2], c[3], c[4]) for c in clusters]


def _merge_close_boxes(
    boxes: list[tuple[int, int, int, int]],
    glyph_w: float,
    *,
    gap_factor: float = 0.32,
    max_factor: float = 1.60,
) -> list[tuple[int, int, int, int]]:
    """把"明显是同一个字的两半"合回去。

    左右结构（日+月、忄+青）在小字号上会被格缝切成两块：间隙很小、合起来还不比
    两个字宽。真正的两个字之间总有一个更大的空白，合起来会明显超宽。
    """
    merged: list[tuple[int, int, int, int]] = []
    limit = max_factor * glyph_w
    gap_limit = max(2.0, gap_factor * glyph_w)
    for box in sorted(boxes):
        if merged:
            x0, y0, x1, y1 = merged[-1]
            gap = box[0] - x1
            combined = max(box[2], x1) - x0
            if gap <= gap_limit and combined <= limit:
                merged[-1] = (
                    min(x0, box[0]),
                    min(y0, box[1]),
                    max(x1, box[2]),
                    max(y1, box[3]),
                )
                continue
        merged.append(box)
    return merged


def _row_groups(blobs: Sequence["_Blob"], cell: float) -> list[list["_Blob"]]:
    """按 cy 排序后，用"竖向上离得太远"作为换行点，把连通域聚成行。

    不要用"竖直重叠率"分组：那要求同一行的字高度相当，遇到偏旁/小字/标点就会
    串行。实测在 4° 倾斜（已纠偏到 ±0.5°）时逐行 cy 的抖动远小于字格，所以只要
    阈值取字格的一半就既能分开行、又不会把一行拆成两行。
    """
    ordered = sorted(blobs, key=lambda blob: blob.cy)
    if not ordered:
        return []
    limit = max(4.0, 0.45 * cell)
    groups: list[list["_Blob"]] = [[ordered[0]]]
    for blob in ordered[1:]:
        if blob.cy - groups[-1][-1].cy <= limit:
            groups[-1].append(blob)
        else:
            groups.append([blob])
    return groups


def _estimate_cell(blobs: Sequence["_Blob"], groups: Sequence[Sequence["_Blob"]], page_h: int) -> float:
    """估"字格"边长（相邻字的中心距）：字高中位数打底，有行距时用行距校准。"""
    heights = [b.height for b in blobs if 4 <= b.height <= 0.45 * page_h]
    if not heights:
        return 0.0
    heights.sort()
    glyph = float(heights[len(heights) // 2])
    base = max(glyph, 8.0) * 1.05
    if len(groups) < 3:
        return base
    centers = []
    for group in groups:
        ys = [b.cy for b in group]
        centers.append(sum(ys) / len(ys))
    diffs = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
    diffs = sorted(d for d in diffs if d >= 0.5 * glyph)
    if not diffs:
        return base
    pitch = float(diffs[len(diffs) // 2])
    return max(glyph, min(pitch, glyph * 1.6))


def _merge_column_runs(
    runs: Sequence[tuple[int, int]], cell: float
) -> list[tuple[int, int]]:
    """把被笔画缝切断的同一个字拼回去，但绝不动相邻的两个字。

    拼的上限是 1.15 个字格：偏旁分开的两块合起来还不到一个字宽，而相邻两个字
    合起来至少一个半字格，这条界线很好用。阈值再放宽（试过 1.90）会把密排稿的
    小字两两并掉。
    """
    merged: list[tuple[int, int]] = []
    cap = 1.15 * cell
    for run in runs:
        if merged:
            gap = run[0] - merged[-1][1]
            candidate = (merged[-1][0], run[1])
            if gap <= max(2, 0.75 * cell) and (candidate[1] - candidate[0]) <= cap:
                merged[-1] = candidate
                continue
        merged.append(run)
    return merged


def _line_pitch(signal: np.ndarray, left: int, right: int, fallback: float) -> float:
    """用列投影的自相关估计这一行的"字距"（平均一个字占多少像素）。

    为什么不用块宽/块高：手写的字距不齐，一个字的笔画在投影上会断成好几段，
    按"块"数出来的字距会被偏旁带偏。自相关看的是整行的周期性，最稳。
    """
    seg = signal[left:right].astype(np.float64)
    if seg.size < 12:
        return fallback
    seg = seg - seg.mean()
    energy = float((seg * seg).sum())
    if energy <= 0:
        return fallback
    min_lag = max(3, int(0.22 * fallback))
    max_lag = min(seg.size - 3, max(min_lag + 2, int(2.2 * fallback)))
    best_lag, best = 0, 0.0
    for lag in range(min_lag, max_lag + 1):
        corr = float((seg[:-lag] * seg[lag:]).sum()) / energy
        if corr > best:
            best, best_lag = corr, lag
    if best_lag <= 0 or best < 0.30:
        return fallback
    # 有时"隔两个字"的相关性更高，折回一个字的距离
    if best_lag > 1.7 * fallback:
        best_lag = int(round(best_lag / 2.0))
    return float(best_lag)


def _grid_bounds(
    signal: np.ndarray, left: int, right: int, count: int, step: float
) -> list[int]:
    """把 [left, right] 等分成 count 格；每条分界线在名义位置附近找墨最少的一列。

    等分保证"一格一个字"——不会几个字挤一框，也不会把字拆成笔画；就近找谷
    只是让分界线落在字与字的缝里，切口不会切到笔画上。
    """
    span = max(1, right - left)
    bounds = [int(left)]
    radius = max(2, int(0.30 * step))
    for i in range(1, max(1, count)):
        nominal = left + span * float(i) / float(count)
        lo = max(bounds[-1] + 2, int(round(nominal)) - radius)
        hi = min(right - 2, int(round(nominal)) + radius)
        if hi <= lo:
            cut = min(right - 2, max(bounds[-1] + 2, int(round(nominal))))
        else:
            cut = lo + int(np.argmin(signal[lo:hi]))
        bounds.append(max(bounds[-1] + 2, min(cut, right - 1)))
    bounds.append(int(right))
    return bounds


def _grid_cost(signal: np.ndarray, bounds: list[int]) -> float:
    """一格一刀的平均"切到多少墨"——越小说明切口越落在字缝里。"""
    cuts = bounds[1:-1]
    if not cuts:
        return 0.0
    return float(sum(int(signal[cut]) for cut in cuts)) / float(len(cuts))


def _cc_chars(
    mask: np.ndarray,
    *,
    gap_ratio: float,
    split_ratio: float,
    min_ink: int,
) -> list[tuple[int, tuple[int, int, int, int], int]] | None:
    """连通域路线：连通域定行，行内按"字格"切字。

    整页投影的毛病是密排稿的行会连成一片；连通域是按竖直位置分行的，行距再小
    也不会串行。行内切字不以"块宽"为准，而以字格（cell）为准——同一页里字号
    差异很大时，块宽会被大字的笔画带偏。
    """
    found = _components(mask)
    if not found:
        return None
    page_h, page_w = mask.shape[:2]
    blobs = [
        blob
        for blob in found
        if blob.area >= 3
        and blob.height > 2
        and blob.width > 2
        and blob.height <= 0.85 * page_h
        # 页边框 / 长横线：极薄且横贯大半页，不是字
        and not (blob.height <= 4 and blob.width >= 0.30 * page_w)
        and not (blob.width <= 4 and blob.height >= 0.30 * page_h)
        # 贴着页边、只有几个像素宽的细条：裁剪边/边框/装订线
        and not (blob.width <= 8 and (blob.x0 <= 7 or blob.x1 >= page_w - 8))
        and not (blob.height <= 8 and (blob.y0 <= 7 or blob.y1 >= page_h - 8))
        # 被页边裁掉一半的字：框贴着边，标不了也没法用
        and not (
            blob.x0 <= 1
            or blob.y0 <= 1
            or blob.x1 >= page_w - 2
            or blob.y1 >= page_h - 2
        )
    ]
    if not blobs:
        return None

    glyph_h, glyph_w = _estimate_glyph(blobs, page_h, page_w)
    if glyph_h <= 0:
        return None
    # 阴影/污渍/糊墨是"实心"大块；标题、批注这类大字虽然高，但笔画稀疏
    # （框内墨迹占比低），必须留下——以前按高度一刀切，混排页的标题整行被删掉。
    kept: list["_Blob"] = []
    for blob in blobs:
        fill = blob.area / float(max(1, blob.width * blob.height))
        if blob.height > 1.9 * glyph_h and fill > 0.55:
            continue
        kept.append(blob)
    if kept and len(kept) < len(blobs):
        blobs = kept
        glyph_h, glyph_w = _estimate_glyph(blobs, page_h, page_w)
    cell = max(glyph_h, glyph_w) * 1.05

    lines = _group_lines(blobs, glyph_h)
    # 阴影/噪点会把同一行切成上下两条，这里把中心离得比半个字还近的行并回去
    merged_lines: list["_Line"] = []
    for line in lines:
        if merged_lines and abs(line.cy - merged_lines[-1].cy) < 0.55 * glyph_h:
            for blob in line.blobs:
                merged_lines[-1].add(blob)
            continue
        merged_lines.append(line)
    lines = merged_lines
    # 大标题、大字的顶撇/点会单独成一小撮块，被分成"另一行"。这类小块的竖直范围
    # 落在某一大行的范围里、块高又只有大行的六成以下，并回去。
    united: list["_Line"] = []
    for line in lines:
        target = None
        line_h = max(1, line.y1 - line.y0)
        line_max = max((blob.height for blob in line.blobs), default=0)
        for cand in united:
            cand_h = max(1, cand.y1 - cand.y0)
            overlap = min(line.y1, cand.y1) - max(line.y0, cand.y0)
            if overlap <= 0.6 * min(line_h, cand_h):
                continue
            cand_max = max((blob.height for blob in cand.blobs), default=0)
            if line_max < 0.65 * cand_max or cand_max < 0.65 * line_max:
                target = cand
                break
        if target is not None:
            for blob in line.blobs:
                target.add(blob)
        else:
            united.append(line)
    lines = united

    out: list[tuple[int, tuple[int, int, int, int], int]] = []
    min_side = max(2, int(round(min_ink)))
    for row_index, line in enumerate(lines):
        line_h = float(max(1, line.y1 - line.y0))
        top, bottom = _band_from_line(line, page_h, 0.06 * line_h)
        if bottom - top < 2:
            continue
        band = mask[top:bottom]
        ink_cols = band.sum(axis=0)
        threshold = max(2, int(round(0.02 * (bottom - top))))
        cols = np.nonzero(ink_cols > threshold)[0]
        if cols.size == 0:
            continue
        left, right = int(cols[0]), int(cols[-1]) + 1
        span = right - left
        if span < 3:
            continue
        # 这一行的字距：先按局部字号给个底，再用列投影的自相关校准（手写的字距
        # 不会整齐，只有自相关这种"整体周期"的算法才抓得准）
        cell_line = _local_size(line.blobs, left, right, cell)
        pitch = _line_pitch(ink_cols, left, right, cell_line)
        count = max(1, int(round(span / max(4.0, pitch))))
        # 兜底：一格里至少要大半个字，防止字距被估成半个字时把字劈成两半
        count = min(count, max(1, int(round(span / max(4.0, 0.55 * cell_line)))))
        # 反过来，土字旁、言字旁这种窄部件会把字距拉小，也别切得过密
        count = max(count, int(round(span / max(4.0, 1.75 * cell_line))))
        count = max(1, count)
        step = span / float(count)
        bounds = _grid_bounds(ink_cols, left, right, count, step)
        # 字距估计会有半个字的误差（行尾留白、最后一个字更窄）。在 ±1 个字上
        # 试几种格数，选"切口落在墨最少处"的那种——多切一格必然切到笔画上，
        # 少切一格会把两个字并进一框，两种都会被这个代价函数压下去。
        best_cost = _grid_cost(ink_cols, bounds)
        for cand in (count - 1, count + 1):
            if cand < 1:
                continue
            cand_bounds = _grid_bounds(ink_cols, left, right, cand, span / float(cand))
            cost = _grid_cost(ink_cols, cand_bounds)
            if cost < best_cost - 0.5:
                best_cost, count, bounds = cost, cand, cand_bounds
        for i in range(count):
            a, b = bounds[i], bounds[i + 1]
            if b - a < 2:
                continue
            tight = _tight_box(mask, a, b, top, bottom)
            if tight is None:
                continue
            (bx0, by0, bx1, by1), ink_count = tight
            if ink_count < min_side:
                continue
            if (bx1 - bx0) < 2 or (by1 - by0) < 2:
                continue
            # 墨迹几乎填满整个框 = 阴影/污渍/整片糊掉的墨，不是字（看着就是个黑团）
            ratio = ink_count / float(max(1, (bx1 - bx0) * (by1 - by0)))
            if ratio > 0.74:
                continue
            out.append((row_index, (bx0, by0, bx1, by1), ink_count))
    return out


def _merge_line_boxes(
    boxes: list[tuple[tuple[int, int, int, int], int]],
) -> list[tuple[tuple[int, int, int, int], int]]:
    """把同一行里被笔画缝隙切开的几段拼回一个字。"""
    if len(boxes) < 2:
        return boxes
    ordered = sorted(boxes, key=lambda item: (item[0][0], item[0][1]))
    merged: list[tuple[tuple[int, int, int, int], int]] = [ordered[0]]
    for (bx0, by0, bx1, by1), ink in ordered[1:]:
        (px0, py0, px1, py1), pink = merged[-1]
        local = float(max(by1 - by0, py1 - py0, 2))
        gap = bx0 - px1
        width = max(bx1, px1) - px0
        if gap <= 0.10 * local and width <= 0.92 * local:
            merged[-1] = (
                (px0, min(py0, by0), max(px1, bx1), max(py1, by1)),
                pink + ink,
            )
        else:
            merged.append(((bx0, by0, bx1, by1), ink))
    return merged


def _legacy_chars(
    mask: np.ndarray,
    *,
    min_height_ratio: float,
    gap_ratio: float,
    split_ratio: float,
    min_ink: int,
) -> list[tuple[int, tuple[int, int, int, int], int]]:
    """投影法路线（没有 opencv，或连通域明显失手时用）。"""
    out: list[tuple[int, tuple[int, int, int, int], int]] = []
    for line_index, band_y in enumerate(_line_bands(mask, min_height_ratio=min_height_ratio)):
        for run in _char_runs(mask, band_y, gap_ratio, split_ratio):
            tight = _tight_box(mask, run[0], run[1], band_y[0], band_y[1])
            if tight is None:
                continue
            (bx0, by0, bx1, by1), ink_count = tight
            if ink_count < int(min_ink) or (bx1 - bx0) < 2 or (by1 - by0) < 2:
                continue
            out.append((line_index, (bx0, by0, bx1, by1), ink_count))
    return out


# ------------------------------------------------------------------ 主入口
def segment_chars(
    image: np.ndarray,
    *,
    deskew: bool = True,
    max_skew: float = 15.0,
    remove_rules: bool = True,
    gap_ratio: float = 0.10,
    split_ratio: float = 1.55,
    min_ink: int = 10,
    min_height_ratio: float = 0.30,
    max_side: int = 0,
) -> CharSegmentation:
    """把一整页图切成单字框。

    参数（都是"按比例"的，换分辨率不用重调）：

    - ``deskew`` / ``max_skew``：整页纠偏，手写照片很值得开；
    - ``remove_rules``：去掉横格线/竖线；
    - ``gap_ratio``：行内并块的间隙（相对行高），越大越容易把两个字并成一个；
    - ``split_ratio``：一块比中位字宽多少倍才拆开，1.55 适合方块汉字；
    - ``min_ink``：墨迹像素少于该值当作噪点；
    - ``min_height_ratio``：短于中位行高该比例的横带不当成文字行；
    - ``max_side``：超过该边长先等比缩小（>0 才生效）。
    """
    if image is None or getattr(image, "size", 0) == 0:
        return CharSegmentation(boxes=[], image=image, params={})
    array = np.asarray(image)
    if array.ndim == 2:
        work = array
    elif array.ndim == 3 and array.shape[2] in (3, 4):
        work = array[:, :, :3] if array.shape[2] == 4 else array
    else:
        raise ValueError(f"不支持的图片形状: {array.shape}")

    if max_side and max(int(work.shape[:2])) > int(max_side):
        scale = float(max_side) / float(max(work.shape[:2]))
        try:
            import cv2  # noqa: PLC0415

            work = cv2.resize(
                work,
                (max(1, int(work.shape[1] * scale)), max(1, int(work.shape[0] * scale))),
                interpolation=cv2.INTER_AREA,
            )
        except Exception:  # noqa: BLE001 - 没 opencv 就按整数步长抽样
            step = max(1, int(round(1.0 / max(scale, 1e-6))))
            work = work[::step, ::step]

    skew = _estimate_skew(work, max_skew) if deskew else 0.0
    if abs(skew) >= 0.5:
        # 先摆正再找格线：格线只有横平竖直时投影才落在一行/一列上，才去得干净。
        work = _rotate(work, skew)

    gray = _denoise(_normalize_background(to_gray(work)))
    if remove_rules:
        gray, _ = _remove_rules_gray(gray)
    mask = _ink_mask(gray, background_level(gray))
    if remove_rules:
        mask, _ = _remove_rules(mask)
    if int(mask.sum()) < 20:
        return CharSegmentation(boxes=[], image=work, skew=skew, params={"ink": 0})

    params = {
        "gap_ratio": float(gap_ratio),
        "split_ratio": float(split_ratio),
        "min_ink": int(min_ink),
        "deskew": bool(deskew),
        "remove_rules": bool(remove_rules),
    }
    found = _cc_chars(mask, gap_ratio=gap_ratio, split_ratio=split_ratio, min_ink=min_ink)
    if found is None or len(found) < 3:
        # 没有 opencv，或连通域把整页并成了大块：退回投影法，谁切得多用谁
        legacy = _legacy_chars(
            mask,
            min_height_ratio=min_height_ratio,
            gap_ratio=gap_ratio,
            split_ratio=split_ratio,
            min_ink=min_ink,
        )
        if found is None or len(legacy) > len(found):
            found = legacy

    boxes: list[CharBox] = []
    for line_index, (x0, y0, x1, y1), ink_count in found:
        if (x1 - x0) > 0.9 * mask.shape[1] and (y1 - y0) < 0.06 * mask.shape[0]:
            continue  # 页边残留的细长条（没去干净的格线/装订线）
        boxes.append(
            CharBox(
                box=(float(x0), float(y0), float(x1), float(y1)),
                line=line_index,
                index=0,
                ink=ink_count,
            )
        )

    # 阅读顺序：先上后下、先左后右，行号按出现顺序重编（避免留下空号）
    boxes.sort(key=lambda char: (char.line, char.box[0], char.box[1]))
    line_map: dict[int, int] = {}
    for index, char in enumerate(boxes):
        if char.line not in line_map:
            line_map[char.line] = len(line_map)
        char.line = line_map[char.line]
        char.index = index
    return CharSegmentation(
        boxes=boxes,
        image=work,
        skew=float(skew),
        line_count=len({char.line for char in boxes}),
        params=params,
    )


def crop_char(image: np.ndarray, box: Sequence[float], pad: float | int = 0) -> np.ndarray:
    """按框裁一个字的图，``pad`` 是四周留白（像素）。"""
    return crop_box(image, tuple(float(v) for v in box), int(round(float(pad or 0))))


def segment_and_crop(
    image: np.ndarray,
    *,
    pad_ratio: float = 0.10,
    max_dark_ratio: float = 0.70,
    **options: Any,
) -> tuple[list[np.ndarray], CharSegmentation]:
    """切图 + 逐个裁好，返回 (小图列表, 切图结果)。

    小图与 ``seg.boxes`` 一一对应，除非 ``max_dark_ratio`` 把"整片都是墨"的框
    剔掉了（那种图看着就是个黑团，标不了也用不上）。同一页码里偶尔会少一两个。
    """
    seg = segment_chars(image, **options)
    if seg.image is None:
        return [], seg
    crops: list[np.ndarray] = []
    for char in seg.boxes:
        pad = max(1, int(round(float(pad_ratio) * max(char.width, char.height))))
        crop = crop_char(seg.image, char.box, pad)
        if crop.size:
            gray = crop.astype(np.float32).mean(axis=2) if crop.ndim == 3 else crop.astype(np.float32)
            paper = float(np.percentile(gray, 90))
            if paper > 1 and float((gray < 0.45 * paper).mean()) > max_dark_ratio:
                continue  # 黑团：几乎整块都是墨，不是字
        crops.append(crop)
    return crops, seg


def describe_segmentation(seg: CharSegmentation) -> dict[str, Any]:
    """给界面/日志用的摘要。"""
    if not seg.boxes:
        return {"chars": 0, "lines": 0, "skew": round(seg.skew, 2), "median_height": 0}
    heights = sorted(char.height for char in seg.boxes)
    widths = sorted(char.width for char in seg.boxes)
    mid = len(heights) // 2
    return {
        "chars": len(seg.boxes),
        "lines": seg.line_count,
        "skew": round(seg.skew, 2),
        "median_height": int(heights[mid]),
        "median_width": int(widths[len(widths) // 2]),
        "tiny": sum(1 for h in heights if h < 0.25 * heights[-1]),
    }
