"""图片预处理：自动转正、纠偏、去黑团/噪点、增强对比度。

这一层只做"让 OCR 更容易看清"的几何与像素修正，不改变文字内容：

1. ``auto_orient``   手机拍歪 90° / 180° / 270° 的页面自动转正；
2. ``deskew``        扫描或拍照时的轻微倾斜（默认 ±12°）自动摆正；
3. ``suppress_blobs`` 大面积黑团、墨渍、阴影遮挡 → 局部涂白；
4. ``denoise``       椒盐噪点/压缩噪点，3×3 中值；
5. ``contrast``      灰度百分位拉伸，提升淡字对比度。

设计约定
--------
- 只依赖 numpy + Pillow；装了 opencv 会自动用（更快），没装也能跑；
- 每个步骤既能单独调用，也能在 ``config.yaml`` 的 ``preprocess`` 段关掉；
- 输入输出统一为 BGR ndarray（与 ``pipeline.load_image`` 一致）。

新增一种预处理？写一个 ``def xxx(image, **cfg) -> np.ndarray``，
再在 ``prepare()`` 里加一行即可，不需要动其它模块。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np

from .ocr.detect import ink_mask, otsu_threshold, to_gray

# 默认参数：全部可在 config.yaml 的 preprocess 段覆盖
PREPROCESS_DEFAULTS: dict[str, Any] = {
    "enabled": True,
    "auto_orient": True,
    "orient_min_confidence": 1.04,  # 最佳方向比次佳至少要强 4%，否则保持不动
    "deskew": True,
    "max_skew": 12.0,               # 只纠正 ±12° 以内的轻微倾斜
    "min_skew": 0.6,                # 小于该角度不动，避免反复插值糊字
    "suppress_blobs": True,
    "blob_density": 0.85,           # 局部墨迹密度超过该值视为黑团
    "blob_ratio": 0.0004,           # 黑团像素占全图低于该比例则不处理
    "denoise": True,
    "contrast": True,
    "debug_dir": "",                # 填目录则把每一步结果存盘，便于排查
}

# 常见"请旋转"标记：⟲ ⟳ ↻ ↺ ↶ ↷ ⤾ ⤿ ² 等，出现在页边时基本是方向提示
DIRECTION_MARKS = "⟲⟳↻↺↶↷⤾⤿"


@dataclass
class PreprocessInfo:
    """一次预处理的记录，写进任务清单，方便回溯"这张图被怎么动过"。"""

    rotation: int = 0          # 自动转正的纠正角度（0/90/180/270）
    skew: float = 0.0          # 纠偏角度，正为逆时针
    blobs: int = 0             # 被涂白的黑团像素数
    denoise: bool = False
    contrast: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rotation": self.rotation,
            "skew": round(self.skew, 2),
            "blobs": self.blobs,
            "denoise": self.denoise,
            "contrast": self.contrast,
            "notes": list(self.notes),
        }

    def touched(self) -> bool:
        return bool(self.rotation or self.skew or self.blobs or self.denoise or self.contrast)


# ------------------------------------------------------------------ 基础工具
_CV2: Any = None


def _cv2():
    """opencv 是可选的加速项；导入失败一律退化到纯 numpy 实现。"""
    global _CV2
    if _CV2 is None:
        try:
            import cv2  # type: ignore

            _CV2 = cv2
        except Exception:  # noqa: BLE001 - 没装 opencv 属于正常情况
            _CV2 = False
    return _CV2 or None


def gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.uint8)
    image = image[:, :, :3]
    return (
        0.114 * image[:, :, 0] + 0.587 * image[:, :, 1] + 0.299 * image[:, :, 2]
    ).astype(np.uint8)


def _downscale(mask: np.ndarray, max_side: int) -> np.ndarray:
    """投影分析不需要原分辨率，缩小到 ~900px 长边，速度提升一个数量级。"""
    h, w = mask.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return mask
    step = int(np.ceil(longest / float(max_side)))
    return mask[::step, ::step]


def _rot90(image: np.ndarray, k: int) -> np.ndarray:
    return np.rot90(image, k % 4).copy()


def _bands(active: np.ndarray, min_len: int = 2) -> list[tuple[int, int]]:
    bands: list[tuple[int, int]] = []
    start = None
    for i, flag in enumerate(active):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if i - start >= min_len:
                bands.append((start, i))
            start = None
    if start is not None and len(active) - start >= min_len:
        bands.append((start, len(active)))
    return bands


def _baseline_bias(mask: np.ndarray, bands: Iterable[tuple[int, int]]) -> float:
    """正立文字的墨迹更靠行带下沿（基线、逗号句号都在下方）。

    对 0°/180° 这种"行投影完全一样"的两个方向，用这个上下不对称性来区分。
    返回值 -1~1：越正说明越可能正立。
    """
    top = bottom = 0.0
    for y0, y1 in bands:
        height = y1 - y0
        if height < 10:
            continue
        quarter = max(2, height // 4)
        top += float(mask[y0 : y0 + quarter].sum())
        bottom += float(mask[y1 - quarter : y1].sum())
    total = top + bottom
    if total <= 0:
        return 0.0
    return (bottom - top) / total


def _margin_bias(mask: np.ndarray, bands: Iterable[tuple[int, int]]) -> float:
    """段落的左边距整齐、右边参差；旋转 180° 后就反过来。

    这是区分 0°/180° 最稳的证据（比"墨迹靠下沿"可靠得多），
    对左对齐/两端对齐的印刷稿都成立；居中对齐时信号变弱，
    由 ``_baseline_bias`` 兜底。
    """
    lefts: list[int] = []
    rights: list[int] = []
    width = mask.shape[1]
    for y0, y1 in bands:
        if y1 - y0 < 8:
            continue
        columns = mask[y0:y1].sum(axis=0)
        ink = np.flatnonzero(columns)
        if ink.size == 0:
            continue
        lefts.append(int(ink[0]))
        rights.append(int(width - 1 - ink[-1]))
    if len(lefts) < 3:
        return 0.0
    left_spread = float(np.std(lefts))
    right_spread = float(np.std(rights))
    total = left_spread + right_spread + 1e-6
    return (right_spread - left_spread) / total


def _score_mask(mask: np.ndarray) -> float:
    """给一个二值图打"像不像正立文字排版"的分。

    文字行的行投影呈"强峰 + 空白带"，方差大；文字竖排或躺倒时行投影接近均匀。
    在此基础上用"左边距整齐度"和"墨迹靠下沿"两个排版先验加权，
    以区分行投影完全相同的 0° 与 180°。
    """
    rows = mask.sum(axis=1).astype(np.float64)
    total = float(rows.sum())
    if total <= 0:
        return -1.0
    mean = rows.mean() + 1e-6
    proj = float(rows.std() / mean)
    bands = _bands(rows > 0)
    if len(bands) < 2:          # 只有一整块墨迹，多半不是正常文字页
        proj *= 0.35
    density = total / float(mask.shape[0] * mask.shape[1])
    if density > 0.6:           # 黑团/阴影占满画面
        proj *= 0.2
    bias = _baseline_bias(mask, bands)
    margin = _margin_bias(mask, bands)
    return proj * (1.0 + 0.60 * margin + 0.25 * bias)


def _rotate_mask(mask: np.ndarray, angle: float) -> np.ndarray:
    from PIL import Image

    if abs(angle) < 1e-6:
        return mask
    img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    rotated = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=0)
    return np.asarray(rotated) > 127


# ------------------------------------------------------------------ 方向检测
def detect_orientation(
    image: np.ndarray,
    min_confidence: float = 1.04,
) -> tuple[int, dict[int, float]]:
    """判断图片相对"正立"需要转多少度。

    返回 ``(angle, scores)``，angle ∈ {0, 90, 180, 270}，表示要**纠正**的角度
    （用 ``np.rot90(image, angle // 90)`` 应用到原图，逆时针为正）。
    """
    mask = _downscale(ink_mask(gray(image)), 900)
    if float(mask.mean()) < 0.002:      # 几乎空白
        return 0, {0: 0.0}

    scores: dict[int, float] = {}
    for k in (0, 1, 2, 3):
        scores[k * 90] = _score_mask(np.rot90(mask, k))

    rank = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_angle, best_score = rank[0]
    second_score = rank[1][1]
    if best_score <= 0:
        return 0, scores
    if best_angle != 0 and best_score < second_score * float(min_confidence):
        # 差别太小，宁可不动：错转 180° 比不转更糟
        return 0, scores
    return best_angle, scores


def fix_orientation(image: np.ndarray, min_confidence: float = 1.04) -> tuple[np.ndarray, int, dict[int, float]]:
    """按检测结果转正；返回 (新图, 纠正角度, 各方向得分)。"""
    angle, scores = detect_orientation(image, min_confidence=min_confidence)
    if angle:
        image = _rot90(image, angle // 90)
    return image, angle, scores


# ------------------------------------------------------------------ 倾斜纠正
def estimate_skew(mask: np.ndarray, max_angle: float = 12.0, coarse: float = 1.0) -> float:
    """在 ±max_angle 内搜索让"行投影最锐利"的角度。

    返回需要施加的旋转角（PIL ``rotate`` 约定：正数逆时针）。
    """
    small = _downscale(mask, 700)
    if float(small.mean()) < 0.002:
        return 0.0

    def scan(angles: Iterable[float]) -> tuple[float, float]:
        best_angle, best_score = 0.0, -1.0
        for angle in angles:
            score = _score_mask(_rotate_mask(small, angle))
            if score > best_score:
                best_angle, best_score = float(angle), score
        return best_angle, best_score

    coarse_angles = np.arange(-max_angle, max_angle + 1e-9, coarse)
    best_angle, _ = scan(coarse_angles)
    fine_angles = np.arange(best_angle - coarse, best_angle + coarse + 1e-9, 0.25)
    fine_angle, _ = scan(fine_angles)
    return float(fine_angle)


def deskew(image: np.ndarray, angle: float) -> np.ndarray:
    """按角度旋转图片（白底填充），角度过小直接返回原图。"""
    from PIL import Image

    if abs(angle) < 0.05:
        return image
    pil = Image.fromarray(image[:, :, ::-1])   # BGR → RGB
    rotated = pil.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    return np.ascontiguousarray(np.asarray(rotated)[:, :, ::-1])


# ------------------------------------------------------------------ 黑团/噪点
def _box_sum(array: np.ndarray, k: int) -> np.ndarray:
    """k×k 邻域求和（积分图实现，纯 numpy，O(1) 每像素）。"""
    a = array.astype(np.int64)
    h, w = a.shape
    ii = np.zeros((h + 1, w + 1), dtype=np.int64)
    ii[1:, 1:] = a.cumsum(axis=0).cumsum(axis=1)
    r = k // 2
    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - r, 0, h)
    y1 = np.clip(ys + r + 1, 0, h)
    x0 = np.clip(xs - r, 0, w)
    x1 = np.clip(xs + r + 1, 0, w)
    return (
        ii[y1][:, x1] - ii[y0][:, x1] - ii[y1][:, x0] + ii[y0][:, x0]
    )


def _box_mean(mask: np.ndarray, k: int) -> np.ndarray:
    h, w = mask.shape
    r = k // 2
    ys = np.arange(h)
    xs = np.arange(w)
    area = (np.clip(ys + r + 1, 0, h) - np.clip(ys - r, 0, h))[:, None] * (
        np.clip(xs + r + 1, 0, w) - np.clip(xs - r, 0, w)
    )[None, :]
    return _box_sum(mask, k) / np.maximum(area, 1)


def suppress_blobs(
    image: np.ndarray,
    density: float = 0.85,
    min_ratio: float = 0.0004,
) -> tuple[np.ndarray, int]:
    """把"局部实心墨块"涂白。

    文字笔画细，k×k 窗口内的墨迹密度不会接近 1；而黑团、墨渍、手指阴影
    的局部密度接近 1。所以按局部密度阈值找实心区域，再向外膨胀把边缘
    一起擦掉，剩余文字不受影响。
    """
    g = gray(image)
    mask = ink_mask(g)
    h, w = mask.shape
    if h < 8 or w < 8:
        return image, 0

    k = int(max(9, min(h, w) // 60))
    k += 1 - (k % 2)                      # 保持奇数
    density_map = _box_mean(mask, k)
    solid = density_map >= float(density)
    count = int(solid.sum())
    if count < int(min_ratio * h * w):
        return image, 0

    blob = _box_sum(solid, max(3, k // 2)) > 0   # 膨胀一圈，连边缘一起清
    out = image.copy()
    out[blob] = 255
    return out, int(blob.sum())


def _median3(image: np.ndarray) -> np.ndarray:
    cv2 = _cv2()
    if cv2 is not None:
        return cv2.medianBlur(image, 3)
    # 退路：逐通道 3×3 中值（内存可控，3000×4000 也能跑）
    pad = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode="edge")
    h, w = image.shape[:2]
    out = np.empty_like(image)
    for c in range(image.shape[2]):
        stack = np.stack(
            [pad[dy : dy + h, dx : dx + w, c] for dy in (0, 1, 2) for dx in (0, 1, 2)],
            axis=0,
        )
        out[:, :, c] = np.median(stack, axis=0).astype(np.uint8)
    return out


def denoise(image: np.ndarray) -> np.ndarray:
    """3×3 中值滤波：去掉椒盐点，同时基本不糊笔画。"""
    return _median3(image)


def enhance_contrast(image: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    """按灰度 2%~98% 分位做线性拉伸，淡字/灰底会明显变清楚。"""
    g = gray(image)
    lo, hi = np.percentile(g, [low, high])
    if hi - lo < 20:            # 对比度本来就够，别过度拉
        return image
    scale = 255.0 / float(hi - lo)
    out = (image.astype(np.float32) - float(lo)) * scale
    return np.clip(out, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ 组合入口
def prepare(
    image: np.ndarray,
    config: dict[str, Any] | None = None,
    on_step: Callable[[str, PreprocessInfo], None] | None = None,
) -> tuple[np.ndarray, PreprocessInfo]:
    """按配置依次执行预处理，返回 (处理后的图, 处理记录)。"""
    cfg = {**PREPROCESS_DEFAULTS, **(config or {})}
    info = PreprocessInfo()
    if not cfg.get("enabled", True):
        return image, info

    if cfg.get("auto_orient", True):
        image, angle, _ = fix_orientation(
            image, min_confidence=float(cfg.get("orient_min_confidence", 1.04))
        )
        if angle:
            info.rotation = int(angle)
            info.notes.append(f"自动转正 {angle}°")
            if on_step:
                on_step("auto_orient", info)

    if cfg.get("deskew", True):
        angle = estimate_skew(ink_mask(gray(image)), float(cfg.get("max_skew", 12.0)))
        if abs(angle) >= float(cfg.get("min_skew", 0.6)):
            image = deskew(image, angle)
            info.skew = float(angle)
            info.notes.append(f"纠偏 {angle:+.2f}°")
            if on_step:
                on_step("deskew", info)

    if cfg.get("suppress_blobs", True):
        image, removed = suppress_blobs(
            image,
            density=float(cfg.get("blob_density", 0.85)),
            min_ratio=float(cfg.get("blob_ratio", 0.0004)),
        )
        if removed:
            info.blobs = removed
            info.notes.append(f"清除黑团 {removed} 像素")
            if on_step:
                on_step("suppress_blobs", info)

    if cfg.get("denoise", True):
        before = image
        image = denoise(image)
        info.denoise = image is not before
        if on_step:
            on_step("denoise", info)

    if cfg.get("contrast", True):
        image = enhance_contrast(image)
        info.contrast = True
        if on_step:
            on_step("contrast", info)

    return image, info


__all__ = [
    "PREPROCESS_DEFAULTS",
    "PreprocessInfo",
    "denoise",
    "deskew",
    "detect_orientation",
    "enhance_contrast",
    "estimate_skew",
    "fix_orientation",
    "gray",
    "prepare",
    "suppress_blobs",
]
