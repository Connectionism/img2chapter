"""OCR 引擎抽象层与"任意形状返回值"归一化。

各引擎返回结构差别很大，全部经 :func:`lines_from_payload` 归一成
``list[OcrLine]``，上层完全不感知引擎差异。新增引擎只要实现
:class:`OcrEngine` 并注册即可。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterable, Iterator

import numpy as np

from ..models import BBox, DependencyError, OcrLine
from ..registry import missing_modules

# 统一使用 models.DependencyError，避免出现两套同名异常导致调用方捕获不到


# ---------------------------------------------------------------- 设备选择
DEVICE_CHOICES: tuple[str, ...] = ("auto", "cpu", "cuda")


def onnx_providers() -> list[str]:
    """本机 onnxruntime 可用的执行后端（装了 onnxruntime-gpu 才会出现 CUDA）。"""
    try:
        import onnxruntime as ort  # type: ignore
    except Exception:  # noqa: BLE001 - 没装或 CUDA 库缺失都算不可用
        return []
    try:
        return [str(p) for p in ort.get_available_providers()]
    except Exception:  # noqa: BLE001
        return []


def cuda_available() -> bool:
    """本机能否用 CUDA 推理（只看 onnxruntime，不导入 torch）。"""
    return any("CUDA" in p for p in onnx_providers())


def resolve_device(requested: str | None = "auto") -> str:
    """把 auto/cuda/cpu 归一成实际设备；显卡不可用时自动降级到 CPU。"""
    req = str(requested or "auto").strip().lower()
    if req == "cpu":
        return "cpu"
    if cuda_available():
        return "cuda"
    return "cpu"


# ---------------------------------------------------------------- 坐标归一化
def _as_list(obj: Any) -> Any:
    if hasattr(obj, "tolist"):
        try:
            return obj.tolist()
        except Exception:  # noqa: BLE001
            return obj
    return obj


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_point(value: Any) -> bool:
    value = _as_list(value)
    return (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and _is_number(value[0])
        and _is_number(value[1])
    )


def looks_like_box(value: Any) -> bool:
    value = _as_list(value)
    if value is None:
        return False
    if isinstance(value, dict):
        return any(k in value for k in ("x0", "left", "bbox", "points", "x", "y"))
    if isinstance(value, (list, tuple)):
        if len(value) == 8 and all(_is_number(v) for v in value):
            return True
        if len(value) == 4:
            if all(_is_number(v) for v in value):
                return True
            return all(_is_point(p) for p in value)
        if len(value) >= 4 and all(_is_point(p) for p in value):
            return True
    return False


def bbox_from(value: Any) -> BBox | None:
    """把各种框表示统一成 (x0, y0, x1, y1)。"""
    value = _as_list(value)
    if value is None:
        return None
    if isinstance(value, dict):
        if all(k in value for k in ("x0", "y0", "x1", "y1")):
            return (float(value["x0"]), float(value["y0"]), float(value["x1"]), float(value["y1"]))
        if all(k in value for k in ("left", "top", "width", "height")):
            x, y = float(value["left"]), float(value["top"])
            return (x, y, x + float(value["width"]), y + float(value["height"]))
        if all(k in value for k in ("x", "y", "w", "h")):
            x, y = float(value["x"]), float(value["y"])
            return (x, y, x + float(value["w"]), y + float(value["h"]))
        for key in ("bbox", "box", "points"):
            if key in value:
                return bbox_from(value[key])
        return None
    if not isinstance(value, (list, tuple)):
        return None
    if len(value) == 8 and all(_is_number(v) for v in value):
        xs, ys = value[0::2], value[1::2]
        return (float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys)))
    if len(value) == 4 and all(_is_number(v) for v in value):
        return (float(min(value[0], value[2])), float(min(value[1], value[3])),
                float(max(value[0], value[2])), float(max(value[1], value[3])))
    points = [p for p in value if _is_point(p)]
    if points:
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        return (min(xs), min(ys), max(xs), max(ys))
    return None


# ---------------------------------------------------------------- 结果遍历
def _iter_from_mapping(mapping: dict[str, Any]) -> Iterator[tuple[Any, str, float]]:
    # RapidOCR v1.4+ / PaddleOCR v3 风格
    for text_key, box_key, score_key in (
        ("txts", "boxes", "scores"),
        ("rec_texts", "dt_polys", "rec_scores"),
        ("texts", "boxes", "scores"),
        ("text", "box", "score"),
    ):
        if text_key in mapping and box_key in mapping:
            texts = _as_list(mapping[text_key]) or []
            boxes = _as_list(mapping[box_key]) or []
            scores = _as_list(mapping.get(score_key) or []) or []
            for i, text in enumerate(texts):
                if not isinstance(text, str):
                    continue
                box = boxes[i] if i < len(boxes) else None
                score = scores[i] if i < len(scores) else 1.0
                yield box, text, float(score) if _is_number(score) else 1.0
            return
    for value in mapping.values():
        if isinstance(value, (list, tuple, dict)):
            yield from iter_triples(value)


def iter_triples(payload: Any, depth: int = 0) -> Iterator[tuple[Any, str, float]]:
    """递归挖掘 (框, 文本, 置信度) 三元组，兼容各引擎返回结构。"""
    if payload is None or depth > 8:
        return
    if not isinstance(payload, (list, tuple, dict)):
        boxes = getattr(payload, "boxes", None)
        texts = getattr(payload, "txts", None)
        if boxes is not None and texts is not None:
            yield from _iter_from_mapping(
                {"boxes": boxes, "txts": texts, "scores": getattr(payload, "scores", None)}
            )
            return
        if hasattr(payload, "__iter__"):
            yield from iter_triples(list(payload), depth + 1)
        return

    if isinstance(payload, dict):
        yield from _iter_from_mapping(payload)
        return

    payload = list(payload)
    # [框, 文本, 置信度]
    if len(payload) >= 3 and isinstance(payload[1], str) and _is_number(payload[2]) \
            and looks_like_box(payload[0]):
        yield payload[0], payload[1], float(payload[2])
        return
    # [框, (文本, 置信度)]
    if len(payload) == 2 and isinstance(payload[1], (list, tuple)) and len(payload[1]) >= 2 \
            and isinstance(payload[1][0], str) and _is_number(payload[1][1]) and looks_like_box(payload[0]):
        yield payload[0], payload[1][0], float(payload[1][1])
        return
    for item in payload:
        yield from iter_triples(item, depth + 1)


def lines_from_payload(
    payload: Any,
    page_index: int = 0,
    min_score: float = 0.0,
    drop_empty: bool = True,
) -> list[OcrLine]:
    lines: list[OcrLine] = []
    seen: set[tuple[str, tuple[int, int, int, int] | None]] = set()
    for raw_box, text, score in iter_triples(payload):
        text = (text or "").strip()
        if not text and drop_empty:
            continue
        if score < min_score:
            continue
        box = bbox_from(raw_box)
        key = (text, tuple(round(v) for v in box) if box else None)
        if key in seen:
            continue
        seen.add(key)
        lines.append(OcrLine(text=text, bbox=box, score=score, page=page_index))
    return lines


class OcrEngine(ABC):
    """所有 OCR 引擎的基类。

    约定输入图像为 **BGR 顺序的 numpy 数组**（OpenCV 习惯），
    输出 :class:`OcrLine` 列表，坐标以原图像素为单位。
    """

    name = "base"
    display_name = "基础引擎"

    def __init__(self, **options: Any) -> None:
        self.options: dict[str, Any] = dict(options)
        # 离网模式标记：由 select_engine 传入，引擎内不得据此联网
        self.offline_mode: bool = bool(options.get("offline", True))
        # 推理设备：cpu / cuda；auto 已在本机支持时自动选显卡
        self.device: str = resolve_device(options.get("device"))

    # ---------- 可用性 ----------
    #: 需要的第三方模块名；空元组表示无第三方依赖（子类用类属性覆盖）。
    requires: tuple[str, ...] = ()

    @classmethod
    def check(cls) -> tuple[bool, str]:
        missing = missing_modules(cls.requires)
        if missing:
            return False, "缺少模块: " + ", ".join(missing)
        return True, ""

    # ---------- 设备 ----------
    def apply_device(self, requested: str | None = None) -> None:
        """按 select_engine 的最终决定设置设备。

        默认走 onnxruntime 的 CUDA 判断；torch 类引擎（如 TrOCR）会覆盖此方法，
        改用 ``torch.cuda.is_available()`` 并把模型搬上显卡。
        """
        self.device = resolve_device(
            requested if requested is not None else self.options.get("device")
        )

    # ---------- 能力 ----------
    def warmup(self) -> None:
        """可选：提前初始化（如下载模型）。默认空实现。"""

    @abstractmethod
    def recognize(self, image: np.ndarray, page_index: int = 0, source: str | None = None) -> list[OcrLine]:
        """识别单张图片。"""

    def close(self) -> None:
        self._engine = None  # type: ignore[assignment]

    def __enter__(self) -> "OcrEngine":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def to_pil(image: np.ndarray):
    from PIL import Image

    if image.ndim == 2:
        return Image.fromarray(image)
    return Image.fromarray(image[:, :, ::-1])


def coerce_image(image: np.ndarray | str | Any) -> np.ndarray:
    """让引擎实现可以接收路径、PIL、ndarray 三种输入。"""
    if isinstance(image, np.ndarray):
        return image
    if isinstance(image, str):
        from PIL import Image

        with Image.open(image) as im:
            return np.asarray(im.convert("RGB"))[:, :, ::-1]
    return np.asarray(image)


def ensure_entries(entries: Iterable[OcrLine]) -> list[OcrLine]:
    return [e for e in entries if e.text]
