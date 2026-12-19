"""排除区域：用户在图片上框出的范围（公章、黑块、印章、手写批注）不做文字识别。

坐标一律使用**归一化**数值（0~1，左上为原点），这样与原图分辨率、缩放、自动旋转都无关：

* 识别前先在原图上把该区域涂成“纸色”，OCR 引擎自然不会去读它；
* 识别后再用它做一次兜底过滤（有些引擎不理会被涂白的区域），并按旋转角度把区域换算到
  预处理后的坐标系里。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np


def _clamp(value: float, low: float, high: float) -> float:
    return low if value < low else high if value > high else value


@dataclass(frozen=True)
class Region:
    """一个矩形排除区（归一化坐标）。"""

    x: float
    y: float
    w: float
    h: float
    label: str = ""

    def __post_init__(self) -> None:
        x = _clamp(float(self.x), 0.0, 1.0)
        y = _clamp(float(self.y), 0.0, 1.0)
        w = _clamp(float(self.w), 0.0, 1.0 - x)
        h = _clamp(float(self.h), 0.0, 1.0 - y)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "w", w)
        object.__setattr__(self, "h", h)

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def area(self) -> float:
        return self.w * self.h

    def contains(self, px: float, py: float) -> bool:
        """px/py 为归一化坐标。"""
        return self.x <= px <= self.x2 and self.y <= py <= self.y2

    def pixel_box(self, width: int, height: int) -> tuple[int, int, int, int]:
        left = int(round(self.x * width))
        top = int(round(self.y * height))
        right = int(round(self.x2 * width))
        bottom = int(round(self.y2 * height))
        return left, top, right, bottom

    def rotated(self, quarters: int) -> "Region":
        """把区域换算到“图像逆时针旋转 quarters×90°”之后的新坐标系。

        旋转会让画布的宽高互换，所以返回的是相对**新画布**的归一化坐标。
        """
        k = int(quarters) % 4
        if k == 0:
            return self
        if k == 1:  # 逆时针 90°：(u, v) -> (v, 1 - u)
            return Region(self.y, 1.0 - self.x2, self.h, self.w, self.label)
        if k == 2:  # 180°：(u, v) -> (1 - u, 1 - v)
            return Region(1.0 - self.x2, 1.0 - self.y2, self.w, self.h, self.label)
        # 顺时针 90°（即逆时针 270°）：(u, v) -> (1 - v, u)
        return Region(1.0 - self.y2, self.x, self.h, self.w, self.label)

    def as_dict(self) -> dict[str, Any]:
        return {
            "x": round(self.x, 5),
            "y": round(self.y, 5),
            "w": round(self.w, 5),
            "h": round(self.h, 5),
            "label": self.label,
        }

    @classmethod
    def from_any(cls, item: Any) -> "Region | None":
        """支持 "0.1,0.1,0.3,0.2"、[x, y, w, h] 与 {"x":..,"y":..,"w":..,"h":..}。"""
        if isinstance(item, Region):
            return item
        if isinstance(item, dict):
            try:
                return cls(
                    float(item.get("x", 0.0)),
                    float(item.get("y", 0.0)),
                    float(item.get("w", 0.0)),
                    float(item.get("h", 0.0)),
                    str(item.get("label", "")),
                )
            except (TypeError, ValueError):
                return None
        if isinstance(item, str):
            parts = _numbers(item)
            if len(parts) >= 4:
                return cls(*parts[:4])
            return None
        if isinstance(item, (list, tuple)) and len(item) >= 4:
            try:
                return cls(*(float(v) for v in item[:4]))
            except (TypeError, ValueError):
                return None
        return None


def _numbers(spec: str) -> list[float]:
    values: list[float] = []
    for chunk in spec.replace(";", ",").replace("，", ",").split(","):
        chunk = chunk.strip().rstrip("%")
        if not chunk:
            continue
        try:
            values.append(float(chunk))
        except ValueError:
            continue
    return values


def _raw_parts(item: Any) -> tuple[list[float], str]:
    """取出未归一化、未裁剪的 [x, y, w, h] 与标签。"""
    if isinstance(item, dict):
        try:
            return (
                [float(item.get("x", 0.0)), float(item.get("y", 0.0)),
                 float(item.get("w", 0.0)), float(item.get("h", 0.0))],
                str(item.get("label", "")),
            )
        except (TypeError, ValueError):
            return [], ""
    if isinstance(item, str):
        return _numbers(item)[:4], ""
    if isinstance(item, (list, tuple)):
        try:
            return [float(v) for v in item[:4]], ""
        except (TypeError, ValueError):
            return [], ""
    return [], ""


def parse_regions(items: Any) -> list[Region]:
    """把配置/命令行里的区域描述解析成 Region 列表。

    支持 ``"x,y,w,h"``（归一化 0~1）与百分比写法（任一数值 > 1 视为百分数，如
    ``"0,0,100,20"`` 表示顶部 20%）。
    """
    if items is None:
        return []
    if isinstance(items, (str, Region, dict)):
        items = [items]
    regions: list[Region] = []
    for item in items:
        if isinstance(item, Region):
            if item.area > 0:
                regions.append(item)
            continue
        parts, label = _raw_parts(item)
        if len(parts) < 4:
            continue
        x, y, w, h = parts
        if max(x + w, y + h) > 1.0 + 1e-9:
            # 看起来是百分数：0~100
            x, y, w, h = x / 100.0, y / 100.0, w / 100.0, h / 100.0
        region = Region(x, y, w, h, label)
        if region.area <= 0:
            continue
        regions.append(region)
    return regions


@dataclass
class ExclusionSet:
    """一次任务使用的排除区域集合。

    ``regions`` 是对所有图片生效的全局区域（CLI / 配置文件写法）；
    ``per_image`` 按文件名单独设置（界面上对某张图框选的区域）。
    """

    regions: list[Region] = field(default_factory=list)
    enabled: bool = True
    per_image: dict[str, list[Region]] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.enabled and bool(self.regions or self.per_image)

    @classmethod
    def from_config(cls, cfg: Any) -> "ExclusionSet":
        try:
            enabled = bool(cfg.get("exclusions.enabled", False))
            items = cfg.get("exclusions.regions", []) or []
            raw_map = cfg.get("exclusions.per_image", {}) or {}
        except Exception:  # noqa: BLE001 - 配置异常不应中断任务
            return cls([], False)
        per_image = {
            str(name): parse_regions(value) for name, value in dict(raw_map).items()
        }
        return cls(parse_regions(items), enabled, {k: v for k, v in per_image.items() if v})

    @classmethod
    def from_any(cls, value: "ExclusionSet | Iterable[Any] | None") -> "ExclusionSet":
        if isinstance(value, ExclusionSet):
            return value
        return cls(parse_regions(value), True)

    def for_source(self, name: str) -> "ExclusionSet":
        """取某张图片实际生效的区域：按文件名优先，其次全局。"""
        if not self.enabled:
            return ExclusionSet([], False)
        specific = self.per_image.get(name)
        if specific:
            return ExclusionSet(list(specific), True)
        return ExclusionSet(list(self.regions), True)

    def rotated(self, quarters: int) -> "ExclusionSet":
        return ExclusionSet([region.rotated(quarters) for region in self.regions], self.enabled)

    def paint(self, image: np.ndarray, color: Sequence[int] | None = None) -> tuple[np.ndarray, int]:
        """把区域涂成纸色，返回 (处理后图像, 涂抹的区域数)。"""
        if not self:
            return image, 0
        height, width = int(image.shape[0]), int(image.shape[1])
        fill = np.asarray(self._paper_color(image) if color is None else color, dtype=image.dtype)
        painted = image.copy()
        applied = 0
        for region in self.regions:
            left, top, right, bottom = region.pixel_box(width, height)
            if right - left < 2 or bottom - top < 2:
                continue
            painted[top:bottom, left:right] = fill
            applied += 1
        return painted, applied

    @staticmethod
    def _paper_color(image: np.ndarray) -> list[int]:
        """取四周边缘的中位数当“纸色”，避免涂出突兀的白块。"""
        height, width = int(image.shape[0]), int(image.shape[1])
        band = max(2, min(height, width) // 20)
        edges = np.concatenate(
            [
                image[:band, :].reshape(-1, image.shape[2]),
                image[-band:, :].reshape(-1, image.shape[2]),
                image[:, :band].reshape(-1, image.shape[2]),
                image[:, -band:].reshape(-1, image.shape[2]),
            ]
        )
        return [int(v) for v in np.median(edges, axis=0)]

    def filter_lines(self, lines: Iterable[Any], width: int, height: int) -> tuple[list[Any], int]:
        """兜底：丢掉行中心落在排除区里的识别结果。"""
        if not self:
            return list(lines), 0
        kept: list[Any] = []
        dropped = 0
        for line in lines:
            bbox = getattr(line, "bbox", None)
            if bbox is None or width <= 0 or height <= 0:
                kept.append(line)
                continue
            center_x = (float(bbox[0]) + float(bbox[2])) / 2.0 / width
            center_y = (float(bbox[1]) + float(bbox[3])) / 2.0 / height
            if any(region.contains(center_x, center_y) for region in self.regions):
                dropped += 1
                continue
            kept.append(line)
        return kept, dropped

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "regions": [region.as_dict() for region in self.regions],
            "per_image": {
                name: [region.as_dict() for region in regions]
                for name, regions in self.per_image.items()
            },
        }
