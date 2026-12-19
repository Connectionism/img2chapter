"""全部数据结构。所有模块之间只交换这里定义的对象，便于单独替换某一层。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# 像素坐标：x0, y0, x1, y1
BBox = tuple[float, float, float, float]


@dataclass
class OcrLine:
    """OCR 引擎返回的一行文字。"""

    text: str
    bbox: BBox | None = None
    score: float = 1.0
    page: int = 0

    def __post_init__(self) -> None:
        self.text = (self.text or "").strip()


@dataclass
class OcrPage:
    """一张图片（一页）的识别结果。"""

    source: str
    page: int = 0
    width: int = 0
    height: int = 0
    lines: list[OcrLine] = field(default_factory=list)
    elapsed: float = 0.0

    @property
    def chars(self) -> int:
        return sum(len(l.text) for l in self.lines)


@dataclass
class Block:
    """版面还原后的一个自然段，是分段算法的基本单位。"""

    text: str
    page: int = 0
    pages: list[int] = field(default_factory=list)
    bbox: BBox | None = None
    line_count: int = 1
    centered: bool = False
    gap_before: float = 1.0  # 与上一段的垂直间距 / 正文行高
    heading_cue: float = 0.0  # 显式标题线索强度 0~1
    heading_label: str = ""
    chars: int = 0

    def __post_init__(self) -> None:
        self.chars = len(self.text)


@dataclass
class Boundary:
    """某个段落之前的分段决策，用于排查与调参。"""

    index: int
    score: float
    reasons: list[str] = field(default_factory=list)
    cut: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TitleResult:
    title: str
    keywords: list[str] = field(default_factory=list)
    source: str = ""  # heading / keyword / textrank / firstline / fallback


@dataclass
class Chapter:
    index: int
    title: str
    text: str
    keywords: list[str] = field(default_factory=list)
    char_count: int = 0
    start_block: int = 0
    end_block: int = 0
    pages: list[int] = field(default_factory=list)
    title_source: str = ""
    file: str = ""  # 相对任务目录的文件名
    path: str = ""  # 绝对路径，导出后填充

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        return data


@dataclass
class SourceInfo:
    path: str
    page: int = 0
    lines: int = 0
    chars: int = 0
    elapsed: float = 0.0
    skipped: str = ""
    rotate: int = 0      # 自动转正角度（0/90/180/270）
    skew: float = 0.0    # 纠偏角度
    blobs: int = 0       # 清除的黑团像素数
    fixed: int = 0       # 上下文纠错改动的字数
    excluded: int = 0    # 被排除区域挡掉的识别行数
    reviewed: int = 0    # 识别后审查改动的处数
    timings: dict[str, float] = field(default_factory=dict)  # 各阶段耗时（秒）


@dataclass
class JobResult:
    job_id: str
    job_dir: str
    chapters: list[Chapter] = field(default_factory=list)
    sources: list[SourceInfo] = field(default_factory=list)
    engine: str = ""
    device: str = "cpu"          # cpu / cuda，实际使用的推理设备
    offline: bool = True         # 本次任务是否处于离网模式
    segmenter: str = ""
    title_engine: str = ""
    total_chars: int = 0
    elapsed: float = 0.0
    warnings: list[str] = field(default_factory=list)
    outputs: dict[str, str] = field(default_factory=dict)
    cancelled: bool = False
    exclusions: dict[str, Any] = field(default_factory=dict)

    def paths(self) -> list[str]:
        return [c.path for c in self.chapters]

    def as_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["chapters"] = [c.as_dict() for c in self.chapters]
        return data


class JobCancelled(Exception):
    """用户主动取消。"""


class DependencyError(RuntimeError):
    """缺少 OCR 依赖。"""


class InputError(RuntimeError):
    """输入不合法/找不到图片。"""


def _page_numbers(chapters: list[Chapter]) -> list[int]:
    seen: list[int] = []
    for ch in chapters:
        for p in ch.pages:
            if p not in seen:
                seen.append(p)
    return seen


def safe_path(value: str | Path) -> Path:
    return Path(value).expanduser()
