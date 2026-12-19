"""导出器抽象。"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..models import Chapter, JobResult


@dataclass
class ExportContext:
    job_dir: Path
    chapters: list[Chapter]
    cfg: Any
    result: JobResult
    doc_title: str = ""
    warnings: list[str] = field(default_factory=list)


class Exporter(ABC):
    name = "base"
    display_name = "基础导出器"

    def __init__(self, **options: Any) -> None:
        self.options = dict(options)

    @abstractmethod
    def export(self, ctx: ExportContext) -> dict[str, str]:
        """写出文件，返回 {键: 绝对路径}，并回填 chapter.file / chapter.path。"""


def write_text(path: Path, content: str, encoding: str = "utf-8-sig") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding=encoding, newline="\r\n") as handle:
        handle.write(content)
    return path


def chapter_header(chapter: Chapter, cfg: Any) -> str:
    if not cfg.get("export.header", True):
        return ""
    pages = ",".join(str(p + 1) for p in chapter.pages)
    lines = [f"标题：{chapter.title}"]
    if chapter.keywords:
        lines.append("关键词：" + "、".join(chapter.keywords))
    lines.append(f"字数：{chapter.char_count}　来源页：{pages or '-'}")
    lines.append("-" * 40)
    lines.append("")
    return "\n".join(lines)
