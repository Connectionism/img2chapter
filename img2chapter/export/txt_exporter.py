"""TXT 导出：每章一个 txt + 目录 + 全文。这是默认输出。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from ..textutil import NameAllocator, sanitize_filename
from . import EXPORTERS
from .base import ExportContext, Exporter, chapter_header, write_text


def _file_width(count: int) -> int:
    return max(2, len(str(max(1, count))))


@EXPORTERS.register("txt", aliases=("text",), description="每章一个 txt + 目录 + 全文", order=10)
class TxtExporter(Exporter):
    name = "txt"
    display_name = "TXT"

    def export(self, ctx: ExportContext) -> dict[str, str]:
        job_dir = Path(ctx.job_dir)
        job_dir.mkdir(parents=True, exist_ok=True)
        encoding = str(ctx.cfg.get("export.encoding", "utf-8-sig"))
        max_name = int(ctx.cfg.get("export.filename_max", 60))
        width = _file_width(len(ctx.chapters))
        allocator = NameAllocator()
        outputs: dict[str, str] = {}

        for chapter in ctx.chapters:
            base = sanitize_filename(chapter.title or "未命名", max_name)
            filename = allocator.allocate(f"{chapter.index:0{width}d}_{base}.txt")
            path = job_dir / filename
            content = chapter_header(chapter, ctx.cfg) + chapter.text.rstrip() + "\n"
            write_text(path, content, encoding)
            chapter.file = filename
            chapter.path = str(path.resolve())

        if ctx.cfg.get("export.index_file", True):
            index_path = job_dir / "00_目录.txt"
            write_text(index_path, self._index_text(ctx, width), encoding)
            outputs["index_file"] = str(index_path.resolve())

        if ctx.cfg.get("export.full_text", True):
            full_path = job_dir / "全文.txt"
            write_text(full_path, self._full_text(ctx, width), encoding)
            outputs["full_text"] = str(full_path.resolve())

        outputs["dir"] = str(job_dir.resolve())
        return outputs

    # ---------- 汇总文件 ----------
    def _index_text(self, ctx: ExportContext, width: int) -> str:
        total = sum(c.char_count for c in ctx.chapters)
        lines = [
            "目　录",
            "=" * 40,
            f"文档：{ctx.doc_title or '未命名'}",
            f"生成：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"章节：{len(ctx.chapters)} 章　总字数：{total}",
            "=" * 40,
            "",
        ]
        for chapter in ctx.chapters:
            lines.append(f"{chapter.index:0{width}d}　{chapter.title}　（{chapter.char_count} 字）")
            lines.append(f"      {chapter.file}")
        lines.append("")
        return "\n".join(lines)

    def _full_text(self, ctx: ExportContext, width: int) -> str:
        lines = [
            ctx.doc_title or "未命名",
            "=" * 40,
            "",
        ]
        for chapter in ctx.chapters:
            lines.append(f"{chapter.index:0{width}d}　{chapter.title}")
            lines.append("")
            lines.append(chapter.text)
            lines.append("")
            lines.append("")
        return "\n".join(lines)


@EXPORTERS.register("markdown", aliases=("md",), description="整篇 Markdown（可选）", order=20)
class MarkdownExporter(Exporter):
    name = "markdown"
    display_name = "Markdown"

    def export(self, ctx: ExportContext) -> dict[str, str]:
        job_dir = Path(ctx.job_dir)
        encoding = str(ctx.cfg.get("export.encoding", "utf-8-sig"))
        lines = [f"# {ctx.doc_title or '未命名'}", ""]
        for chapter in ctx.chapters:
            lines.append(f"## {chapter.index:02d}　{chapter.title}")
            lines.append("")
            for paragraph in chapter.text.split("\n\n"):
                lines.append(paragraph.strip())
                lines.append("")
        path = job_dir / "全文.md"
        write_text(path, "\n".join(lines), encoding)
        return {"markdown": str(path.resolve())}


@EXPORTERS.register("json", aliases=("js",), description="章节结构化 JSON（可选）", order=30)
class JsonExporter(Exporter):
    name = "json"
    display_name = "JSON"

    def export(self, ctx: ExportContext) -> dict[str, str]:
        import json

        job_dir = Path(ctx.job_dir)
        encoding = str(ctx.cfg.get("export.encoding", "utf-8-sig"))
        payload = {
            "doc_title": ctx.doc_title,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "chapters": [
                {
                    "index": c.index,
                    "title": c.title,
                    "keywords": c.keywords,
                    "char_count": c.char_count,
                    "pages": c.pages,
                    "file": c.file,
                    "text": c.text,
                }
                for c in ctx.chapters
            ],
        }
        path = job_dir / "chapters.json"
        write_text(path, json.dumps(payload, ensure_ascii=False, indent=2), encoding)
        return {"json": str(path.resolve())}
