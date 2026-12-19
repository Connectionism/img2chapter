"""任务索引与“输出文件路径查询”接口。

只读取磁盘上的 ``manifest.json``，不依赖界面，可被 GUI / CLI / 外部脚本复用::

    from img2chapter import jobs

    for job in jobs.list_jobs():
        print(job["job_id"], job["chapter_count"])
    detail = jobs.job_summary("20261206_214530")
    print(detail["files"])
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from .config import Config, resolve_output_dir

MANIFEST_NAME = "manifest.json"

SUMMARY_FIELDS = (
    "schema",
    "job_id",
    "doc_title",
    "created_at",
    "engine",
    "segmenter",
    "title_engine",
    "chapter_count",
    "total_chars",
    "elapsed",
    "warnings",
    "outputs",
    "job_dir",
)


def output_root(root: str | Path | None = None, cfg: Config | None = None) -> Path:
    return Path(root) if root else resolve_output_dir(cfg or Config())


def _read_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return {
            "job_id": path.parent.name,
            "job_dir": str(path.parent),
            "error": f"清单读取失败：{exc}",
            "chapter_count": 0,
        }
    data.setdefault("job_dir", str(path.parent))
    return data


def job_files(job_dir: str | Path) -> list[dict[str, Any]]:
    directory = Path(job_dir)
    if not directory.is_dir():
        return []
    files = []
    for entry in sorted(directory.iterdir()):
        if entry.is_file() and entry.name != MANIFEST_NAME:
            try:
                size = entry.stat().st_size
            except OSError:
                size = 0
            files.append({"name": entry.name, "path": str(entry.resolve()), "size": size})
    return files


def summarize(data: dict[str, Any], include_chapters: bool = False) -> dict[str, Any]:
    summary = {key: data.get(key) for key in SUMMARY_FIELDS}
    summary["job_dir"] = str(Path(str(data.get("job_dir", ""))).resolve()) if data.get("job_dir") else ""
    chapters = data.get("chapters") or []
    summary["chapter_count"] = data.get("chapter_count", len(chapters)) or 0
    summary["chapter_titles"] = [chapter.get("title", "") for chapter in chapters]
    if include_chapters:
        summary["chapters"] = [
            {
                "index": chapter.get("index"),
                "title": chapter.get("title"),
                "char_count": chapter.get("char_count"),
                "file": chapter.get("file"),
                "path": chapter.get("path"),
                "keywords": chapter.get("keywords", []),
                "pages": chapter.get("pages", []),
            }
            for chapter in chapters
        ]
    summary["files"] = job_files(summary["job_dir"]) if summary["job_dir"] else []
    return summary


def list_jobs(
    root: str | Path | None = None,
    cfg: Config | None = None,
    limit: int = 100,
    include_chapters: bool = False,
) -> list[dict[str, Any]]:
    """按生成时间倒序列出所有任务。"""
    base = output_root(root, cfg)
    if not base.is_dir():
        return []
    jobs: list[dict[str, Any]] = []
    for child in base.iterdir():
        if not child.is_dir():
            continue
        manifest = child / MANIFEST_NAME
        if manifest.is_file():
            jobs.append(summarize(_read_manifest(manifest), include_chapters))
        else:
            jobs.append(
                {
                    "job_id": child.name,
                    "job_dir": str(child.resolve()),
                    "doc_title": "",
                    "chapter_count": 0,
                    "files": job_files(child),
                    "warning": "缺少 manifest.json，可能是被手动修改过的目录",
                }
            )
    jobs.sort(key=lambda item: (item.get("created_at") or "", item.get("job_id") or ""), reverse=True)
    return jobs[: max(1, int(limit))]


def find_job(job_id: str, root: str | Path | None = None, cfg: Config | None = None) -> Path | None:
    base = output_root(root, cfg)
    candidate = base / str(job_id)
    if candidate.is_dir():
        return candidate
    if base.is_dir():
        for child in base.iterdir():
            if child.is_dir() and (child.name == job_id or child.name.startswith(f"{job_id}_")):
                return child
    return None


def job_summary(
    job_id_or_dir: str | Path,
    root: str | Path | None = None,
    cfg: Config | None = None,
    include_chapters: bool = True,
) -> dict[str, Any] | None:
    """查询单个任务的章节文件路径；找不到返回 None。"""
    raw = Path(str(job_id_or_dir))
    directory: Path | None = None
    if raw.is_dir() and (raw / MANIFEST_NAME).is_file():
        directory = raw
    else:
        directory = find_job(str(job_id_or_dir), root, cfg)
    if directory is None:
        return None
    manifest = directory / MANIFEST_NAME
    if not manifest.is_file():
        return {
            "job_id": directory.name,
            "job_dir": str(directory.resolve()),
            "chapter_count": 0,
            "files": job_files(directory),
            "warning": "缺少 manifest.json",
        }
    return summarize(_read_manifest(manifest), include_chapters)


def latest_job_dir(root: str | Path | None = None, cfg: Config | None = None) -> Path | None:
    jobs = list_jobs(root, cfg, limit=1)
    return Path(jobs[0]["job_dir"]) if jobs else None


def open_path(path: str | Path) -> bool:
    """在系统文件管理器里打开目录或选中文件。"""
    target = Path(str(path))
    if not target.exists():
        return False
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)])
        else:
            subprocess.Popen(["xdg-open", str(target)])
    except Exception:  # noqa: BLE001
        return False
    return True


__all__ = [
    "MANIFEST_NAME",
    "find_job",
    "job_files",
    "job_summary",
    "latest_job_dir",
    "list_jobs",
    "open_path",
    "output_root",
    "summarize",
]
