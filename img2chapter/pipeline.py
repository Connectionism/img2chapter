"""完整流水线：发现图片 → OCR → 版面成段 → 分段 → 标题 → 导出 → 清单。

界面、命令行、外部脚本都只调用这里的 :func:`run`。
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from . import __version__
from .config import Config, resolve_output_dir
from .export import ExportContext, run_exporters
from .layout import build_blocks
from .models import (
    Block,
    Chapter,
    InputError,
    JobCancelled,
    JobResult,
    OcrPage,
    SourceInfo,
)
from .ocr import select_engine
from .segment import segment_blocks
from .preprocess import PreprocessInfo, prepare as preprocess_image
from .exclusions import ExclusionSet
from .postprocess import configure_jieba, correct_lines, select_corrector
from .review import TextReviewer, write_report as write_review_report
from .textutil import clean_symbol_noise, has_cjk
from .title import extract_title

LOG = logging.getLogger(__name__)

IMAGE_SUFFIXES = {
    ".jpg", ".jpeg", ".jpe", ".jfif", ".png", ".bmp", ".webp", ".tif", ".tiff",
}

EventCallback = Callable[[str, dict[str, Any]], None]


# ---------------------------------------------------------------- 工具函数
def _noop_emitter(kind: str, payload: dict[str, Any]) -> None:  # pragma: no cover
    return None


def _make_emitter(on_event: EventCallback | None) -> EventCallback:
    callback = on_event or _noop_emitter

    def emit(kind: str, payload: dict[str, Any]) -> None:
        try:
            callback(kind, payload)
        except Exception:  # noqa: BLE001 - 界面回调异常不能打断任务
            LOG.debug("事件回调异常", exc_info=True)

    return emit


def _natural_key(path: Path) -> list[Any]:
    parts = re.split(r"(\d+)", path.name.lower())
    return [int(p) if p.isdigit() else p for p in parts]


def _check_cancel(cancel: Callable[[], bool] | None) -> None:
    if cancel and cancel():
        raise JobCancelled("任务已取消")


def collect_sources(
    cfg: Config, inputs: Iterable[str | Path] | None = None
) -> tuple[list[Path], list[str]]:
    """把用户给的路径（文件或文件夹）展开成有序图片列表，并按内容去重。"""
    roots = [Path(str(p)) for p in (list(inputs) if inputs else cfg.get("input.paths", []) or [])]
    if not roots:
        raise InputError("没有提供图片路径。")

    recursive = bool(cfg.get("input.recursive", True))
    warnings: list[str] = []
    files: list[Path] = []

    for root in roots:
        if not root.exists():
            warnings.append(f"路径不存在：{root}")
            continue
        if root.is_file():
            if root.suffix.lower() in IMAGE_SUFFIXES:
                files.append(root)
            else:
                warnings.append(f"不是支持的图片格式，已跳过：{root.name}")
            continue
        pattern = "**/*" if recursive else "*"
        for candidate in root.glob(pattern):
            if candidate.is_file() and candidate.suffix.lower() in IMAGE_SUFFIXES:
                files.append(candidate)

    dedupe = bool(cfg.get("input.dedupe", True))
    ordered: list[Path] = []
    seen_paths: set[str] = set()
    seen_hashes: set[str] = set()
    for path in sorted(files, key=_natural_key):
        key = str(path.resolve()).lower()
        if key in seen_paths:
            continue
        seen_paths.add(key)
        if dedupe:
            try:
                digest = hashlib.sha1(path.read_bytes()).hexdigest()
            except OSError as exc:
                warnings.append(f"读取失败 {path.name}：{exc}")
                continue
            if digest in seen_hashes:
                warnings.append(f"重复图片已跳过：{path.name}")
                continue
            seen_hashes.add(digest)
        ordered.append(path)

    if not ordered:
        raise InputError("在给定路径下没有找到图片（支持 jpg/jpeg/png/bmp/webp/tif）。")
    return ordered, warnings


def load_image(path: Path, max_side: int = 2400) -> np.ndarray:
    """读图并统一成 BGR ndarray；过大的图片按长边缩放，降低 OCR 显存占用。"""
    from PIL import Image, ImageOps

    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        width, height = image.size
        if max_side and max(width, height) > max_side:
            scale = max_side / float(max(width, height))
            image = image.resize((max(1, int(width * scale)), max(1, int(height * scale))), Image.LANCZOS)
        rgb = np.asarray(image.convert("RGB"))
    return np.ascontiguousarray(rgb[:, :, ::-1])


def _adaptive_resolution(cfg, source: Path, image: np.ndarray) -> tuple[np.ndarray, int]:
    """小字照片自动加一档分辨率：缩到 2400 后行高太矮，识别率会明显掉。"""
    from .ocr.detect import estimate_line_height  # noqa: PLC0415 - 避免循环导入

    max_side = int(cfg.get("input.max_side", 2400))
    if not bool(cfg.get("input.auto_upscale", True)):
        return image, max_side
    cap = int(cfg.get("input.max_side_cap", 3600))
    min_line = float(cfg.get("input.min_line_height", 18))
    if max_side >= cap or min_line <= 0:
        return image, max_side
    try:
        line_height = estimate_line_height(image)
    except Exception:  # noqa: BLE001 - 估不出来就按原分辨率走
        return image, max_side
    if line_height <= 0 or line_height >= min_line:
        return image, max_side
    bigger = min(cap, max(max_side + 400, int(max_side * 1.5)))
    try:
        return load_image(source, bigger), bigger
    except Exception:  # noqa: BLE001
        return image, max_side


def prepare_job_dir(root: Path, job_id: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    base = root / job_id
    if not base.exists():
        return base
    for index in range(2, 1000):
        candidate = root / f"{job_id}_{index}"
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"输出目录名冲突过多：{base}")


def build_chapters(
    blocks: list[Block],
    ranges: list[tuple[int, int]],
    cfg: Config,
    warnings: list[str] | None = None,
) -> list[Chapter]:
    """把段落区间变成带标题、字数、页码的章节。"""
    chapters: list[Chapter] = []
    for offset, (start, end) in enumerate(ranges):
        subset = blocks[start:end]
        text = "\n\n".join(b.text.strip() for b in subset if b.text.strip())
        if not text:
            continue
        title = extract_title(text, subset, cfg)
        if not title.title.strip():
            if warnings is not None:
                warnings.append(f"第 {offset + 1} 段标题为空，已使用“未命名”")
            title.title = "未命名"
        pages: list[int] = []
        for block in subset:
            for page in block.pages:
                if page not in pages:
                    pages.append(page)
        chapters.append(
            Chapter(
                index=len(chapters) + 1,
                title=title.title,
                text=text,
                keywords=title.keywords,
                char_count=sum(1 for ch in text if not ch.isspace()),
                start_block=start,
                end_block=end,
                pages=pages,
                title_source=title.source,
            )
        )
    return chapters


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return path


def write_manifest(
    result: JobResult,
    cfg: Config,
    job_dir: Path,
    doc_title: str,
) -> Path:
    """manifest.json 是“输出文件路径查询接口”的数据源。"""
    payload = {
        "schema": "img2chapter.job/1",
        "app_version": __version__,
        "job_id": result.job_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "doc_title": doc_title,
        "job_dir": result.job_dir,
        "engine": result.engine,
        "device": result.device,
        "offline": result.offline,
        "segmenter": result.segmenter,
        "title_engine": result.title_engine,
        "chapter_count": len(result.chapters),
        "total_chars": result.total_chars,
        "elapsed": result.elapsed,
        "warnings": result.warnings,
        "outputs": result.outputs,
        "sources": [
            {
                "path": s.path,
                "name": Path(s.path).name,
                "page": s.page,
                "lines": s.lines,
                "chars": s.chars,
                "elapsed": round(s.elapsed, 3),
                "skipped": s.skipped,
                "rotate": s.rotate,
                "skew": round(s.skew, 2),
                "blobs": s.blobs,
                "excluded": s.excluded,
                "fixed": s.fixed,
                "reviewed": s.reviewed,
                "timings": {key: round(value, 3) for key, value in s.timings.items()},
            }
            for s in result.sources
        ],
        "chapters": [c.as_dict() for c in result.chapters],
    }
    path = job_dir / "manifest.json"
    return _write_json(path, payload)


# ---------------------------------------------------------------- 主流程
def run(
    config: Config | dict[str, Any] | None = None,
    inputs: Iterable[str | Path] | None = None,
    on_event: EventCallback | None = None,
    cancel: Callable[[], bool] | None = None,
    job_id: str | None = None,
) -> JobResult:
    """执行一次完整任务。任何一层都可以通过注册表替换，本函数不知道具体实现。"""
    cfg = config if isinstance(config, Config) else Config.from_mapping(config or {})
    warnings = list(cfg.validate())
    # 自定义 jieba 词典要在任何分词（纠错 / 审查 / 标题）之前登记好
    configure_jieba(cfg.get("postprocess.userdicts") or [])
    emit = _make_emitter(on_event)
    started = time.perf_counter()

    sources, source_warnings = collect_sources(cfg, inputs)
    warnings.extend(source_warnings)

    job_id = job_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = resolve_output_dir(cfg)
    job_dir = prepare_job_dir(out_root, job_id)
    emit("stage", {"stage": "init", "job_dir": str(job_dir), "sources": len(sources)})

    # 1) OCR（默认离网：只用本机已装模型，绝不联网下载）
    offline_mode = bool(cfg.get("runtime.offline", True))
    engine = select_engine(
        cfg.get("ocr.engine", "auto"),
        dict(cfg.get("ocr.options") or {}),
        allow_mock_fallback=bool(cfg.get("ocr.allow_mock_fallback", False)),
        offline=offline_mode,
        device=str(cfg.get("runtime.device", "auto")),
    )
    emit(
        "stage",
        {
            "stage": "ocr",
            "engine": engine.name,
            "device": engine.device,
            "offline": offline_mode,
            "sources": len(sources),
        },
    )
    requested_device = str(cfg.get("runtime.device", "auto")).lower()
    if requested_device == "cuda" and getattr(engine, "device", "cpu") == "cpu":
        if engine.name in ("rapidocr", "paddleocr", "easyocr"):
            warnings.append(
                f"{engine.name} 实际跑在 CPU 上：它用的是 onnxruntime，当前安装的是 CPU 版"
                "（没有 CUDAExecutionProvider），config.yaml 的 runtime.device=cuda 对它不生效。"
                "让 rapidocr 用显卡需装版本匹配的 onnxruntime-gpu（CUDA 11.8+cuDNN 8 → <=1.17.x；"
                "CUDA 12+cuDNN 9 → >=1.18），可运行 安装GPU版ONNXRuntime.bat；"
                "只有 torch 引擎（如 trocr）才会真正占用显卡。"
            )
        else:
            warnings.append(
                f"请求 cuda，但引擎 {engine.name} 解析为 cpu（torch/env 里没有可用的 CUDA）。"
            )

    pages: list[OcrPage] = []
    infos: list[SourceInfo] = []
    corrector = None
    if bool(cfg.get("postprocess.enabled", True)):
        corrector = select_corrector(
            str(cfg.get("postprocess.engine", "context")), cfg.section("postprocess")
        )
    reviewer = None
    if bool(cfg.get("review.enabled", True)):
        reviewer = TextReviewer(cfg.section("review"), cfg.section("postprocess"))
        emit("stage", {"stage": "review", "sources": len(sources)})
    reviewed_total = 0
    total = len(sources)
    exclusions = ExclusionSet.from_config(cfg)
    if exclusions:
        emit(
            "stage",
            {
                "stage": "exclude",
                "regions": len(exclusions.regions)
                + sum(len(v) for v in exclusions.per_image.values()),
                "sources": total,
            },
        )
    for index, source in enumerate(sources):
        _check_cancel(cancel)
        emit("page", {"index": index + 1, "total": total, "source": str(source), "stage": "ocr"})
        started_page = time.perf_counter()
        prep = PreprocessInfo()
        page_excl = exclusions.for_source(source.name)
        try:
            image, used_side = _adaptive_resolution(
                cfg, source, load_image(source, int(cfg.get("input.max_side", 2400)))
            )
            t_loaded = time.perf_counter()
            if used_side > int(cfg.get("input.max_side", 2400)):
                warnings.append(f"{source.name}：行高偏小，已自动升到 {used_side}px 再识别")
            if page_excl:
                image, painted = page_excl.paint(image)
                if painted:
                    emit(
                        "page",
                        {
                            "index": index + 1,
                            "total": total,
                            "source": str(source),
                            "stage": "exclude",
                            "regions": painted,
                        },
                    )
            image, prep = preprocess_image(image, cfg.section("preprocess"))
            t_pre = time.perf_counter()
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"无法读取图片 {source.name}：{exc}")
            infos.append(SourceInfo(path=str(source), page=index, skipped=f"读取失败：{exc}"))
            emit("page_done", {"index": index + 1, "total": total, "source": str(source), "skipped": True})
            continue
        if prep.rotation or prep.skew or prep.blobs:
            emit(
                "page",
                {
                    "index": index + 1,
                    "total": total,
                    "source": str(source),
                    "stage": "preprocess",
                    "rotation": prep.rotation,
                    "skew": round(prep.skew, 2),
                    "blobs": prep.blobs,
                },
            )

        try:
            lines = engine.recognize(image, page_index=index, source=str(source))
        except JobCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"识别失败 {source.name}：{exc}")
            lines = []
        t_ocr = time.perf_counter()

        dropped = 0
        if page_excl and lines:
            rotated = page_excl.rotated(prep.rotation // 90)
            lines, dropped = rotated.filter_lines(
                lines, int(image.shape[1]), int(image.shape[0])
            )

        cleaned: list[Any] = []
        for line in lines:
            text = clean_symbol_noise(line.text)
            if not text:
                continue
            line.text = text
            cleaned.append(line)
        lines = cleaned
        fixed_count = 0
        if corrector is not None and lines:
            fixed_texts, corrections = correct_lines([line.text for line in lines], corrector)
            for line, fixed_text in zip(lines, fixed_texts):
                if fixed_text != line.text:
                    line.text = fixed_text
            fixed_count = len(corrections)
        reviewed_count = 0
        suggested_count = 0
        if reviewer is not None and lines:
            reviewed_texts, review_issues = reviewer.review_lines([line.text for line in lines])
            for line, new_text in zip(lines, reviewed_texts):
                if new_text != line.text:
                    line.text = new_text
            reviewed_count = sum(
                1 for i in review_issues if i.applied and i.original != i.replaced
            )
            suggested_count = sum(1 for i in review_issues if not i.applied)
            reviewed_total += reviewed_count
            if review_issues and bool(cfg.get("review.report", True)):
                write_review_report(job_dir, review_issues, source.name)
        t_done = time.perf_counter()
        elapsed = t_done - started_page
        timings = {
            "load": round(t_loaded - started_page, 3),
            "preprocess": round(t_pre - t_loaded, 3),
            "ocr": round(t_ocr - t_pre, 3),
            "post": round(t_done - t_ocr, 3),
        }
        page = OcrPage(
            source=str(source),
            page=index,
            width=int(image.shape[1]),
            height=int(image.shape[0]),
            lines=lines,
            elapsed=elapsed,
        )
        pages.append(page)
        infos.append(
            SourceInfo(
                path=str(source),
                page=index,
                lines=len(lines),
                chars=page.chars,
                elapsed=elapsed,
                skipped="" if lines else "未识别到文字",
                rotate=prep.rotation,
                skew=prep.skew,
                blobs=prep.blobs,
                fixed=fixed_count,
                excluded=dropped,
                reviewed=reviewed_count,
                timings=timings,
            )
        )
        emit(
            "page_done",
            {
                "index": index + 1,
                "total": total,
                "source": str(source),
                "lines": len(lines),
                "chars": page.chars,
                "fixed": fixed_count,
                "excluded": dropped,
                "reviewed": reviewed_count,
                "suggested": suggested_count,
                "timings": timings,
                "elapsed": round(elapsed, 2),
            },
        )

    _check_cancel(cancel)
    if not any(p.chars for p in pages):
        hint = getattr(engine, "hint", "") or ""
        raise InputError(
            "没有识别到任何文字。请确认图片清晰、文字方向正确，"
            "或换一个更强的 OCR 引擎。" + (f"\n{hint}" if hint else "")
        )

    # 2) 版面成段
    blocks = build_blocks(pages, cfg)
    if not blocks:
        total_lines = sum(len(page.lines) for page in pages)
        raise InputError(
            f"OCR 识别出 {total_lines} 行文字，但没能还原成段落"
            "（常见原因：整页被当成一行，或每行只有一个字）。\n"
            "按顺序试：\n"
            "  1) 换检测策略：--set ocr.options.detector=rapidocr\n"
            "  2) 排除预处理误伤：--set preprocess.enabled=false\n"
            "  3) 看识别明细：python probes\\diagnose_image.py \"图片路径\"\n"
            "  4) 最后才动版面阈值：--set layout.paragraph_gap=1.1"
        )

    # 3) 内容分段
    emit("stage", {"stage": "segment", "blocks": len(blocks)})
    ranges, ctx = segment_blocks(blocks, cfg, job_id)
    if not ranges:
        raise InputError("分段结果为空，请检查 segment.min_chars / threshold 设置。")

    # 4) 标题与章节
    chapters = build_chapters(blocks, ranges, cfg, warnings)
    doc_title = chapters[0].title if chapters else "未命名"

    if cfg.get("segment.debug", False):
        _write_json(
            job_dir / "segment_debug.json",
            {
                "threshold": cfg.get("segment.threshold", 0.55),
                "total_chars": ctx.total_chars,
                "boundaries": [b.as_dict() for b in ctx.boundaries][:5000],
            },
        )

    # 5) 导出
    emit("stage", {"stage": "export", "chapters": len(chapters)})
    result = JobResult(
        job_id=job_id,
        job_dir=str(job_dir.resolve()),
        chapters=chapters,
        sources=infos,
        engine=engine.name,
        device=engine.device,
        offline=offline_mode,
        segmenter=getattr(ctx, "resolved_engine", str(cfg.get("segment.engine", ""))),
        title_engine=str(cfg.get("title.engine", "auto")),
        total_chars=sum(c.char_count for c in chapters),
        exclusions=exclusions.as_dict(),
    )
    export_ctx = ExportContext(
        job_dir=job_dir,
        chapters=chapters,
        cfg=cfg,
        result=result,
        doc_title=doc_title,
        warnings=warnings,
    )
    result.outputs = run_exporters(list(cfg.get("export.formats", ["txt"]) or ["txt"]), export_ctx)
    result.elapsed = round(time.perf_counter() - started, 3)
    manifest = write_manifest(result, cfg, job_dir, doc_title)
    result.outputs["manifest"] = str(manifest.resolve())

    emit(
        "done",
        {
            "job_id": job_id,
            "job_dir": result.job_dir,
            "chapters": len(chapters),
            "total_chars": result.total_chars,
            "elapsed": result.elapsed,
            "excluded_regions": len(exclusions.regions)
            + sum(len(v) for v in exclusions.per_image.values()),
            "warnings": warnings,
        },
    )
    return result


__all__ = [
    "IMAGE_SUFFIXES",
    "build_chapters",
    "collect_sources",
    "load_image",
    "prepare_job_dir",
    "run",
    "write_manifest",
]
