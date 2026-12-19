"""命令行入口：``python -m img2chapter ...``。

子命令
    run     识别图片并分章
    probe   检查环境与 OCR 引擎
    query   查询某个任务的输出路径（默认最近一次）
    list    列出历史任务
    engines 列出可用 OCR 引擎
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .api import probe
from .config import Config, load_default_config
from .exclusions import parse_regions
from .jobs import list_jobs, open_path
from .models import DependencyError, InputError, JobCancelled
from .pipeline import run


def _coerce(value: str) -> Any:
    low = value.strip().lower()
    if low in ("true", "yes", "on", "1"):
        return True
    if low in ("false", "no", "off", "0"):
        return False
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _apply_overrides(cfg: Config, pairs: list[str]) -> list[str]:
    warnings: list[str] = []
    for pair in pairs or []:
        if "=" not in pair:
            warnings.append(f"忽略无法解析的覆盖项：{pair}")
            continue
        key, value = pair.split("=", 1)
        key = key.strip()
        if "." not in key:
            warnings.append(f"覆盖项缺少分组（如 ocr.engine=auto）：{pair}")
            continue
        cfg.set(key, _coerce(value))
    return warnings


def _progress(kind: str, payload: dict[str, Any]) -> None:
    if kind == "page":
        return
    if kind == "page_done":
        mark = "跳过" if payload.get("skipped") else f"{payload.get('lines', 0)} 行 / {payload.get('chars', 0)} 字"
        if payload.get("fixed"):
            mark += f" / 纠错 {payload['fixed']} 处"
        if payload.get("reviewed"):
            mark += f" / 审查 {payload['reviewed']} 处"
        if payload.get("suggested"):
            mark += f" / 建议 {payload['suggested']} 条"
        if payload.get("excluded"):
            mark += f" / 排除 {payload['excluded']} 行"
        timings = payload.get("timings") or {}
        if timings:
            mark += (
                f"  〔载入 {timings.get('load', 0):.2f}s / 预处理 {timings.get('preprocess', 0):.2f}s"
                f" / 识别 {timings.get('ocr', 0):.2f}s / 后处理 {timings.get('post', 0):.2f}s〕"
            )
        print(
            f"[{payload.get('index')}/{payload.get('total')}] {Path(str(payload.get('source', ''))).name}  {mark}",
            file=sys.stderr,
            flush=True,
        )
    elif kind == "stage":
        stage = payload.get("stage")
        if stage == "ocr":
            print(f"OCR 引擎：{payload.get('engine')}", file=sys.stderr, flush=True)
        elif stage == "segment":
            print(f"段落数：{payload.get('blocks')}", file=sys.stderr, flush=True)


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_default_config(args.config)
    overrides = _apply_overrides(cfg, args.set or [])
    if args.engine:
        cfg.set("ocr.engine", args.engine)
    if args.segmenter:
        cfg.set("segment.engine", args.segmenter)
    if args.title:
        cfg.set("title.engine", args.title)
    if args.out:
        cfg.set("export.dir", str(Path(args.out).expanduser()))
    if args.formats:
        cfg.set("export.formats", [f.strip() for f in args.formats.split(",") if f.strip()])
    if args.debug:
        cfg.set("segment.debug", True)
    if args.exclude:
        regions = parse_regions(args.exclude)
        if regions:
            cfg.set("exclusions.enabled", True)
            cfg.set("exclusions.regions", [region.as_dict() for region in regions])
        else:
            print("排除区域格式不对，应为 x,y,w,h（0~1），已忽略。", file=sys.stderr)

    try:
        result = run(cfg, args.paths, on_event=_progress)
    except JobCancelled:
        print("已取消。", file=sys.stderr)
        return 130
    except DependencyError as exc:
        print(f"缺少依赖：{exc}", file=sys.stderr)
        return 3
    except InputError as exc:
        print(f"输入错误：{exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("已中断。", file=sys.stderr)
        return 130

    for warning in result.warnings:
        print(f"⚠ {warning}", file=sys.stderr)
    print("")
    print(f"引擎：{result.engine}　分段：{result.segmenter}　标题：{result.title_engine}")
    print(f"章节：{len(result.chapters)}　总字数：{result.total_chars}　耗时：{result.elapsed:.1f}s")
    print(f"输出目录：{result.job_dir}")
    print("")
    for chapter in result.chapters:
        print(f"{chapter.index:02d}  {chapter.title}　（{chapter.char_count} 字）")
        print(f"    {chapter.path}")
    for warning in overrides:
        print(f"⚠ {warning}", file=sys.stderr)
    if args.open and open_path(result.job_dir):
        pass
    return 0


def cmd_probe(_args: argparse.Namespace) -> int:
    info = probe()
    print(f"img2chapter {info['version']}　Python {info['python']}")
    print(f"解释器：{info['executable']}")
    if info["missing_required"]:
        print(f"缺少必需依赖：{', '.join(info['missing_required'])}")
    else:
        print("必需依赖：齐全")
    print(f"可用 OCR 引擎：{', '.join(info['available_engines']) or '无'}")
    for engine in info["engines"]:
        mark = "可用" if engine["available"] else "未安装"
        print(f"  - {engine['name']:<10} {mark:<4} {engine['display']}")
    found = "已找到" if info.get("trocr_model_found") else "未找到"
    print(f"TrOCR 模型：{info.get('trocr_model', '')}（{found}）")
    if info.get("trocr_model_hint"):
        print(f"  {info['trocr_model_hint']}")
    if info.get("device_note"):
        print("")
        print(f"显卡提示：{info['device_note']}")
    print(f"建议安装：{info['suggested_install'] or '无需安装'}")
    return 0 if not info["missing_required"] else 3


def cmd_query(args: argparse.Namespace) -> int:
    jobs = list_jobs(root=args.root, limit=1, include_chapters=True) if not args.job_id else []
    if args.job_id:
        from .jobs import job_summary

        detail = job_summary(args.job_id, root=args.root, include_chapters=True)
        jobs = [detail] if detail else []
    if not jobs:
        print("没有找到任务。", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(jobs[0], ensure_ascii=False, indent=2))
        return 0
    job = jobs[0]
    print(f"任务：{job.get('job_id')}")
    print(f"目录：{job.get('job_dir')}")
    if job.get("doc_title"):
        print(f"文档：{job['doc_title']}")
    print(f"章节：{job.get('chapter_count')}　总字数：{job.get('total_chars')}")
    for chapter in job.get("chapters") or []:
        print(f"{chapter.get('index'):02d}  {chapter.get('title')}")
        print(f"    {chapter.get('path')}")
    for item in job.get("files") or []:
        print(f"  · {item['name']}  ({item['size']} 字节)")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    jobs = list_jobs(root=args.root, limit=args.limit)
    if args.json:
        print(json.dumps(jobs, ensure_ascii=False, indent=2))
        return 0
    if not jobs:
        print("还没有任何任务。")
        return 0
    for job in jobs:
        print(
            f"{job.get('created_at', '')[:19]}  {job.get('job_id'):<16} "
            f"{job.get('chapter_count', 0):>3} 章　{job.get('doc_title', '')}"
        )
    return 0


def cmd_engines(_args: argparse.Namespace) -> int:
    from .ocr import engine_infos

    for info in engine_infos():
        print(f"{info['name']:<10} {info['display']:<16} {info['description']}")
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    """同一张图，多引擎跑一遍，直接看谁识得准。"""
    from .compare import compare

    config = load_default_config(args.config or None)
    for item in args.set:
        key, _, value = item.partition("=")
        config.set(key.strip(), _coerce(value))

    engines = [name.strip() for name in args.engines.split(",") if name.strip()]
    try:
        report = compare(
            args.image,
            config=config,
            engines=engines or None,
            out_dir=args.out or None,
            max_side=args.max_side or None,
        )
    except (DependencyError, InputError) as exc:
        print(f"对比失败：{exc}", file=sys.stderr)
        return 2

    for run in report.runs:
        if not run.ok:
            print(f"{run.engine:<10} 失败：{run.error}", file=sys.stderr)
            continue
        print(
            f"{run.engine:<10} {run.device or 'cpu':<5} {run.lines:>3} 行 "
            f"{run.chars:>5} 字 {run.elapsed:>6.2f}s"
            + (f"  → {run.path}" if run.path else "")
        )
    if report.similarity:
        print("\n引擎一致度（越高越一致，分歧大的地方值得人工核对）：")
        for key, value in sorted(report.similarity.items(), key=lambda item: -item[1]):
            print(f"  {key:<24} {value:.3f}")
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="img2chapter",
        description="本地图片识别成文字，按内容自动分章，每章输出一个 txt。",
    )
    parser.add_argument("--version", action="version", version=f"img2chapter {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_run = sub.add_parser("run", help="识别图片并分章")
    p_run.add_argument("paths", nargs="+", help="图片文件或图片所在文件夹")
    p_run.add_argument("--engine", default="", help="OCR 引擎：auto/rapidocr/paddleocr/easyocr/tesseract/mock")
    p_run.add_argument("--segmenter", default="", help="分段策略：heuristic/topic_shift/fixed_window")
    p_run.add_argument("--title", default="", help="标题策略：auto/keyword/textrank/firstline")
    p_run.add_argument("--out", default="", help="输出根目录")
    p_run.add_argument("--formats", default="", help="额外导出格式，如 txt,json")
    p_run.add_argument("--config", default="", help="配置文件路径（yaml/json）")
    p_run.add_argument("--set", action="append", default=[], help="覆盖配置，如 --set segment.threshold=0.5")
    p_run.add_argument("--debug", action="store_true", help="输出分段落点调试文件")
    p_run.add_argument(
        "--exclude",
        action="append",
        default=[],
        metavar="X,Y,W,H",
        help="排除区域，0~1 归一化坐标，可重复；如 0,0,1,0.15 表示顶部一条不识别",
    )
    p_run.add_argument("--open", action="store_true", help="完成后打开输出目录")
    p_run.set_defaults(func=cmd_run)

    p_probe = sub.add_parser("probe", help="检查环境与 OCR 引擎")
    p_probe.set_defaults(func=cmd_probe)

    p_query = sub.add_parser("query", help="查询任务的输出路径")
    p_query.add_argument("job_id", nargs="?", default="", help="任务号，省略则为最近一次")
    p_query.add_argument("--root", default="", help="输出根目录")
    p_query.add_argument("--json", action="store_true", help="输出 JSON")
    p_query.set_defaults(func=cmd_query)

    p_list = sub.add_parser("list", help="列出历史任务")
    p_list.add_argument("--root", default="", help="输出根目录")
    p_list.add_argument("--limit", type=int, default=20)
    p_list.add_argument("--json", action="store_true")
    p_list.set_defaults(func=cmd_list)

    p_engines = sub.add_parser("engines", help="列出 OCR 引擎")
    p_engines.set_defaults(func=cmd_engines)

    p_compare = sub.add_parser("compare", help="同一张图多引擎对比（挑引擎/调参用）")
    p_compare.add_argument("image", help="单张图片路径")
    p_compare.add_argument("--engines", default="", help="逗号分隔，如 trocr,rapidocr,tesseract；省略=所有已装引擎")
    p_compare.add_argument("--out", default="", help="把每个引擎的文本写到该目录")
    p_compare.add_argument("--max-side", type=int, default=0, help="识别前缩放的最长边（默认读配置）")
    p_compare.add_argument("--config", default="", help="配置文件路径（yaml/json）")
    p_compare.add_argument("--set", action="append", default=[], help="覆盖配置，如 --set ocr.options.det_limit_side_len=1600")
    p_compare.add_argument("--json", action="store_true", help="额外输出 JSON")
    p_compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        parser.print_help()
        return 1
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
