"""多引擎对比：同一张图分别用不同引擎识别，输出各自文本与互相相似度。

用途：**用样品挑引擎**。同一批扫描件，哪个引擎识得对、花多少时间，一眼能看出来，
不用反复改配置重跑整条流水线。

    python run_cli.py compare "D:\\样品.jpg" --engines trocr,rapidocr,tesseract

输出：
    * 每个引擎一行汇总（行数 / 字数 / 耗时 / 设备）
    * 两两相似度（0~1，越高说明两个引擎越一致；一致≠正确，但分歧大的地方值得人看）
    * ``--out`` 指定目录时，每个引擎写一份 ``<引擎>.txt``，可直接对照
"""

from __future__ import annotations

import difflib
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .models import DependencyError
from .ocr import available_names, select_engine


@dataclass
class EngineRun:
    """单个引擎跑一张图的结果。"""

    engine: str
    ok: bool
    device: str = ""
    lines: int = 0
    chars: int = 0
    elapsed: float = 0.0
    text: str = ""
    error: str = ""
    path: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "engine": self.engine,
            "ok": self.ok,
            "device": self.device,
            "lines": self.lines,
            "chars": self.chars,
            "elapsed": round(self.elapsed, 2),
            "error": self.error,
            "path": self.path,
        }


@dataclass
class CompareReport:
    """一张图的对比结果。"""

    image: str
    runs: list[EngineRun] = field(default_factory=list)
    similarity: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "image": self.image,
            "runs": [run.as_dict() for run in self.runs],
            "similarity": {k: round(v, 4) for k, v in self.similarity.items()},
        }


def _normalize(text: str) -> str:
    return "".join(text.split())


def _similarity(left: str, right: str) -> float:
    """两段文本的相似度（0~1），按字符序列比较。"""
    a, b = _normalize(left), _normalize(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def default_engines() -> list[str]:
    """默认对比"已经装好、能离线跑"的引擎（不含 mock）。"""
    return [name for name in available_names(offline_only=True) if name != "mock"]


def compare(
    image_path: str | Path,
    config: Config | dict[str, Any] | None = None,
    engines: list[str] | None = None,
    out_dir: str | Path | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    max_side: int | None = None,
) -> CompareReport:
    """对同一张图依次跑多个引擎，返回对比报告。"""
    from .pipeline import load_image  # 延迟导入，避免循环依赖

    cfg = config if isinstance(config, Config) else Config(config or {})
    source = Path(image_path).expanduser()
    report = CompareReport(image=str(source))

    names = [name for name in (engines or default_engines()) if name]
    if not names:
        raise DependencyError("没有可对比的引擎：先安装 rapidocr 或 tesseract，再重试")

    side = int(max_side or cfg.get("input.max_side", 2400))
    image = load_image(source, side)
    save_dir = Path(out_dir).expanduser() if out_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        run = EngineRun(engine=name, ok=False)
        started = time.monotonic()
        try:
            engine = select_engine(
                name,
                cfg.section("ocr.options"),
                offline=bool(cfg.get("runtime.offline", True)),
                device=cfg.get("runtime.device"),
            )
            try:
                lines = engine.recognize(image, page_index=0, source=str(source))
                run.device = getattr(engine, "device", "")
            finally:
                try:
                    engine.close()
                except Exception:  # noqa: BLE001 - 关闭失败不影响结果
                    pass
            run.ok = True
            run.lines = len(lines)
            run.text = "\n".join(line.text for line in lines if line.text)
            run.chars = len(run.text)
        except (DependencyError, RuntimeError, ValueError, OSError) as exc:
            run.error = str(exc)
        except Exception as exc:  # noqa: BLE001 - 单个引擎失败不能拖垮整个对比
            run.error = f"{type(exc).__name__}: {exc}"
        run.elapsed = time.monotonic() - started

        if save_dir is not None and run.ok:
            target = save_dir / f"{name}.txt"
            target.write_text(run.text + "\n", encoding="utf-8-sig")
            run.path = str(target)

        report.runs.append(run)
        if on_event is not None:
            on_event("engine_done", run.as_dict())

    ok_runs = [run for run in report.runs if run.ok]
    for i, left in enumerate(ok_runs):
        for right in ok_runs[i + 1 :]:
            key = f"{left.engine}~{right.engine}"
            report.similarity[key] = _similarity(left.text, right.text)
    return report


__all__ = ["CompareReport", "EngineRun", "compare", "default_engines"]
