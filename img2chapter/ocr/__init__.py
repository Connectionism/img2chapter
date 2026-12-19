"""OCR 引擎注册表 + 自动选择。

默认离网运行：:func:`select_engine` 只会挑"装好依赖 + 模型在本地即可断网使用"的引擎
（trocr / rapidocr / tesseract / mock）；需要联网下载模型的引擎（paddleocr / easyocr）
必须显式指定，或先关闭配置项 ``runtime.offline``。

新增引擎三步：
1. 在本目录新建 ``xxx_engine.py``，继承 :class:`OcrEngine`；
2. 用 ``@OCR_ENGINES.register("xxx", requires=("模块名",))`` 装饰；
3. 在下面的 import 列表里加一行。
引擎就会自动出现在界面下拉框、CLI ``--engine`` 和 ``probe`` 自检里。
"""
from __future__ import annotations

from typing import Any, Iterator

from ..registry import Entry, Registry
from .base import DependencyError, OcrEngine, cuda_available, lines_from_payload, resolve_device

OCR_ENGINES: Registry[OcrEngine] = Registry("OCR 引擎")

# 自动模式下的尝试顺序：越靠前越优先（自训练手写模型 > TrOCR > 轻量离线 > 联网引擎）
AUTO_ORDER: tuple[str, ...] = ("rapidocr", "trocr", "tesseract", "paddleocr", "easyocr")

# 触发注册副作用（顺序即下拉框顺序）
from . import mock_engine, rapidocr_engine  # noqa: E402,F401
from . import trocr_engine, tesseract_engine  # noqa: E402,F401
from . import paddleocr_engine, easyocr_engine  # noqa: E402,F401

MISSING_HINT = (
    "未检测到可运行的 OCR 引擎。默认推荐 TrOCR（本地模型、可用显卡、完全离线）：\n"
    "    pip install -r requirements.txt      （会装 torch + transformers）\n"
    "    再把 TrOCR 模型放到 models/trocr，或在 config.yaml 设置 ocr.options.model\n"
    "    模型下载命令见 README「TrOCR 本地模型」一节\n"
    "\n"
    "轻量替代（模型随安装包，装完即断网可用）：\n"
    "    pip install rapidocr-onnxruntime\n"
    "\n"
    "先用演示引擎跑通流程：--engine mock\n"
    "环境自检：python run_cli.py probe"
)


def engine_infos(offline_only: bool = False) -> list[dict[str, Any]]:
    """供界面/CLI 展示的引擎清单（含可用性与离网属性）。"""
    infos: list[dict[str, Any]] = []
    for entry in OCR_ENGINES.available():
        ok, reason = entry.cls.check()
        infos.append(
            {
                "name": entry.name,
                "display": getattr(entry.cls, "display_name", entry.name),
                "description": entry.description,
                "available": ok,
                "reason": reason,
                "requires": list(entry.requires),
                "offline": bool(entry.offline),
                "gpu": bool(entry.meta.get("gpu", True)),
                "selectable": bool(ok and (entry.offline or not offline_only)),
            }
        )
    return infos


def available_names(offline_only: bool = False) -> list[str]:
    return [info["name"] for info in engine_infos(offline_only) if info["selectable"]]


def auto_name(preferred: tuple[str, ...] = AUTO_ORDER, offline: bool = True) -> str | None:
    for name in preferred:
        if not OCR_ENGINES.has(name):
            continue
        entry = OCR_ENGINES.entry(name)
        if offline and not entry.offline:
            continue
        if entry.cls.check()[0]:
            return name
    for name in available_names(offline_only=offline):
        if name != "mock":
            return name
    return None


def _offline_error(entry: Entry[OcrEngine]) -> DependencyError:
    return DependencyError(
        f"引擎 {entry.name}（{entry.description}）需要联网下载模型，当前是离网模式。\n"
        "二选一：\n"
        "  1) 改用离线引擎：--engine trocr（模型放本地）或 --engine rapidocr\n"
        "  2) 确实要用它：先把模型下载到本地，把 ocr.options.model_dir 指向模型目录，\n"
        "     并把 runtime.offline 设为 false"
    )


def _auto_candidates(offline: bool = True, include_mock: bool = False) -> Iterator[str]:
    """auto 模式的候选顺序：AUTO_ORDER 优先，再补注册表里剩下的引擎。"""
    ordered = list(AUTO_ORDER) + [name for name in OCR_ENGINES.names() if name not in AUTO_ORDER]
    seen: set[str] = set()
    for name in ordered:
        if name in seen or not OCR_ENGINES.has(name):
            continue
        seen.add(name)
        if name == "mock" and not include_mock:
            continue
        if offline and not OCR_ENGINES.entry(name).offline:
            continue
        yield name


def _build_engine(name: str, options: dict[str, Any], offline: bool) -> OcrEngine:
    """构造引擎：先查离网许可与依赖，再实例化并设定设备。"""
    entry = OCR_ENGINES.entry(name)
    if offline and not entry.offline:
        raise _offline_error(entry)
    ok, reason = entry.cls.check()
    if not ok:
        message = f"OCR 引擎 {entry.name} 不可用（{reason}）。"
        if reason.startswith("缺少模块"):
            message += f"\n安装命令示例: pip install {' '.join(entry.requires) or entry.name}"
        raise DependencyError(message)
    engine = entry.cls(**options)
    engine.offline_mode = bool(offline)
    engine.apply_device(options.get("device"))
    engine.warmup()
    return engine


def select_engine(
    name: str | None = "auto",
    options: dict[str, Any] | None = None,
    allow_mock_fallback: bool = False,
    offline: bool = True,
    device: str | None = None,
) -> OcrEngine:
    """按名称创建引擎；auto 时按顺序尝试，构造失败（如模型缺失）自动换下一个。

    offline=True（默认）：只选离线可用的引擎，且不触发任何联网下载。
    device 为 cpu/cuda/auto；torch 引擎走 ``torch.cuda.is_available()``。
    """
    options = dict(options or {})
    if device is not None:
        options.setdefault("device", device)
    options.setdefault("offline", bool(offline))
    requested = (name or "auto").strip().lower()

    if requested in ("auto", ""):
        last_error: Exception | None = None
        for candidate in _auto_candidates(offline=offline, include_mock=allow_mock_fallback):
            try:
                return _build_engine(candidate, options, offline)
            except DependencyError as exc:
                last_error = exc
                continue
        if allow_mock_fallback and OCR_ENGINES.has("mock"):
            return _build_engine("mock", options, offline)
        message = MISSING_HINT
        if last_error is not None:
            message = f"{message}\n\n最后一次尝试失败的原因：{last_error}"
        raise DependencyError(message)

    if not OCR_ENGINES.has(requested):
        raise DependencyError(f"未知 OCR 引擎: {requested}；可选 {OCR_ENGINES.names()}")
    return _build_engine(requested, options, offline)
