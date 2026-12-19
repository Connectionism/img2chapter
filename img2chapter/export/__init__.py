"""导出器注册表。

新增导出格式：在 ``export/`` 下新建模块，继承 :class:`Exporter`，
用 ``@EXPORTERS.register("名字")`` 装饰，并在下面 import 一行。
"""
from __future__ import annotations

from typing import Any

from ..registry import Registry
from .base import ExportContext, Exporter

EXPORTERS: Registry[Exporter] = Registry("导出器")

from . import txt_exporter  # noqa: E402,F401


def exporter_infos() -> list[dict[str, Any]]:
    return [
        {
            "name": entry.name,
            "display": getattr(entry.cls, "display_name", entry.name),
            "description": entry.description,
        }
        for entry in EXPORTERS.available()
    ]


def run_exporters(names: list[str], ctx: ExportContext) -> dict[str, str]:
    """按顺序执行导出器；txt 必须成功，其他格式失败只记警告。"""
    ordered: list[str] = []
    for name in names or []:
        if name not in ordered:
            ordered.append(name)
    if "txt" not in ordered:
        ordered.insert(0, "txt")

    outputs: dict[str, str] = {}
    for name in ordered:
        if not EXPORTERS.has(name):
            ctx.warnings.append(f"未知导出格式 {name}，已跳过")
            continue
        try:
            outputs.update(EXPORTERS.create(name).export(ctx))
        except Exception as exc:  # noqa: BLE001
            if name == "txt":
                raise
            ctx.warnings.append(f"导出格式 {name} 失败：{exc}")
    return outputs


__all__ = ["EXPORTERS", "ExportContext", "Exporter", "exporter_infos", "run_exporters"]
