"""EasyOCR 引擎（可选；首次运行会联网下载模型）。"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..models import OcrLine
from . import OCR_ENGINES
from .base import DependencyError, OcrEngine, coerce_image, lines_from_payload


@OCR_ENGINES.register(
    "easyocr",
    aliases=("easy",),
    description="EasyOCR（首次运行需联网下载模型）",
    requires=("easyocr", "torch"),
    order=30,
    offline=False,  # 首次运行会联网下载模型
    meta={"gpu": True},
)
class EasyOcrEngine(OcrEngine):
    name = "easyocr"
    display_name = "EasyOCR"
    requires = ("easyocr", "torch")

    def __init__(self, **options):
        super().__init__(**options)
        try:
            import easyocr  # type: ignore
        except ImportError as exc:
            raise DependencyError("未安装 EasyOCR。安装命令：pip install easyocr") from exc

        langs = options.get("langs") or ["ch_sim", "en"]
        if isinstance(langs, str):
            langs = [s.strip() for s in langs.split(",") if s.strip()]
        gpu = options.get("gpu")
        kwargs: dict[str, Any] = {"lang_list": langs, "verbose": False}
        if gpu is not None:
            kwargs["gpu"] = bool(gpu)
        self._reader = easyocr.Reader(**kwargs)
        self._min_score = float(options.get("min_score", 0.0))

    def warmup(self) -> None:
        """EasyOCR 在构造时已完成模型加载/下载。"""

    def recognize(self, image: np.ndarray, page_index: int = 0, source: str | None = None) -> list[OcrLine]:
        payload = self._reader.readtext(coerce_image(image), detail=1, paragraph=False)
        return lines_from_payload(payload, page_index=page_index, min_score=self._min_score)
