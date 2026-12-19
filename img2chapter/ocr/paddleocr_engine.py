"""PaddleOCR 引擎（精度最高，安装包较大，可选）。"""
from __future__ import annotations

import numpy as np

from ..models import OcrLine
from . import OCR_ENGINES
from .base import DependencyError, OcrEngine, coerce_image, lines_from_payload


@OCR_ENGINES.register(
    "paddleocr",
    aliases=("paddle",),
    description="PaddleOCR（精度好，体积大；模型需提前下载到本地）",
    requires=("paddleocr", "paddle"),
    order=20,
    offline=False,  # 首次使用会联网下载模型；离线使用需 ocr.options.model_dir
    meta={"gpu": True},
)
class PaddleOcrEngine(OcrEngine):
    name = "paddleocr"
    display_name = "PaddleOCR（精度优先）"
    requires = ("paddleocr", "paddle")

    def __init__(self, **options):
        super().__init__(**options)
        try:
            from paddleocr import PaddleOCR  # type: ignore
        except ImportError as exc:
            raise DependencyError(
                "未安装 PaddleOCR。安装命令：pip install paddlepaddle paddleocr"
            ) from exc

        lang = options.get("lang") or "ch"
        attempts = (
            {"use_angle_cls": True, "lang": lang, "show_log": False},
            {"lang": lang},
            {},
        )
        last_error: Exception | None = None
        self._ocr = None
        for kwargs in attempts:
            try:
                self._ocr = PaddleOCR(**kwargs)
                break
            except (TypeError, ValueError) as exc:  # 不同大版本参数差异
                last_error = exc
        if self._ocr is None:
            raise DependencyError(f"PaddleOCR 初始化失败: {last_error}")
        self._min_score = float(options.get("min_score", 0.0))

    def recognize(self, image: np.ndarray, page_index: int = 0, source: str | None = None) -> list[OcrLine]:
        img = coerce_image(image)
        payload = None
        for call in (
            lambda: self._ocr.ocr(img, cls=True),
            lambda: self._ocr.ocr(img),
            lambda: self._ocr.predict(img),
        ):
            try:
                payload = call()
                break
            except TypeError:
                continue
            except AttributeError:
                continue
        if payload is None:
            return []
        return lines_from_payload(payload, page_index=page_index, min_score=self._min_score)
