"""Tesseract 引擎：需要先安装 Tesseract-OCR 程序与 chi_sim 语言包。"""
from __future__ import annotations

import numpy as np

from ..models import OcrLine
from ..textutil import smart_join
from . import OCR_ENGINES
from .base import DependencyError, OcrEngine, coerce_image, to_pil


@OCR_ENGINES.register(
    "tesseract",
    aliases=("tess",),
    description="Tesseract（纯本地，需另装 Tesseract-OCR 程序）",
    requires=("pytesseract",),
    order=40,
    meta={"gpu": False},
)
class TesseractEngine(OcrEngine):
    name = "tesseract"
    display_name = "Tesseract（系统程序）"
    requires = ("pytesseract",)

    def __init__(self, **options):
        super().__init__(**options)
        try:
            import pytesseract  # type: ignore
        except ImportError as exc:
            raise DependencyError(
                "未安装 pytesseract。安装命令：pip install pytesseract，并安装 Tesseract-OCR 程序"
            ) from exc
        self._pt = pytesseract
        cmd = options.get("tesseract_cmd") or options.get("cmd")
        if cmd:
            pytesseract.pytesseract.tesseract_cmd = str(cmd)
        self._lang = options.get("lang") or "chi_sim+eng"
        self._config = options.get("tess_config") or "--psm 3"
        self._min_score = float(options.get("min_score", 0.0))

    def recognize(self, image: np.ndarray, page_index: int = 0, source: str | None = None) -> list[OcrLine]:
        from pytesseract import Output  # type: ignore

        pil = to_pil(coerce_image(image))
        try:
            data = self._pt.image_to_data(
                pil, lang=self._lang, config=self._config, output_type=Output.DICT
            )
        except self._pt.TesseractNotFoundError as exc:
            raise DependencyError(
                "找不到 tesseract 可执行程序，请安装 Tesseract-OCR 并在 ocr.options.tesseract_cmd 指定路径"
            ) from exc
        except self._pt.TesseractError as exc:
            raise DependencyError(f"Tesseract 执行失败（可能缺少 chi_sim 语言包）: {exc}") from exc

        groups: dict[tuple[int, int, int], dict] = {}
        count = len(data.get("text", []))
        for i in range(count):
            text = (data["text"][i] or "").strip()
            if not text:
                continue
            try:
                conf = float(data["conf"][i])
            except (TypeError, ValueError):
                conf = -1.0
            if conf < 0:
                continue
            key = (int(data["block_num"][i]), int(data["par_num"][i]), int(data["line_num"][i]))
            left, top = float(data["left"][i]), float(data["top"][i])
            width, height = float(data["width"][i]), float(data["height"][i])
            group = groups.setdefault(
                key,
                {"text": "", "x0": left, "y0": top, "x1": left + width, "y1": top + height, "scores": []},
            )
            group["text"] = smart_join(group["text"], text) if group["text"] else text
            group["x0"] = min(group["x0"], left)
            group["y0"] = min(group["y0"], top)
            group["x1"] = max(group["x1"], left + width)
            group["y1"] = max(group["y1"], top + height)
            group["scores"].append(conf / 100.0)

        lines: list[OcrLine] = []
        for key in sorted(groups):
            group = groups[key]
            score = sum(group["scores"]) / max(1, len(group["scores"]))
            if score < self._min_score:
                continue
            lines.append(
                OcrLine(
                    text=group["text"].strip(),
                    bbox=(group["x0"], group["y0"], group["x1"], group["y1"]),
                    score=round(score, 4),
                    page=page_index,
                )
            )
        return lines
