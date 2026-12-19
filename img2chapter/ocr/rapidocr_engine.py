"""RapidOCR（ONNX Runtime）引擎：离线、轻量、中文印刷体准确率高。

- 识别模型**打包在 rapidocr-onnxruntime 安装包内**，装完即可断网运行，不需要联网；
- 想用本机显卡：额外安装 ``onnxruntime-gpu``（同一条命令即可与 CPU 版共存），
  本引擎会自动尝试 ``use_cuda=True``，成功后 ``engine.device == "cuda"``；
- 显卡不可用/驱动版本不匹配时自动降级到 CPU，不会中断任务。
"""
from __future__ import annotations

import numpy as np

from ..models import OcrLine
from . import OCR_ENGINES
from .base import DependencyError, OcrEngine, coerce_image, lines_from_payload


@OCR_ENGINES.register(
    "rapidocr",
    aliases=("rapid", "onnx", "rapidocr_onnxruntime"),
    description="RapidOCR（ONNX，离线，可用本地显卡，推荐）",
    requires=("rapidocr_onnxruntime", "rapidocr"),
    order=10,
    meta={"gpu": True},
)
class RapidOcrEngine(OcrEngine):
    name = "rapidocr"
    display_name = "RapidOCR（离线 · 推荐）"

    @classmethod
    def requires(cls) -> tuple[str, ...]:
        return ("rapidocr_onnxruntime", "rapidocr")

    @classmethod
    def check(cls) -> tuple[bool, str]:
        import importlib.util

        for mod in ("rapidocr_onnxruntime", "rapidocr"):
            try:
                if importlib.util.find_spec(mod) is not None:
                    return True, ""
            except (ImportError, ValueError):
                continue
        return False, "缺少模块: rapidocr_onnxruntime（pip install rapidocr-onnxruntime）"

    def __init__(self, **options):
        super().__init__(**options)
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError:
            try:
                from rapidocr import RapidOCR  # type: ignore
            except ImportError as exc:  # pragma: no cover - 依赖缺失时
                raise DependencyError(
                    "未安装 RapidOCR。安装命令：pip install rapidocr-onnxruntime"
                ) from exc

        self._engine = self._build(RapidOCR, self._param_kwargs(options))
        self._min_score = float(options.get("min_score", 0.0))

    # ---------- 构造 ----------
    @staticmethod
    def _param_kwargs(options: dict) -> dict:
        aliases = {
            "det_model_path": "det_model_path",
            "rec_model_path": "rec_model_path",
            "cls_model_path": "cls_model_path",
            "intra_op_num_threads": "intra_op_num_threads",
            "threads": "intra_op_num_threads",
            "use_det": "use_det",
            "use_cls": "use_cls",
            "use_rec": "use_rec",
            "use_gpu": "use_gpu",
            # 影响精度的后端参数（透传给 RapidOCR，未设置的按官方默认）
            "det_limit_side_len": "det_limit_side_len",   # 检测时长边上限，默认 736；扫描件建议 1600~2000
            "det_limit_type": "det_limit_type",           # "max" / "min"
            "det_db_thresh": "det_db_thresh",             # 二值化阈值，默认 0.3
            "det_db_box_thresh": "det_db_box_thresh",     # 文本框置信度阈值，默认 0.5；漏检可降到 0.3
            "det_db_unclip_ratio": "det_db_unclip_ratio", # 文本框外扩，默认 1.6；边缘被切可加到 1.8~2.0
            "det_max_candidates": "det_max_candidates",
            "use_dilation": "use_dilation",
            "rec_batch_num": "rec_batch_num",
            "drop_score": "drop_score",                   # 低于该置信度的行丢弃，默认 0.5；可降到 0.3
            "cls_thresh": "cls_thresh",
            "cls_batch_num": "cls_batch_num",
        }
        kwargs: dict[str, object] = {}
        for src, dst in aliases.items():
            if src in options and options[src] is not None:
                kwargs.setdefault(dst, options[src])
        return kwargs

    def _build(self, RapidOCR, kwargs: dict):
        """按设备尝试构造；显卡不可用时静默降级到 CPU。"""
        last_err: Exception | None = None
        if self.device == "cuda":
            attempts = (
                {**kwargs, "use_cuda": True},                        # rapidocr 1.x
                {**kwargs, "params": {"Global.use_cuda": True}},     # rapidocr 2.x
            )
            for extra in attempts:
                try:
                    engine = RapidOCR(**extra)
                    self.device = "cuda"
                    return engine
                except Exception as exc:  # noqa: BLE001 - 后端不认参数或 CUDA 库缺失
                    last_err = exc
            self.device = "cpu"  # 自动降级
        try:
            return RapidOCR(**kwargs)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if kwargs:
                try:
                    return RapidOCR()
                except Exception as exc2:  # noqa: BLE001
                    last_err = exc2
            raise DependencyError(f"RapidOCR 初始化失败：{last_err}") from last_err

    # ---------- 识别 ----------
    def recognize(self, image: np.ndarray, page_index: int = 0, source: str | None = None) -> list[OcrLine]:
        result = self._engine(coerce_image(image))
        # v1.x 返回 (结果, 耗时)，v1.4+/2.x 返回结果对象
        if isinstance(result, tuple) and len(result) == 2 and not isinstance(result[0], str):
            payload = result[0]
        else:
            payload = result
        return lines_from_payload(payload, page_index=page_index, min_score=self._min_score)
