"""TrOCR 引擎：transformers 的 VisionEncoderDecoderModel，纯本地、可用显卡。

TrOCR 只负责"识别"，不做行检测，所以这里先用 :mod:`img2chapter.ocr.detect`
把图片切成文本行，再逐行识别。模型必须事先放在本地（离网模式绝不联网）。

配置示例（config.yaml）::

    ocr:
      engine: trocr
      options:
        model: D:/models/trocr-base-printed   # 模型目录，缺省找 models/trocr
        detector: auto                        # auto / rapidocr / projection / none
        max_batch: 8
        fp16: true

一次性下载模型（在有网环境执行）::

    python -c "from transformers import TrOCRProcessor, VisionEncoderDecoderModel as M; \\
p='microsoft/trocr-base-printed'; d=r'D:/models/trocr-base-printed'; \\
M.from_pretrained(p).save_pretrained(d); \\
TrOCRProcessor.from_pretrained(p).save_pretrained(d)"
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..config import program_dir
from ..models import DependencyError, OcrLine
from ..registry import missing_modules
from . import OCR_ENGINES
from .base import OcrEngine, coerce_image, to_pil
from .chars import segment_chars
from .detect import crop_box, detect_lines

DEFAULT_MODEL = "microsoft/trocr-base-printed"
MODEL_SUBDIR = Path("models") / "trocr"
TRMCR_SUBDIR = Path("models") / "TRMCR"

_DOWNLOAD_HINT = (
    "TrOCR 需要先把模型放到本地（离网模式不会联网下载）：\n"
    "  方式一：把模型目录放到 {local}\n"
    "  方式二：在 config.yaml 设置 ocr.options.model: D:/models/trocr-base-printed\n"
    "  下载（只需一次，找台有网的机器）：\n"
    "    python -c \"from transformers import TrOCRProcessor, VisionEncoderDecoderModel as M;"
    " p='microsoft/trocr-base-printed'; d=r'D:/models/trocr-base-printed';"
    " M.from_pretrained(p).save_pretrained(d);"
    " TrOCRProcessor.from_pretrained(p).save_pretrained(d)\""
)


def resolve_model_dir(
    options: dict[str, Any], default_subdir: Path = MODEL_SUBDIR
) -> Path | None:
    """找到本地模型目录：显式配置优先，其次 ``models/trocr``（或引擎自己的子目录）。"""
    for key in ("model", "model_dir", "model_path"):
        raw = options.get(key)
        if raw:
            path = Path(str(raw)).expanduser()
            return path if path.is_absolute() else (program_dir() / path)
    for base in (program_dir(), Path.cwd()):
        candidate = base / default_subdir
        if candidate.is_dir():
            return candidate
    return None


@OCR_ENGINES.register(
    "trocr",
    aliases=("tr", "microsoft_trocr"),
    description="TrOCR（transformers · 本地模型 · 可用显卡）",
    requires=("transformers", "torch"),
    order=5,
    meta={"gpu": True},
)
class TrOcrEngine(OcrEngine):
    """微软 TrOCR：印刷体/手写体的单行识别器，配合行检测使用。"""

    name = "trocr"
    display_name = "TrOCR（本地模型 · 可用显卡）"
    requires = ("transformers", "torch")
    model_subdir = MODEL_SUBDIR  # 子类改这个就能指向自己的模型目录
    hint_dir = MODEL_SUBDIR  # 提示里显示的路径
    char_mode = False  # 子类置 True：先按字切图，再逐字识别

    @classmethod
    def check(cls) -> tuple[bool, str]:
        missing = missing_modules(cls.requires)
        if missing:
            return False, "缺少模块: " + ", ".join(missing) + "（pip install -r requirements.txt）"
        return True, ""

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self._torch: Any = None
        self._processor: Any = None
        self._model: Any = None
        self.model_dir = resolve_model_dir(options, self.model_subdir)
        self.detector = str(options.get("detector", "auto")).strip().lower() or "auto"
        self.max_batch = max(1, int(options.get("max_batch", 8) or 8))
        self.max_length = max(8, int(options.get("max_length", 64) or 64))
        self.num_beams = max(1, int(options.get("num_beams", 1) or 1))
        self.fp16 = bool(options.get("fp16", True))
        self.line_pad = max(0, int(options.get("line_pad", 3) or 0))
        self.fallback_whole = bool(options.get("fallback_whole", False))
        # 版面自适应：密集排版 / 稀疏小字都不靠单一检测参数硬扛
        self.retry_detection = bool(options.get("retry_detection", True))
        self.min_line_height = int(options.get("min_line_height", 0) or 0)
        self.upscale_below = int(options.get("upscale_below", 0) or 0)
        self._init_model()

    # ---------- 初始化 ----------
    def _init_model(self) -> None:
        try:
            import torch  # noqa: PLC0415 - 只在真正用到 TrOCR 时才导入
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # noqa: PLC0415
        except Exception as exc:  # noqa: BLE001 - torch 的 DLL 问题也要给可读提示
            raise DependencyError(
                f"TrOCR 依赖加载失败（torch / transformers）：{type(exc).__name__}: {exc}\n"
                "常见原因：torch 与 Python 版本不匹配，或缺少 Visual C++ 运行库。\n"
                "重新安装：pip install -r requirements.txt"
            ) from exc

        self._torch = torch
        local_only = bool(self.offline_mode)
        if self.model_dir is None:
            if local_only:
                raise DependencyError(_DOWNLOAD_HINT.format(local=str(program_dir() / self.hint_dir)))
            model_ref = DEFAULT_MODEL
        else:
            model_ref = str(self.model_dir)
            if not (self.model_dir / "config.json").is_file():
                raise DependencyError(
                    f"TrOCR 模型目录不完整（缺少 config.json）：{self.model_dir}\n"
                    + _DOWNLOAD_HINT.format(local=str(program_dir() / self.hint_dir))
                )
        try:
            self._processor = TrOCRProcessor.from_pretrained(
                model_ref, local_files_only=local_only
            )
            self._model = VisionEncoderDecoderModel.from_pretrained(
                model_ref, local_files_only=local_only
            )
        except Exception as exc:  # noqa: BLE001 - 统一转成可读错误
            raise DependencyError(
                f"TrOCR 模型加载失败（{model_ref}）：{exc}\n"
                + _DOWNLOAD_HINT.format(local=str(program_dir() / self.hint_dir))
            ) from exc
        self._model.eval()

    # ---------- 设备 ----------
    def apply_device(self, requested: str | None = None) -> None:
        """用 torch 判断显卡（而不是 onnxruntime），并把模型搬过去。"""
        torch = self._torch
        if torch is None or self._model is None:
            self.device = "cpu"
            return
        want = str(requested if requested is not None else "auto").strip().lower()
        if want == "cpu" or not torch.cuda.is_available():
            self.device = "cpu"
        else:
            self.device = "cuda"
        self._model.to(self.device)
        if self.device == "cuda" and self.fp16:
            self._model.half()
        else:
            self._model.float()

    # ---------- 识别 ----------
    def recognize(
        self, image: np.ndarray, page_index: int = 0, source: str | None = None
    ) -> list[OcrLine]:
        image = coerce_image(image)
        if image is None or getattr(image, "size", 0) == 0:
            return []
        boxes = detect_lines(image, self.detector)
        boxes = self._retry_detection(image, boxes)
        if getattr(self, "min_line_height", 0) > 0:
            min_h = int(getattr(self, "min_line_height", 0) or 0)
            kept = [box for box in boxes if (box[3] - box[1]) >= min_h]
            boxes = kept or boxes
        if not boxes and self.fallback_whole:
            height, width = image.shape[:2]
            boxes = [(0.0, 0.0, float(width), float(height))]
        if not boxes:
            return []
        texts = self._recognize_boxes(image, boxes)
        if (
            getattr(self, "fallback_whole", False)
            and len(boxes) > 1
            and all(not str(text).strip() for text in texts)
        ):
            height, width = image.shape[:2]
            texts = self._recognize_boxes(image, [(0.0, 0.0, float(width), float(height))])
            boxes = [(0.0, 0.0, float(width), float(height))]
        lines: list[OcrLine] = []
        for box, raw in zip(boxes, texts):
            text = " ".join(str(raw).split())
            if not text:
                continue
            lines.append(
                OcrLine(
                    text=text,
                    bbox=(float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    score=1.0,
                    page=page_index,
                )
            )
        return lines

    def _retry_detection(self, image: np.ndarray, boxes: list[Any]) -> list[Any]:
        """只切出 0~1 行时换一种检测策略重试，挑切得更合理的那个。

        相机照片上投影法容易把整页并成一条大带，这时 rapidocr 的检测器
        往往能救回来；反过来，扫描件上 rapidocr 偶尔漏行，投影法更稳。
        """
        if not getattr(self, "retry_detection", True) or (self.detector or "auto").lower() == "none":
            return boxes
        if len(boxes) > 1:
            return boxes
        height, width = image.shape[:2]
        if max(height, width) < 600:
            return boxes
        fallbacks = ["projection"] if (self.detector or "").lower() == "rapidocr" else ["rapidocr"]
        best = boxes
        for candidate in fallbacks:
            try:
                alt = detect_lines(image, candidate)
            except Exception:  # noqa: BLE001 - 检测器不可用时保持原结果
                continue
            if len(alt) > len(best):
                best = alt
        return best

    def _prepare_crop(self, crop: np.ndarray):
        """裁出来的行太矮时放大再识别：小字 / 远景拍摄的关键一步。"""
        if crop is None or getattr(crop, "size", 0) == 0:
            return None
        pil = to_pil(crop).convert("RGB")
        upscale = int(getattr(self, "upscale_below", 0) or 0)
        if upscale > 0 and pil.height < upscale:
            from PIL import Image as _Image  # noqa: PLC0415

            factor = min(3.0, max(2.0, upscale / max(1, pil.height)))
            pil = pil.resize(
                (max(8, int(pil.width * factor)), max(8, int(pil.height * factor))),
                _Image.BICUBIC,
            )
        return pil

    def _recognize_boxes(self, image: np.ndarray, boxes: list[Any]) -> list[str]:
        torch = self._torch
        outputs: list[str] = []
        for start in range(0, len(boxes), self.max_batch):
            batch = boxes[start : start + self.max_batch]
            covers = [crop_box(image, box, self.line_pad) for box in batch]
            crops = [self._prepare_crop(crop) for crop in covers]
            crops = [crop for crop in crops if crop is not None]
            if not crops:
                outputs.extend([""] * len(batch))
                continue
            pixel_values = self._processor(images=crops, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)
            if self.device == "cuda" and self.fp16:
                pixel_values = pixel_values.half()
            with torch.no_grad():
                ids = self._model.generate(
                    pixel_values, max_length=self.max_length, num_beams=self.num_beams
                )
            outputs.extend(str(t) for t in self._processor.batch_decode(ids, skip_special_tokens=True))
        return outputs

    # ---------- 资源 ----------
    def close(self) -> None:
        self._model = None
        self._processor = None
        torch = self._torch
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass


# ---------------------------------------------------------------------------
# TRMCR：用你自己的手写单字数据微调出来的 TrOCR
# ---------------------------------------------------------------------------
TRMCR_HINT = (
    "TRMCR 是你自己的手写模型，需要在本地先训练一个：\n"
    "  1. 用你自己的手写数据训练一个 TrOCR 微调模型（训练脚本不在本仓库）\n"
    "  2. 训练脚本会把结果存到 {local}\n"
    "  3. 回来把 config.yaml 的 ocr.engine 改成 trmcr 即可\n"
    "\n"
    "没训练好之前不要用它——base 模型没见过你的字，识别率不如 trocr。"
)


@OCR_ENGINES.register(
    "trmcr",
    aliases=("trm", "handwriting", "my_trocr"),
    description="TRMCR（自训练手写模型 · 按字识别）",
    requires=("transformers", "torch"),
    order=1,
    meta={"gpu": True},
)
class TrmcrEngine(TrOcrEngine):
    """手写体专用引擎：先按单字切图，逐字识别，再按行拼接。

    和父类的区别就两点：
    1. 模型目录换成 ``models/TRMCR``；
    2. 输入喂的是"单个字"，不是"一整行"——这才是训练数据的形态。
    """

    name = "trmcr"
    display_name = "TRMCR（自训练手写模型）"
    requires = ("transformers", "torch")
    model_subdir = TRMCR_SUBDIR
    hint_dir = TRMCR_SUBDIR
    char_mode = True

    @classmethod
    def check(cls) -> tuple[bool, str]:
        missing = missing_modules(cls.requires)
        if missing:
            return False, "缺少模块: " + ", ".join(missing) + "（pip install -r requirements.txt）"
        if resolve_model_dir({}, cls.model_subdir) is None:
            return False, f"还没训练：找不到 {cls.model_subdir.as_posix()}"
        return True, ""

    def __init__(self, **options: Any) -> None:
        options = dict(options)
        options.setdefault("max_length", 16)  # 单字最多几个 token
        options.setdefault("line_pad", 1)
        options.setdefault("upscale_below", 0)
        super().__init__(**options)
        self.char_mode = bool(options.get("char_mode", True))
        self.char_join = str(options.get("char_join", ""))
        self.min_char_side = max(2, int(options.get("min_char_side", 6) or 6))
        self.char_deskew = bool(options.get("char_deskew", True))
        self.char_remove_rules = bool(options.get("char_remove_rules", True))

    def _init_model(self) -> None:
        try:
            super()._init_model()
        except DependencyError as exc:
            if self.model_dir is None:
                raise DependencyError(TRMCR_HINT.format(local=str(program_dir() / TRMCR_SUBDIR))) from exc
            raise

    # ---------- 识别 ----------
    def recognize(
        self, image: np.ndarray, page_index: int = 0, source: str | None = None
    ) -> list[OcrLine]:
        if not self.char_mode:
            return super().recognize(image, page_index, source)
        image = coerce_image(image)
        if image is None or getattr(image, "size", 0) == 0:
            return []
        try:
            segmentation = segment_chars(
                image,
                deskew=self.char_deskew,
                remove_rules=self.char_remove_rules,
            )
        except Exception:  # noqa: BLE001 - 切图失败就退回整行模式，别让整页失败
            return super().recognize(image, page_index, source)
        chars = [
            box
            for box in segmentation.boxes
            if box.width >= self.min_char_side and box.height >= self.min_char_side
        ]
        if not chars:
            return super().recognize(image, page_index, source) if self.fallback_whole else []
        texts = self._recognize_boxes(image, [box.box for box in chars])
        per_line: dict[int, list[tuple[float, tuple[float, float, float, float], str]]] = {}
        for char, raw in zip(chars, texts):
            clean = str(raw or "").strip()
            if not clean:
                continue
            per_line.setdefault(char.line, []).append((char.box[0], char.box, clean))
        lines: list[OcrLine] = []
        for line_index in sorted(per_line):
            items = sorted(per_line[line_index], key=lambda item: item[0])
            text = self.char_join.join(item[2] for item in items)
            if not text.strip():
                continue
            x0 = min(item[1][0] for item in items)
            y0 = min(item[1][1] for item in items)
            x1 = max(item[1][2] for item in items)
            y1 = max(item[1][3] for item in items)
            lines.append(
                OcrLine(
                    text=text,
                    bbox=(float(x0), float(y0), float(x1), float(y1)),
                    score=1.0,
                    page=page_index,
                )
            )
        lines.sort(key=lambda line: (line.bbox[1], line.bbox[0]))
        return lines
