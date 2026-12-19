"""逐级拆开看：一张图片到底卡在哪一步。

用法：
    python probes\\diagnose_image.py "D:\\照片\\_DSC2395.JPG"
    python probes\\diagnose_image.py 照片.jpg --save-dir D:\\crops --engine trocr
    python probes\\diagnose_image.py 照片.jpg --no-engine     # 只看检测，不加载模型

输出：
    1. 图片尺寸 / 方向检测得分 / 纠偏角 / 去黑团数
    2. 各检测模式（auto / projection / rapidocr / none）切出多少框、框多高
    3. 用真实引擎识别前几行，打印文本预览（--no-engine 跳过）
    4. --save-dir 时把每个框裁出来存成 PNG，人眼直接对照

判断要点：
    * 框数 = 1 且框很高  → 行检测塌了：换 --set ocr.options.detector=rapidocr，
      或 --set preprocess.enabled=false 排除预处理误伤。
    * 框高普遍 < 15px   → 分辨率不够：把 input.max_side 调到 3000~3600 重拍/重扫。
    * 框数正常但文本是乱码/单字 → 模型问题：确认 models/trocr 完整，或换 trocr-large-printed。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from img2chapter.config import Config, load_default_config  # noqa: E402
from img2chapter.ocr import detect  # noqa: E402
from img2chapter.pipeline import load_image  # noqa: E402
from img2chapter.preprocess import prepare as preprocess_image  # noqa: E402


def _boxes_summary(boxes: list[tuple[float, float, float, float]]) -> str:
    if not boxes:
        return "0 个"
    heights = [box[3] - box[1] for box in boxes]
    widths = [box[2] - box[0] for box in boxes]
    return (
        f"{len(boxes)} 个；高 中位 {np.median(heights):.0f}px "
        f"({min(heights):.0f}~{max(heights):.0f})，宽 中位 {np.median(widths):.0f}px"
    )


def _save_crops(image: np.ndarray, boxes, directory: Path) -> None:
    from PIL import Image  # noqa: PLC0415

    directory.mkdir(parents=True, exist_ok=True)
    height, width = image.shape[:2]
    for index, (x0, y0, x1, y1) in enumerate(boxes, start=1):
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(width, int(x1)), min(height, int(y1))
        if x1 <= x0 or y1 <= y0:
            continue
        crop = image[y0:y1, x0:x1][:, :, ::-1]
        Image.fromarray(crop).save(directory / f"box_{index:03d}.png")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="逐级诊断一张图片的识别链路")
    parser.add_argument("image", help="图片路径")
    parser.add_argument("--config", default=None, help="配置文件（默认自动找 config.yaml）")
    parser.add_argument("--engine", default="trocr", help="用哪个引擎做文本预览")
    parser.add_argument("--no-engine", action="store_true", help="只诊断检测层，不加载模型")
    parser.add_argument("--max-preview", type=int, default=5, help="预览前几行文本")
    parser.add_argument("--save-dir", default=None, help="把每个框裁成 PNG 存到这里")
    args = parser.parse_args(argv)

    config = load_default_config(args.config)
    path = Path(args.image)
    if not path.is_file():
        print(f"[X] 找不到图片：{path}")
        return 2

    image = load_image(path, int(config.get("input.max_side", 2400)))
    print(f"图片：{path.name}  载入后 {image.shape[1]}x{image.shape[0]}")
    print(f"行高估计：{detect.estimate_line_height(image):.0f}px"
          f"（< {config.get('input.min_line_height', 18)} 会自动升分辨率）")

    angle, scores = detect.detect_orientation(image)
    detail = "，".join(f"{deg}°:{score:.2f}" for deg, score in sorted(scores.items()))
    print(f"方向检测：纠正 {angle}°（得分 {detail}）")
    gray = detect.to_gray(image)
    print(f"纠偏角估计：{detect.estimate_skew(detect.ink_mask(gray)):+.2f}°")

    prepared, info = preprocess_image(image, config.section("preprocess"))
    print(
        f"预处理：旋转 {info.rotation}°，纠偏 {info.skew:+.2f}°，"
        f"去黑团 {info.blobs} 处，去噪 {info.denoise}，对比度 {info.contrast}"
    )

    boxes_by_mode: dict[str, list] = {}
    for mode in ("auto", "projection", "rapidocr", "none"):
        try:
            boxes = detect.detect_lines(prepared, mode)
        except Exception as exc:  # noqa: BLE001 - 诊断脚本要容错
            print(f"  [{mode:10s}] 检测失败：{exc}")
            continue
        boxes_by_mode[mode] = boxes
        print(f"  [{mode:10s}] {_boxes_summary(boxes)}")

    if args.save_dir:
        target = Path(args.save_dir)
        for mode, boxes in boxes_by_mode.items():
            if boxes:
                _save_crops(prepared, boxes, target / mode)
        print(f"裁剪图已保存：{target}")

    if args.no_engine:
        return 0

    boxes = boxes_by_mode.get("auto") or []
    if not boxes:
        print("[X] 没有检测到任何文字行：换 detector=rapidocr，或关掉预处理再试")
        return 1

    from img2chapter.ocr import select_engine  # noqa: PLC0415

    try:
        engine = select_engine(args.engine, {"device": config.get("runtime.device", "auto")},
                               allow_mock_fallback=False,
                               offline=bool(config.get("runtime.offline", True)))
    except Exception as exc:  # noqa: BLE001 - 诊断脚本要容错
        print(f"[X] 引擎 {args.engine} 不可用：{exc}")
        return 1

    try:
        lines = engine.recognize(prepared, page_index=0, source=str(path))
    finally:
        engine.close()

    print(f"识别：{len(lines)} 行，共 {sum(len(line.text) for line in lines)} 字")
    for line in lines[: max(1, args.max_preview)]:
        text = line.text if len(line.text) <= 60 else line.text[:57] + "..."
        print(f"  · {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
