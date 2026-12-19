"""单张图片的分阶段耗时基准：看清"慢"到底慢在哪。

    python probes/bench.py "D:\\样品.jpg" --engine rapidocr --repeat 2

输出每一步的耗时（秒）与占比：
    读图 → 预处理 → 行检测 → 识别 → 纠错 → 审查
其中"行检测 / 识别"由引擎内部完成，这里用 detect_lines + recognize 分别计时。

注意：首次运行会包含模型加载时间（通常 1~5 秒），用 --repeat 2 看第二次更准。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from img2chapter.config import Config, load_default_config  # noqa: E402
from img2chapter.ocr import select_engine  # noqa: E402
from img2chapter.pipeline import load_image  # noqa: E402
from img2chapter.postprocess import correct_lines, select_corrector  # noqa: E402
from img2chapter.review import TextReviewer  # noqa: E402


def _row(name: str, seconds: float, total: float) -> str:
    share = (seconds / total * 100.0) if total > 0 else 0.0
    bar = "#" * max(0, min(40, round(share / 2.5)))
    return f"{name:<8} {seconds:>8.3f}s  {share:>5.1f}%  {bar}"


def bench(path: Path, cfg: Config, engine_name: str, repeat: int) -> int:
    from img2chapter.ocr.detect import detect_lines
    from img2chapter.preprocess import prepare as preprocess_image

    source = Path(path).expanduser()
    if not source.is_file():
        print(f"找不到图片：{source}", file=sys.stderr)
        return 2

    max_side = int(cfg.get("input.max_side", 2400))
    print(f"图片：{source}")
    print(f"引擎：{engine_name}　最长边：{max_side}px　重复：{repeat} 次（首次含模型加载）")

    engine = select_engine(
        engine_name,
        dict(cfg.get("ocr.options") or {}),
        offline=bool(cfg.get("runtime.offline", True)),
        device=str(cfg.get("runtime.device", "auto")),
    )
    device = getattr(engine, "device", "cpu")
    print(f"实际设备：{device}\n")

    corrector = select_corrector(str(cfg.get("postprocess.engine", "context")), cfg.section("postprocess"))
    reviewer = TextReviewer(cfg.section("review"), cfg.section("postprocess"))

    for attempt in range(1, repeat + 1):
        timings: dict[str, float] = {}

        started = time.perf_counter()
        image = load_image(source, max_side)
        timings["读图"] = time.perf_counter() - started

        started = time.perf_counter()
        image, prep = preprocess_image(image, cfg.section("preprocess"))
        timings["预处理"] = time.perf_counter() - started

        detector = str(cfg.get("ocr.options.detector", "auto"))
        started = time.perf_counter()
        boxes = detect_lines(image, detector)
        timings["行检测"] = time.perf_counter() - started

        started = time.perf_counter()
        lines = engine.recognize(image, page_index=0, source=str(source))
        timings["识别"] = time.perf_counter() - started

        started = time.perf_counter()
        fixed, corrections = correct_lines([line.text for line in lines], corrector)
        timings["纠错"] = time.perf_counter() - started

        started = time.perf_counter()
        reviewed, issues = reviewer.review_lines([line.text for line in lines])
        timings["审查"] = time.perf_counter() - started

        total = sum(timings.values())
        print(f"—— 第 {attempt} 次：{total:.3f}s　{len(lines)} 行 / {sum(map(len, fixed))} 字")
        for name, seconds in timings.items():
            print("  " + _row(name, seconds, total))
        print(
            f"  检测框：{len(boxes)}　纠错：{len(corrections)} 处　"
            f"审查：{sum(1 for i in issues if i.applied)} 处（建议 {sum(1 for i in issues if not i.applied)} 条）"
        )
        if prep.touched():
            print(f"  预处理：转正 {prep.rotation}° 纠偏 {prep.skew:.2f}° 黑团 {prep.blobs}px")
        print()

    if device == "cpu":
        print("提示：当前跑在 CPU 上。rapidocr/paddle/easyocr 走 onnxruntime，")
        print("      只有装 onnxruntime-gpu 才会用显卡；torch 引擎（trocr）才直接吃 CUDA。")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="单张图片分阶段耗时基准")
    parser.add_argument("image", help="图片路径")
    parser.add_argument("--engine", default="", help="引擎名，默认读 config.yaml 的 ocr.engine")
    parser.add_argument("--repeat", type=int, default=2, help="重复次数（默认 2，第二次不含模型加载）")
    parser.add_argument("--config", default="", help="配置文件路径")
    args = parser.parse_args(argv)

    cfg = load_default_config(args.config or None)
    engine_name = args.engine or str(cfg.get("ocr.engine", "auto"))
    return bench(Path(args.image), cfg, engine_name, max(1, args.repeat))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
