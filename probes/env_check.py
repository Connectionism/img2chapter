"""依赖体检：逐个检查本程序需要的模块是否可用，并列出缺什么。"""
import importlib.util
import sys
from pathlib import Path

REQUIRED = [
    ("PIL", "Pillow", "读图/旋转/纠偏"),
    ("numpy", "numpy", "全部图像处理"),
    ("jieba", "jieba", "关键词提取（标题）"),
    ("yaml", "PyYAML", "读取 config.yaml"),
    ("torch", "torch", "TrOCR 推理 / 显卡"),
    ("transformers", "transformers", "TrOCR 模型加载"),
]

OPTIONAL = [
    ("cv2", "opencv-python", "中值去噪加速（可选）"),
    ("rapidocr_onnxruntime", "rapidocr-onnxruntime", "复杂版面行检测 / 轻量替代引擎（可选）"),
    ("onnxruntime", "onnxruntime", "rapidocr 的 CPU 后端（可选）"),
    ("pytesseract", "pytesseract", "备用 OCR 引擎（可选）"),
    ("paddleocr", "paddleocr", "备用 OCR 引擎（可选，首次要联网下模型）"),
    ("easyocr", "easyocr", "备用 OCR 引擎（可选，首次要联网下模型）"),
]


def spec_ok(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:  # noqa: BLE001 - 某些包的 find_spec 会抛异常
        return False


def version(dist: str) -> str:
    import importlib.metadata as md

    try:
        return md.version(dist)
    except Exception:  # noqa: BLE001
        return "-"


def main() -> int:
    print(f"python: {sys.version.split()[0]}  ({sys.executable})")
    print("\n[必需]")
    missing_required = []
    for mod, dist, why in REQUIRED:
        ok = spec_ok(mod)
        print(f"  {'OK ' if ok else '缺 '} {mod:22s} {version(dist):15s} {why}")
        if not ok:
            missing_required.append(dist)
    print("\n[可选]")
    for mod, dist, why in OPTIONAL:
        ok = spec_ok(mod)
        print(f"  {'OK ' if ok else '缺 '} {mod:22s} {version(dist):15s} {why}")

    import tkinter  # noqa: F401 - UI 需要

    print("\n[Tk 界面] OK（tkinter 可用）")

    root = Path(__file__).resolve().parent.parent
    model = root / "models" / "trocr"
    print("\n[模型]")
    print(f"  TrOCR 模型目录：{model}")
    print(f"  {'已就位' if (model / 'config.json').exists() else '未放模型（需一次性下载后拷贝过来）'}")

    print("\n结论：")
    if missing_required:
        print("  必需依赖缺失：" + "、".join(missing_required))
        return 1
    print("  必需依赖齐全。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
