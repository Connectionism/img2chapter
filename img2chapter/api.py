"""给界面、命令行和外部脚本使用的薄封装层。

这里只做三件事：环境体检、跑一次任务、查输出路径。
真正的算法都在 pipeline / ocr / segment / title / export 里。
"""
from __future__ import annotations

import importlib.util
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

from . import __version__
from .config import Config, load_default_config, program_dir, resolve_output_dir
from .jobs import job_summary, list_jobs
from .models import JobResult
from .ocr import OCR_ENGINES, available_names as available_ocr_engines, engine_infos
from .ocr.base import cuda_available, onnx_providers, resolve_device
from .ocr.trocr_engine import resolve_model_dir
from .pipeline import run

_REQUIRED = {
    "numpy": "numpy",
    "PIL": "Pillow",
    "yaml": "PyYAML",
}
_OPTIONAL = {
    "jieba": "jieba",
    "cv2": "opencv-python",
    "rapidocr_onnxruntime": "rapidocr-onnxruntime",
    "onnxruntime": "onnxruntime",
    "onnxruntime_gpu": "onnxruntime-gpu",
    "paddleocr": "paddleocr",
    "easyocr": "easyocr",
    "pytesseract": "pytesseract",
}


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _gpu_hardware() -> str:
    """用 nvidia-smi 读显卡型号（不导入 torch，几百毫秒内返回）。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3,
        )
        line = (out.stdout or "").strip().splitlines()
        return line[0].strip() if line and out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def gpu_info() -> dict[str, Any]:
    """本机推理硬件情况：模型识别走 CPU 还是本地显卡。"""
    providers = onnx_providers()
    hardware = _gpu_hardware()
    return {
        "hardware": hardware,                    # 例如 "NVIDIA GeForce RTX 4060 Ti, 16380 MiB"
        "has_cuda_gpu": bool(hardware),
        "onnx_providers": providers,
        "cuda_available": cuda_available(),      # onnxruntime-gpu 已装且能初始化 CUDA
        "resolved_device": resolve_device("auto"),
    }


def probe() -> dict[str, Any]:
    """检查运行环境与各 OCR 引擎可用性，供界面显示"缺少依赖/离线可用"提示。"""
    missing = [package for module, package in _REQUIRED.items() if not _installed(module)]
    optional = {package: _installed(module) for module, package in _OPTIONAL.items()}
    gpu = gpu_info()
    engine_ok = {info["name"]: bool(info["available"]) for info in engine_infos()}
    model_dir = resolve_model_dir({})
    install: list[str] = []
    if not engine_ok.get("trocr"):
        install.append("pip install -r requirements.txt")
        if not engine_ok.get("rapidocr"):
            install.append("pip install rapidocr-onnxruntime")
    if gpu["has_cuda_gpu"] and not gpu["cuda_available"] and not engine_ok.get("trocr"):
        install.append("pip install onnxruntime-gpu")
    model_hint = ""
    if engine_ok.get("trocr") and not model_dir:
        model_hint = (
            "未找到 TrOCR 模型：把模型目录放到 models/trocr，"
            "或在 config.yaml 设置 ocr.options.model（下载命令见 README）"
        )
    device_note = ""
    if gpu["has_cuda_gpu"] and "CUDAExecutionProvider" not in gpu.get("onnx_providers", []):
        device_note = (
            "GPU 只对 torch 引擎（trocr）生效。你当前主力是 rapidocr，它走 onnxruntime；"
            "本机装的是 CPU 版 onnxruntime，所以 runtime.device: cuda 不会让它占用显卡，"
            "任务管理器里 GPU 占用 1% 是正常的。要让 rapidocr 上显卡：装 onnxruntime-gpu，"
            "版本必须与 CUDA/cuDNN 匹配——CUDA 11.8 + cuDNN 8 用 onnxruntime-gpu<=1.17.x；"
            "CUDA 12 + cuDNN 9 用 >=1.18。装完确认 "
            "onnxruntime.get_available_providers() 里出现 CUDAExecutionProvider。"
            "本项目自带 安装GPU版ONNXRuntime.bat 可一键处理。"
        )
    return {
        "version": __version__,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "platform": platform.platform(),
        "missing_required": missing,
        "optional": optional,
        "gpu": gpu,
        "ocr_kernel": "trocr",
        "trocr_model": str(model_dir or (program_dir() / "models" / "trocr")),
        "trocr_model_found": model_dir is not None,
        "trocr_model_hint": model_hint,
        "offline_ready": bool(available_ocr_engines(offline_only=True)),
        "device_note": device_note,
        "available_engines": available_ocr_engines(offline_only=True),
        "available_engines_all": available_ocr_engines(offline_only=False),
        "engines": engine_infos(),
        "engine_names": OCR_ENGINES.names(),
        "suggested_install": " && ".join(install),
    }


def run_job(
    inputs: Iterable[str | Path],
    config: Config | dict[str, Any] | None = None,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> JobResult:
    cfg = config if isinstance(config, Config) else Config.from_mapping(config or load_default_config())
    return run(cfg, inputs, on_event=on_event, cancel=cancel)


def query_outputs(
    job_id: str | Path | None = None,
    root: str | Path | None = None,
    include_chapters: bool = True,
) -> dict[str, Any] | None:
    """按任务号查询输出路径；不传 job_id 时返回最近一次任务。"""
    if job_id is None:
        jobs = list_jobs(root=root, limit=1, include_chapters=include_chapters)
        return jobs[0] if jobs else None
    return job_summary(job_id, root=root, include_chapters=include_chapters)


def load_config(path: str | Path | None = None) -> Config:
    return load_default_config(path)


__all__ = [
    "gpu_info",
    "load_config",
    "probe",
    "query_outputs",
    "resolve_output_dir",
    "run_job",
]
