"""img2chapter —— 本地图片文字识别与自动分章工具。

对外稳定接口（界面、CLI、脚本、二次开发都从这里进入）::

    import img2chapter as i2c

    cfg = i2c.load_config()                 # 读取 config.yaml（缺省则用内置默认值）
    result = i2c.run(cfg, ["a.jpg", "b.jpg"])
    print(result.paths())                   # 每个章节 txt 的绝对路径

扩展点：``i2c.OCR_ENGINES`` / ``i2c.SEGMENTERS`` / ``i2c.TITLE_EXTRACTORS`` /
``i2c.EXPORTERS`` 四个注册表，详见 README。
"""
from __future__ import annotations

from typing import Any

__version__ = "0.1.0"

from .config import DEFAULTS, Config, load_default_config, program_dir, resolve_output_dir
from .export import EXPORTERS, exporter_infos, run_exporters
from .jobs import list_jobs, job_summary, find_job, latest_job_dir, open_path
from .ocr import (
    OCR_ENGINES,
    available_names as available_ocr_engines,
    engine_infos as ocr_engine_infos,
    select_engine,
)
from .pipeline import run
from .segment import SEGMENTERS, segment_blocks, segmenter_infos
from .title import TITLE_EXTRACTORS, extract_title, title_infos
from . import api, jobs  # noqa: E402 - 对外暴露 api / jobs 两个命名空间

__all__ = [
    "__version__",
    "Config",
    "DEFAULTS",
    "EXPORTERS",
    "OCR_ENGINES",
    "SEGMENTERS",
    "TITLE_EXTRACTORS",
    "available_ocr_engines",
    "exporter_infos",
    "extract_title",
    "find_job",
    "job_summary",
    "latest_job_dir",
    "list_jobs",
    "load_default_config",
    "ocr_engine_infos",
    "open_path",
    "program_dir",
    "resolve_output_dir",
    "run",
    "run_exporters",
    "segment_blocks",
    "segmenter_infos",
    "select_engine",
    "title_infos",
]


def describe(config: Config | None = None) -> dict[str, Any]:
    """返回程序能力清单，方便界面显示可选项。"""
    cfg = config or load_default_config()
    return {
        "version": __version__,
        "ocr_engines": ocr_engine_infos(),
        "available_ocr_engines": available_ocr_engines(),
        "segmenters": segmenter_infos(),
        "title_extractors": title_infos(),
        "exporters": exporter_infos(),
        "output_dir": str(resolve_output_dir(cfg)),
        "config": cfg.as_dict(),
    }
