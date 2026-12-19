"""配置：默认值 + YAML/JSON 文件 + 命令行/界面覆盖，全部可热改。"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable

DEFAULTS: dict[str, Any] = {
    "runtime": {
        "offline": True,         # 只允许本地推理：不联网、不自动下载模型
        "device": "auto",        # auto / cpu / cuda（自动挑本机显卡）
    },
    "input": {
        "recursive": True,       # 目录输入是否递归
        "dedupe": True,          # 跳过内容完全相同的图片
        "max_side": 2400,        # 超过该像素边长先等比缩小，提速
        "auto_upscale": True,    # 行高太小（字太密/图太大）时自动加一档分辨率
        "min_line_height": 18,   # 行高低于该像素数就自动升分辨率
        "max_side_cap": 3600,    # 自动升分辨率的封顶
    },
    # 预处理：拍歪、倒置、黑团、噪点、低对比度都在这里处理
    "preprocess": {
        "enabled": True,
        "auto_orient": True,              # 自动转正 90/180/270°
        "orient_min_confidence": 1.04,    # 方向优势不足则保持不动
        "deskew": True,                   # 轻微倾斜自动摆正
        "max_skew": 12.0,                 # 只纠正 ±12° 以内
        "min_skew": 0.6,                  # 小于该角度不处理
        "suppress_blobs": True,           # 大面积黑团/墨渍涂白
        "blob_density": 0.85,             # 局部墨迹密度阈值
        "denoise": True,                  # 3×3 中值去噪
        "contrast": True,                 # 灰度百分位拉伸
    },
    "ocr": {
        "engine": "auto",        # auto = 按优先级挑第一个可用引擎
        "min_score": 0.55,       # 低于该置信度的行丢弃
        "options": {},           # 直接透传给引擎构造函数
        # 真没有可用引擎时是否悄悄退回演示引擎。默认关闭：
        # 宁可报"缺依赖"，也不要拿示例文本冒充识别结果。
        "allow_mock_fallback": False,
    },
    # 后处理：用词典 + 上下文修正形近误识（瓣证法 → 辩证法）
    "postprocess": {
        "enabled": True,
        "engine": "context",     # context（整页分词+语境）/ lexicon（单字形近）/ off
        "min_freq": 80,          # 候选词的最低词频
        "min_ratio": 8.0,        # 候选词频至少是原词的多少倍才改
        "max_window": 4,         # 最长看几个字（词窗口）
        "min_gain": 0.5,         # context：语境分增益低于此值不改（越大越保守）
        "bigram_weight": 0.6,    # context：前后词共现的权重
        "max_changes": 60,       # context：每页最多改多少处
        "lexicon": [],           # 自定义词表（专业术语优先，不会被改坏）
        "lexicon_file": "",      # 每行一个词的文本文件
        # jieba 用户词典：格式「词语 词频 [词性]」，相对路径按程序根目录解析。
        # 会真正进入 jieba 词频表，影响分词、纠错、审查、标题关键词。
        "userdicts": ["userdict/handwriting.txt"],
    },
    # 识别后审查：把“压根不像词”的片段换成只差一个字的常用词，并写审查报告
    "review": {
        "enabled": True,
        "min_freq": 80,          # 可信候选词的最低词频
        "min_ratio": 10.0,       # 候选词频至少是原片段的多少倍
        "max_window": 4,         # 最长检查几个字
        "max_changes": 80,       # 每页最多改多少处
        "single_char_trust": 5000,  # 单字词频多高才算"可信"，不参与审查
        "rare_char": 2000,       # 片段里要有低于该词频的字，才按"冷僻字"处理
        "note_char": 300,        # 多冷僻的字才写"[需复核]"
        "strong_freq": 1200,     # 没证据但词频高于该值的候选，写进报告当"[建议]"
        "doc_min_count": 1,      # 候选词在本页出现几次才算"本页佐证"
        "report": True,          # 在输出目录写「审查报告.txt」
    },
    "exclusions": {
        "enabled": False,        # 是否启用“排除区域”（公章/黑块/手写批注不识别）
        "regions": [],           # 归一化矩形："x,y,w,h"（0~1）或 {"x":..,"y":..,"w":..,"h":..}
        "per_image": {},         # 按文件名单独设置：{"扫描件01.jpg": ["0.1,0.1,0.3,0.2"]}
    },
    "layout": {
        "paragraph_gap": 1.25,   # 行距 > 该倍数视为新段落
        "normalize_width": True,
        "drop_running_headers": True,  # 丢弃跨页重复的页眉/页脚
        "header_band": 0.12,     # 页面上下各 12% 视为页眉页脚区
    },
    "segment": {
        "engine": "heuristic",
        "min_chars": 150,        # 单章最少字数
        "max_chars": 2600,       # 单章超过该字数强制切分
        "threshold": 0.55,       # 边界得分阈值
        "window_chars": 260,     # 主题漂移比较窗口
        "debug": False,          # 输出每个边界的得分明细
        "options": {},
    },
    "title": {
        "engine": "auto",        # auto = 标题线索 → 关键词 → 首句
        "max_chars": 30,
        "top_keywords": 4,
        "options": {},
    },
    "export": {
        "dir": "output",         # 输出根目录（相对路径以程序目录为准）
        "formats": ["txt"],      # txt / markdown / json
        "encoding": "utf-8-sig", # 带 BOM，Windows 记事本直接可读
        "header": True,          # txt 顶部写入标题/关键词/来源
        "index_file": True,      # 生成「00_目录.txt」
        "full_text": True,       # 生成「全文.txt」
        "filename_max": 60,
    },
}

_ALIASES = {
    "input.dir": "input.dirs",
    "ocr.options": "ocr.options",
}

MISSING_OCR_HINT = (
    "未安装任何可运行的 OCR 引擎（默认 TrOCR）。推荐（本地模型、可用显卡、完全离线）：\n"
    "  pip install -r requirements.txt     # torch + transformers\n"
    "  再把 TrOCR 模型放到 models/trocr，或在 config.yaml 设置 ocr.options.model\n"
    "\n"
    "轻量替代（模型随包，装完即断网可用）：\n"
    "  pip install rapidocr-onnxruntime\n"
    "\n"
    "也可以先用演示引擎跑通流程：--engine mock\n"
    "查看环境自检：python run_cli.py probe"
)



def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


class Config:
    """点号访问的配置对象：cfg.get("segment.min_chars") / cfg.set(...)"""

    def __init__(self, data: dict[str, Any] | None = None):
        self._data = deep_merge(DEFAULTS, data or {})

    # ---------- 读写 ----------
    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> "Config":
        parts = dotted.split(".")
        node = self._data
        for part in parts[:-1]:
            nxt = node.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                node[part] = nxt
            node = nxt
        node[parts[-1]] = value
        return self

    def section(self, name: str) -> dict[str, Any]:
        value = self._data.get(name, {})
        return copy.deepcopy(value) if isinstance(value, dict) else {}

    def as_dict(self) -> dict[str, Any]:
        return copy.deepcopy(self._data)

    def updated(self, override: dict[str, Any]) -> "Config":
        return Config(deep_merge(self._data, override))

    # ---------- 加载/保存 ----------
    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        cfg = cls()
        if path is None:
            return cfg
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"配置文件不存在: {p}")
        text = p.read_text(encoding="utf-8")
        if p.suffix.lower() in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text or "{}")
        if not isinstance(data, dict):
            raise ValueError(f"配置文件顶层必须是字典: {p}")
        return cls(data)

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> "Config":
        return cls(data or {})

    def save(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self._data, ensure_ascii=False, indent=2)
        if p.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml

                text = yaml.safe_dump(self._data, allow_unicode=True, sort_keys=False)
            except ImportError:
                pass
        p.write_text(text, encoding="utf-8")
        return p

    # ---------- 校验 ----------
    def validate(self, strict: bool = False) -> list[str]:
        """检查配置；返回告警列表，strict=True 时遇到错误直接抛 ValueError。

        默认不抛异常，方便界面把问题显示成一排提示，而不是整个程序弹窗退出。
        """
        from .export import EXPORTERS
        from .ocr import OCR_ENGINES
        from .segment import SEGMENTERS
        from .title import TITLE_EXTRACTORS

        warnings: list[str] = []
        errors: list[str] = []

        for key, registry, label in (
            ("segment.engine", SEGMENTERS, "分段器"),
            ("title.engine", TITLE_EXTRACTORS, "标题抽取器"),
        ):
            name = self.get(key)
            if name and not registry.has(name):
                errors.append(f"未知{label}: {name}；可选 {registry.names()}")

        engine = self.get("ocr.engine")
        if engine and engine != "auto" and not OCR_ENGINES.has(engine):
            errors.append(f"未知 OCR 引擎: {engine}；可选 {OCR_ENGINES.names()}")

        formats = self.get("export.formats") or []
        if not isinstance(formats, list):
            errors.append("export.formats 必须是列表")
            formats = []
        for fmt in formats:
            if not EXPORTERS.has(fmt):
                errors.append(f"未知导出格式: {fmt}；可选 {EXPORTERS.names()}")

        try:
            min_chars = int(self.get("segment.min_chars", 150))
            max_chars = int(self.get("segment.max_chars", 2600))
            if min_chars < 0:
                errors.append("segment.min_chars 不能为负")
            if max_chars <= min_chars:
                errors.append("segment.max_chars 必须大于 segment.min_chars")
            for key in ("ocr.min_score", "segment.threshold"):
                value = float(self.get(key, 0.5))
                if not 0.0 <= value <= 1.0:
                    errors.append(f"{key} 应在 0~1 之间")
            if int(self.get("export.filename_max", 60)) < 8:
                errors.append("export.filename_max 至少为 8")
            if int(self.get("input.max_side", 2400)) < 200:
                warnings.append("input.max_side 过小，可能影响识别")
        except (TypeError, ValueError):
            errors.append("配置中有无法解析的数值项")

        if errors and strict:
            raise ValueError("；".join(errors))
        return errors + warnings


def program_dir() -> Path:
    """程序根目录（img2chapter 包的上一层）。"""
    return Path(__file__).resolve().parent.parent


def resolve_output_dir(cfg: Config) -> Path:
    raw = str(cfg.get("export.dir", "output") or "output")
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = program_dir() / p
    return p.resolve()


def load_default_config(explicit: str | Path | None = None) -> Config:
    """优先用显式路径，其次程序目录下的 config.yaml / config.json。"""
    if explicit:
        return Config.load(explicit)
    base = program_dir()
    for name in ("config.yaml", "config.yml", "config.json"):
        candidate = base / name
        if candidate.is_file():
            return Config.load(candidate)
    return Config()


def flatten(data: dict[str, Any], prefix: str = "") -> Iterable[tuple[str, Any]]:
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            yield from flatten(value, dotted + ".")
        else:
            yield dotted, value
