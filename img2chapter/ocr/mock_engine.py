"""演示/离线引擎：不识别图像，用于在没有装任何 OCR 时跑通全流程。

取文本的顺序：
1. 同名旁路文件：``IMG_0001.jpg.txt`` / ``IMG_0001.ocr.txt`` / ``IMG_0001.txt``
2. 否则返回内置演示文稿（4 个主题、无显式标题，正好用来演示"按内容分段"）

这样改分段参数时不必反复跑 OCR，几百毫秒就能看到结果。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..models import OcrLine
from . import OCR_ENGINES
from .base import OcrEngine

DEMO_TEXT = """上周三上午，公司安全生产委员会组织了对一号厂房和二号仓库的全面检查。检查发现，一号厂房东侧的消防通道被临时堆放的包装箱占用，最窄处不足一米，已不满足紧急疏散要求；二号仓库的配电箱缺少防护罩，箱体周围还堆放了两桶油漆。上述隐患已于当天下午清理完毕，责任部门为仓储部，整改情况需在下次例会上书面反馈。

检查组同时抽查了三个车间的灭火器压力表，其中两只指针已进入红色区域，现已全部更换。委员会要求各车间在本月底前完成一次消防演练，演练记录和照片报安全员归档，未按期完成的车间将在月度考核中扣分。

财务部通报了第三季度预算执行情况。截至九月三十日，市场推广费用累计支出四十六点八万元，占全年预算的百分之七十八；差旅费支出十二点三万元，占年度预算的百分之五十一。整体执行进度与时间进度基本匹配，但市场推广费用增速偏快，按当前节奏全年可能超出预算约五个百分点。

财务部建议第四季度压缩线下活动场次，优先保留转化率较高的行业展会；同时要求各部门在十月十五日前提交下季度用款计划，逾期未报的部门暂停新增支出审批。关于报销流程，财务部提出将纸质审批改为线上审批，预计十一月上线测试。

人事部汇报，本年度新入职员工共四十二人，其中十二人尚未完成岗前安全培训。人事部已与安全员协调，安排在十月八日至十月十二日集中补训，培训结束后统一组织闭卷考试，成绩低于八十分的安排一次补考。

针对近期离职率上升的问题，人事部提出三项措施：一是完善入职引导，为新员工指定一名带教同事；二是每月组织一次部门负责人与员工的座谈；三是调整试用期考核周期，由三个月缩短为两个月，提前识别不适应岗位的人员。

工程部汇报了二期项目的建设进度。目前主体结构已于九月底封顶，比原计划提前六天；二次结构和砌体工程完成约七成，外墙保温材料已进场并检验合格。施工单位提出，受连续降雨影响，屋面防水作业可能推迟三至五天。

项目组要求在十月底前完成全部屋面防水和门窗安装，为室内装修留出时间。设备采购方面，两台空压机的技术协议已经签订，预计十一月下旬到货，安装调试安排在十二月上旬。项目整体进度可控，但需要重点关注雨季施工和材料到货两个风险点。"""

SIDECAR_SUFFIXES = (".txt", ".ocr.txt")


def sidecar_paths(source: str | Path) -> list[Path]:
    p = Path(source)
    return [p.with_name(p.name + suf) for suf in SIDECAR_SUFFIXES] + [p.with_suffix(".ocr.txt")]


def read_sidecar(source: str | Path) -> str | None:
    for candidate in sidecar_paths(source):
        try:
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8", errors="replace")
                if text.strip():
                    return text
        except OSError:
            continue
    return None


def _wrap(text: str, width: int = 26) -> list[str]:
    text = text.strip()
    if not text:
        return []
    return [text[i : i + width] for i in range(0, len(text), width)]


def text_to_lines(
    text: str,
    page_index: int = 0,
    width: int = 26,
    x0: float = 90.0,
    y0: float = 110.0,
    line_h: float = 34.0,
    para_gap: float = 20.0,
) -> tuple[list[OcrLine], int]:
    """把纯文本伪造成带版面坐标的 OCR 行，便于在没有图像时调试分段。"""
    lines: list[OcrLine] = []
    y = y0
    for paragraph in [p.strip() for p in text.split("\n") if p.strip()]:
        for piece in _wrap(paragraph, width):
            lines.append(
                OcrLine(
                    text=piece,
                    bbox=(x0, y, x0 + min(len(piece), width) * 26.0, y + line_h - 6),
                    score=0.99,
                    page=page_index,
                )
            )
            y += line_h
        y += para_gap
    return lines, int(y + 120)


@OCR_ENGINES.register(
    "mock",
    aliases=("demo", "dryrun", "fake"),
    description="演示引擎（不识别，返回演示文本/旁路 txt）",
    requires=(),
    order=90,
)
class MockOcrEngine(OcrEngine):
    name = "mock"
    display_name = "演示引擎（免 OCR）"

    def __init__(self, **options):
        super().__init__(**options)
        self._demo_text = str(options.get("demo_text") or DEMO_TEXT)
        self._width = int(options.get("chars_per_line", 26))

    def recognize(self, image: np.ndarray, page_index: int = 0, source: str | None = None) -> list[OcrLine]:
        text = read_sidecar(source) if source else None
        if not text:
            text = self._demo_text
        lines, _height = text_to_lines(text, page_index=page_index, width=self._width)
        return lines
