#!/usr/bin/env python
"""命令行入口：适合批处理、定时任务和脚本调用。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from img2chapter.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
