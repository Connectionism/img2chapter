#!/usr/bin/env python
"""图形界面入口：双击运行，或 `python run_gui.py`。"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from img2chapter.ui.app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
