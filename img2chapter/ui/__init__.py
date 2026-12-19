"""桌面界面包。UI 只是外壳，所有逻辑都在 pipeline/api 里。"""
from .app import App, main

__all__ = ["App", "main"]
