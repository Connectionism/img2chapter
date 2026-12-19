"""排除区域编辑器：在图片上直接拖框，圈出“不要识别”的地方（公章、黑块、印章、批注）。

坐标统一转成归一化值（0~1）回传，所以图片多大、是否被缩放都不影响结果。
"""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Callable, Sequence

from PIL import Image

from ..exclusions import Region

MAX_W = 880
MAX_H = 620

HINT = "按住鼠标左键拖出矩形；右键撤销上一个；红色虚线框内的文字不会被识别。"


class RegionEditor(tk.Toplevel):
    """图片上的矩形框选器。"""

    def __init__(
        self,
        master: tk.Misc,
        image_path: str | Path,
        regions: Sequence[Region] = (),
        on_apply: Callable[[list[Region]], None] | None = None,
    ) -> None:
        super().__init__(master)
        self.title(f"排除区域 - {Path(image_path).name}")
        self.transient(master)
        self.resizable(False, False)
        self.on_apply = on_apply
        self.regions: list[Region] = [Region(r.x, r.y, r.w, r.h, r.label) for r in regions]

        try:
            self._image = Image.open(str(image_path)).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("打不开图片", f"{image_path}\n{exc}", parent=self)
            self.destroy()
            return

        self._orig_w, self._orig_h = self._image.size
        scale = min(MAX_W / self._orig_w, MAX_H / self._orig_h, 1.0)
        size = (max(1, int(self._orig_w * scale)), max(1, int(self._orig_h * scale)))
        self._thumb = self._image.resize(size, Image.LANCZOS)
        self._photo = _photo(self._thumb)

        self._start: tuple[int, int] | None = None
        self._preview: int | None = None

        self._build()
        self._redraw()

    # ------------------------------------------------------------------ UI
    def _build(self) -> None:
        pad = {"padx": 10, "pady": 6}
        hint = ttk.Label(self, text=HINT, foreground="#555")
        hint.pack(anchor="w", **pad)

        canvas_w, canvas_h = self._thumb.size
        self.canvas = tk.Canvas(self, width=canvas_w, height=canvas_h, bg="#222", highlightthickness=1)
        self.canvas.pack(padx=10)
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo)
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)
        self.canvas.bind("<Button-3>", lambda _e: self._undo())

        self.info = ttk.Label(self, text="")
        self.info.pack(anchor="w", **pad)

        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(bar, text="撤销上一个", command=self._undo).pack(side="left")
        ttk.Button(bar, text="清空", command=self._clear).pack(side="left", padx=6)
        ttk.Button(bar, text="取消", command=self.destroy).pack(side="right")
        ttk.Button(bar, text="确定", command=self._apply).pack(side="right", padx=6)

    # -------------------------------------------------------------- 事件
    def _on_press(self, event: tk.Event) -> None:
        self._start = (int(event.x), int(event.y))
        self._preview = None

    def _on_drag(self, event: tk.Event) -> None:
        if not self._start:
            return
        if self._preview is not None:
            self.canvas.delete(self._preview)
        x0, y0 = self._start
        self._preview = self.canvas.create_rectangle(
            x0, y0, int(event.x), int(event.y), outline="#ff3b30", dash=(4, 3), width=2
        )

    def _on_release(self, event: tk.Event) -> None:
        if not self._start:
            return
        x0, y0 = self._start
        x1, y1 = int(event.x), int(event.y)
        self._start = None
        if self._preview is not None:
            self.canvas.delete(self._preview)
            self._preview = None
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        if right - left < 6 or bottom - top < 6:
            return
        thumb_w, thumb_h = self._thumb.size
        region = Region(
            left / thumb_w,
            top / thumb_h,
            (right - left) / thumb_w,
            (bottom - top) / thumb_h,
        )
        if region.area <= 0:
            return
        self.regions.append(region)
        self._redraw()

    def _undo(self) -> None:
        if self.regions:
            self.regions.pop()
            self._redraw()

    def _clear(self) -> None:
        self.regions.clear()
        self._redraw()

    def _apply(self) -> None:
        if self.on_apply:
            try:
                self.on_apply(list(self.regions))
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("保存失败", str(exc), parent=self)
                return
        self.destroy()

    # -------------------------------------------------------------- 绘制
    def _redraw(self) -> None:
        self.canvas.delete("region")
        thumb_w, thumb_h = self._thumb.size
        for index, region in enumerate(self.regions, start=1):
            left = region.x * thumb_w
            top = region.y * thumb_h
            right = region.x2 * thumb_w
            bottom = region.y2 * thumb_h
            self.canvas.create_rectangle(
                left, top, right, bottom, outline="#ff3b30", width=2, tags="region"
            )
            self.canvas.create_text(
                left + 4, top + 2, anchor="nw", text=str(index), fill="#ff3b30", tags="region"
            )
        self.info.configure(text=f"已选 {len(self.regions)} 个区域（这些区域内的文字会被跳过）")


def _photo(image: Image.Image) -> tk.PhotoImage:
    """延迟导入 ImageTk，避免没有显示环境时 import 失败。"""
    from PIL import ImageTk

    return ImageTk.PhotoImage(image)
