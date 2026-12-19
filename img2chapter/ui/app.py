"""桌面界面（tkinter）：单图 / 批量、进度反馈、章节预览、输出路径查询。

界面只是一个"壳"：真正的流程都在 pipeline/api 里，任何一步都能被替换或扩展。
"""
from __future__ import annotations

import os
import queue
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from ..api import probe, query_outputs
from ..config import Config, load_default_config, program_dir, resolve_output_dir
from ..exclusions import parse_regions
from ..jobs import job_summary, list_jobs, open_path
from ..models import DependencyError, InputError, JobCancelled
from ..pipeline import IMAGE_SUFFIXES, run

APP_TITLE = "图片转文本 · 自动分章"
IMAGE_FILETYPES = [
    ("图片文件", " ".join(f"*{ext}" for ext in sorted(IMAGE_SUFFIXES))),
    ("所有文件", "*.*"),
]
FORMAT_LABELS = {"txt": "TXT（每章一个）", "markdown": "Markdown（汇总）", "json": "JSON（结构化）"}


def enable_high_dpi() -> None:
    """Windows 高分屏下让界面不被系统拉伸模糊。"""
    if os.name != "nt":
        return
    try:
        import ctypes

        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001 - 老系统退回到 user32
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:  # noqa: BLE001
        pass


class JobRunner:
    """把任务放到后台线程，事件通过队列回到主线程，避免界面卡死。"""

    def __init__(self, events: "queue.Queue[tuple[str, Any]]") -> None:
        self.events = events
        self.thread: threading.Thread | None = None
        self.cancel_event = threading.Event()

    @property
    def running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, config: Config, inputs: list[str]) -> None:
        self.cancel_event.clear()

        def target() -> None:
            try:
                result = run(
                    config,
                    inputs,
                    on_event=lambda kind, payload: self.events.put((kind, payload)),
                    cancel=self.cancel_event.is_set,
                )
                self.events.put(("finished", result))
            except JobCancelled:
                self.events.put(("cancelled", None))
            except (InputError, DependencyError) as exc:
                self.events.put(("failed", str(exc)))
            except Exception as exc:  # noqa: BLE001 - 兜底，保证界面不静默
                self.events.put(("failed", f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"))

        self.thread = threading.Thread(target=target, name="img2chapter-job", daemon=True)
        self.thread.start()

    def cancel(self) -> None:
        self.cancel_event.set()


class App:
    def __init__(self, config: Config | None = None) -> None:
        self.config = config or load_default_config()
        self.events: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self.runner = JobRunner(self.events)
        self.inputs: list[str] = []
        self.last_result: Any = None
        self.started_at = 0.0

        self.root = tk.Tk()
        self.root.title(APP_TITLE)
        self.root.geometry("1040x680")
        self.root.minsize(860, 540)
        self._build_vars()
        self._build_ui()
        self._load_history()
        self.root.after(120, self._drain_events)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------ 变量
    def _build_vars(self) -> None:
        self.engine_var = tk.StringVar(value=str(self.config.get("ocr.engine", "auto")))
        self.device_var = tk.StringVar(value=str(self.config.get("runtime.device", "auto")))
        self.offline_var = tk.BooleanVar(value=bool(self.config.get("runtime.offline", True)))
        self.segment_var = tk.StringVar(value=str(self.config.get("segment.engine", "heuristic")))
        self.title_var = tk.StringVar(value=str(self.config.get("title.engine", "auto")))
        self.output_var = tk.StringVar(value=str(resolve_output_dir(self.config)))
        self.status_var = tk.StringVar(value="就绪")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.history_var = tk.StringVar()
        self.formats = {fmt: tk.BooleanVar(value=fmt in (self.config.get("export.formats") or ["txt"]))
                        for fmt in FORMAT_LABELS}

    # ------------------------------------------------------------ 布局
    def _build_ui(self) -> None:
        self.style = ttk.Style(self.root)
        try:
            self.style.theme_use("vista")
        except tk.TclError:
            pass
        self.style.configure("Treeview", rowheight=24)

        self._build_toolbar()

        body = ttk.Frame(self.root, padding=(10, 4))
        body.pack(fill="both", expand=True)
        panes = ttk.Panedwindow(body, orient="horizontal")
        panes.pack(fill="both", expand=True)

        left = ttk.Labelframe(panes, text="输入图片", padding=6)
        right = ttk.Labelframe(panes, text="章节结果", padding=6)
        panes.add(left, weight=2)
        panes.add(right, weight=3)
        self._build_inputs(left)
        self._build_results(right)

        self._build_output_bar()
        self._build_status_bar()
        self.log("提示：不联网的离线模式已默认开启；未安装 OCR 依赖时会给出安装建议。")
        self._report_probe()

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self.root, padding=(10, 8, 10, 0))
        bar.pack(fill="x")
        ttk.Button(bar, text="添加图片", command=self.add_images).pack(side="left")
        ttk.Button(bar, text="添加文件夹", command=self.add_folder).pack(side="left", padx=4)
        ttk.Button(bar, text="清空列表", command=self.clear_inputs).pack(side="left")
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=10)

        ttk.Label(bar, text="识别引擎").pack(side="left")
        self.engine_box = ttk.Combobox(bar, textvariable=self.engine_var, width=12, state="readonly")
        self.engine_box.pack(side="left", padx=(4, 10))

        ttk.Label(bar, text="设备").pack(side="left")
        self.device_box = ttk.Combobox(
            bar, textvariable=self.device_var, width=8, state="readonly",
            values=("auto", "cpu", "cuda"),
        )
        self.device_box.pack(side="left", padx=(4, 10))

        ttk.Checkbutton(bar, text="离网模式", variable=self.offline_var,
                        command=self._refresh_engine_choices).pack(side="left", padx=4)
        ttk.Button(bar, text="更多设置", command=self.open_settings).pack(side="left", padx=(10, 0))
        ttk.Button(bar, text="排除区域…", command=self.open_region_editor).pack(side="left", padx=(6, 0))

        self.start_btn = ttk.Button(bar, text="开始识别", command=self.start_job)
        self.start_btn.pack(side="right")
        self.cancel_btn = ttk.Button(bar, text="取消", command=self.cancel_job, state="disabled")
        self.cancel_btn.pack(side="right", padx=(0, 6))

    def _build_inputs(self, parent: ttk.Frame) -> None:
        self.input_tree = ttk.Treeview(parent, columns=("size", "status"), show="headings", height=10)
        self.input_tree.heading("size", text="大小")
        self.input_tree.heading("status", text="状态")
        self.input_tree.column("size", width=80, anchor="e")
        self.input_tree.column("status", width=90, anchor="w")
        self.input_tree.heading("#0", text="文件名")
        self.input_tree.pack(side="left", fill="both", expand=True)
        scroll = ttk.Scrollbar(parent, orient="vertical", command=self.input_tree.yview)
        scroll.pack(side="right", fill="y")
        self.input_tree.configure(yscrollcommand=scroll.set)
        self.input_tree.bind("<Double-1>", lambda _e: self.open_selected_input())

    def _build_results(self, parent: ttk.Frame) -> None:
        self.chapter_tree = ttk.Treeview(
            parent, columns=("chars", "file"), show="headings", height=8
        )
        self.chapter_tree.heading("#0", text="章节标题")
        self.chapter_tree.heading("chars", text="字数")
        self.chapter_tree.heading("file", text="文件")
        self.chapter_tree.column("#0", width=230)
        self.chapter_tree.column("chars", width=70, anchor="e")
        self.chapter_tree.column("file", width=180)
        self.chapter_tree.pack(fill="both", expand=True)
        self.chapter_tree.bind("<Double-1>", lambda _e: self.open_selected_chapter())

        log_frame = ttk.Frame(parent)
        log_frame.pack(fill="both", expand=True, pady=(8, 0))
        self.log_text = tk.Text(log_frame, height=8, wrap="word", state="disabled",
                                font=("Consolas", 9))
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

    def _build_output_bar(self) -> None:
        bar = ttk.Frame(self.root, padding=(10, 6))
        bar.pack(fill="x")
        ttk.Label(bar, text="输出目录").pack(side="left")
        entry = ttk.Entry(bar, textvariable=self.output_var, state="readonly", width=64)
        entry.pack(side="left", padx=6)
        ttk.Button(bar, text="打开", command=self.open_output_dir).pack(side="left")
        ttk.Button(bar, text="复制路径", command=self.copy_output_path).pack(side="left", padx=4)
        ttk.Button(bar, text="刷新", command=self._load_history).pack(side="left")

        ttk.Label(bar, text="历史任务").pack(side="left", padx=(16, 4))
        self.history_box = ttk.Combobox(bar, textvariable=self.history_var, width=26, state="readonly")
        self.history_box.pack(side="left")
        self.history_box.bind("<<ComboboxSelected>>", lambda _e: self.show_history())

    def _build_status_bar(self) -> None:
        bar = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        bar.pack(fill="x")
        self.progress = ttk.Progressbar(bar, variable=self.progress_var, maximum=100, length=260)
        self.progress.pack(side="left")
        ttk.Label(bar, textvariable=self.status_var).pack(side="left", padx=10)

    # ------------------------------------------------------------ 输入
    def add_images(self) -> None:
        paths = filedialog.askopenfilenames(title="选择图片", filetypes=IMAGE_FILETYPES)
        if paths:
            self._add_paths([Path(p) for p in paths])

    def add_folder(self) -> None:
        folder = filedialog.askdirectory(title="选择包含图片的文件夹")
        if not folder:
            return
        files = [
            path for path in sorted(Path(folder).rglob("*"))
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ]
        if not files:
            messagebox.showinfo(APP_TITLE, "这个文件夹里没有找到图片。")
            return
        self._add_paths(files)

    def _add_paths(self, paths: list[Path]) -> None:
        existing = set(self.inputs)
        added = 0
        for path in paths:
            resolved = str(path.resolve())
            if resolved in existing or resolved in self.inputs:
                continue
            self.inputs.append(resolved)
            try:
                size = max(1, path.stat().st_size) // 1024
                size_text = f"{size} KB"
            except OSError:
                size_text = "-"
            self.input_tree.insert("", "end", iid=resolved, text=path.name,
                                   values=(size_text, "待处理"))
            added += 1
        self.status_var.set(f"已添加 {added} 张，共 {len(self.inputs)} 张")
        self.log(f"添加 {added} 张图片，队列共 {len(self.inputs)} 张。")

    def clear_inputs(self) -> None:
        if self.runner.running:
            messagebox.showwarning(APP_TITLE, "任务进行中，请先取消。")
            return
        self.inputs.clear()
        for item in self.input_tree.get_children():
            self.input_tree.delete(item)
        self.status_var.set("就绪")
        self.progress_var.set(0)

    def open_selected_input(self) -> None:
        selection = self.input_tree.selection()
        if selection:
            open_path(selection[0])

    # ------------------------------------------------------------ 任务
    def open_region_editor(self) -> None:
        """在图片上框选“不识别”的区域（公章、黑块、印章、批注）。"""
        if not self.inputs:
            messagebox.showinfo("还没有图片", "请先添加一张图片，再在图片上框选排除区域。", parent=self.root)
            return
        selection = self.input_tree.selection()
        target = selection[0] if selection else self.inputs[0]
        try:
            from .region_editor import RegionEditor
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("无法打开编辑器", str(exc), parent=self.root)
            return
        raw_map = dict(self.config.get("exclusions.per_image", {}) or {})
        key = Path(target).name
        existing = parse_regions(raw_map.get(key, []))

        def apply(regions: list) -> None:
            if regions:
                raw_map[key] = [region.as_dict() for region in regions]
            else:
                raw_map.pop(key, None)
            self.config.set("exclusions.per_image", raw_map)
            self.config.set("exclusions.enabled", bool(raw_map))
            self._save_config(self._collect_config())
            self.log(f"{key}：排除区域 {len(regions)} 个（只对这张图生效）。")
            self.status_var.set(f"{key} 排除区域：{len(regions)} 个")

        RegionEditor(self.root, target, existing, apply)

    def start_job(self) -> None:
        if self.runner.running:
            return
        if not self.inputs:
            messagebox.showinfo(APP_TITLE, "请先添加图片或文件夹。")
            return
        cfg = self._collect_config()
        problems = cfg.validate()
        errors = [p for p in problems if p.startswith(("未知", "export.formats", "配置中"))]
        if errors:
            messagebox.showerror(APP_TITLE, "配置有误：\n" + "\n".join(errors))
            return
        if self.engine_var.get() == "mock":
            if not messagebox.askyesno(
                APP_TITLE,
                "mock 是演示引擎：它不会真的识别图片，只会输出示例文本。\n仍要继续吗？",
            ):
                return
        self._save_config(cfg)
        self.config = cfg

        self.last_result = None
        self.progress_var.set(0)
        self.start_btn.configure(state="disabled")
        self.cancel_btn.configure(state="normal")
        for item in self.chapter_tree.get_children():
            self.chapter_tree.delete(item)
        self.started_at = time.time()
        self.log(f"开始处理 {len(self.inputs)} 张图片；引擎 {cfg.get('ocr.engine')}，"
                 f"设备 {cfg.get('runtime.device')}，离网 {cfg.get('runtime.offline')}")
        per_image = dict(cfg.get("exclusions.per_image", {}) or {})
        if per_image:
            self.log(f"已设置排除区域的图片：{len(per_image)} 张（这些区域不参与识别）。")
        self.runner.start(cfg, list(self.inputs))

    def cancel_job(self) -> None:
        if self.runner.running:
            self.runner.cancel()
            self.status_var.set("正在取消…")
            self.log("已发送取消请求，当前图片处理完就停。")

    def _drain_events(self) -> None:
        try:
            while True:
                kind, payload = self.events.get_nowait()
                self._handle_event(kind, payload)
        except queue.Empty:
            pass
        self.root.after(120, self._drain_events)

    def _handle_event(self, kind: str, payload: Any) -> None:
        if kind == "stage":
            stage = (payload or {}).get("stage", "")
            names = {"init": "整理输入", "ocr": "识别文字", "segment": "划分章节", "export": "写出文件"}
            self.status_var.set(names.get(stage, stage))
        elif kind == "page":
            data = payload or {}
            index, total = data.get("index", 0), max(1, data.get("total", 1))
            name = data.get("source", "")
            self.progress_var.set(min(99.0, 100.0 * (index - 1) / total))
            self.status_var.set(f"[{index}/{total}] 正在识别 {name}")
            if name in self.input_tree.get_children():
                self.input_tree.item(name, values=(self._size_text(name), "识别中"))
        elif kind == "page_done":
            data = payload or {}
            name = data.get("source", "")
            if name in self.input_tree.get_children():
                if data.get("skipped"):
                    status = "跳过"
                else:
                    status = f"{data.get('lines', 0)} 行"
                self.input_tree.item(name, values=(self._size_text(name), status))
            self.log(f"{Path(str(name)).name}：{data.get('lines', 0)} 行，"
                     f"{data.get('chars', 0)} 字，{float(data.get('elapsed', 0)):.2f}s")
            if data.get("reviewed") or data.get("suggested"):
                self.log(
                    f"  审查：改 {data.get('reviewed', 0)} 处"
                    + (f"，建议 {data.get('suggested', 0)} 条（见「审查报告.txt」）" if data.get("suggested") else "")
                )
        elif kind == "segment":
            self.status_var.set(str((payload or {}).get("strategy") or "划分章节…"))
        elif kind == "finished":
            self._on_finished(payload)
        elif kind == "cancelled":
            self._on_cancelled()
        elif kind == "failed":
            self._on_failed(str(payload))

    def _size_text(self, iid: str) -> str:
        try:
            return f"{max(1, Path(iid).stat().st_size // 1024)} KB"
        except OSError:
            return "-"

    def _on_finished(self, result: Any) -> None:
        self.last_result = result
        self.start_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        self.progress_var.set(100)
        for warning in getattr(result, "warnings", []) or []:
            self.log(f"警告：{warning}")
        self._fill_chapters(getattr(result, "chapters", []) or [])
        job_dir = str(getattr(result, "job_dir", "") or "")
        if job_dir:
            self.output_var.set(job_dir)
        self.status_var.set(
            f"完成：{len(getattr(result, 'chapters', []) or [])} 个章节，"
            f"共 {getattr(result, 'total_chars', 0)} 字，"
            f"{float(getattr(result, 'elapsed', 0.0)):.1f}s"
        )
        self._load_history(select=job_dir)
        if job_dir and self.config.get("ui.open_when_done", False):
            open_path(job_dir)

    def _on_cancelled(self) -> None:
        self.start_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        self.status_var.set("已取消")
        self.progress_var.set(0)
        self.log("任务已取消（已生成的章节文件保留在输出目录）。")

    def _on_failed(self, message: str) -> None:
        self.start_btn.configure(state="normal")
        self.cancel_btn.configure(state="disabled")
        self.status_var.set("失败")
        self.log(f"错误：{message}")
        messagebox.showerror(APP_TITLE, message[:1200])

    def _fill_chapters(self, chapters: list[Any]) -> None:
        for item in self.chapter_tree.get_children():
            self.chapter_tree.delete(item)
        for chapter in chapters:
            self.chapter_tree.insert(
                "", "end", iid=str(getattr(chapter, "index", "")),
                text=str(getattr(chapter, "title", "") or "未命名"),
                values=(getattr(chapter, "char_count", 0), getattr(chapter, "file", "") or ""),
            )

    def open_selected_chapter(self) -> None:
        selection = self.chapter_tree.selection()
        if not selection or self.last_result is None:
            return
        index = selection[0]
        for chapter in self.last_result.chapters:
            if str(chapter.index) == index and chapter.path:
                open_path(chapter.path)
                return

    # ------------------------------------------------------------ 输出查询
    def open_output_dir(self) -> None:
        path = self.output_var.get().strip()
        if path and Path(path).exists():
            open_path(path)
        else:
            messagebox.showinfo(APP_TITLE, "输出目录还不存在，先跑一次任务吧。")

    def copy_output_path(self) -> None:
        path = self.output_var.get().strip()
        if not path:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(path)
        self.status_var.set("输出路径已复制到剪贴板")

    def _load_history(self, select: str = "") -> None:
        try:
            jobs = list_jobs(root=resolve_output_dir(self.config), limit=20, include_chapters=False)
        except Exception as exc:  # noqa: BLE001 - 历史读不出来不该影响主流程
            self.log(f"读取历史任务失败：{exc}")
            return
        labels = []
        self._history_map: dict[str, str] = {}
        for job in jobs:
            job_dir = str(job.get("job_dir", ""))
            label = f"{Path(job_dir).name} · {job.get('chapter_count', 0)}章 · {job.get('total_chars', 0)}字"
            labels.append(label)
            self._history_map[label] = job_dir
        self.history_box.configure(values=labels)
        if select:
            for label, job_dir in self._history_map.items():
                if job_dir == select:
                    self.history_var.set(label)
                    break
        elif labels and not self.history_var.get():
            self.history_var.set(labels[0])

    def show_history(self) -> None:
        label = self.history_var.get()
        job_dir = getattr(self, "_history_map", {}).get(label)
        if not job_dir:
            return
        summary = job_summary(job_dir, include_chapters=True) or {}
        self.output_var.set(job_dir)
        rows = [
            {
                "index": item.get("index"),
                "title": item.get("title"),
                "char_count": item.get("char_count"),
                "file": item.get("file"),
                "path": item.get("path"),
            }
            for item in summary.get("chapters", []) or []
        ]
        self._fill_chapters_from_dicts(rows)
        self.log(f"载入历史任务 {Path(job_dir).name}：{summary.get('chapter_count', 0)} 章，"
                 f"{summary.get('total_chars', 0)} 字。")

    def _fill_chapters_from_dicts(self, rows: list[dict[str, Any]]) -> None:
        for item in self.chapter_tree.get_children():
            self.chapter_tree.delete(item)
        self._history_chapters = rows
        for row in rows:
            self.chapter_tree.insert(
                "", "end", iid=str(row.get("index", "")),
                text=str(row.get("title") or "未命名"),
                values=(row.get("char_count", 0), row.get("file") or ""),
            )

    # ------------------------------------------------------------ 设置
    def _collect_config(self) -> Config:
        cfg = self.config
        cfg.set("ocr.engine", self.engine_var.get() or "auto")
        cfg.set("runtime.device", self.device_var.get() or "auto")
        cfg.set("runtime.offline", bool(self.offline_var.get()))
        cfg.set("segment.engine", self.segment_var.get() or "heuristic")
        cfg.set("title.engine", self.title_var.get() or "auto")
        formats = [fmt for fmt, var in self.formats.items() if var.get()]
        cfg.set("export.formats", formats or ["txt"])
        return cfg

    def _save_config(self, cfg: Config) -> None:
        try:
            cfg.save(program_dir() / "config.yaml")
        except OSError as exc:
            self.log(f"配置没能保存（不影响本次任务）：{exc}")

    def open_settings(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("设置")
        win.transient(self.root)
        win.resizable(False, False)
        frame = ttk.Frame(win, padding=14)
        frame.pack(fill="both", expand=True)

        from ..segment import segmenter_infos
        from ..title import title_infos

        rows = [
            ("OCR 引擎", ttk.Combobox(frame, textvariable=self.engine_var, state="readonly",
                                    values=("auto",) + tuple(i["name"] for i in probe()["engines"]))),
            ("分段策略", ttk.Combobox(frame, textvariable=self.segment_var, state="readonly",
                                    values=tuple(i["name"] for i in segmenter_infos()))),
            ("标题策略", ttk.Combobox(frame, textvariable=self.title_var, state="readonly",
                                    values=("auto",) + tuple(i["name"] for i in title_infos()))),
        ]
        for row, (label, widget) in enumerate(rows):
            ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=6)
            try:
                widget.configure(width=24)       # Combobox 没有 grid 的 width 选项
            except tk.TclError:
                pass
            widget.grid(row=row, column=1, sticky="ew", pady=6, padx=(10, 0))

        threshold = tk.StringVar(value=str(self.config.get("segment.threshold", 0.55)))
        ttk.Label(frame, text="分段阈值").grid(row=3, column=0, sticky="w", pady=6)
        ttk.Spinbox(frame, from_=0.1, to=0.95, increment=0.05, textvariable=threshold,
                    width=8).grid(row=3, column=1, sticky="w", pady=6, padx=(10, 0))

        folder = tk.StringVar(value=self.output_var.get())
        ttk.Label(frame, text="输出目录").grid(row=4, column=0, sticky="w", pady=6)
        ttk.Entry(frame, textvariable=folder, width=32).grid(row=4, column=1, sticky="ew", pady=6, padx=(10, 0))

        pre = ttk.LabelFrame(frame, text="图片预处理", padding=8)
        pre.grid(row=5, column=0, columnspan=2, sticky="ew", pady=(10, 6))
        auto_orient = tk.BooleanVar(value=bool(self.config.get("preprocess.auto_orient", True)))
        deskew_var = tk.BooleanVar(value=bool(self.config.get("preprocess.deskew", True)))
        blob_clean = tk.BooleanVar(value=bool(self.config.get("preprocess.suppress_blobs", True)))
        ttk.Checkbutton(pre, text="自动转正横置 / 倒置的图片", variable=auto_orient).pack(anchor="w")
        ttk.Checkbutton(pre, text="自动纠正轻微倾斜（±12°）", variable=deskew_var).pack(anchor="w")
        ttk.Checkbutton(pre, text="清除大面积黑团、墨渍", variable=blob_clean).pack(anchor="w")

        correct_frame = ttk.LabelFrame(frame, text="文字纠错（上下文）", padding=8)
        correct_frame.grid(row=6, column=0, columnspan=2, sticky="ew", pady=(10, 6))
        correct_on = tk.BooleanVar(value=bool(self.config.get("postprocess.enabled", True)))
        ttk.Checkbutton(
            correct_frame,
            text="用上下文修正形近字（辨析 / 己经 / 瓣证法）",
            variable=correct_on,
        ).pack(anchor="w")
        ttk.Label(
            correct_frame,
            text="整页分词后按语境打分，只改可疑的字，行数与坐标不变",
            foreground="#666",
        ).pack(anchor="w")

        review_on = tk.BooleanVar(value=bool(self.config.get("review.enabled", True)))
        ttk.Checkbutton(
            correct_frame,
            text="识别后审查：把读不通的 2~4 字片段改成最可能的形近词",
            variable=review_on,
        ).pack(anchor="w", pady=(6, 0))
        ttk.Label(
            correct_frame,
            text="改不掉的片段会写进输出目录的「审查报告.txt」，留给人工复核",
            foreground="#666",
        ).pack(anchor="w")

        format_frame = ttk.LabelFrame(frame, text="输出格式", padding=8)
        format_frame.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(10, 6))
        for fmt, var in self.formats.items():
            ttk.Checkbutton(format_frame, text=FORMAT_LABELS[fmt], variable=var).pack(anchor="w")

        def apply() -> None:
            try:
                value = float(threshold.get())
            except ValueError:
                messagebox.showerror(APP_TITLE, "分段阈值必须是数字", parent=win)
                return
            self.config.set("segment.threshold", max(0.05, min(0.95, value)))
            self.config.set("export.dir", folder.get().strip() or "output")
            self.config.set("preprocess.auto_orient", bool(auto_orient.get()))
            self.config.set("preprocess.deskew", bool(deskew_var.get()))
            self.config.set("preprocess.suppress_blobs", bool(blob_clean.get()))
            self.config.set("postprocess.enabled", bool(correct_on.get()))
            self.config.set("review.enabled", bool(review_on.get()))
            self.output_var.set(str(resolve_output_dir(self.config)))
            self._save_config(self._collect_config())
            win.destroy()
            self.log("设置已更新（不影响正在运行的任务）。")

        buttons = ttk.Frame(frame)
        buttons.grid(row=8, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(buttons, text="取消", command=win.destroy).pack(side="right")
        ttk.Button(buttons, text="保存", command=apply).pack(side="right", padx=6)

    # ------------------------------------------------------------ 杂项
    def _report_probe(self) -> None:
        try:
            info = probe()
        except Exception as exc:  # noqa: BLE001
            self.log(f"环境检测失败：{exc}")
            return
        usable = [
            item for item in info.get("engines", [])
            if item.get("available") and (item.get("offline") or not self.offline_var.get())
        ]
        gpu = info.get("gpu") or {}
        if usable:
            self.log(f"可用识别引擎：{', '.join(item['display'] for item in usable)}")
        else:
            self.log("当前没有可用的识别引擎。建议安装："
                     f"{info.get('suggested_install') or 'pip install -r requirements.txt'}")
        if info.get("trocr_model_hint"):
            self.log(str(info["trocr_model_hint"]))
        if gpu.get("hardware"):
            self.log(f"显卡：{gpu['hardware']}；CUDA 可用：{bool(gpu.get('cuda_available'))}")
        self._refresh_engine_choices()

    def _refresh_engine_choices(self) -> None:
        """引擎下拉框只列当前模式下真能用的（离网时隐藏需要联网下模型的）。"""
        try:
            info = probe()
        except Exception:  # noqa: BLE001
            return
        names = [
            item["name"] for item in info.get("engines", [])
            if item.get("available") and (item.get("offline") or not self.offline_var.get())
        ]
        self.engine_box.configure(values=("auto",) + tuple(names))
        if self.engine_var.get() not in ("auto", *names):
            self.engine_var.set("auto")

    def log(self, message: str) -> None:
        self.log_text.configure(state="normal")
        self.log_text.insert("end", f"[{time.strftime('%H:%M:%S')}] {message}\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    def _on_close(self) -> None:
        if self.runner.running:
            if not messagebox.askyesno(APP_TITLE, "任务还在进行，确定退出吗？"):
                return
            self.runner.cancel()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main(config: Config | None = None) -> int:
    enable_high_dpi()
    App(config).run()
    return 0
