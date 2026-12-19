"""运行环境适配层：把"能不能写盘"的问题集中到一处。

背景：Windows 上系统临时目录不可用（受限账户、沙箱、杀毒软件拦截）时，
jieba 首次分词会调用 ``tempfile.mkstemp`` 逐个尝试上万个候选文件名，
表现就是程序"卡住不动"。本模块先找一个可写目录；找不到就跳过缓存写盘，
只把词典建在内存里，功能不受影响。
"""
from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path


def writable_dir(path: str | Path) -> Path | None:
    """返回可写的目录（不存在则尝试创建），不可写返回 None。"""
    try:
        target = Path(path)
        target.mkdir(parents=True, exist_ok=True)
        probe = target / f".write_probe_{os.getpid()}"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return target
    except OSError:
        return None


def candidate_temp_dirs() -> list[Path]:
    """按优先级给出候选临时目录：系统临时目录 > 程序目录 > 用户目录 > 当前目录。"""
    candidates: list[Path] = []
    try:
        candidates.append(Path(tempfile.gettempdir()) / "img2chapter")
    except Exception:  # noqa: BLE001 - 系统临时目录不可用时 gettempdir 直接抛异常
        pass
    try:
        from .config import program_dir

        candidates.append(program_dir() / ".cache" / "tmp")
    except Exception:  # noqa: BLE001
        pass
    try:
        candidates.append(Path.home() / ".img2chapter" / "tmp")
    except Exception:  # noqa: BLE001
        pass
    candidates.append(Path.cwd() / ".cache" / "tmp")
    return candidates


def writable_temp_dir(*candidates: Path) -> Path | None:
    for candidate in candidates or tuple(candidate_temp_dirs()):
        found = writable_dir(candidate)
        if found is not None:
            return found
    return None


def prepare_jieba(jieba_module, userdicts: list[str] | None = None) -> None:
    """让 jieba 在只读/受限环境下也能正常分词，并加载项目自定义词典。

    ``userdicts`` 为空列表表示"不用自定义词典"；为 ``None`` 表示沿用
    :func:`set_userdicts` 设置过的默认值（pipeline 启动时会设置一次）。
    """
    if userdicts is not None:
        set_userdicts(userdicts)

    try:
        jieba_module.setLogLevel(logging.CRITICAL)  # 缓存写失败时不要刷屏
    except Exception:  # noqa: BLE001
        pass

    tmp_dir = writable_temp_dir()
    if tmp_dir is not None:
        jieba_module.dt.tmp_dir = str(tmp_dir)
        try:
            jieba_module.dt.check_initialized()
        except Exception:  # noqa: BLE001 - 缓存有问题也不影响后续分词
            pass
        _load_userdicts(jieba_module)
        return

    # 没有任何可写目录：避免 gettempdir 抛错 + 避免 mkstemp 长时间重试
    try:
        from .config import program_dir

        jieba_module.dt.tmp_dir = str(program_dir())
    except Exception:  # noqa: BLE001
        jieba_module.dt.tmp_dir = str(Path.cwd())

    original_mkstemp = tempfile.mkstemp

    def _blocked_mkstemp(*args, **kwargs):  # noqa: ANN002, ANN003
        raise PermissionError("临时目录不可写，跳过 jieba 词典缓存写盘")

    tempfile.mkstemp = _blocked_mkstemp  # type: ignore[assignment]
    try:
        jieba_module.dt.check_initialized()
    except Exception:  # noqa: BLE001 - 退回纯内存词典
        pass
    finally:
        tempfile.mkstemp = original_mkstemp  # type: ignore[assignment]
    _load_userdicts(jieba_module)


# ---------------------------------------------------------------------------
# jieba 自定义词典（用户词典）
# ---------------------------------------------------------------------------
_USERDICTS: list[Path] = []
_LOADED_SIGNATURE: tuple[str, ...] | None = None


def set_userdicts(paths) -> None:
    """登记要加载的 jieba 用户词典；相对路径按程序根目录解析。

    形如 ``["userdict/handwriting.txt"]``。文件不存在不报错（用户可以先不建）。
    """
    global _USERDICTS, _LOADED_SIGNATURE
    try:
        from .config import program_dir

        base = program_dir()
    except Exception:  # noqa: BLE001
        base = Path.cwd()
    resolved: list[Path] = []
    for item in paths or []:
        raw = str(item or "").strip()
        if not raw:
            continue
        path = Path(raw).expanduser()
        resolved.append(path if path.is_absolute() else base / path)
    if resolved != _USERDICTS:
        _USERDICTS = resolved
        _LOADED_SIGNATURE = None


def userdicts() -> list[Path]:
    """当前登记的词典文件（含不存在的）。"""
    return list(_USERDICTS)


def _load_userdicts(jieba_module) -> None:
    """把用户词典灌进 jieba；同一批文件只加载一次（重复加载会叠加词频）。"""
    global _LOADED_SIGNATURE
    if not _USERDICTS:
        return
    signature = []
    for path in _USERDICTS:
        try:
            stamp = path.stat().st_mtime_ns if path.is_file() else 0
        except OSError:
            stamp = 0
        signature.append(f"{path}|{stamp}")
    current = tuple(signature)
    if current == _LOADED_SIGNATURE:
        return
    for path in _USERDICTS:
        if not path.is_file():
            continue
        try:
            # 自己读一遍再交给 jieba：jieba.load_userdict 不认 "#" 注释行，
            # 会把 "#" 当成词条吃进词频表。这里把注释行剔掉。
            lines = []
            for raw in path.read_text(encoding="utf-8-sig").splitlines():
                text = raw.strip()
                if text and not text.startswith("#"):
                    lines.append(text)
            if lines:
                jieba_module.load_userdict(lines)
        except Exception as exc:  # noqa: BLE001 - 词典格式错误只提示，不中断识别
            logging.getLogger(__name__).warning("jieba 用户词典加载失败 %s：%s", path, exc)
    _LOADED_SIGNATURE = current
