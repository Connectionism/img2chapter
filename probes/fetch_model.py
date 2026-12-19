"""从国内镜像下载 TrOCR 模型（一次性，之后全离线）。

用法::

    python probes/fetch_model.py                  # 下载默认模型到 models/trocr
    python probes/fetch_model.py --check          # 只检查本地文件是否齐
    python probes/fetch_model.py --model microsoft/trocr-large-printed --dest D:/models/trocr-large
    python probes/fetch_model.py --mirror https://hf-mirror.com
    python probes/fetch_model.py --plain          # 不用 huggingface_hub，逐个文件直下

说明
----
- 默认走 ``https://hf-mirror.com``（huggingface.co 的国内镜像），不需要科学上网。
- 优先用 ``huggingface_hub.snapshot_download``（断点续传、并发）；失败自动回退到
  ``urllib`` 逐文件下载 ``resolve/main/<file>``。
- 下载完会校验文件清单和总大小，缺文件会明确列出来。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "microsoft/trocr-base-printed"
DEFAULT_MIRROR = "https://hf-mirror.com"

# TrOCR 加载必需的文件（少一个都会在 from_pretrained 时报错）
REQUIRED = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
)
WEIGHTS = ("model.safetensors", "pytorch_model.bin")
# 权重文件下限，低于这个值基本可判定下载中断（base ≈ 1.3 GB，large ≈ 2.2 GB）
MIN_WEIGHT_BYTES = 300 * 1024 * 1024


def default_dest() -> Path:
    return Path(__file__).resolve().parent.parent / "models" / "trocr"


def human(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} GB"


def inspect(dest: Path) -> tuple[list[str], list[str], int]:
    """返回 (缺失的必需文件, 找到的权重文件, 总字节数)。"""
    missing = [name for name in REQUIRED if not (dest / name).is_file()]
    weights = [name for name in WEIGHTS if (dest / name).is_file()]
    total = 0
    if dest.is_dir():
        for path in dest.rglob("*"):
            if path.is_file():
                total += path.stat().st_size
    return missing, weights, total


def report(dest: Path) -> bool:
    missing, weights, total = inspect(dest)
    print(f"模型目录：{dest}")
    if not dest.is_dir():
        print("  [X] 目录不存在")
        return False
    print(f"  文件总大小：{human(total)}")
    if missing:
        print("  [X] 缺少：" + "、".join(missing))
    else:
        print("  [OK] 配置文件齐全")
    if not weights:
        print("  [X] 缺少权重文件（model.safetensors 或 pytorch_model.bin）")
        return False
    for name in weights:
        size = (dest / name).stat().st_size
        flag = "[OK]" if size >= MIN_WEIGHT_BYTES else "[X] "
        print(f"  {flag} 权重 {name}：{human(size)}")
        if size < MIN_WEIGHT_BYTES:
            print("      -> 文件偏小，可能没下完，删掉重下")
            return False
    return not missing


def download_snapshot(model: str, dest: Path, mirror: str, workers: int) -> None:
    os.environ["HF_ENDPOINT"] = mirror
    from huggingface_hub import snapshot_download  # type: ignore

    print(f"[snapshot_download] {model} -> {dest}  (mirror={mirror})")
    snapshot_download(
        repo_id=model,
        local_dir=str(dest),
        max_workers=workers,
    )


def _url(mirror: str, model: str, filename: str) -> str:
    return f"{mirror.rstrip('/')}/{model}/resolve/main/{filename}?download=true"


def download_plain(model: str, dest: Path, mirror: str) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    names = list(REQUIRED) + ["model.safetensors"]
    print(f"[urllib] 逐个文件下载 {model} -> {dest}")
    for name in names:
        target = dest / name
        if target.is_file() and target.stat().st_size > 0:
            print(f"  - {name} 已存在（{human(target.stat().st_size)}），跳过")
            continue
        url = _url(mirror, model, name)
        tmp = target.with_suffix(target.suffix + ".part")
        print(f"  -> {name} ...")
        start, mark = time.time(), -1.0
        req = urllib.request.Request(url, headers={"User-Agent": "img2chapter/0.1"})
        with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as fh:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if total and time.time() - mark > 1.0:
                    mark = time.time()
                    print(f"      {done * 100 / total:5.1f}%  {human(done)}/{human(total)}")
        tmp.replace(target)
        print(f"    ok {name}（{human(target.stat().st_size)}，{time.time() - start:.0f}s）")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="从镜像下载 TrOCR 模型")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF 仓库名")
    parser.add_argument("--dest", default=None, help="目标目录，默认 models/trocr")
    parser.add_argument("--mirror", default=DEFAULT_MIRROR, help="镜像地址")
    parser.add_argument("--check", action="store_true", help="只检查，不下载")
    parser.add_argument("--plain", action="store_true", help="不用 huggingface_hub")
    parser.add_argument("--workers", type=int, default=4, help="并发数（默认 4）")
    args = parser.parse_args(argv)

    dest = Path(args.dest).expanduser() if args.dest else default_dest()
    print(f"模型：{args.model}\n目标：{dest}\n镜像：{args.mirror}\n")

    if args.check:
        ok = report(dest)
        print("\n结论：" + ("可以使用" if ok else "还不完整，运行本脚本下载或缺文件可删掉重下"))
        return 0 if ok else 1

    if report(dest):
        print("\n已完整，无需下载。")
        return 0

    try:
        if args.plain:
            download_plain(args.model, dest, args.mirror)
        else:
            download_snapshot(args.model, dest, args.mirror, args.workers)
    except Exception as exc:  # noqa: BLE001 - 一律回退到直下
        print(f"\n[snapshot_download 失败] {type(exc).__name__}: {exc}")
        print("回退到逐文件下载…\n")
        try:
            download_plain(args.model, dest, args.mirror)
        except Exception as exc2:  # noqa: BLE001
            print(f"\n[下载失败] {type(exc2).__name__}: {exc2}")
            print("可以手动用浏览器打开下面的链接，把文件存到目标目录：")
            print(f"  {args.mirror}/{args.model}/tree/main")
            return 2

    print()
    ok = report(dest)
    if ok:
        print("\n完成。下一步：")
        print("  E:\\anaconda\\envs\\LEARN\\python.exe run_cli.py probe   # 应显示“已找到”")
    return 0 if ok else 1


def _tee_output(path: Path) -> None:
    """把输出同时写一份到日志：窗口被关掉时，日志还能留下来看原因。"""
    import io
    import sys as _sys

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", encoding="utf-8", errors="replace")

    class _Tee(io.TextIOBase):
        def __init__(self, stream, sink):
            self.stream = stream
            self.sink = sink

        def write(self, data):  # type: ignore[no-untyped-def]
            self.sink.write(data)
            self.sink.flush()
            return self.stream.write(data)

        def flush(self):  # type: ignore[no-untyped-def]
            self.sink.flush()
            self.stream.flush()

    _sys.stdout = _Tee(_sys.stdout, handle)  # type: ignore[assignment]
    _sys.stderr = _Tee(_sys.stderr, handle)  # type: ignore[assignment]
    print(f"日志：{path}")


if __name__ == "__main__":
    _tee_output(Path(__file__).resolve().parent.parent / "logs" / "model_download.log")
    sys.exit(main())
