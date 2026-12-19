"""只审查已有文本，不重跑 OCR。

用途：上次识别出来的 txt 已经在那儿了，想看看"审查步骤"会怎么改，或者想
先把文本过一遍再人工校对时用。

    python probes\\review_file.py output\\20261207_003239\\全文.txt
    python probes\\review_file.py 全文.txt --apply 全文.审查后.txt

输出（连到控制台）：
    [改] 突践 → 实践
    [建议] 条许 → 条件（…）

``--apply`` 会把"已采纳的改动"写成一个新文件，**不会**覆盖原文件。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from img2chapter.review import TextReviewer  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="审查一份已有 txt（不重跑 OCR）")
    parser.add_argument("path", help="文本文件路径（utf-8 或 utf-8-sig）")
    parser.add_argument("--apply", default="", help="把采纳的改动写成这个新文件")
    parser.add_argument("--max-window", type=int, default=4, help="片段最长字数")
    parser.add_argument("--min-freq", type=int, default=80, help="词的最低词频")
    args = parser.parse_args(argv)

    source = Path(args.path).expanduser()
    if not source.is_file():
        print(f"找不到文件：{source}", file=sys.stderr)
        return 2
    text = source.read_text(encoding="utf-8-sig", errors="replace")
    lines = text.split("\n")

    reviewer = TextReviewer({"min_freq": args.min_freq, "max_window": args.max_window})
    fixed_lines, issues = reviewer.review_lines(lines)

    applied = [i for i in issues if i.applied and i.original != i.replaced]
    suggested = [i for i in issues if not i.applied]
    notes = [i for i in issues if i.applied and i.original == i.replaced]

    for issue in applied:
        print(f"[改] {issue.original} → {issue.replaced}")
    for issue in suggested:
        print(f"[建议] {issue.original} → {issue.replaced}")
    for issue in notes:
        print(f"[需复核] {issue.original}")

    print(
        f"\n共 {len(lines)} 行：改 {len(applied)} 处，建议 {len(suggested)} 条，需复核 {len(notes)} 条。",
        file=sys.stderr,
    )

    if args.apply:
        target = Path(args.apply).expanduser()
        target.write_text("\n".join(fixed_lines), encoding="utf-8-sig")
        print(f"已写出：{target}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
