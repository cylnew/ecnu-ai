"""将 Markdown 报告中的图片重排为紧凑的并排网格，压缩版面高度。

pandoc 的 Markdown 表格可内嵌图片。用「N 列 × M 行」的表格把多张图并排，
再在 Word 中把每张图缩到单元格宽度，即可把原本纵向堆叠的图压成几行。

关键点：图注与图片必须成对绑定后再排序，否则排版后会出现
「图 X 的注跑到图 Y 上面」的错位。

用法：
    python pair_figures.py 实验报告.md
"""
from __future__ import annotations

import re
import sys

IMG_RE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)\s*$")
# 图注：以 **图 N-M** 开头（行首可有空白）
CAP_RE = re.compile(r"^\*\*图[\s\u3000]*([\d\-]+)[^*]*\*\*")
# 图注里可能夹带正文尾巴，需要在下一个空行/块级元素处截断
TAIL_CUT = re.compile(r'(?=\n\s*\n|\n\s*\|)')


def parse_caption(line: str) -> tuple[str, str] | None:
    """拆分图注行：('**图 3-1　标题**', '（补充说明）')。

    图注后面若跟着正文分析（不在 ** 内），返回的说明部分会被保留在正文中，
    避免整行被当作图注删除而丢失分析内容。
    """
    s = line.strip()
    m = CAP_RE.match(s)
    if not m:
        return None
    return m.group(0), s[m.end():].strip()


def caption_number(line: str) -> str | None:
    m = CAP_RE.match(line.strip())
    return m.group(1) if m else None


def collect_pairs(md: str) -> list[dict]:
    """扫描全文，把每张图片与其图注配成一对。

    配对策略（按可靠性排序）：
      1. 图注中显式写出的图片路径（如 ![](path) 与图注同段）；
      2. 图注出现在图片之前 —— 取最近的、尚未使用的图注；
      3. 图注出现在图片之后 —— 取紧接其后的第一个图注。
    """
    lines = md.split("\n")

    # 先找出所有图注行及其编号
    # 元组含义：(行号, 编号, 图注本体, 整行原文, 图注后的尾随正文)
    caps = []
    for i, ln in enumerate(lines):
        p = parse_caption(ln)
        if p:
            caps.append((i, caption_number(ln), p[0], ln.strip(), p[1]))
    cap_by_num = {}
    for c in caps:
        cap_by_num.setdefault(c[1], c)

    used_caps = set()
    pairs = []
    for i, ln in enumerate(lines):
        m = IMG_RE.match(ln.strip())
        if not m:
            continue
        path = m.group('path')
        num = None
        # 从 alt 文本里找图号，例如 "E5 曲线" -> 无；"图 3-2" -> 有
        am = re.search(r'图\s*([\d\-]+)', m.group('alt'))
        if am:
            num = am.group(1)

        cap = None
        if num and num in cap_by_num and cap_by_num[num][0] not in used_caps:
            cap = cap_by_num[num]
        else:
            # 向前找最近的未使用图注（跨越空行，允许中间有正文）
            for c in caps:
                if c[0] < i and c[0] not in used_caps:
                    cap = c
                    break
            if cap is None:
                # 向后找最近的未使用图注
                for c in caps:
                    if c[0] > i and c[0] not in used_caps:
                        cap = c
                        break
        if cap is not None:
            used_caps.add(cap[0])
        pairs.append({
            'alt': m.group('alt'),
            'path': path,
            'cap_line': cap[0] if cap else None,
            'cap_text': cap[2] if cap else None,
            'cap_full': cap[3] if cap else None,
            'cap_tail': (cap[4] if cap else None),
            'img_line': i,
        })
    return pairs


def _aspect(path: str) -> float:
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size[1] / im.size[0]
    except Exception:
        return 1.0


def build_grid(md: str, cols: int = 3) -> tuple[str, int]:
    """把文中所有图片收进一个 cols 列的表格；正文文字保持原样。"""
    lines = md.split("\n")
    pairs = collect_pairs(md)
    if not pairs:
        return md, 0

    # 从正文中移除所有图片行与图注行。
    # 图注行若带有尾随正文（图注本身之外的说明文字），只把图注部分替换为
    # 尾随正文并保留该行——否则整行被删会连同分析文字一起丢失。
    drop = {p['img_line'] for p in pairs}
    kept = []
    cap_by_line = {p['cap_line']: p for p in pairs if p['cap_line'] is not None}
    for i, ln in enumerate(lines):
        if i in drop:
            continue
        p = cap_by_line.get(i)
        if p is not None:
            tail = p.get('cap_tail') or ""
            if tail:
                kept.append(tail)
            continue
        kept.append(ln)

    # 按长宽比排序「图片+图注」整对，使同一行的图高度接近
    pairs.sort(key=lambda p: _aspect(p['path']))

    # 生成网格表格：每行 cols 张图，每张图下方紧跟自己的图注
    grid = ["| " + " | ".join([""] * cols) + " |",
            "|" + "|".join(["---"] * cols) + "|"]
    for r in range(0, len(pairs), cols):
        row = pairs[r:r + cols]
        cells = []
        for p in row:
            cap = p['cap_text'] or " "
            cells.append(f"![{p['alt']}]({p['path']})<br>{cap}")
        while len(cells) < cols:
            cells.append(" ")
        grid.append("| " + " | ".join(cells) + " |")

    # 把网格插到「## 1. 实验设置」之前（正文前部版面较空，
    # 图片集中放置可避免正文末尾溢出到新的一页）
    text = "\n".join(kept)
    anchor = None
    for m in re.finditer(r'(?m)^## .*$', text):
        if '实验设置' in m.group():
            anchor = m.start()
            break
    if anchor is None:
        return text + "\n" + "\n".join(grid) + "\n", len(pairs)

    return text[:anchor] + "\n".join(grid) + "\n" + text[anchor:], len(pairs)


def main(path: str) -> None:
    md = open(path, encoding="utf-8").read()
    out, n = build_grid(md)
    out_path = path.replace(".md", "_并排图.md")
    open(out_path, "w", encoding="utf-8").write(out)
    print(f"网格排布 {n} 张图 -> {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "实验报告.md")
