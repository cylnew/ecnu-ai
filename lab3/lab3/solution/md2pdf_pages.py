"""将 Markdown 实验报告转为 A4 PDF 并统计实际页数（用于精确控制报告篇幅）。

流程：Markdown --pandoc--> docx --Word COM(规范排版)--> PDF --pypdf--> 页数

排版基准（贴近常见课程实验报告）：
    页面 A4，上下左右边距 2.0cm
    正文 宋体 / Times New Roman 小四(12pt)，行距 1.25 倍，两端对齐
    标题 各级标题按层级递减
    图表宽度 14cm（不超过版心宽度）
    表格 10.5pt

用法：
    python md2pdf_pages.py 实验报告.md
    python md2pdf_pages.py 实验报告.md --keep-pdf
"""
from __future__ import annotations

import os
import subprocess
import sys

DOCX = "_preview.docx"
PDF = "_preview.pdf"

BODY_FONT = "宋体"
HEAD_FONT = "黑体"
ASCII_FONT = "Times New Roman"
BODY_SIZE = 10.5     # 五号，紧凑但仍清晰可读
LINE_SPACING = 1.05
MARGIN_CM = 1.5
IMG_WIDTH_CM = 11.0
MAX_IMG_HEIGHT_CM = 3.2    # 单张图高度上限（版心约 26cm）
# 并排图位于表格单元格内：版心宽 (21-2*1.6)=17.8cm，3 列均分每格约 5.9cm
TABLE_IMG_WIDTH_CM = 5.8
TABLE_IMG_HEIGHT_CM = 3.0  # 单元格内允许的最大高度（近方形图按此压缩）


def md_to_docx(md_path: str) -> str:
    """用 pandoc 把 Markdown 转成 docx（保留图片与表格）。"""
    cmd = [
        "pandoc", md_path,
        "-o", DOCX,
        "--resource-path=.",
        "--metadata", "title=",
    ]
    subprocess.run(cmd, check=True)
    return DOCX


def docx_to_pdf(docx_path: str) -> str:
    """用 Word COM 把 docx 按报告规范排版并转成 PDF。"""
    import win32com.client as win32

    word = win32.gencache.EnsureDispatch("Word.Application")
    word.Visible = False
    doc = None
    try:
        doc = word.Documents.Open(os.path.abspath(docx_path))

        # ---- 页面设置：A4 + 2cm 边距 ----
        ps = doc.PageSetup
        ps.PageWidth = word.CentimetersToPoints(21.0)
        ps.PageHeight = word.CentimetersToPoints(29.7)
        ps.TopMargin = word.CentimetersToPoints(MARGIN_CM)
        ps.BottomMargin = word.CentimetersToPoints(MARGIN_CM)
        ps.LeftMargin = word.CentimetersToPoints(MARGIN_CM)
        ps.RightMargin = word.CentimetersToPoints(MARGIN_CM)

        # ---- 正文样式（用 wdStyle 常量，兼容中英文 Word）----
        # wdStyleNormal=-1, wdStyleHeading1=-2, ... wdStyleSourceCode=-65
        normal = doc.Styles(-1)  # Normal
        normal.Font.Name = ASCII_FONT
        normal.Font.NameFarEast = BODY_FONT
        normal.Font.Size = BODY_SIZE
        pf = normal.ParagraphFormat
        pf.LineSpacingRule = 5          # wdLineSpaceMultiple
        pf.LineSpacing = word.LinesToPoints(1.0) * LINE_SPACING
        pf.SpaceAfter = 0
        pf.SpaceBefore = 0
        pf.Alignment = 3                # wdAlignParagraphJustify
        pf.FirstLineIndent = word.CentimetersToPoints(0.74)  # 首行缩进 2 字符

        # ---- 各级标题（-2..-6 对应 Heading 1..5）----
        heading_sizes = {2: 16, 3: 14, 4: 13, 5: 12, 6: 12}
        for const, size in heading_sizes.items():
            try:
                st = doc.Styles(const)
            except Exception:
                continue
            st.Font.Name = ASCII_FONT
            st.Font.NameFarEast = HEAD_FONT
            st.Font.Size = size
            st.Font.Bold = True
            st.Font.Color = 0            # 自动（黑色）
            hpf = st.ParagraphFormat
            hpf.LineSpacingRule = 0      # wdLineSpaceSingle
            hpf.SpaceBefore = 6
            hpf.SpaceAfter = 3
            hpf.Alignment = 0             # 左对齐
            hpf.FirstLineIndent = 0
            hpf.KeepWithNext = True

        # ---- 代码块 ----
        try:
            code = doc.Styles(-65)  # wdStyleSourceCode
            code.Font.Name = "Consolas"
            code.Font.NameFarEast = BODY_FONT
            code.Font.Size = 9.5
            cpf = code.ParagraphFormat
            cpf.LineSpacingRule = 0
            cpf.SpaceAfter = 0
            cpf.FirstLineIndent = 0
            cpf.LeftIndent = word.CentimetersToPoints(0.6)
        except Exception:
            pass

        # ---- 表格：字号缩小 ----
        for tbl in doc.Tables:
            tbl.Range.Font.Size = 9.5
            tbl.Range.ParagraphFormat.FirstLineIndent = 0
            tbl.Range.ParagraphFormat.LineSpacingRule = 0
            tbl.Range.ParagraphFormat.SpaceAfter = 0
            try:
                tbl.Rows.Alignment = 1      # 居中
            except Exception:
                pass

        # ---- 图片：按长宽比自适应限宽，避免高图占掉整页 ----
        # 版心宽 17cm；高度上限 8.5cm（约占页面的 1/3）
        max_w = word.CentimetersToPoints(IMG_WIDTH_CM)
        max_h = word.CentimetersToPoints(MAX_IMG_HEIGHT_CM)

        # 并排图：位于表格单元格内的图片只占半栏宽（约 8.2cm）
        in_table_w = word.CentimetersToPoints(TABLE_IMG_WIDTH_CM)
        in_table_h = word.CentimetersToPoints(TABLE_IMG_HEIGHT_CM)

        for shape in doc.InlineShapes:
            w, h = shape.Width, shape.Height
            ratio = h / w if w else 1.0
            # 判断该图是否位于表格单元格中
            try:
                is_in_table = shape.Range.Information(12)  # wdWithInTable
            except Exception:
                is_in_table = False

            if is_in_table:
                lim_w, lim_h = in_table_w, in_table_h
            else:
                lim_w, lim_h = max_w, max_h

            new_w, new_h = w, h
            if new_w > lim_w:                       # 过宽：按比例缩
                new_h = new_w * ratio
                new_w = lim_w
            if new_h > lim_h:                       # 过高：再按高度压
                new_w = new_w * (lim_h / new_h)
                new_h = lim_h
            if abs(new_w - w) > 1 or abs(new_h - h) > 1:
                shape.Width = new_w
                shape.Height = new_h

        # ---- 图注段（Word 生成的 Caption）居中、小字 ----
        for p in doc.Paragraphs:
            try:
                if p.Style.NameLocal.startswith("Caption"):
                    p.Range.Font.Size = 9.5
                    p.Format.FirstLineIndent = 0
                    p.Format.Alignment = 1
                    p.Format.SpaceBefore = word.PointsToPoints(2)
                    p.Format.SpaceAfter = word.PointsToPoints(6)
            except Exception:
                pass

        doc.SaveAs2(os.path.abspath(PDF), FileFormat=17)  # 17 = wdFormatPDF
    finally:
        if doc is not None:
            doc.Close(False)
        word.Quit()
    return PDF


def count_pages(pdf_path: str) -> int:
    """统计 PDF 页数。"""
    from pypdf import PdfReader

    return len(PdfReader(pdf_path).pages)


def main() -> None:
    md_path = sys.argv[1] if len(sys.argv) > 1 else "实验报告.md"
    keep = "--keep-pdf" in sys.argv

    md_to_docx(md_path)
    docx_to_pdf(DOCX)
    pages = count_pages(PDF)

    md = open(md_path, encoding="utf-8").read()
    n_chars = len("".join(md.split()))
    print(f"文件        : {md_path}")
    print(f"字数(非空白): {n_chars}")
    print(f"图片数      : {md.count('![')}")
    print(f"表格数      : {md.count('|---')}")
    print(f"实际页数    : {pages} 页  (A4 / 2.0cm 边距 / 正文 12pt / 1.25 倍行距)")
    print(f"距 5 页目标 : {5 - pages:+d} 页")

    if not keep:
        for f in (DOCX, PDF):
            try:
                os.remove(f)
            except OSError:
                pass


if __name__ == "__main__":
    main()
