"""Build the IJHSR submission (.docx) from main_ijhsr.tex inside the official template.

Usage, from paper/ijhsr:  python build_docx.py
Needs pandoc (3.x) and python-docx. Output: Wang_Ray.docx
The template is IJHSR's own research article template, downloaded from
https://terra-docs.s3.us-east-2.amazonaws.com/IJHSR/IJHSR_Research_Template.docx
"""
import copy
import re
import subprocess
import tempfile
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "template" / "IJHSR_Research_Template.docx"
CSL = HERE / "template" / "american-chemical-society.csl"
OUT = HERE / "Wang_Ray.docx"

EQ_NUMBERS = {"eq:phi": "1", "eq:ce": "2", "eq:delta": "3", "eq:qstar": "4"}


def prepare_inputs(tmp: Path) -> tuple[Path, Path]:
    tex = (HERE / "main_ijhsr.tex").read_text()
    title = re.search(r"\\fontsize\{16\}\{19\}\\bfseries (.*?)\\par\}", tex).group(1)
    front = tex.split("\\section{Abstract}", 1)[0]
    body = "\\section{Abstract}" + tex.split("\\section{Abstract}", 1)[1]
    for key, num in EQ_NUMBERS.items():
        body = body.replace(f"equation~\\ref{{{key}}}", f"Equation {num}")
        body = body.replace(f"\\ref{{{key}}}", num)
    # Glossary: a bold term followed by its definition, one paragraph each.
    body = re.sub(
        r"\\item\[(.*?):\]\s*(.*)",
        lambda m: f"\\textbf{{{m.group(1)}:}} {m.group(2)}\n",
        body,
    )
    body = re.sub(r"\\begin\{description\}.*?\n", "", body)
    body = body.replace("\\end{description}", "")
    # Plain numbers are set as text (with a true minus sign) rather than as math.
    body = re.sub(r"\$([-+]?)(\d[\d.]*(?:\{,\}\d+)*)\$",
                  lambda m: ("\u2212" if m.group(1) == "-" else m.group(1)) + m.group(2).replace("{,}", ","), body)
    body = body.replace("$-$", "\u2212")
    body = re.sub(r"\\cmidrule\(lr\)\{[^}]*\}", "", body)
    # Pandoc places the reference list at the end; the Authors section is added after it later.
    body = body.split("\\bibliographystyle{achemso}")[0] + "\\section{References}\n\n\\end{document}\n"
    src = tmp / "body.tex"
    src.write_text("\\documentclass{article}\n\\usepackage{amsmath}\n\\begin{document}\n" + body)
    bib = (HERE / "references_ijhsr.bib").read_text()
    bib = re.sub(r"@Control\{.*?\n\}", "", bib, flags=re.S)
    bib = bib.replace("\\%", "%").replace("%20-%20", "%20%2D%20")
    # Keep corporate names whole so "and" inside them is not read as two authors.
    bib = re.sub(r"(institution\s*=\s*)\{([^{}]*)\}", r"\1{{\2}}", bib)
    bibf = tmp / "refs.bib"
    bibf.write_text(bib)
    (tmp / "front.txt").write_text(title + "\n" + front)
    return src, bibf


def set_font(run, size=None, bold=None, italic=None):
    run.font.name = "Arial"
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        fonts.set(qn(attr), "Arial")
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic


def number_equations(doc):
    n = 0
    for p in doc.paragraphs:
        para = p._element.find(qn("m:oMathPara"))
        if para is None:
            continue
        n += 1
        omath = para.find(qn("m:oMath"))
        para.getparent().remove(para)
        tab1 = OxmlElement("w:r")
        tab1.append(OxmlElement("w:tab"))
        p._element.append(tab1)
        p._element.append(omath)
        r = p.add_run()
        r.add_tab()
        r.add_text(f"({n})")
        set_font(r, 10)
        ts = p.paragraph_format.tab_stops
        ts.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.CENTER)
        ts.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
        p.style = doc.styles["Normal"]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT


def border(el, side, sz=8):
    b = OxmlElement(f"w:{side}")
    b.set(qn("w:val"), "single")
    b.set(qn("w:sz"), str(sz))
    b.set(qn("w:space"), "0")
    b.set(qn("w:color"), "000000")
    el.append(b)


def style_tables(doc):
    for t in doc.tables:
        tblPr = t._element.tblPr
        for old in tblPr.findall(qn("w:tblBorders")):
            tblPr.remove(old)
        borders = OxmlElement("w:tblBorders")
        border(borders, "top", 12)
        border(borders, "bottom", 12)
        tblPr.append(borders)
        jc = OxmlElement("w:jc")
        jc.set(qn("w:val"), "center")
        tblPr.append(jc)
        for i, row in enumerate(t.rows):
            for j, cell in enumerate(row.cells):
                if i == 0:
                    tcPr = cell._element.get_or_add_tcPr()
                    tb = OxmlElement("w:tcBorders")
                    border(tb, "bottom", 6)
                    tcPr.append(tb)
                for p in cell.paragraphs:
                    p.style = doc.styles["Normal"]
                    p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.space_before = Pt(2)
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
                    for r in p.runs:
                        set_font(r, 9, bold=(i == 0))


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        src, bib = prepare_inputs(tmp)
        raw = tmp / "raw.docx"
        subprocess.run(
            ["pandoc", str(src), "-f", "latex", "-t", "docx", "--citeproc",
             f"--bibliography={bib}", f"--csl={CSL}", f"--reference-doc={TEMPLATE}",
             f"--resource-path={HERE}", "-o", str(raw)],
            check=True,
        )
        title, front = (tmp / "front.txt").read_text().split("\n", 1)
        doc = docx.Document(str(raw))
    normal = doc.styles["Normal"]
    fig_n = tab_n = 0
    ids = {"Heading1": "Heading 1", "Heading2": "Heading 2", "ImageCaption": "Image Caption",
           "TableCaption": "Table Caption", "FirstParagraph": "First Paragraph", "BodyText": "Body Text",
           "Compact": "Compact", "Bibliography": "Bibliography", "CaptionedFigure": "Captioned Figure",
           "Figure": "Figure"}
    for p in list(doc.paragraphs):
        ppr = p._element.pPr
        sid = ppr.find(qn("w:pStyle")).get(qn("w:val")) if ppr is not None and ppr.find(qn("w:pStyle")) is not None else ""
        name = ids.get(sid, p.style.name)
        if name == "Heading 1":
            p.style = doc.styles["Style1"]
            for r in p.runs:
                set_font(r, 14, bold=True)
                r.font.color.rgb = RGBColor(0x00, 0x20, 0x60)
        elif name == "Heading 2":
            p.style = doc.styles["Style2"]
            for r in p.runs:
                set_font(r, 12, bold=True, italic=True)
            p.paragraph_format.space_after = Pt(8)
        elif name in ("Image Caption", "Table Caption"):
            is_fig = name == "Image Caption"
            if is_fig:
                fig_n += 1
                label = f"Figure {fig_n}. "
            else:
                tab_n += 1
                label = f"Table {tab_n}. "
            p.style = normal
            first = p.runs[0] if p.runs else p.add_run("")
            new = OxmlElement("w:r")
            p._element.insert(1 if p._element.pPr is not None else 0, new)
            run = docx.text.run.Run(new, p)
            run.text = label
            set_font(run, 11, bold=True)
            for r in p.runs[1:]:
                set_font(r, 11)
            p.paragraph_format.space_after = Pt(8)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        elif name in ("First Paragraph", "Body Text", "Compact", "Bibliography", "Captioned Figure", "Figure"):
            p.style = normal
            if name in ("Captioned Figure", "Figure"):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                set_font(r)
    for p in doc.paragraphs:
        m = re.match(r"^\((\d+)\)\s*", p.text)
        if m and p.runs:
            for r in p.runs:
                if r.text.startswith(f"({m.group(1)})"):
                    r.text = r.text.replace(f"({m.group(1)})", f"{m.group(1)}.", 1)
                    break
            p.paragraph_format.space_after = Pt(3)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for r in p.runs:
                set_font(r, 9)
    h = doc.add_paragraph("", style=doc.styles["Style1"])
    rr = h.add_run("Authors")
    set_font(rr, 14, bold=True)
    rr.font.color.rgb = RGBColor(0x00, 0x20, 0x60)
    bio = re.search(r"\\section\{Authors\}\s*(.*?)\s*\\end\{document\}", (HERE / "main_ijhsr.tex").read_text(), re.S).group(1)
    set_font(doc.add_paragraph(bio.strip(), style=normal).runs[0])
    number_equations(doc)
    style_tables(doc)

    # Title block at the top of the document, in the template's layout.
    first = doc.paragraphs[0]
    lines = [l for l in re.findall(r"^(.*?)\\par$", front, re.M) if "fontsize" not in l and "fbox" not in l]

    def clean(t):
        return re.sub(r"\\textsuperscript\{(.*?)\}", r"^\1^", t)

    tp = first.insert_paragraph_before("")
    tp.style = doc.styles["Style1"]
    r = tp.add_run(title)
    set_font(r, 16, bold=True)
    r.font.color.rgb = RGBColor(0x00, 0x20, 0x60)
    for line in lines:
        q = first.insert_paragraph_before("")
        q.style = normal
        parts = re.split(r"(\\textsuperscript\{.*?\})", line.strip())
        for part in parts:
            m = re.match(r"\\textsuperscript\{(.*?)\}", part)
            run = q.add_run(m.group(1) if m else part)
            set_font(run)
            if m:
                run.font.superscript = True
        q.paragraph_format.space_after = Pt(2)
    first.insert_paragraph_before("").style = normal

    doc.save(OUT)
    print("wrote", OUT, "figures", fig_n, "tables", tab_n)


if __name__ == "__main__":
    main()
