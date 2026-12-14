"""Small helpers to insert content into the official report template with python-docx."""
import re, textwrap, copy
import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

HEADER_FILL = "D9EAF7"
COUNT = {"Figure": 0, "Table": 0}

def _runs(par, text, size=None, bold=False, italic=False, font=None, color=None, highlight=False):
    text = text.replace("`", "")
    for i, chunk in enumerate(re.split(r"\*\*", text)):
        if not chunk: continue
        r = par.add_run(chunk); r.bold = bold or (i % 2 == 1); r.italic = italic
        if size: r.font.size = Pt(size)
        if font:
            r.font.name = font; r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), font)
        if color: r.font.color.rgb = RGBColor.from_string(color)
        if highlight:
            h = OxmlElement("w:highlight"); h.set(qn("w:val"), "yellow"); r._r.get_or_add_rPr().append(h)

def _shade(el_pr, fill):
    shd = OxmlElement("w:shd"); shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill); el_pr.append(shd)

class Cursor:
    """Insert paragraphs / tables / figures sequentially after an anchor element."""
    def __init__(self, document, anchor_el):
        self.doc, self.el = document, anchor_el
    def _add(self, el): self.el.addnext(el); self.el = el
    def p(self, text, style=None, align=None, size=None, italic=False, bold=False, after=6, before=0, highlight=False, keep_next=False):
        par = self.doc.add_paragraph(style=style); _runs(par, text, size, bold, italic, highlight=highlight)
        pf = par.paragraph_format; pf.space_after = Pt(after); pf.space_before = Pt(before)
        if keep_next: pf.keep_with_next = True
        if align == "center": par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == "justify": par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        self._add(par._p); return par
    def bullets(self, items, size=None):
        for it in items: self.p(it, style="List Bullet", size=size, after=2)
        self.p("", after=2)
    def numbered(self, items):
        for i, it in enumerate(items, 1): self.p(f"{i}. {it}", after=2)
        self.p("", after=2)
    def caption(self, kind, text):
        COUNT[kind] += 1; n = COUNT[kind]
        return self.p(f"**{kind} {n}:** {text}", align="center", size=9, italic=True, after=6, before=2, keep_next=(kind == "Table"))
    def image(self, path, width=6.4, caption=None):
        par = self.doc.add_paragraph(); par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        par.add_run().add_picture(str(path), width=Inches(width)); par.paragraph_format.space_after = Pt(2)
        par.paragraph_format.keep_with_next = bool(caption); self._add(par._p)
        if caption: self.caption("Figure", caption)
    def code(self, text, size=7.2, width=108):
        lines = []
        for ln in text.split("\n"):
            ind = len(ln) - len(ln.lstrip())
            lines += textwrap.wrap(ln, width, subsequent_indent=" " * (ind + 4), replace_whitespace=False, drop_whitespace=False) or [""]
        par = self.doc.add_paragraph(); pPr = par._p.get_or_add_pPr(); _shade(pPr, "F2F2F2")
        for i, ln in enumerate(lines):
            r = par.add_run(ln); r.font.name = "Courier New"; r.font.size = Pt(size)
            r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "Courier New")
            if i < len(lines) - 1: r.add_break()
        par.paragraph_format.space_after = Pt(6); self._add(par._p)
    def table(self, header, rows, widths, size=8.5, caption=None, align=None):
        if caption: self.caption("Table", caption)
        t = self.doc.add_table(rows=1 + len(rows), cols=len(header)); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for j, h in enumerate(header):
            c = t.rows[0].cells[j]; c.width = Inches(widths[j]); c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            _runs(c.paragraphs[0], str(h), size, bold=True); _shade(c._tc.get_or_add_tcPr(), HEADER_FILL)
        trPr = t.rows[0]._tr.get_or_add_trPr(); trPr.append(OxmlElement("w:tblHeader"))
        for i, row in enumerate(rows, 1):
            for j, v in enumerate(row):
                c = t.rows[i].cells[j]; c.width = Inches(widths[j])
                par = c.paragraphs[0]; par.paragraph_format.space_after = Pt(0)
                if align and align[j] == "c": par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                _runs(par, str(v), size)
            t.rows[i]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        self._add(t._tbl); self.p("", after=4); return t

def find_heading(document, text):
    for p in document.paragraphs:
        if p.style.name.startswith("Heading") and p.text.strip() == text: return p
    raise KeyError(text)

def replace_placeholder(document, heading_text, builder):
    """Insert content after the heading and drop the '[Enter ...]' placeholder paragraph that follows it."""
    h = find_heading(document, heading_text)
    nxt = h._p.getnext(); is_ph = nxt is not None and nxt.tag == qn("w:p") and "".join(nxt.itertext()).strip().startswith("[")
    cur = Cursor(document, h._p); builder(cur)
    if is_ph: nxt.getparent().remove(nxt)
    return cur
