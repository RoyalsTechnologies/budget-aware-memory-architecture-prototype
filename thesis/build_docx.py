"""Build the submission .docx from THESIS_UG.md using the university template.

The template supplies styles, fonts, margins, footers and the crest; only the
document body is regenerated. Captions carry SEQ fields so Word populates the
table of contents, list of figures and list of tables on update.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
TEMPLATE = Path.home() / "Downloads" / "Thesis or Project template_v2 (1).docx"
SOURCE = HERE / "THESIS_UG.md"
OUT = HERE / "BA-HAM_Thesis_UG.docx"
FIGURES = HERE / "figures"

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
NS = (
    f'{W} xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)
FIG_RID_BASE = 900
A4 = '<w:pgSz w:w="11906" w:h="16838"/>'
MARGINS = (
    '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
    '<!--x-->w:header="708" w:footer="708" w:gutter="0"/>'
).replace("<!--x-->", "")

FRONT_TITLES = {
    "DECLARATION",
    "ABSTRACT",
    "DEDICATION",
    "ACKNOWLEDGEMENT",
    "TABLE OF CONTENTS",
    "LIST OF FIGURES",
    "LIST OF TABLES",
    "LIST OF ABBREVIATIONS",
}


# ---------------------------------------------------------------- inline runs
def runs(text: str, *, bold=False, italic=False, size=None) -> str:
    """Convert **bold** / *italic* markdown into w:r runs."""
    out = []
    text = text.replace("\\*", "\x00")  # escaped asterisk is a literal character
    for piece in re.split(r"(\*\*.+?\*\*|\*[^*\n]+?\*|`[^`\n]+`)", text):
        if not piece:
            continue
        b, i, mono = bold, italic, False
        if piece.startswith("**") and piece.endswith("**"):
            piece, b = piece[2:-2], True
        elif piece.startswith("`") and piece.endswith("`"):
            piece, mono = piece[1:-1], True
        elif piece.startswith("*") and piece.endswith("*"):
            piece, i = piece[1:-1], True
        rpr = (
            '<w:rFonts w:ascii="Courier New" w:hAnsi="Courier New" w:cs="Courier New"/>'
            if mono
            else ""
        )
        if b:
            rpr += "<w:b/>"
        if i:
            rpr += "<w:i/>"
        if size:
            rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
        rpr = f"<w:rPr>{rpr}</w:rPr>" if rpr else ""
        piece = piece.replace("\x00", "*")
        out.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(piece)}</w:t></w:r>')
    return "".join(out)


def para(text="", *, style=None, align=None, indent=None, spacing_after=None,
         bold=False, italic=False, size=None, keep_next=False, hanging=None) -> str:
    p = []
    if style:
        p.append(f'<w:pStyle w:val="{style}"/>')
    if keep_next:
        p.append("<w:keepNext/>")
    # w:pPr children follow a schema-enforced order:
    # pStyle -> keepNext -> spacing -> ind -> jc
    if spacing_after is not None:
        p.append(f'<w:spacing w:after="{spacing_after}"/>')
    if indent is not None or hanging is not None:
        ind = f'w:left="{indent or 0}"'
        if hanging:
            ind += f' w:hanging="{hanging}"'
        p.append(f"<w:ind {ind}/>")
    if align:
        p.append(f'<w:jc w:val="{align}"/>')
    ppr = f"<w:pPr>{''.join(p)}</w:pPr>" if p else ""
    return f"<w:p>{ppr}{runs(text, bold=bold, italic=italic, size=size)}</w:p>"


def page_break() -> str:
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def field(instr: str, placeholder: str) -> str:
    return (
        "<w:p>"
        '<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
        f'<w:r><w:instrText xml:space="preserve">{escape(instr)}</w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f'<w:r><w:t xml:space="preserve">{escape(placeholder)}</w:t></w:r>'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        "</w:p>"
    )


def caption(kind: str, chapter: str, number: str, text: str) -> str:
    """Caption with a SEQ field so Word can build the list automatically."""
    seq = f"{kind}{chapter}"
    return (
        '<w:p><w:pPr><w:pStyle w:val="Caption"/><w:keepNext/></w:pPr>'
        f'<w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">{kind} {chapter}.</w:t></w:r>'
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        f'<w:r><w:instrText xml:space="preserve"> SEQ {seq} \\* ARABIC </w:instrText></w:r>'
        '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
        f'<w:r><w:rPr><w:b/></w:rPr><w:t>{number}</w:t></w:r>'
        '<w:r><w:fldChar w:fldCharType="end"/></w:r>'
        f'<w:r><w:t xml:space="preserve">. </w:t></w:r>'
        f"{runs(text)}"
        "</w:p>"
    )


def sect(num_fmt: str, start: int, *, footer_rid: str | None, title_pg=False) -> str:
    f = f'<w:footerReference w:type="default" r:id="{footer_rid}"/>' if footer_rid else ""
    t = "<w:titlePg/>" if title_pg else ""
    return (
        f"{f}{A4}{MARGINS}"
        f'<w:pgNumType w:fmt="{num_fmt}" w:start="{start}"/>'
        f'<w:cols w:space="708"/>{t}<w:docGrid w:linePitch="360"/>'
    )


def section_break(props: str) -> str:
    return f"<w:p><w:pPr><w:sectPr>{props}</w:sectPr></w:pPr></w:p>"


# --------------------------------------------------------------------- tables
def md_table(rows: list[list[str]]) -> str:
    cols = max(len(r) for r in rows)
    total = 9360  # A4 text width in DXA
    width = total // cols
    grid = "".join(f'<w:gridCol w:w="{width}"/>' for _ in range(cols))
    body = []
    for ri, row in enumerate(rows):
        cells = []
        for ci in range(cols):
            txt = row[ci] if ci < len(row) else ""
            shade = (
                '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if ri == 0 else ""
            )
            cells.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shade}</w:tcPr>'
                + para(txt, bold=(ri == 0), size=18, spacing_after=20)
                + "</w:tc>"
            )
        hdr = '<w:trPr><w:tblHeader/></w:trPr>' if ri == 0 else ""
        body.append(f"<w:tr>{hdr}{''.join(cells)}</w:tr>")
    return (
        "<w:tbl><w:tblPr><w:tblStyle w:val=\"TableGrid\"/>"
        f'<w:tblW w:w="{total}" w:type="dxa"/>'
        '<w:tblBorders>'
        '<w:top w:val="single" w:sz="4" w:color="auto"/>'
        '<w:left w:val="single" w:sz="4" w:color="auto"/>'
        '<w:bottom w:val="single" w:sz="4" w:color="auto"/>'
        '<w:right w:val="single" w:sz="4" w:color="auto"/>'
        '<w:insideH w:val="single" w:sz="4" w:color="auto"/>'
        '<w:insideV w:val="single" w:sz="4" w:color="auto"/>'
        "</w:tblBorders></w:tblPr>"
        f"<w:tblGrid>{grid}</w:tblGrid>{''.join(body)}</w:tbl>"
        + para(spacing_after=120)
    )


def image_para(cx_px: int, cy_px: int, rid: str, idx: int, name: str) -> str:
    display_in = 5.7
    cx = int(display_in * 914400)
    cy = int(cx * cy_px / cx_px)
    return (
        '<w:p><w:pPr><w:keepNext/><w:jc w:val="center"/></w:pPr><w:r><w:drawing>'
        f'<wp:inline distT="0" distB="0" distL="0" distR="0">'
        f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{900 + idx}" name="{name}"/>'
        "<a:graphic><a:graphicData "
        'uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        '<pic:pic><pic:nvPicPr><pic:cNvPr id="{900 + idx}" name="{name}"/>'
        "<pic:cNvPicPr/></pic:nvPicPr>"
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/>'
        "</a:stretch></pic:blipFill>"
        "<pic:spPr><a:xfrm><a:off x=\"0\" y=\"0\"/>"
        f'<a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )


def png_size(path: Path) -> tuple[int, int]:
    d = path.read_bytes()
    return int.from_bytes(d[16:20], "big"), int.from_bytes(d[20:24], "big")


# ---------------------------------------------------------------- md -> blocks
def blocks(md: str):
    lines = md.split("\n")
    i, out = 0, []
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s or s == "---":
            i += 1
            continue
        if s.startswith("!["):
            out.append(("image", re.search(r"\]\((.+?)\)", s).group(1)))
            i += 1
            continue
        if s.startswith("#"):
            lvl = len(s) - len(s.lstrip("#"))
            out.append((f"h{lvl}", s.lstrip("#").strip()))
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            out.append(("table", rows))
            continue
        m = re.match(r"\*\*(Table|Figure) (\d+|[A-Z])\.(\d+)\.\*\*\s*(.*)", s)
        if m:
            buf = [m.group(4)]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(
                r"^(\||#|>|!\[|\*\*(Table|Figure) )", lines[i].strip()
            ):
                buf.append(lines[i].strip())
                i += 1
            out.append(("caption", (m.group(1), m.group(2), m.group(3), " ".join(buf))))
            continue
        if s.startswith(">"):
            buf = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                buf.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(("quote", " ".join(buf)))
            continue
        m = re.match(r"^(\d+\.|-)\s+(.*)", s)
        if m:
            buf = [m.group(0)]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(
                r"^(\||#|>|!\[|\d+\.\s|-\s|\*\*(Table|Figure) )", lines[i].strip()
            ):
                buf.append(lines[i].strip())
                i += 1
            out.append(("li", " ".join(buf)))
            continue
        buf = [s]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
            r"^(\||#|>|!\[|\d+\.\s|-\s|\*\*(Table|Figure) )", lines[i].strip()
        ):
            buf.append(lines[i].strip())
            i += 1
        out.append(("p", " ".join(buf)))
    return out


# ------------------------------------------------------------------ title page
def title_page(logo_xml: str) -> str:
    def c(t="", **k):
        return para(t, align="center", **k)

    return "".join(
        [
            c("UNIVERSITY OF GHANA", bold=True, size=32, spacing_after=120),
            c("COLLEGE OF BASIC AND APPLIED SCIENCES", bold=True, size=26,
              spacing_after=240),
            (f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr>{logo_xml}</w:p>'
             if logo_xml else ""),
            c(spacing_after=240),
            c("BUDGET-AWARE MEMORY ARCHITECTURE FOR LONG-HORIZON AGENTIC SYSTEMS",
              bold=True, size=30, spacing_after=360),
            c("BY", size=24, spacing_after=240),
            c("ALEXANDER ADADE", bold=True, size=26, spacing_after=120),
            c("(ID: 22424693)", size=24, spacing_after=360),
            c("A THESIS SUBMITTED TO THE SCHOOL OF GRADUATE STUDIES IN PARTIAL "
              "FULFILLMENT OF THE AWARD OF DEGREE OF MASTER OF SCIENCE IN COMPUTER SCIENCE",
              size=24, spacing_after=360),
            c("DEPARTMENT OF COMPUTER SCIENCE", bold=True, size=26,
              spacing_after=360),
            c("OCTOBER, 2026", size=24),
        ]
    )


# ------------------------------------------------------------------------ main
def main() -> None:
    md = SOURCE.read_text(encoding="utf-8")
    tpl = zipfile.ZipFile(TEMPLATE)
    tpl_doc = tpl.read("word/document.xml").decode("utf-8")
    m = re.search(r"<w:drawing>.*?</w:drawing>", tpl_doc, re.S)
    logo = f"<w:r>{m.group(0)}</w:r>" if m else ""
    # Reuse the template's namespace declarations: the crest drawing references
    # wp14 and other Microsoft extension prefixes that a minimal set omits.
    root_attrs = re.search(r"<w:document\s(.*?)>", tpl_doc, re.S).group(1)
    for extra in ('xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"',
                  'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'):
        if extra.split("=")[0] + "=" not in root_attrs:
            root_attrs += " " + extra

    body: list[str] = [title_page(logo)]
    body.append(section_break(sect("lowerRoman", 1, footer_rid=None, title_pg=True)))

    bl = blocks(md)
    # drop the markdown title-page block (everything before DECLARATION)
    start = next(i for i, (k, v) in enumerate(bl) if k == "h1" and v == "DECLARATION")
    bl = bl[start:]

    in_body = in_refs = False
    images: list[Path] = []

    for kind, val in bl:
        if kind == "h1":
            if val.startswith("CHAPTER") and not in_body:
                # A sectPr applies to everything UP TO the paragraph carrying it,
                # so this break carries the FRONT MATTER's properties (roman,
                # starting at ii because the unnumbered title page is i). The
                # body's arabic numbering is carried by the final sectPr.
                body.append(section_break(sect("lowerRoman", 2, footer_rid="rId10")))
                in_body = True
            elif val in FRONT_TITLES or val.startswith(("CHAPTER", "APPENDIX")):
                body.append(page_break())
            elif val == "REFERENCES":
                body.append(page_break())
            in_refs = val == "REFERENCES"
            body.append(para(val, style="Heading1", align="center"))
            if val == "TABLE OF CONTENTS":
                body.append(field(' TOC \\o "1-3" \\h \\z \\u ',
                                  "Right-click here and choose Update Field."))
            elif val == "LIST OF FIGURES":
                for seq in ("Figure2", "Figure3", "Figure4"):
                    body.append(field(f' TOC \\h \\z \\c "{seq}" ',
                                      "Right-click here and choose Update Field."))
            elif val == "LIST OF TABLES":
                for seq in ("Table1", "Table2", "Table3", "Table4", "TableA", "TableB"):
                    body.append(field(f' TOC \\h \\z \\c "{seq}" ',
                                      "Right-click here and choose Update Field."))
        elif kind == "h2":
            body.append(para(val, style="Heading2"))
        elif kind == "h3":
            body.append(para(val, style="Heading3"))
        elif kind == "p" and in_refs:
            # APA 7: flush left with a 0.5-inch hanging indent
            body.append(para(val, align="left", indent=720, hanging=720))
        elif kind == "p":
            body.append(para(val, align="both"))
        elif kind == "li":
            body.append(para(val, align="both", indent=454))
        elif kind == "quote":
            body.append(para(val, align="center", italic=False, indent=454,
                             spacing_after=120))
        elif kind == "table":
            body.append(md_table(val))
        elif kind == "image":
            path = HERE / val
            images.append(path)
            w, h = png_size(path)
            body.append(image_para(w, h, f"rId{FIG_RID_BASE + len(images)}",
                                   len(images), path.name))
        elif kind == "caption":
            body.append(caption(*val))

    body.append(f"<w:sectPr>{sect('decimal', 1, footer_rid='rId10')}</w:sectPr>")
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        f"<w:document {root_attrs}><w:body>{''.join(body)}</w:body></w:document>"
    )

    rels = tpl.read("word/_rels/document.xml.rels").decode("utf-8")
    extra = "".join(
        f'<Relationship Id="rId{FIG_RID_BASE + i}" Type="http://schemas.openxmlformats.org/'
        f'officeDocument/2006/relationships/image" Target="media/{path.name}"/>'
        for i, path in enumerate(images, start=1)
    )
    rels = rels.replace("</Relationships>", extra + "</Relationships>")

    if OUT.exists():
        OUT.unlink()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as out:
        for item in tpl.infolist():
            if item.filename in ("word/document.xml", "word/_rels/document.xml.rels"):
                continue
            out.writestr(item, tpl.read(item.filename))
        out.writestr("word/document.xml", document)
        out.writestr("word/_rels/document.xml.rels", rels)
        for path in images:
            out.writestr(f"word/media/{path.name}", path.read_bytes())
    print(f"wrote {OUT}  ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
