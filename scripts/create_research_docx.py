from pathlib import Path
import re
import struct
from zipfile import ZipFile, ZIP_DEFLATED
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research_paper.md"
TARGET = ROOT / "research_paper.docx"


def text_run(text, bold=False, italic=False):
    props = ""
    if bold or italic:
        parts = []
        if bold:
            parts.append("<w:b/>")
        if italic:
            parts.append("<w:i/>")
        props = f"<w:rPr>{''.join(parts)}</w:rPr>"
    return f"<w:r>{props}<w:t xml:space=\"preserve\">{escape(text)}</w:t></w:r>"


def paragraph(text="", style=None, align=None):
    ppr_parts = []
    if style:
        ppr_parts.append(f'<w:pStyle w:val="{style}"/>')
    if align:
        ppr_parts.append(f'<w:jc w:val="{align}"/>')
    ppr = f"<w:pPr>{''.join(ppr_parts)}</w:pPr>" if ppr_parts else ""
    return f"<w:p>{ppr}{text_run(text)}</w:p>"


def heading(text, level):
    style = "Title" if level == 1 else f"Heading{min(level, 3)}"
    return paragraph(text, style=style)


def page_break():
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def png_size(path):
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return 1200, 800
    return struct.unpack(">II", data[16:24])


def image_paragraph(rel_id, width_px, height_px, descr):
    max_width_emu = 5_800_000
    cx = max_width_emu
    cy = int(max_width_emu * height_px / max(width_px, 1))
    return f"""
<w:p>
  <w:pPr><w:jc w:val="center"/></w:pPr>
  <w:r>
    <w:drawing>
      <wp:inline distT="0" distB="0" distL="0" distR="0">
        <wp:extent cx="{cx}" cy="{cy}"/>
        <wp:docPr id="{rel_id[3:]}" name="{escape(descr)}"/>
        <a:graphic>
          <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
            <pic:pic>
              <pic:nvPicPr>
                <pic:cNvPr id="0" name="{escape(descr)}"/>
                <pic:cNvPicPr/>
              </pic:nvPicPr>
              <pic:blipFill>
                <a:blip r:embed="{rel_id}"/>
                <a:stretch><a:fillRect/></a:stretch>
              </pic:blipFill>
              <pic:spPr>
                <a:xfrm>
                  <a:off x="0" y="0"/>
                  <a:ext cx="{cx}" cy="{cy}"/>
                </a:xfrm>
                <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
              </pic:spPr>
            </pic:pic>
          </a:graphicData>
        </a:graphic>
      </wp:inline>
    </w:drawing>
  </w:r>
</w:p>
"""


def convert_inline(line):
    # Keep inline markdown readable in Word without needing a full markdown parser.
    return line.replace("**", "").replace("`", "")


def build_document(markdown):
    body = []
    images = []
    in_table = False
    for raw in markdown.splitlines():
        line = raw.rstrip()
        if not line:
            if in_table:
                body.append("</w:tbl>")
                in_table = False
            in_table = False
            body.append(paragraph())
            continue
        if "page-break-after" in line:
            if in_table:
                body.append("</w:tbl>")
                in_table = False
            body.append(page_break())
            continue
        if line in {"---", "***"}:
            body.append(paragraph())
            continue
        image_match = re.match(r"!\[(.*?)\]\((.*?)\)", line)
        if image_match:
            if in_table:
                body.append("</w:tbl>")
                in_table = False
            alt_text, raw_path = image_match.groups()
            img_path = (ROOT / raw_path).resolve()
            if img_path.exists():
                rel_id = f"rId{len(images) + 2}"
                width, height = png_size(img_path)
                images.append((rel_id, img_path, f"image{len(images) + 1}{img_path.suffix.lower()}"))
                body.append(image_paragraph(rel_id, width, height, alt_text or img_path.name))
            else:
                body.append(paragraph(f"Figure file not found: {raw_path}"))
            continue
        if line.startswith("# "):
            body.append(heading(convert_inline(line[2:].strip()), 1))
            continue
        if line.startswith("## "):
            body.append(heading(convert_inline(line[3:].strip()), 2))
            continue
        if line.startswith("### "):
            body.append(heading(convert_inline(line[4:].strip()), 3))
            continue
        if line.startswith("|"):
            if set(line.replace("|", "").replace(":", "").replace("-", "").strip()) == set():
                continue
            cells = [convert_inline(c.strip()) for c in line.strip("|").split("|")]
            row = "".join(
                "<w:tc><w:tcPr><w:tcW w:w=\"2400\" w:type=\"dxa\"/></w:tcPr>"
                f"{paragraph(cell)}</w:tc>"
                for cell in cells
            )
            if not in_table:
                body.append(
                    '<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/>'
                    '<w:tblBorders><w:top w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                    '<w:left w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                    '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                    '<w:right w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                    '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="999999"/>'
                    '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="999999"/></w:tblBorders>'
                    '</w:tblPr>'
                )
                in_table = True
            body.append(f"<w:tr>{row}</w:tr>")
            continue
        if in_table:
            body.append("</w:tbl>")
            in_table = False
        if line[0:3].strip().isdigit() and ". " in line[:5]:
            body.append(paragraph(convert_inline(line)))
            continue
        if line.startswith("- "):
            body.append(paragraph("• " + convert_inline(line[2:])))
            continue
        body.append(paragraph(convert_inline(line)))
    if in_table:
        body.append("</w:tbl>")

    sect = (
        '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" '
        'w:header="720" w:footer="720" w:gutter="0"/></w:sectPr>'
    )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document '
        'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
        f"<w:body>{''.join(body)}{sect}</w:body></w:document>"
    ), images


CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
</Types>
"""

RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""

STYLES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:pPr><w:spacing w:after="120" w:line="480" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="24"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:pPr><w:spacing w:after="240"/></w:pPr>
    <w:rPr><w:b/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="32"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:pPr><w:spacing w:before="240" w:after="120"/></w:pPr>
    <w:rPr><w:b/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="28"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading3">
    <w:name w:val="heading 3"/>
    <w:pPr><w:spacing w:before="180" w:after="100"/></w:pPr>
    <w:rPr><w:b/><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman"/><w:sz w:val="26"/></w:rPr>
  </w:style>
</w:styles>
"""


def main():
    markdown = SOURCE.read_text(encoding="utf-8")
    document, images = build_document(markdown)
    image_rels = "\n".join(
        f'  <Relationship Id="{rel_id}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        f'Target="media/{target_name}"/>'
        for rel_id, _, target_name in images
    )
    doc_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        f"{image_rels}\n"
        "</Relationships>\n"
    )
    with ZipFile(TARGET, "w", ZIP_DEFLATED) as docx:
        docx.writestr("[Content_Types].xml", CONTENT_TYPES)
        docx.writestr("_rels/.rels", RELS)
        docx.writestr("word/_rels/document.xml.rels", doc_rels)
        docx.writestr("word/styles.xml", STYLES)
        docx.writestr("word/document.xml", document)
        for _, img_path, target_name in images:
            docx.write(img_path, f"word/media/{target_name}")
    print(TARGET)


if __name__ == "__main__":
    main()
