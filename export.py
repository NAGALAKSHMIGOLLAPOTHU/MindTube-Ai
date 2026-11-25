"""
export.py
Handles exporting structured notes into PDF, DOCX (Word), and TXT formats.
"""

import io
import re
from typing import Optional
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from fpdf import FPDF


def export_to_txt(notes_markdown: str, video_title: str, channel_name: str = "") -> bytes:
    """Exports notes as a clean plain text file."""
    header = "=" * 70 + "\n"
    header += f"MINDTUBE AI - STRUCTURED VIDEO NOTES\n"
    header += f"Title: {video_title}\n"
    if channel_name:
        header += f"Channel: {channel_name}\n"
    header += "=" * 70 + "\n\n"
    
    # Strip some complex markdown symbols for pure text reading if needed, but preserve layout
    content = header + notes_markdown
    return content.encode("utf-8")


def _add_styled_heading(doc, text: str, level: int):
    """Adds a beautifully styled heading to python-docx."""
    p = doc.add_heading(text, level=level)
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    run = p.runs[0] if p.runs else p.add_run(text)
    if level == 1:
        run.font.color.rgb = RGBColor(30, 58, 138)  # Deep Indigo
        run.font.size = Pt(16)
        run.bold = True
    elif level == 2:
        run.font.color.rgb = RGBColor(14, 116, 144)  # Ocean Cyan / Teal
        run.font.size = Pt(13)
        run.bold = True
    else:
        run.font.color.rgb = RGBColor(55, 65, 81)   # Slate Gray
        run.font.size = Pt(11.5)
        run.bold = True
    return p


def _add_formatted_paragraph(doc, text: str, is_bullet: bool = False):
    """Adds a paragraph with support for **bold** inline Markdown tags."""
    p = doc.add_paragraph(style="List Bullet" if is_bullet else "Normal")
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15

    parts = re.split(r"(\*\*.*?\*\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**") and len(part) >= 4:
            run = p.add_run(part[2:-2])
            run.bold = True
            run.font.color.rgb = RGBColor(31, 41, 55)
        else:
            run = p.add_run(part)
            run.font.color.rgb = RGBColor(55, 65, 81)
    return p


def export_to_docx(notes_markdown: str, video_title: str, channel_name: str = "") -> bytes:
    """
    Generates a professionally styled Microsoft Word document (.docx)
    from markdown notes.
    """
    doc = docx.Document()

    # Set document margins (1 inch)
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    # Document Title Block
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_after = Pt(2)
    title_run = title_p.add_run(video_title)
    title_run.font.size = Pt(22)
    title_run.bold = True
    title_run.font.color.rgb = RGBColor(17, 24, 39)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_p.paragraph_format.space_after = Pt(16)
    sub_run = sub_p.add_run(f"Video Notes & Study Guide  •  MindTube AI  •  Creator: {channel_name or 'YouTube'}")
    sub_run.font.size = Pt(10)
    sub_run.italic = True
    sub_run.font.color.rgb = RGBColor(107, 114, 128)

    # Parse Markdown lines
    lines = notes_markdown.split("\n")
    in_table = False
    table_rows = []

    def flush_table():
        nonlocal in_table, table_rows
        if not table_rows:
            in_table = False
            return
        
        # Determine cols
        num_cols = max(len(r) for r in table_rows)
        table = doc.add_table(rows=len(table_rows), cols=num_cols)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False

        for row_idx, row_data in enumerate(table_rows):
            row_elem = table.rows[row_idx]
            for col_idx, cell_value in enumerate(row_data):
                if col_idx < num_cols:
                    cell = row_elem.cells[col_idx]
                    cell.text = cell_value.strip()
                    # Header formatting
                    if row_idx == 0:
                        shading_elm = parse_xml(r'<w:shd {} w:fill="E0E7FF"/>'.format(nsdecls('w')))
                        cell._tc.get_or_add_tcPr().append(shading_elm)
                        for p in cell.paragraphs:
                            for run in p.runs:
                                run.bold = True
                                run.font.color.rgb = RGBColor(30, 58, 138)
                    else:
                        if row_idx % 2 == 1:
                            shd = parse_xml(r'<w:shd {} w:fill="F9FAFB"/>'.format(nsdecls('w')))
                            cell._tc.get_or_add_tcPr().append(shd)

        doc.add_paragraph()  # spacer
        table_rows = []
        in_table = False

    for line in lines:
        stripped = line.strip()

        # Handle Markdown Table rows
        if stripped.startswith("|") and stripped.endswith("|"):
            cells = [c.strip() for c in stripped.split("|")[1:-1]]
            # Ignore separator lines like |---|---|
            if all(re.match(r"^:?-+:?$", c) for c in cells):
                continue
            table_rows.append(cells)
            in_table = True
            continue
        elif in_table:
            flush_table()

        if not stripped:
            continue

        if stripped.startswith("# "):
            # Main title is already handled at the top
            continue
        elif stripped.startswith("## "):
            _add_styled_heading(doc, stripped[3:], level=1)
        elif stripped.startswith("### "):
            _add_styled_heading(doc, stripped[4:], level=2)
        elif stripped.startswith("#### "):
            _add_styled_heading(doc, stripped[5:], level=3)
        elif stripped.startswith(("- ", "* ", "• ")):
            bullet_text = stripped[2:].strip()
            _add_formatted_paragraph(doc, bullet_text, is_bullet=True)
        elif re.match(r"^\d+\.\s", stripped):
            num_text = re.sub(r"^\d+\.\s", "", stripped)
            _add_formatted_paragraph(doc, num_text, is_bullet=True)
        else:
            _add_formatted_paragraph(doc, stripped, is_bullet=False)

    if in_table:
        flush_table()

    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer.getvalue()


def clean_text_for_pdf(text: str) -> str:
    """
    Cleans and converts Unicode text into Latin-1 compatible characters
    so fpdf standard core fonts (Helvetica) render cleanly without crashing.
    """
    if not text:
        return ""
    replacements = {
        "\u2014": " - ",   # em dash
        "\u2013": " - ",   # en dash
        "\u2018": "'",     # left single quote
        "\u2019": "'",     # right single quote
        "\u201c": '"',     # left double quote
        "\u201d": '"',     # right double quote
        "\u2026": "...",   # ellipsis
        "\u2022": "*",     # bullet
        "\u2192": "->",    # right arrow
        "\u2190": "<-",    # left arrow
        "\u2264": "<=",    # less than or equal
        "\u2265": ">=",    # greater than or equal
        "\u2260": "!=",    # not equal
        "\u00a0": " ",     # non-breaking space
    }
    for orig, rep in replacements.items():
        text = text.replace(orig, rep)
    # Strip emojis and unencodable characters for Latin-1 core fonts
    return text.encode("latin-1", "ignore").decode("latin-1")


class MindTubePDF(FPDF):
    """Custom styled PDF document with clean headers, footers, and page numbers."""
    def __init__(self, title_text: str):
        super().__init__()
        clean_title = clean_text_for_pdf(title_text)
        self.doc_title = clean_title[:60] + ("..." if len(clean_title) > 60 else "")

    def header(self):
        if self.page_no() > 1:
            self.set_font("Helvetica", "I", 8)
            self.set_text_color(128, 128, 128)
            self.cell(0, 8, f"MindTube AI Notes - {self.doc_title}", align="L")
            self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}/{{nb}}", align="C")


def export_to_pdf(notes_markdown: str, video_title: str, channel_name: str = "") -> bytes:
    """
    Generates a clean, readable PDF document using fpdf2.
    Cleans markdown formatting and creates structured headings, bullets, and tables.
    """
    pdf = MindTubePDF(video_title)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Cover / Header Banner
    pdf.set_fill_color(240, 244, 255)
    pdf.rect(10, 12, 190, 24, "F")

    pdf.set_y(15)
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(30, 58, 138)
    
    # Sanitize title for Latin-1 / standard core fonts
    safe_title = clean_text_for_pdf(video_title)
    pdf.cell(0, 8, safe_title, align="C", ln=True)

    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(100, 116, 139)
    safe_channel = clean_text_for_pdf(channel_name or "YouTube Creator")
    pdf.cell(0, 6, f"Generated by MindTube AI | Channel: {safe_channel}", align="C", ln=True)
    pdf.ln(8)

    lines = notes_markdown.split("\n")

    for raw_line in lines:
        line = clean_text_for_pdf(raw_line).strip()
        if not line:
            pdf.ln(2)
            continue

        if line.startswith("# "):
            continue  # Skip top title as header handles it
        elif line.startswith("## "):
            pdf.ln(4)
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(30, 58, 138)
            heading_text = line.replace("## ", "").replace("**", "")
            pdf.multi_cell(0, 7, heading_text)
            pdf.set_draw_color(220, 226, 235)
            pdf.line(pdf.get_x(), pdf.get_y(), pdf.get_x() + 190, pdf.get_y())
            pdf.ln(2)
        elif line.startswith("### "):
            pdf.ln(3)
            pdf.set_font("Helvetica", "B", 10.5)
            pdf.set_text_color(14, 116, 144)
            sub_heading = line.replace("### ", "").replace("**", "")
            pdf.multi_cell(0, 6, sub_heading)
            pdf.ln(1)
        elif line.startswith(("- ", "* ", "• ")) or re.match(r"^\d+\.\s", line):
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(51, 65, 85)
            clean_item = re.sub(r"^[-*•\d\.]+\s*", "", line)
            # Remove markdown bold/italic tags for plain PDF cell
            clean_item = clean_item.replace("**", "").replace("*", "")
            pdf.set_x(15)
            pdf.multi_cell(180, 5.5, f">  {clean_item}")
        elif line.startswith("|") and line.endswith("|"):
            # Simple table row rendering
            cols = [c.strip().replace("**", "") for c in line.split("|")[1:-1]]
            if all(re.match(r"^:?-+:?$", c) for c in cols):
                continue
            pdf.set_font("Helvetica", "B" if "Term" in cols or "Definition" in cols else "", 8.5)
            pdf.set_text_color(30, 41, 59)
            col_w = 180 / max(1, len(cols))
            for c in cols:
                pdf.cell(col_w, 6, c[:40], border=1)
            pdf.ln(6)
        else:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(51, 65, 85)
            clean_para = line.replace("**", "").replace("*", "")
            pdf.multi_cell(0, 5.5, clean_para)
            pdf.ln(1)

    pdf_bytes = bytes(pdf.output())
    return pdf_bytes
