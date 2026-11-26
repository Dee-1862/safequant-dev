# Render the experiment-log and paper-plan markdown files to PDF.
"""Generate PDFs from markdown files using reportlab."""
import re
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.lib.colors import HexColor
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted
)

W, H = A4
MARGIN = 20 * mm

styles = getSampleStyleSheet()
styles.add(ParagraphStyle('Body', parent=styles['Normal'], fontSize=10, leading=14, spaceAfter=6))
styles.add(ParagraphStyle('H1', fontSize=20, leading=24, spaceAfter=10, spaceBefore=16,
                           fontName='Helvetica-Bold', textColor=HexColor('#111111')))
styles.add(ParagraphStyle('H2', fontSize=15, leading=19, spaceAfter=8, spaceBefore=14,
                           fontName='Helvetica-Bold', textColor=HexColor('#222222')))
styles.add(ParagraphStyle('H3', fontSize=12, leading=16, spaceAfter=6, spaceBefore=10,
                           fontName='Helvetica-Bold', textColor=HexColor('#333333')))
styles.add(ParagraphStyle('H4', fontSize=11, leading=14, spaceAfter=4, spaceBefore=8,
                           fontName='Helvetica-Bold', textColor=HexColor('#444444')))
styles.add(ParagraphStyle('CodeBlock', fontName='Courier', fontSize=8, leading=10,
                           backColor=HexColor('#f0f0f0'), spaceAfter=8, spaceBefore=4,
                           leftIndent=10, rightIndent=10))
styles.add(ParagraphStyle('BulletItem', parent=styles['Body'], bulletIndent=10, leftIndent=24))
styles.add(ParagraphStyle('NumberItem', parent=styles['Body'], bulletIndent=10, leftIndent=24))
styles.add(ParagraphStyle('BoldLine', parent=styles['Body'], fontName='Helvetica-Bold'))
styles.add(ParagraphStyle('Cell', fontSize=8, leading=10))
styles.add(ParagraphStyle('CellBold', fontSize=8, leading=10, fontName='Helvetica-Bold'))

TABLE_STYLE = TableStyle([
    ('BACKGROUND', (0, 0), (-1, 0), HexColor('#e0e0e0')),
    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
    ('FONTSIZE', (0, 0), (-1, -1), 8),
    ('GRID', (0, 0), (-1, -1), 0.5, HexColor('#888888')),
    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [HexColor('#ffffff'), HexColor('#f5f5f5')]),
    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
    ('TOPPADDING', (0, 0), (-1, -1), 4),
    ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ('LEFTPADDING', (0, 0), (-1, -1), 4),
    ('RIGHTPADDING', (0, 0), (-1, -1), 4),
])


def fmt(text):
    """
    Markdown inline formatting to reportlab tags.

    Inputs:
        - text (str): Markdown text

    Outputs:
        - text (str): Escaped text with reportlab <b>/<i>/<font> tags
    """
    text = text.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
    text = re.sub(r'\*\*(.+?)\*\*', r'<b>\1</b>', text)
    text = re.sub(r'\*(.+?)\*', r'<i>\1</i>', text)
    text = re.sub(r'`(.+?)`', r'<font face="Courier" size="8">\1</font>', text)
    return text


def is_separator_row(line):
    """
    Check if a pipe-delimited line is a --- separator row.

    Inputs:
        - line (str): Markdown table line

    Outputs:
        - is_sep (bool): True for a separator row
    """
    return bool(re.match(r'^\s*\|[\s\-:|]+\|\s*$', line))


def parse_table_row(line):
    """
    Extract cells from a pipe-delimited row.

    Inputs:
        - line (str): Markdown table line

    Outputs:
        - cells (list[str]): Stripped cell texts
    """
    return [c.strip() for c in line.strip().strip('|').split('|')]


def build_table(rows):
    """
    Build a reportlab Table from row data (first row = header).

    Inputs:
        - rows (list[list[str]]): Table rows; short rows are padded in place

    Outputs:
        - t (Table): Styled reportlab table
    """
    avail = W - 2 * MARGIN
    ncols = len(rows[0])
    data = []
    for ri, row in enumerate(rows):
        if ri == 0:
            st = styles['CellBold']
        else:
            st = styles['Cell']
        # Pad row if needed
        while len(row) < ncols:
            row.append('')
        data.append([Paragraph(fmt(c), st) for c in row[:ncols]])

    # Auto-size columns
    widths = [avail / ncols] * ncols

    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TABLE_STYLE)
    return t


def parse(text):
    """
    Convert markdown text into a list of reportlab flowables.

    Inputs:
        - text (str): Markdown document

    Outputs:
        - elements (list): Paragraphs, tables, code blocks and spacers
    """
    lines = text.split('\n')
    elements = []
    i = 0
    in_code = False
    code_buf = []

    while i < len(lines):
        line = lines[i]

        # Code fences
        if line.strip().startswith('```'):
            if in_code:
                if code_buf:
                    elements.append(Preformatted('\n'.join(code_buf), styles['CodeBlock']))
                code_buf = []
                in_code = False
            else:
                in_code = True
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        # Markdown table: header row followed by separator row
        if '|' in line and i + 1 < len(lines) and is_separator_row(lines[i + 1]):
            rows = []
            rows.append(parse_table_row(line))
            i += 2  # skip header + separator
            while i < len(lines) and '|' in lines[i] and not is_separator_row(lines[i]):
                rows.append(parse_table_row(lines[i]))
                i += 1
            elements.append(Spacer(1, 3 * mm))
            elements.append(build_table(rows))
            elements.append(Spacer(1, 3 * mm))
            continue

        # Headings
        if line.startswith('#### '):
            elements.append(Paragraph(fmt(line[5:].strip()), styles['H4']))
            i += 1
            continue
        if line.startswith('### '):
            elements.append(Paragraph(fmt(line[4:].strip()), styles['H3']))
            i += 1
            continue
        if line.startswith('## '):
            elements.append(Paragraph(fmt(line[3:].strip()), styles['H2']))
            i += 1
            continue
        if line.startswith('# '):
            elements.append(Paragraph(fmt(line[2:].strip()), styles['H1']))
            i += 1
            continue

        # Numbered list
        m = re.match(r'^(\d+)\.\s+(.+)', line.strip())
        if m:
            elements.append(Paragraph(fmt(m.group(2)), styles['NumberItem'],
                                       bulletText=f'{m.group(1)}.'))
            i += 1
            continue

        # Bullet
        if line.strip().startswith('- '):
            elements.append(Paragraph(fmt(line.strip()[2:]), styles['BulletItem'],
                                       bulletText='\u2022'))
            i += 1
            continue

        # Bold-only line
        m = re.match(r'^\*\*(.+)\*\*$', line.strip())
        if m:
            elements.append(Paragraph(fmt(m.group(1)), styles['BoldLine']))
            i += 1
            continue

        # Horizontal rule
        if line.strip() in ('---', '***', '___'):
            elements.append(Spacer(1, 6 * mm))
            i += 1
            continue

        # Empty
        if not line.strip():
            elements.append(Spacer(1, 2 * mm))
            i += 1
            continue

        # Normal paragraph
        elements.append(Paragraph(fmt(line), styles['Body']))
        i += 1

    return elements


def convert(md_path, pdf_path):
    """
    Render one markdown file to a PDF file.

    Inputs:
        - md_path (str): Input markdown path
        - pdf_path (str): Output PDF path

    Outputs:
        - None
    """
    md = open(md_path, encoding='utf-8').read()
    doc = SimpleDocTemplate(
        pdf_path, pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN,
        topMargin=MARGIN, bottomMargin=MARGIN,
    )
    doc.build(parse(md))
    print(f'  ✓ {pdf_path}')


if __name__ == '__main__':
    files = [
        ('EXPERIMENT_LOG.md', 'EXPERIMENT_LOG.pdf'),
        ('PAPER_PLAN.md', 'PAPER_PLAN.pdf'),
    ]

    for md_path, pdf_path in files:
        try:
            convert(md_path, pdf_path)
        except Exception as e:
            print(f'  ✗ {md_path}: {e}')
