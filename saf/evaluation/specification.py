"""Render the editable evaluation specification as a PDF.

Install the reports extra, then run ``python -m saf.evaluation.specification``.
The source document, not the PDF, is the editable specification.
"""

from __future__ import annotations

import argparse
import re
from html import escape
from pathlib import Path


def render_specification(source: Path, destination: Path) -> int:
    """Render the headings, tables, code and page breaks used in the spec.

    This intentionally supports the repository document's Markdown subset,
    rather than arbitrary Markdown or embedded HTML. Return the page count.
    """
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (
        PageBreak,
        Paragraph,
        Preformatted,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    navy = colors.HexColor("#132A3A")
    teal = colors.HexColor("#087F8C")
    pale = colors.HexColor("#F1F6F8")
    body = ParagraphStyle(
        "body", fontName="Helvetica", fontSize=9, leading=12, spaceAfter=7, textColor=navy
    )
    list_item = ParagraphStyle("list_item", parent=body, spaceAfter=2)
    headings = {
        1: ParagraphStyle(
            "title", parent=body, fontName="Helvetica-Bold", fontSize=20, leading=24, spaceAfter=12
        ),
        2: ParagraphStyle(
            "section",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=14,
            leading=18,
            spaceAfter=10,
        ),
        3: ParagraphStyle(
            "subsection",
            parent=body,
            fontName="Helvetica-Bold",
            fontSize=10,
            leading=13,
            spaceBefore=5,
        ),
    }
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10.3, spaceAfter=0)
    header = ParagraphStyle(
        "header", parent=cell, fontName="Helvetica-Bold", textColor=colors.white
    )
    mono = ParagraphStyle(
        "code",
        fontName="Courier",
        fontSize=7.4,
        leading=9.2,
        spaceAfter=10,
        backColor=pale,
        borderPadding=7,
    )

    def inline(value: str) -> str:
        value = escape(value)
        value = re.sub(r"`([^`]+)`", r'<font name="Courier" size="7.5">\1</font>', value)
        return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", value)

    def make_table(lines: list[str]):
        rows = [[v.strip() for v in line.strip().strip("|").split("|")] for line in lines]
        rows = [rows[0], *rows[2:]]
        columns = len(rows[0])
        widths = [142, 382] if columns == 2 else [524 / columns] * columns
        if columns == 3 and rows[0][0] == "Assumption":
            widths = [92, 206, 226]
        values = [
            [Paragraph(inline(v), header if n == 0 else cell) for v in row]
            for n, row in enumerate(rows)
        ]
        table = Table(values, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, pale]),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        return table

    story = []
    lines = Path(source).read_text().splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line == "<!-- PAGEBREAK -->":
            story.append(PageBreak())
            i += 1
        elif line.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i])
                i += 1
            if i == len(lines):
                raise ValueError("Unclosed code fence in specification.")
            story.append(Preformatted("\n".join(code), mono))
            i += 1
        elif line.startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            story.extend([make_table(block), Spacer(1, 8)])
        elif line.startswith("#"):
            depth = len(line) - len(line.lstrip("#"))
            story.append(Paragraph(inline(line[depth:].strip()), headings.get(depth, headings[3])))
            i += 1
        else:
            block = [line]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and not lines[i].startswith(("#", "|", "```", "<!--"))
            ):
                if re.match(r"^(?:\d+\. |[-*] )", lines[i]):
                    break
                block.append(lines[i])
                i += 1
            style = list_item if re.match(r"^(?:\d+\. |[-*] )", line) else body
            story.append(Paragraph(inline(" ".join(block)), style))

    def page_frame(canvas, document):
        canvas.setStrokeColor(teal)
        canvas.setLineWidth(3)
        canvas.line(44, 763, 568, 763)
        canvas.setFillColor(teal)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(44, 773, "SAF PROJECT / TESTING STAGE / EVALUATION SPECIFICATION 4.1")
        canvas.setFillColor(navy)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(
            44,
            23,
            "Corrlib forecast evaluations / explicit benchmarks / full PIT validation pending",
        )
        canvas.drawRightString(568, 23, str(document.page))

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(
        str(destination),
        pagesize=(612, 792),
        rightMargin=44,
        leftMargin=44,
        topMargin=43,
        bottomMargin=42,
        title="Testing stage: correlation evaluation specification",
        author="SAF correlation project",
    )
    document.build(story, onFirstPage=page_frame, onLaterPages=page_frame)
    return int(document.page)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("docs/evaluation_handoff.md"))
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/evaluation_spec/evaluation_handoff.pdf")
    )
    args = parser.parse_args()
    count = render_specification(args.source, args.output)
    print(f"Rendered {count} pages: {args.output.resolve()}")


if __name__ == "__main__":
    main()
