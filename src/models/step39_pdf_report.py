"""
=========================================================
TGSRN STEP 39 — PROFESSIONAL PDF RESEARCH REPORT
=========================================================

Converts:

    reports/TGSRN_Final_Research_Report.md

into:

    reports/TGSRN_Final_Research_Report.pdf

Also embeds the research figures generated in Step 35.

=========================================================
"""

from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle,
)
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    PageBreak,
    Image,
    Table,
    TableStyle,
    KeepTogether,
)
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REPORTS_DIR = PROJECT_ROOT / "reports"

FIGURES_DIR = REPORTS_DIR / "figures"

MARKDOWN_FILE = (
    REPORTS_DIR
    / "TGSRN_Final_Research_Report.md"
)

PDF_FILE = (
    REPORTS_DIR
    / "TGSRN_Final_Research_Report.pdf"
)


# =========================================================
# CHECK INPUT
# =========================================================

print()
print("=" * 90)
print("TGSRN STEP 39 — PROFESSIONAL PDF RESEARCH REPORT")
print("=" * 90)

if not MARKDOWN_FILE.exists():

    raise FileNotFoundError(
        f"Research report not found:\n"
        f"{MARKDOWN_FILE}\n\n"
        f"Run Step 38 first."
    )


# =========================================================
# FONT
# =========================================================

font_registered = False

font_candidates = [

    Path("C:/Windows/Fonts/arial.ttf"),

    Path("C:/Windows/Fonts/calibri.ttf"),

    Path("C:/Windows/Fonts/segoeui.ttf"),

]

for font_path in font_candidates:

    if font_path.exists():

        try:

            pdfmetrics.registerFont(
                TTFont(
                    "TGSRNFont",
                    str(font_path),
                )
            )

            font_registered = True

            print(
                f"Font loaded: {font_path}"
            )

            break

        except Exception:

            pass


if not font_registered:

    BASE_FONT = "Helvetica"
    BOLD_FONT = "Helvetica-Bold"

else:

    BASE_FONT = "TGSRNFont"
    BOLD_FONT = "TGSRNFont"


# =========================================================
# READ MARKDOWN
# =========================================================

markdown = MARKDOWN_FILE.read_text(
    encoding="utf-8"
)

lines = markdown.splitlines()


# =========================================================
# DOCUMENT
# =========================================================

doc = SimpleDocTemplate(

    str(PDF_FILE),

    pagesize=A4,

    rightMargin=18 * mm,
    leftMargin=18 * mm,

    topMargin=20 * mm,
    bottomMargin=20 * mm,

    title=(
        "TGSRN — Temporal Graph "
        "Sector Rotation Network"
    ),

    author="TGSRN Research Project",

    subject=(
        "Temporal Graph Sector Rotation "
        "Research Report"
    ),

)


# =========================================================
# STYLES
# =========================================================

styles = getSampleStyleSheet()


TITLE = ParagraphStyle(

    "TGSRNTitle",

    parent=styles["Title"],

    fontName=BOLD_FONT,

    fontSize=24,

    leading=30,

    alignment=TA_CENTER,

    spaceAfter=12,

)


SUBTITLE = ParagraphStyle(

    "TGSRNSubtitle",

    parent=styles["Normal"],

    fontName=BASE_FONT,

    fontSize=12,

    leading=17,

    alignment=TA_CENTER,

    spaceAfter=20,

)


H1 = ParagraphStyle(

    "TGSRNH1",

    parent=styles["Heading1"],

    fontName=BOLD_FONT,

    fontSize=17,

    leading=21,

    spaceBefore=14,

    spaceAfter=9,

    keepWithNext=True,

)


H2 = ParagraphStyle(

    "TGSRNH2",

    parent=styles["Heading2"],

    fontName=BOLD_FONT,

    fontSize=13,

    leading=17,

    spaceBefore=10,

    spaceAfter=6,

    keepWithNext=True,

)


BODY = ParagraphStyle(

    "TGSRNBody",

    parent=styles["BodyText"],

    fontName=BASE_FONT,

    fontSize=9.5,

    leading=14,

    alignment=TA_LEFT,

    spaceAfter=7,

)


BULLET = ParagraphStyle(

    "TGSRNBullet",

    parent=BODY,

    leftIndent=12,

    firstLineIndent=-7,

    bulletIndent=3,

    spaceAfter=4,

)


SMALL = ParagraphStyle(

    "TGSRNSmall",

    parent=BODY,

    fontSize=8,

    leading=11,

)


TABLE_TEXT = ParagraphStyle(

    "TGSRNTable",

    parent=BODY,

    fontSize=7.5,

    leading=9,

)


TABLE_HEADER = ParagraphStyle(

    "TGSRNTableHeader",

    parent=TABLE_TEXT,

    fontName=BOLD_FONT,

)


# =========================================================
# HELPERS
# =========================================================

def escape_xml(text):

    text = str(text)

    text = text.replace(
        "&",
        "&amp;"
    )

    text = text.replace(
        "<",
        "&lt;"
    )

    text = text.replace(
        ">",
        "&gt;"
    )

    return text


def inline_format(text):

    text = escape_xml(text)

    # Bold
    text = re.sub(
        r"\*\*(.+?)\*\*",
        r"<b>\1</b>",
        text,
    )

    # Italic
    text = re.sub(
        r"\*(.+?)\*",
        r"<i>\1</i>",
        text,
    )

    # Inline code
    text = re.sub(
        r"`(.+?)`",
        r"<font name='Courier'>\1</font>",
        text,
    )

    return text


def make_image(path):

    if not path.exists():

        return None

    img = Image(
        str(path)
    )

    max_width = 165 * mm
    max_height = 105 * mm

    scale = min(
        max_width / img.imageWidth,
        max_height / img.imageHeight,
    )

    img.drawWidth = (
        img.imageWidth * scale
    )

    img.drawHeight = (
        img.imageHeight * scale
    )

    return img


def add_page_number(canvas, doc):

    canvas.saveState()

    width, height = A4

    canvas.setFont(
        BASE_FONT,
        7.5,
    )

    canvas.drawCentredString(

        width / 2,

        10 * mm,

        f"TGSRN Research Report  |  "
        f"Page {doc.page}",

    )

    canvas.restoreState()


# =========================================================
# STORY
# =========================================================

story = []


# =========================================================
# COVER PAGE
# =========================================================

story.append(
    Spacer(
        1,
        35 * mm,
    )
)

story.append(
    Paragraph(
        "TGSRN",
        TITLE,
    )
)

story.append(
    Paragraph(
        "Temporal Graph Sector Rotation Network",
        TITLE,
    )
)

story.append(
    Spacer(
        1,
        8 * mm,
    )
)

story.append(
    Paragraph(
        "Final Quantitative Research Report",
        SUBTITLE,
    )
)

story.append(
    Spacer(
        1,
        12 * mm,
    )
)

cover_data = [

    [
        Paragraph(
            "<b>Research Area</b>",
            TABLE_HEADER,
        ),
        Paragraph(
            "Quantitative Finance / "
            "Machine Learning",
            TABLE_TEXT,
        ),
    ],

    [
        Paragraph(
            "<b>Market</b>",
            TABLE_HEADER,
        ),
        Paragraph(
            "Indian Equity Sectors",
            TABLE_TEXT,
        ),
    ],

    [
        Paragraph(
            "<b>Sector Universe</b>",
            TABLE_HEADER,
        ),
        Paragraph(
            "9 sector indices",
            TABLE_TEXT,
        ),
    ],

    [
        Paragraph(
            "<b>Prediction Horizon</b>",
            TABLE_HEADER,
        ),
        Paragraph(
            "5 trading days",
            TABLE_TEXT,
        ),
    ],

    [
        Paragraph(
            "<b>Final Strategy</b>",
            TABLE_HEADER,
        ),
        Paragraph(
            "Equal-weight Top-3 sectors",
            TABLE_TEXT,
        ),
    ],

    [
        Paragraph(
            "<b>Backtest Return</b>",
            TABLE_HEADER,
        ),
        Paragraph(
            "<b>20.88%</b>",
            TABLE_TEXT,
        ),
    ],

    [
        Paragraph(
            "<b>Sharpe Ratio</b>",
            TABLE_HEADER,
        ),
        Paragraph(
            "<b>1.574</b>",
            TABLE_TEXT,
        ),
    ],

    [
        Paragraph(
            "<b>Maximum Drawdown</b>",
            TABLE_HEADER,
        ),
        Paragraph(
            "<b>-4.81%</b>",
            TABLE_TEXT,
        ),
    ],

]


cover_table = Table(

    cover_data,

    colWidths=[
        55 * mm,
        100 * mm,
    ],

)

cover_table.setStyle(

    TableStyle([

        (
            "BACKGROUND",
            (0, 0),
            (-1, -1),
            colors.whitesmoke,
        ),

        (
            "GRID",
            (0, 0),
            (-1, -1),
            0.4,
            colors.lightgrey,
        ),

        (
            "VALIGN",
            (0, 0),
            (-1, -1),
            "MIDDLE",
        ),

        (
            "LEFTPADDING",
            (0, 0),
            (-1, -1),
            7,
        ),

        (
            "RIGHTPADDING",
            (0, 0),
            (-1, -1),
            7,
        ),

        (
            "TOPPADDING",
            (0, 0),
            (-1, -1),
            6,
        ),

        (
            "BOTTOMPADDING",
            (0, 0),
            (-1, -1),
            6,
        ),

    ])

)

story.append(
    cover_table
)

story.append(
    Spacer(
        1,
        15 * mm,
    )
)

story.append(
    Paragraph(
        "Historical research backtest only. "
        "Results do not guarantee future investment performance.",
        SMALL,
    )
)

story.append(
    PageBreak()
)


# =========================================================
# RESEARCH FIGURE MAPPING
# =========================================================

figure_map = {

    "equity curve":
        FIGURES_DIR
        / "01_tgsrn_equity_curve.png",

    "drawdown":
        FIGURES_DIR
        / "02_tgsrn_drawdown.png",

    "benchmark":
        FIGURES_DIR
        / "03_tgsrn_vs_benchmarks.png",

    "annual performance":
        FIGURES_DIR
        / "04_tgsrn_annual_performance.png",

    "sector contribution":
        FIGURES_DIR
        / "05_sector_contribution.png",

    "top-k robustness":
        FIGURES_DIR
        / "07_topk_robustness.png",

}


# =========================================================
# MARKDOWN PARSING
# =========================================================

i = 0

while i < len(lines):

    line = lines[i].strip()

    # -----------------------------------------------------
    # EMPTY
    # -----------------------------------------------------

    if not line:

        story.append(
            Spacer(
                1,
                2,
            )
        )

        i += 1

        continue

    # -----------------------------------------------------
    # TITLE
    # -----------------------------------------------------

    if line.startswith("# ") and not line.startswith("# #"):

        text = line[2:].strip()

        # Skip duplicate title on first page
        if "TGSRN —" in text:

            i += 1

            continue

        story.append(
            Paragraph(
                inline_format(text),
                H1,
            )
        )

        i += 1

        continue

    # -----------------------------------------------------
    # H2
    # -----------------------------------------------------

    if line.startswith("## "):

        text = line[3:].strip()

        story.append(
            Paragraph(
                inline_format(text),
                H1,
            )
        )

        # Add relevant figure after section

        lower = text.lower()

        for key, image_path in figure_map.items():

            if key in lower:

                image = make_image(
                    image_path
                )

                if image:

                    story.append(
                        Spacer(
                            1,
                            4,
                        )
                    )

                    story.append(
                        image
                    )

                    story.append(
                        Spacer(
                            1,
                            5,
                        )
                    )

                break

        i += 1

        continue

    # -----------------------------------------------------
    # H3
    # -----------------------------------------------------

    if line.startswith("### "):

        text = line[4:].strip()

        story.append(
            Paragraph(
                inline_format(text),
                H2,
            )
        )

        i += 1

        continue

    # -----------------------------------------------------
    # BULLET
    # -----------------------------------------------------

    if line.startswith("- "):

        text = line[2:].strip()

        story.append(
            Paragraph(
                "• " + inline_format(text),
                BULLET,
            )
        )

        i += 1

        continue

    # -----------------------------------------------------
    # TABLE
    # -----------------------------------------------------

    if (
        line.startswith("|")
        and i + 1 < len(lines)
        and "|" in lines[i + 1]
    ):

        table_lines = []

        while (
            i < len(lines)
            and lines[i].strip().startswith("|")
        ):

            current = lines[i].strip()

            # Skip separator row

            if not re.match(
                r"^\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?$",
                current,
            ):

                cells = [
                    cell.strip()
                    for cell in current.strip("|").split("|")
                ]

                table_lines.append(
                    cells
                )

            i += 1

        if table_lines:

            header = table_lines[0]

            data = []

            data.append([

                Paragraph(
                    inline_format(cell),
                    TABLE_HEADER,
                )

                for cell in header

            ])

            for row in table_lines[1:]:

                # Match number of columns

                if len(row) < len(header):

                    row += [
                        ""
                    ] * (
                        len(header)
                        - len(row)
                    )

                row = row[
                    :len(header)
                ]

                data.append([

                    Paragraph(
                        inline_format(cell),
                        TABLE_TEXT,
                    )

                    for cell in row

                ])

            column_count = len(
                data[0]
            )

            usable_width = (
                170 * mm
            )

            column_width = (
                usable_width
                / column_count
            )

            table = Table(

                data,

                colWidths=[
                    column_width
                ] * column_count,

                repeatRows=1,

            )

            table.setStyle(

                TableStyle([

                    (
                        "BACKGROUND",
                        (0, 0),
                        (-1, 0),
                        colors.lightgrey,
                    ),

                    (
                        "TEXTCOLOR",
                        (0, 0),
                        (-1, 0),
                        colors.black,
                    ),

                    (
                        "GRID",
                        (0, 0),
                        (-1, -1),
                        0.35,
                        colors.grey,
                    ),

                    (
                        "VALIGN",
                        (0, 0),
                        (-1, -1),
                        "TOP",
                    ),

                    (
                        "LEFTPADDING",
                        (0, 0),
                        (-1, -1),
                        4,
                    ),

                    (
                        "RIGHTPADDING",
                        (0, 0),
                        (-1, -1),
                        4,
                    ),

                    (
                        "TOPPADDING",
                        (0, 0),
                        (-1, -1),
                        4,
                    ),

                    (
                        "BOTTOMPADDING",
                        (0, 0),
                        (-1, -1),
                        4,
                    ),

                ])

            )

            story.append(
                Spacer(
                    1,
                    4,
                )
            )

            story.append(
                table
            )

            story.append(
                Spacer(
                    1,
                    7,
                )
            )

        continue

    # -----------------------------------------------------
    # HORIZONTAL RULE
    # -----------------------------------------------------

    if line == "---":

        story.append(
            Spacer(
                1,
                3,
            )
        )

        i += 1

        continue

    # -----------------------------------------------------
    # INLINE CODE BLOCK
    # -----------------------------------------------------

    if line.startswith("`") and line.endswith("`"):

        text = line.strip("`")

        story.append(
            Paragraph(
                inline_format(text),
                SMALL,
            )
        )

        i += 1

        continue

    # -----------------------------------------------------
    # NORMAL PARAGRAPH
    # -----------------------------------------------------

    paragraph_lines = [line]

    i += 1

    while i < len(lines):

        next_line = lines[i].strip()

        if not next_line:

            break

        if (
            next_line.startswith("#")
            or next_line.startswith("- ")
            or next_line.startswith("|")
            or next_line == "---"
        ):

            break

        paragraph_lines.append(
            next_line
        )

        i += 1

    text = " ".join(
        paragraph_lines
    )

    story.append(
        Paragraph(
            inline_format(text),
            BODY,
        )
    )


# =========================================================
# BUILD PDF
# =========================================================

print()
print(
    "Building professional A4 PDF..."
)

doc.build(

    story,

    onFirstPage=add_page_number,

    onLaterPages=add_page_number,

)


# =========================================================
# VALIDATION
# =========================================================

if not PDF_FILE.exists():

    raise RuntimeError(
        "PDF generation failed."
    )

pdf_size = PDF_FILE.stat().st_size


if pdf_size < 10_000:

    raise RuntimeError(
        "Generated PDF appears unexpectedly small."
    )


# =========================================================
# FINAL STATUS
# =========================================================

print()
print("=" * 90)
print(
    "TGSRN PROFESSIONAL PDF GENERATED"
)
print("=" * 90)

print()
print(
    f"PDF saved to:\n{PDF_FILE}"
)

print()
print(
    f"PDF size: {pdf_size:,} bytes"
)

print()
print(
    "Embedded research figures:"
)

for image_path in figure_map.values():

    if image_path.exists():

        print(
            f"  ✓ {image_path.name}"
        )

print()
print("=" * 90)
print("STEP 39 STATUS: PASSED")
print("=" * 90)
