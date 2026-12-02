"""Build the 3-slide Role C deck and the speaker script.

    python src/make_deck_assets.py   # graphics
    python src/make_deck.py          # pptx + script

Outputs
-------
reports/deck/RoleC_methodology_results.pptx
reports/deck/script.md
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from config import ROOT

DECK_DIR = ROOT / "reports" / "deck"
IMG_DIR = DECK_DIR / "img"
OUT_PPTX = DECK_DIR / "RoleC_methodology_results.pptx"
OUT_SCRIPT = DECK_DIR / "script.md"

INK = RGBColor(0x1B, 0x2A, 0x41)
ACCENT = RGBColor(0xE7, 0x6F, 0x51)
GRAY = RGBColor(0x6B, 0x72, 0x80)
LIGHT = RGBColor(0xF4, 0xF1, 0xEA)
PALE_ACCENT = RGBColor(0xFB, 0xE9, 0xE4)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RULE = RGBColor(0xD8, 0xDC, 0xE2)

FONT = "Arial"
SLIDE_W = 13.333
SLIDE_H = 7.5

SPEAKER_NOTES = {
    1: (
        "We predict 30-day readmission for diabetic inpatients. The cohort is "
        "99,340 admissions from 69,987 patients, and 11.4 percent are positive.\n\n"
        "The critical design choice is the split. We group by patient, so no "
        "patient appears in both training and test. That stops the model from "
        "memorising a patient and calling it generalisation.\n\n"
        "Fifteen attributes were fixed before looking at the outcome, and all "
        "preprocessing is fitted inside the training fold only. Training rows "
        "are undersampled, then probabilities are corrected back to the real "
        "11.4 percent prevalence.\n\n"
        "We compare three models: dummy, logistic regression, and histogram "
        "gradient boosting. The headline is chosen on validation PR-AUC before "
        "test is opened."
    ),
    2: (
        "On validation, gradient boosting scores 0.204 PR-AUC against 0.196 for "
        "logistic. That is a 0.0076 gap, above our pre-set 0.005 threshold, so "
        "boosting becomes the headline model.\n\n"
        "On test it holds: 0.211 PR-AUC versus 0.199, ROC-AUC 0.662, and a "
        "Brier score of 0.097 against the 0.101 baseline. The dummy gets 0.114, "
        "so the model is clearly better than chance, but the gain over logistic "
        "is modest: about one point of PR-AUC.\n\n"
        "Calibration is the stronger result. Boosting has a slope of 0.98 and "
        "intercept of minus 0.03, essentially perfect, while logistic is "
        "overconfident at 0.84. So the boosted probabilities can be read as "
        "absolute risk."
    ),
    3: (
        "Operationally we flag the top 10 percent by risk. That is 1,489 "
        "admissions and it catches 370 of 1,697 readmissions: 21.8 percent "
        "recall at 24.8 percent precision, 2.18 times better than random.\n\n"
        "The honest figure is the failure: 78 percent of readmissions are "
        "missed, and the misses are not random. Among patients with no prior "
        "inpatient visits, which is half of all positives, recall is only 8 "
        "percent. For three or more prior visits it is 79 percent.\n\n"
        "SHAP agrees: prior inpatient visits, discharge destination and "
        "diagnosis count dominate. So the contribution is a calibrated, "
        "leakage-safe risk ranking with an explicit statement of who it fails. "
        "It is a triage aid, not a decision-maker."
    ),
}


def flatten(shape):
    """Remove the theme style (and therefore the default shadow) from a shape."""
    shape.shadow.inherit = False
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)


def set_run(run, size, color=INK, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color


def add_text(slide, x, y, w, h, text, size, color=INK, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    set_run(run, size, color, bold)
    return box


def add_header(slide, kicker, title, subtitle=None):
    add_text(slide, 0.6, 0.30, 8.0, 0.28, kicker, 10, ACCENT, bold=True)
    add_text(slide, 0.6, 0.56, 12.1, 0.55, title, 27, INK, bold=True)
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(1.13), Inches(1.35), Inches(0.055)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT
    bar.line.fill.background()
    flatten(bar)
    if subtitle:
        add_text(slide, 0.6, 1.24, 12.1, 0.30, subtitle, 13.5, GRAY)


def add_footer(slide, number):
    add_text(
        slide,
        0.6,
        7.14,
        6.0,
        0.22,
        "Diabetes 30-day readmission  ·  Role C  ·  methodology & results",
        9,
        GRAY,
    )
    add_text(slide, 12.35, 7.14, 0.4, 0.22, str(number), 9, GRAY, align=PP_ALIGN.RIGHT)


def add_picture(slide, name, x, y, w):
    path = IMG_DIR / name
    with Image.open(path) as im:
        ratio = im.height / im.width
    h = w * ratio
    slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    return y + h


def add_table(slide, data, x, y, widths, row_h, highlight=None, font_size=11):
    rows, cols = len(data), len(data[0])
    total_w = sum(widths)
    shape = slide.shapes.add_table(
        rows, cols, Inches(x), Inches(y), Inches(total_w), Inches(row_h * rows)
    )
    table = shape.table
    table.first_row = False
    table.horz_banding = False

    for i, cw in enumerate(widths):
        table.columns[i].width = Inches(cw)
    for r in range(rows):
        table.rows[r].height = Inches(row_h)

    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.text = ""
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE

            tf = cell.text_frame
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
            run = p.add_run()
            run.text = str(data[r][c])

            if r == 0:
                set_run(run, font_size - 0.5, WHITE, bold=True)
                cell.fill.solid()
                cell.fill.fore_color.rgb = INK
            elif highlight is not None and r == highlight:
                set_run(run, font_size, INK, bold=True)
                cell.fill.solid()
                cell.fill.fore_color.rgb = PALE_ACCENT
            else:
                set_run(run, font_size, INK)
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE

    return shape


def add_card(slide, x, y, w, h, label, body, body_size=12):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = RULE
    flatten(card)
    card.adjustments[0] = 0.08

    add_text(slide, x + 0.22, y + 0.16, w - 0.44, 0.24, label, 9.5, ACCENT, bold=True)
    box = slide.shapes.add_textbox(
        Inches(x + 0.22), Inches(y + 0.44), Inches(w - 0.44), Inches(max(h - 0.5, 0.3))
    )
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_top = 0
    p = tf.paragraphs[0]
    run = p.add_run()
    run.text = body
    set_run(run, body_size, INK)


def add_callout(slide, x, y, w, h, label, body, size=11.5):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = RULE
    flatten(card)
    card.adjustments[0] = 0.14

    box = slide.shapes.add_textbox(Inches(x + 0.28), Inches(y), Inches(w - 0.56), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    first = p.add_run()
    first.text = label + "   "
    set_run(first, size, ACCENT, bold=True)
    run = p.add_run()
    run.text = body
    set_run(run, size, INK)


def slide_one(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "ROLE C  ·  METHODOLOGY",
        "Leakage-safe by construction",
        "Patient-grouped split · 15 pre-specified attributes · three models compared on validation only",
    )

    add_picture(slide, "flow.png", 0.55, 1.68, 12.23)

    add_table(
        slide,
        [
            ["Split", "Patients", "Admissions", "Positives", "Prevalence"],
            ["Train", "48,991", "69,548", "7,948", "11.43%"],
            ["Validation", "10,497", "14,898", "1,669", "11.20%"],
            ["Test", "10,499", "14,894", "1,697", "11.39%"],
        ],
        x=0.6,
        y=4.62,
        widths=[1.45, 1.25, 1.45, 1.25, 1.35],
        row_h=0.36,
        font_size=11,
    )

    bullets = [
        ("No patient crosses splits", "20 folds grouped by patient_nbr"),
        ("Preprocessing fitted on train only", "median / most-frequent impute → one-hot"),
        ("Model chosen before test", "GBM only if validation PR-AUC gap > 0.005"),
    ]
    y = 4.55
    for head, sub in bullets:
        dot = slide.shapes.add_shape(
            MSO_SHAPE.OVAL, Inches(8.35), Inches(y + 0.09), Inches(0.11), Inches(0.11)
        )
        dot.fill.solid()
        dot.fill.fore_color.rgb = ACCENT
        dot.line.fill.background()
        flatten(dot)
        add_text(slide, 8.62, y, 4.1, 0.26, head, 12, INK, bold=True)
        add_text(slide, 8.62, y + 0.25, 4.1, 0.26, sub, 10, GRAY)
        y += 0.58

    add_callout(
        slide,
        0.6,
        6.4,
        12.2,
        0.58,
        "WHY IT MATTERS",
        "Grouping by patient removes the leakage that makes readmission models look better than they are. "
        "Test is opened once, at the end.",
    )
    add_footer(slide, 1)


def slide_two(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "RESULTS  ·  DISCRIMINATION & CALIBRATION",
        "Gradient boosting wins — and it is calibrated",
        "Test set: 14,894 admissions · 1,697 readmissions (11.39%)",
    )

    add_picture(slide, "pr.png", 1.25, 1.62, 5.1)
    add_picture(slide, "calibration.png", 6.95, 1.62, 5.1)

    add_table(
        slide,
        [
            ["Model", "PR-AUC", "ROC-AUC", "Brier", "Calib. slope"],
            ["Dummy (always “no”)", "0.114", "0.500", "0.101", "—"],
            ["Logistic regression", "0.199", "0.656", "0.098", "0.835"],
            ["Gradient boosting", "0.211", "0.662", "0.097", "0.981"],
        ],
        x=2.07,
        y=5.82,
        widths=[3.4, 1.4, 1.4, 1.4, 1.6],
        row_h=0.27,
        highlight=3,
        font_size=11,
    )
    add_footer(slide, 2)


def slide_three(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    add_header(
        slide,
        "RESULTS  ·  OPERATING POINT & FAILURE MODE",
        "Real capacity, honest limits",
        "Flagging the top 10% catches 1 in 5 readmissions — and misses first-time cases",
    )

    add_picture(slide, "capacity.png", 0.6, 1.66, 6.6)
    add_picture(slide, "error.png", 0.6, 4.72, 6.6)
    add_picture(slide, "shap_bar.png", 7.62, 1.66, 5.1)

    add_card(
        slide,
        7.62,
        5.82,
        5.1,
        1.14,
        "TAKEAWAY",
        "A calibrated triage aid for repeat high-utilisers — not a first-time readmission detector.",
    )
    add_footer(slide, 3)


def build():
    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)

    slide_one(prs)
    slide_two(prs)
    slide_three(prs)

    for index, slide in enumerate(prs.slides, start=1):
        slide.notes_slide.notes_text_frame.text = SPEAKER_NOTES[index]

    DECK_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(OUT_PPTX)
    print(f"wrote {OUT_PPTX}")


def write_script():
    text = f"""# Role C — 3-slide script

Target: **2 min 30 s** at a normal pace (~145 words per minute).
The same text is in the speaker notes of each slide.

| Slide | Topic | Time | Cumulative |
|---|---|---|---|
| 1 | Methodology | 0:00 – 0:50 | 0:50 |
| 2 | Results: discrimination & calibration | 0:50 – 1:40 | 1:40 |
| 3 | Results: capacity, drivers, limits | 1:40 – 2:30 | 2:30 |

---

## Slide 1 — Methodology (0:00 – 0:50)

{SPEAKER_NOTES[1].replace(chr(10) + chr(10), chr(10) + chr(10))}

> **Point at the pipeline.** “Patient-grouped split” and “models” are the two
> choices that decide whether the results are trustworthy.

---

## Slide 2 — Results: discrimination & calibration (0:50 – 1:40)

{SPEAKER_NOTES[2]}

> **Point at the PR curve.** The orange line stays above the dashed baseline.
> **Point at the calibration plot.** Orange sits on the diagonal; blue bends
> below it at high risk.

---

## Slide 3 — Results: capacity, drivers, limits (1:40 – 2:30)

{SPEAKER_NOTES[3]}

> **Point at the bar chart.** The 8% bar is the headline limitation.
> **Close on the takeaway card.**

---

## Delivery notes

- Do **not** read the tables aloud. Say the one number that matters per table.
- If you are running long, cut the ROC-AUC sentence on slide 2.
- If asked “is 0.21 good?”, answer: “It is weak in absolute terms, but it is
  2.2× the base rate at the top 10%, and it is calibrated — which is what a
  triage tool needs.”
- Never claim the model predicts readmission causally. It ranks risk.
"""
    OUT_SCRIPT.write_text(text)
    print(f"wrote {OUT_SCRIPT}")


if __name__ == "__main__":
    build()
    write_script()
