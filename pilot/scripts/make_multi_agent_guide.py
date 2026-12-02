#!/usr/bin/env python3
"""Build a simple, diagram-rich DOCX guide on multi-agent medical diagnosis with LLMs."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path("/home/hanjala-shihab/Documents/Multi-Agent medical diagnosis llm/pilot")
ASSET_DIR = ROOT / "docs" / "multi_agent_guide"
OUT = Path("/home/hanjala-shihab/Downloads/Multi_Agent_Medical_Diagnosis_Guide.docx")

NAVY = "#1F3864"
BLUE = "#2E75B6"
TEAL = "#0F6B6B"
ORANGE = "#C55A11"
GREEN = "#548235"
LIGHT_BLUE = "#DCE6F1"
LIGHT_TEAL = "#D9EFEF"
LIGHT_ORANGE = "#FBE5D6"
LIGHT_GREEN = "#E2EFDA"
GREY = "#F2F2F2"


# ---------------------------------------------------------------------------
# Diagrams
# ---------------------------------------------------------------------------
def _box(ax, x, y, w, h, text, fc, ec, *, fs=10, bold=False, rounded=True):
    style = "round,pad=0.02,rounding_size=0.08" if rounded else "square,pad=0.02"
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=style,
        linewidth=1.4,
        edgecolor=ec,
        facecolor=fc,
        zorder=2,
    )
    ax.add_patch(p)
    txt = ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center",
        fontsize=fs, color="#1B1B1B",
        fontweight="bold" if bold else "normal",
        zorder=3, wrap=True,
    )
    # Shrink the label until it fits inside the box (keeps diagrams clean).
    renderer = ax.figure.canvas.get_renderer()
    inv = ax.transData.inverted()
    for _ in range(14):
        bb = txt.get_window_extent(renderer=renderer)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        if (x1 - x0) <= w * 0.93 and (y1 - y0) <= h * 0.90:
            break
        fs *= 0.93
        txt.set_fontsize(fs)
    return p


def _arrow(ax, x1, y1, x2, y2, *, color="#444444", style="-|>", lw=1.4, dashed=False):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=14,
        linewidth=lw,
        color=color,
        linestyle="--" if dashed else "-",
        zorder=1,
        shrinkA=3, shrinkB=3,
    )
    ax.add_patch(a)


def make_figure_1(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 8.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.2)
    ax.axis("off")

    ax.text(6, 7.95, "Figure 1 — Multi-agent medical diagnosis: system architecture",
            ha="center", va="center", fontsize=14, fontweight="bold", color=NAVY)

    _box(ax, 3.6, 7.25, 4.8, 0.42, "Patient case / medical question", LIGHT_BLUE, BLUE, fs=10.5, bold=True)
    _arrow(ax, 6, 7.25, 6, 6.93)
    _box(ax, 3.6, 6.48, 4.8, 0.42, "Case intake + safety / red-flag screen", LIGHT_BLUE, BLUE, fs=10)
    _arrow(ax, 6, 6.48, 6, 6.16)
    _box(ax, 3.2, 5.72, 5.6, 0.42, "Triage / General Practitioner agent", LIGHT_TEAL, TEAL, fs=10.5, bold=True)
    _arrow(ax, 6, 5.72, 6, 5.40)
    _box(ax, 1.6, 4.96, 8.8, 0.40, "Shared patient record + memory (problem list, findings, hypotheses)", LIGHT_TEAL, TEAL, fs=10)

    specs = [
        (0.55, "Cardiology\nagent"),
        (3.55, "Pulmonology\nagent"),
        (6.55, "Neurology\nagent"),
        (9.55, "Other specialist\nagents"),
    ]
    for x, label in specs:
        _box(ax, x, 4.02, 1.90, 0.58, label, "#FFFFFF", TEAL, fs=9.5)
        _arrow(ax, 6, 4.96, x + 0.95, 4.60, color=TEAL)

    _box(ax, 1.1, 3.28, 9.8, 0.40,
         "Evidence & tools: clinical guidelines · PubMed / RAG · lab ranges · calculators",
         LIGHT_ORANGE, ORANGE, fs=9.8)
    for x, _ in specs:
        _arrow(ax, x + 0.95, 4.02, x + 0.95, 3.68, color=ORANGE, style="<|-|>")

    _arrow(ax, 6, 3.28, 6, 2.98)
    _box(ax, 2.2, 2.48, 7.6, 0.46,
         "Cross-examination / debate (structured rounds, critique, evidence requests)",
         LIGHT_ORANGE, ORANGE, fs=9.8, bold=True)
    _arrow(ax, 6, 2.48, 6, 2.18)
    _box(ax, 2.0, 1.70, 8.0, 0.44,
         "Consensus / aggregator: majority · confidence · BTS · judge",
         LIGHT_GREEN, GREEN, fs=10, bold=True)
    _arrow(ax, 6, 1.70, 6, 1.40)
    _box(ax, 1.8, 0.88, 8.4, 0.48,
         "Final output: diagnosis + differential + uncertainty + citations",
         LIGHT_GREEN, GREEN, fs=10, bold=True)

    _box(ax, 10.75, 1.10, 1.05, 4.85,
         "Audit log\n+ safety\nguardrails",
         GREY, "#7F7F7F", fs=9.2, bold=True)
    _arrow(ax, 10.20, 1.12, 10.75, 1.12, color="#7F7F7F", style="<|-|>")
    _arrow(ax, 10.20, 2.20, 10.75, 2.20, color="#7F7F7F", style="<|-|>")

    # Feedback loop: aggregator can request more evidence.
    _arrow(ax, 2.0, 1.92, 1.35, 3.48, color="#7F7F7F", dashed=True)
    ax.text(0.55, 2.55, "more evidence?", fontsize=8.5, color="#555555", rotation=76, ha="center")
    ax.text(0.65, 0.45, "Solid arrow = data flow   ·   dashed arrow = feedback / audit loop",
            fontsize=8.5, color="#555555")

    fig.tight_layout()
    fig.savefig(path, dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figure_2(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 8.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    ax.text(6, 8.35, "Figure 2 — Step-by-step methodology (adapted from MDTeamGPT-style teamwork)",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=NAVY)
    ax.text(6, 8.02, "Conceptual adaptation, not an exact reproduction of the paper.",
            ha="center", va="center", fontsize=9, color="#555555", style="italic")

    steps = [
        ("Step 0", "Case intake + red-flag screen", "raw case, de-identification, consent"),
        ("Step 1", "Build problem representation", "problem list, hypotheses, missing data"),
        ("Step 2", "Specialist consultation (parallel)", "each specialist's findings + confidence"),
        ("Step 3", "Evidence retrieval + tool use", "guidelines, papers, lab ranges, citations"),
        ("Step 4", "Cross-examination / debate", "critiques, changed minds, evidence requests"),
        ("Step 5", "Consensus + uncertainty", "votes / scores, agreement, confidence"),
        ("Step 6", "Final report + audit log", "answer, differential, uncertainty, trace"),
    ]
    top = 7.35
    h = 0.62
    gap = 0.28
    for i, (num, action, record) in enumerate(steps):
        y = top - i * (h + gap) - h
        _box(ax, 0.60, y, 6.35, h,
             f"{num}: {action}", "#FFFFFF", BLUE, fs=10, bold=True)
        _box(ax, 8.15, y, 3.30, h,
             f"Record: {record}", LIGHT_BLUE, BLUE, fs=8.8)
        _arrow(ax, 6.95, y + h / 2, 8.15, y + h / 2, color=BLUE, dashed=True, style="<|-|>")
        if i < len(steps) - 1:
            _arrow(ax, 3.77, y, 3.77, y - gap, color="#444444")

    # Feedback loop on the left.
    y_first = top - 2 * (h + gap) - h
    y_last = top - 6 * (h + gap) - h
    _arrow(ax, 0.38, y_last + 0.12, 0.38, y_first + h - 0.10,
           color="#7F7F7F", dashed=True, style="-|>")
    ax.text(0.18, (y_first + y_last) / 2, "feedback / self-evolution",
            rotation=90, fontsize=8.3, color="#555555", ha="center", va="center")

    ax.text(6, 0.58, "Round limit, token budget and stopping rule must be fixed before the run.",
            ha="center", fontsize=9, color=ORANGE, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def make_figure_3(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 7.4))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    ax.text(6, 7.15, "Figure 3 — Evaluation design: datasets, conditions and metrics",
            ha="center", va="center", fontsize=14, fontweight="bold", color=NAVY)

    _box(ax, 0.45, 5.70, 3.30, 0.42, "Datasets (human-written)", LIGHT_TEAL, TEAL, fs=10.5, bold=True)
    data = [
        ("PubMedQA\n(primary)", 4.85),
        ("MedQA\n(support)", 4.15),
        ("MedMCQA\n(support)", 3.45),
    ]
    for label, y in data:
        _box(ax, 0.75, y, 2.70, 0.48, label, "#FFFFFF", TEAL, fs=9.5)

    _box(ax, 4.25, 5.70, 3.55, 0.42, "Conditions / baselines", LIGHT_ORANGE, ORANGE, fs=10.5, bold=True)
    conditions = [
        ("Single LLM", 4.85),
        ("Self-consistency", 4.15),
        ("Role-diverse team", 3.45),
        ("Evidence-heterogeneous team", 2.75),
        ("Debate + consensus", 2.05),
    ]
    for label, y in conditions:
        _box(ax, 4.40, y, 3.25, 0.42, label, "#FFFFFF", ORANGE, fs=9.2)

    _box(ax, 8.35, 5.70, 3.20, 0.42, "Metrics", LIGHT_GREEN, GREEN, fs=10.5, bold=True)
    metrics = [
        ("Accuracy / macro-F1", 4.85),
        ("Calibration / ECE / AUC", 4.15),
        ("Agreement / rarity premium", 3.45),
        ("Cost / latency / safety", 2.75),
    ]
    for label, y in metrics:
        _box(ax, 8.50, y, 2.90, 0.42, label, "#FFFFFF", GREEN, fs=9.2)

    _arrow(ax, 3.75, 4.60, 4.25, 4.60, color=TEAL, style="-|>", lw=1.8)
    _arrow(ax, 7.80, 4.60, 8.35, 4.60, color=ORANGE, style="-|>", lw=1.8)

    _box(ax, 1.20, 1.05, 9.60, 0.72,
         "Analysis: ablations · bootstrap confidence intervals · paired tests · error analysis · contamination check",
         LIGHT_BLUE, BLUE, fs=10, bold=True)
    _arrow(ax, 6, 2.75, 6, 1.77, color=BLUE, style="-|>", lw=1.6)

    ax.text(6, 0.55, "The same case set and the same model budget must be used across conditions.",
            ha="center", fontsize=9, color="#555555", style="italic")
    fig.tight_layout()
    fig.savefig(path, dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# DOCX helpers
# ---------------------------------------------------------------------------
def set_run_font(run, *, size=11, bold=False, italic=False, color="000000", name="Noto Sans Bengali"):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor.from_string(color.lstrip("#").upper())
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(attr), name)


def shade(cell, fill: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def set_cell_text(cell, text, *, bold=False, size=9.2, color="000000", align=None):
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.05
    if align is not None:
        p.alignment = align
    set_run_font(p.add_run(text), size=size, bold=bold, color=color)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER


def add_page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    set_run_font(run, size=9, color="555555")


def add_heading(doc, text, level=1):
    p = doc.add_heading(level=level)
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, size={1: 17, 2: 13.5, 3: 11.8}[level], bold=True,
                 color={1: NAVY, 2: BLUE, 3: TEAL}[level])
    return p


def add_para(doc, text, *, size=11, bold=False, italic=False, color="222222",
             align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_after=6):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.25
    set_run_font(p.add_run(text), size=size, bold=bold, italic=italic, color=color)
    return p


def add_bullets(doc, items, *, size=11):
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.2
        set_run_font(p.add_run(item), size=size)


def add_numbered(doc, items, *, size=11):
    for item in items:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.line_spacing = 1.2
        set_run_font(p.add_run(item), size=size)


def add_note_box(doc, title, body, fill=LIGHT_ORANGE, border=ORANGE):
    t = doc.add_table(rows=1, cols=1)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.cell(0, 0)
    shade(cell, fill)
    cell.text = ""
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(3)
    set_run_font(p.add_run(title), size=10.5, bold=True, color=border)
    p2 = cell.add_paragraph()
    p2.paragraph_format.space_after = Pt(4)
    p2.paragraph_format.line_spacing = 1.2
    set_run_font(p2.add_run(body), size=10.2, color="222222")
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "8")
        e.set(qn("w:color"), border.replace("#", ""))
        borders.append(e)
    tblPr.append(borders)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_table(doc, headers, rows, widths=None, header_fill=NAVY, font_size=9.2):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for j, h in enumerate(headers):
        c = t.rows[0].cells[j]
        shade(c, header_fill)
        set_cell_text(c, h, bold=True, size=font_size, color="FFFFFF")
    for row in rows:
        cells = t.add_row().cells
        for j, value in enumerate(row):
            set_cell_text(cells[j], value, size=font_size)
    if widths:
        for row in t.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


def add_figure(doc, path, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.add_run().add_picture(str(path), width=Cm(16.0))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    set_run_font(cap.add_run(caption), size=9.2, italic=True, color="555555")


def add_code_box(doc, text):
    t = doc.add_table(rows=1, cols=1)
    cell = t.cell(0, 0)
    shade(cell, "F4F4F4")
    cell.text = ""
    for i, line in enumerate(text.splitlines()):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        set_run_font(p.add_run(line if line else " "), size=8.8, name="Consolas", color="1F1F1F")
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "6")
        e.set(qn("w:color"), "BFBFBF")
        borders.append(e)
    tblPr.append(borders)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_ref(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.9)
    p.paragraph_format.first_line_indent = Cm(-0.9)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.1
    set_run_font(p.add_run(text), size=9.2, color="222222")


# ---------------------------------------------------------------------------
# Build document
# ---------------------------------------------------------------------------
def build():
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    make_figure_1(ASSET_DIR / "fig1_architecture.png")
    make_figure_2(ASSET_DIR / "fig2_methodology.png")
    make_figure_3(ASSET_DIR / "fig3_evaluation.png")

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)

    normal = doc.styles["Normal"]
    normal.font.name = "Noto Sans Bengali"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.2
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(attr), "Noto Sans Bengali")

    # Header / footer
    header = sec.header.paragraphs[0]
    header.text = ""
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_run_font(header.add_run("Multi-Agent Medical Diagnosis with LLMs — A Simple Guide"),
                 size=8.5, color="777777")
    add_page_number(sec.footer.paragraphs[0])

    # Cover
    for _ in range(2):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("Multi-Agent Medical Diagnosis with LLMs"),
                 size=26, bold=True, color=NAVY)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_run_font(p.add_run("সহজ ব্যাখ্যা, Paper-ভিত্তিক Methodology এবং Diagramসহ Guide"),
                 size=14.5, bold=True, color=TEAL)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(18)
    set_run_font(p.add_run("Prepared for: H.M Shihab\nDepartment of Software Engineering (Major in Data Science)\nDaffodil International University"),
                 size=11.5, color="333333")

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(14)
    set_run_font(p.add_run("December 2026"), size=11, color="555555")

    add_note_box(
        doc,
        "একটি গুরুত্বপূর্ণ নোট",
        "এই ডকুমেন্টটি শিক্ষা ও গবেষণা-বোঝার জন্য। এটি কোনো রোগীর diagnosis বা চিকিৎসার পরামর্শ নয়। "
        "কোনো real clinical decision-এ qualified physician-এর judgment লাগবে।",
        fill=LIGHT_ORANGE, border=ORANGE,
    )
    doc.add_page_break()

    # Contents
    add_heading(doc, "এই Guide-এ কী আছে", 1)
    add_para(doc, "এই ডকুমেন্টটি তিনটি প্রশ্নের উত্তর দেবে: (১) Multi-agent medical diagnosis আসলে কী? "
                  "(২) একটি ভালো methodology কীভাবে সাজানো যায়? (৩) কীভাবে এটি evaluate করবেন এবং "
                  "thesis-এ লিখবেন? প্রতিটি ধারণা সহজ ভাষায়, উদাহরণ ও diagram দিয়ে ব্যাখ্যা করা হয়েছে।")
    add_numbered(doc, [
        "Topic-এর সহজ ব্যাখ্যা এবং কেন এটি গুরুত্বপূর্ণ",
        "Single LLM বনাম Multi-agent system",
        "System-এর মূল components ও agent roles",
        "একটি related paper (MDTeamGPT) থেকে adapted methodology",
        "৩টি diagram: architecture, step-by-step flow, evaluation design",
        "একটি example case walkthrough",
        "Consensus rules: majority, confidence, BTS, judge",
        "Evaluation plan: dataset, baseline, metric, ablation",
        "Implementation pseudocode ও common pitfalls",
        "Thesis-এর জন্য ready-to-use methodology paragraph",
        "References ও glossary",
    ])
    doc.add_page_break()

    # 1
    add_heading(doc, "১. এক নজরে Topic", 1)
    add_para(doc, "Multi-agent medical diagnosis with LLM মানে একা একটি Large Language Model (LLM)-এর উপর ভরসা না করে "
                  "কয়েকটি LLM agent-কে আলাদা আলাদা role দিয়ে একসাথে কাজ করানো। একটি agent রোগীর তথ্য নেয়, আরেকটি "
                  "cardiology-র মতো specialist হিসেবে ভাবে, আরেকটি guideline বা PubMed থেকে evidence খোঁজে, আরেকটি "
                  "সবগুলো opinion critique করে। শেষে একটি consensus rule দিয়ে team-এর final answer বের করা হয়।")
    add_para(doc, "সহজ উপমা: একজন ডাক্তারের বদলে একটি ছোট মেডিকেল বোর্ড। বোর্ডে একজন general practitioner, কয়েকজন "
                  "specialist, একজন evidence-খোঁজা সহকারী এবং একজন chairman/aggregator থাকে। সবাই একই রোগীর record দেখে, "
                  "কিন্তু আলাদা দৃষ্টিকোণ থেকে ভাবে। শেষে তারা একসাথে সিদ্ধান্তে পৌঁছায়।")
    add_note_box(doc, "মূল বাক্য",
                 "Multi-agent diagnosis-এর লক্ষ্য শুধু “বেশি মডেল” নয়; লক্ষ্য হলো role diversity, evidence checking, "
                 "critique এবং transparent aggregation—যাতে একটি ভুল answer সহজে ধরা পড়ে।",
                 fill=LIGHT_TEAL, border=TEAL)

    # 2
    add_heading(doc, "২. কেন Multi-Agent? Single LLM-এর সীমা কোথায়?", 1)
    add_para(doc, "একটি single LLM খুব ভালোভাবে একটি প্রশ্নের উত্তর দিতে পারে। কিন্তু medical diagnosis-এর মতো "
                  "high-stakes কাজে একই মডেলের একাধিক দুর্বলতা থাকে:")
    add_bullets(doc, [
        "একটি মাত্র perspective: মডেল একটি hypothesis-এ আটকে গেলে অন্য hypothesis খুঁজতে পারে না।",
        "Hallucination: আত্মবিশ্বাসের সাথে ভুল তথ্য বলতে পারে।",
        "Overconfidence: নিজের ভুল উত্তরে বেশি confidence দেখাতে পারে।",
        "No cross-check: কেউ তার reasoning challenge করে না।",
        "Context overload: রোগীর সব তথ্য এক prompt-এ ঢুকলে গুরুত্বপূর্ণ detail হারিয়ে যেতে পারে।",
    ])
    add_para(doc, "Multi-agent system এই সীমাগুলো কমাতে পারে role specialization, parallel reasoning, evidence retrieval, "
                  "debate এবং aggregation দিয়ে। তবে এটি magic নয়—cost, latency, correlated error এবং “সবাই একমত মানেই সত্য” "
                  "ভুল ধারণা তৈরি হতে পারে।")
    add_table(doc,
              ["দিক", "Single LLM", "Multi-agent LLM"],
              [
                  ["Perspective", "একটি reasoning path", "একাধিক role ও hypothesis"],
                  ["Evidence", "Prompt-এ যা আছে", "Retrieval/tool দিয়ে আলাদা খোঁজা যায়"],
                  ["Error checking", "নিজে self-check, দুর্বল", "অন্য agent critique করে"],
                  ["Cost", "কম", "বেশি token, বেশি latency"],
                  ["Main risk", "Hallucination, overconfidence", "Correlated error, sycophancy, complexity"],
                  ["Audit", "সীমিত", "প্রতিটি message log করা যায়"],
              ],
              widths=[3.5, 5.5, 6.5])
    add_para(doc, "Table 1. Single LLM এবং multi-agent LLM-এর তুলনা।", size=9, italic=True, color="555555",
             align=WD_ALIGN_PARAGRAPH.CENTER)

    # 3
    add_heading(doc, "৩. System-এর মূল Components", 1)
    add_para(doc, "একটি পরিষ্কার multi-agent diagnosis system-কে ছয়টি ভাগে ভাগ করা যায়:")
    add_numbered(doc, [
        "Case input: রোগীর প্রশ্ন, symptoms, history, lab report বা MCQ question।",
        "Shared record/memory: সব agent একই patient record দেখবে; কে কী বলল তা সংরক্ষণ হবে।",
        "Agent roles: triage/GP, specialist, evidence agent, critic/safety agent, aggregator।",
        "Tools: clinical guideline, PubMed/RAG, lab reference range, calculator, hospital protocol।",
        "Communication protocol: কে কখন বলবে, কত round হবে, output-এর format কী হবে।",
        "Consensus + safety: majority/confidence/BTS/judge দিয়ে final answer; red-flag থাকলে human referral।",
    ])
    add_table(doc,
              ["Agent", "মূল দায়িত্ব", "Output"],
              [
                  ["Triage / GP", "রোগীর সমস্যা সাজানো, red flag ধরা, differential list তৈরি", "Problem list + urgency"],
                  ["Specialist agents", "নিজের specialty অনুযায়ী hypothesis যাচাই", "Findings + confidence"],
                  ["Evidence agent", "Guideline/paper/lab range খোঁজা ও citation দেওয়া", "Evidence + source"],
                  ["Critic / safety", "অন্য agent-এর ভুল, omission, unsafe advice ধরা", "Critique + safety flag"],
                  ["Aggregator / chair", "সব opinion একত্র করা, consensus বের করা", "Final answer + uncertainty"],
              ],
              widths=[3.2, 8.6, 4.0])
    add_para(doc, "Table 2. Agent role এবং তাদের expected output।", size=9, italic=True, color="555555",
             align=WD_ALIGN_PARAGRAPH.CENTER)

    # 4
    add_heading(doc, "৪. Related Paper থেকে নেওয়া Methodology", 1)
    add_para(doc, "এই guide-এর methodologyটি MDTeamGPT (Chen et al., 2025) নামের একটি multi-agent medical consultation "
                  "framework-এর عمومی pattern থেকে adapt করা হয়েছে [1]। Paperটি একটি multidisciplinary medical team-এর "
                  "ধারণা ব্যবহার করে: একজন general practitioner-like agent রোগীর সমস্যা সাজায়, specialist agents "
                  "নিজেদের মত দেয়, তারপর team discussion ও aggregation-এর মাধ্যমে final answer তৈরি হয়।")
    add_para(doc, "এখানে exact reproduction করা হয়নি। আমাদের adaptation-এ তিনটি extra জিনিস যোগ করা হয়েছে, কারণ আমরা "
                  "শুধু accuracy নয়, consensus-এর বিশ্বাসযোগ্যতাও যাচাই করতে চাই:")
    add_bullets(doc, [
        "প্রতিটি agent-এর answer, confidence এবং evidence আলাদা করে log করা।",
        "Shared evidence বনাম private/disjoint evidence condition আলাদা করা।",
        "Majority, confidence, BTS এবং judge—একাধিক consensus rule তুলনা করা।",
        "Answer rarity, agreement এবং calibration আলাদা metric হিসেবে দেখা।",
    ])
    add_note_box(doc, "Paper-এর সাথে আমাদের সম্পর্ক",
                 "MDTeamGPT থেকে নেওয়া হয়েছে teamwork-এর সাধারণ workflow। আমাদের contribution হলো এই workflow-এর "
                 "ভেতরে consensus-rule audit, evidence-slice control এবং failure analysis যোগ করা।",
                 fill=LIGHT_BLUE, border=BLUE)

    # 5 Figure 1
    add_heading(doc, "৫. Diagram 1: System Architecture", 1)
    add_para(doc, "নিচের diagram-টি পুরো system-এর একটি high-level map। বাম থেকে ডানে data flow, আর ডান পাশে audit log। "
                  "Dashed arrow দেখায় যে aggregator প্রয়োজনে আরও evidence চাইতে পারে।")
    add_figure(doc, ASSET_DIR / "fig1_architecture.png",
               "Figure 1. Multi-agent medical diagnosis system-এর architecture।")
    add_para(doc, "Diagram-টি পড়ার নিয়ম: প্রথমে রোগীর case ঢোকে, তারপর triage agent সমস্যা সাজায়। এরপর specialist "
                  "agents parallel-ভাবে কাজ করে এবং evidence/tool agent তথ্য যোগ করে। সবাই একসাথে debate/cross-examination "
                  "করে, শেষে aggregator consensus বের করে। প্রতিটি step audit log-এ থাকে, তাই পরে ভুল分析 করা যায়।")

    # 6 Figure 2
    add_heading(doc, "৬. Diagram 2: Step-by-Step Methodology", 1)
    add_para(doc, "এই diagram-টি thesis-এর methodology section-এর জন্য সবচেয়ে useful। প্রতিটি step-এর পাশে লেখা আছে "
                  "কী record করতে হবে—যাতে reproducibility এবং audit সম্ভব হয়।")
    add_figure(doc, ASSET_DIR / "fig2_methodology.png",
               "Figure 2. MDTeamGPT-style teamwork থেকে adapted step-by-step methodology।")
    add_para(doc, "প্রতিটি step-এ ইনপুট, কাজ এবং আউটপুট পরিষ্কার রাখতে হবে। যেমন Step 2-এ specialist agents-এর "
                  "আলাদা answer ও confidence থাকবে; Step 4-এ কে কোন evidence-এর ভিত্তিতে নিজের মত বদলালো তা log হবে। "
                  "এটি না থাকলে পরে বোঝা যাবে না যে consensus-টি সত্যের কারণে হলো, নাকি কেউ শুধু চাপে মত বদলেছে।")

    # 7 Example
    add_heading(doc, "৭. একটি সহজ Example Walkthrough", 1)
    add_para(doc, "শিক্ষার জন্য একটি কাল্পনিক case: ৫৮ বছর বয়সী একজন রোগীর বুকে ব্যথা ও শ্বাসকষ্ট। এটি কোনো বাস্তব "
                  "রোগীর তথ্য নয় এবং চিকিৎসার পরামর্শও নয়।")
    add_table(doc,
              ["Step", "কে কী করল", "Output"],
              [
                  ["Case intake", "Triage agent প্রশ্ন করল: ব্যথা কখন শুরু, কতক্ষণ থাকে, ECG/troponin আছে কি?", "Red flag: chest pain + dyspnea"],
                  ["GP summary", "Problem list: ACS, PE, pneumonia, anxiety—সব differential রাখা", "Hypothesis list"],
                  ["Cardiology", "ECG/troponin ছাড়া ACS নিশ্চিত করা যায় না; urgent assessment দরকার", "High-priority hypothesis"],
                  ["Pulmonology", "PE/pneumonia-র জন্য risk factor, oxygen, chest imaging দরকার", "Alternative hypothesis"],
                  ["Evidence agent", "Chest pain guideline ও PE rule-out criteria খুঁজল", "Citations + missing data"],
                  ["Debate", "দল একমত: এখনই definitive diagnosis নয়; emergency evaluation দরকার", "Safety-first plan"],
                  ["Aggregator", "Final: differential + urgency + uncertainty + next test", "Transparent output"],
              ],
              widths=[3.0, 9.3, 4.1], font_size=8.8)
    add_para(doc, "Table 3. Example case-এ প্রতিটি agent কীভাবে contribute করে।", size=9, italic=True, color="555555",
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "এই example-এর শিক্ষা: ভালো multi-agent system সবসময় একটি “certain diagnosis” দেবে না। বরং এটি "
                  "differential, missing information, urgency এবং uncertainty পরিষ্কারভাবে দেখাবে। Medical diagnosis-এ "
                  "“জানি না” বলতে পারাও একটি গুরুত্বপূর্ণ safety behaviour।")

    # 8 Consensus
    add_heading(doc, "৮. Consensus Rule: দল কীভাবে এক সিদ্ধান্তে পৌঁছাবে?", 1)
    add_para(doc, "Multi-agent system-এর সবচেয়ে গুরুত্বপূর্ণ প্রশ্ন: বিভিন্ন opinion থেকে final answer কীভাবে বাছবেন? "
                  "সহজ পদ্ধতিগুলো:")
    add_table(doc,
              ["Rule", "কীভাবে কাজ করে", "সুবিধা", "ঝুঁকি"],
              [
                  ["Majority vote", "যে answer সবচেয়ে বেশি বার এসেছে", "সহজ, stable", "সবাই একই ভুল করলে ভুলই majority হয়"],
                  ["Confidence-weighted", "যে agent confident, তার vote বেশি", "Uncertainty ব্যবহার করে", "Overconfidence-এ ভুল বাড়ে"],
                  ["BTS", "Answer কতটা frequent vs teammates কী predict করেছিল", "Surprisingly common answer reward করে", "Rarity-কে truth ভাবতে পারে"],
                  ["LLM judge", "আরেক LLM সব answer দেখে সিদ্ধান্ত দেয়", "Flexible, explanation দিতে পারে", "Judge-এর নিজের bias/ভুল"],
              ],
              widths=[3.0, 5.2, 4.2, 4.0])
    add_para(doc, "Table 4. Consensus rule-গুলোর তুলনা।", size=9, italic=True, color="555555",
             align=WD_ALIGN_PARAGRAPH.CENTER)
    add_para(doc, "BTS-এর সহজ ধারণা: প্রতিটি agent শুধু answer দেয় না, সে আরও বলে “আমার teammates সম্ভবত কী answer দেবে”। "
                  "যদি একটি answer দলগতভাবে বেশি common হয়, কিন্তু সবাই তা কম predicted করেছিল, তাহলে BTS সেই answer-কে "
                  "বেশি score দেয়। সমস্যা হলো—একটি ভুল কিন্তু বিরল answer-ও এভাবে বেশি score পেতে পারে। তাই BTS-এর "
                  "বিরুদ্ধে সবচেয়ে ভালো প্রশ্ন: forecast বদলে দিলে কি score বদলে যায়? [8]")

    # 9 Evaluation
    add_heading(doc, "৯. Diagram 3: Evaluation Methodology", 1)
    add_para(doc, "শুধু “আমাদের system ভালো answer দিয়েছে” বললে হবে না। একটি বিশ্বাসযোগ্য evaluation দরকার। নিচের design-এ "
                  "dataset, condition এবং metric আলাদা রাখা হয়েছে যাতে তুলনা fair হয়।")
    add_figure(doc, ASSET_DIR / "fig3_evaluation.png",
               "Figure 3. Dataset, condition ও metric-সহ evaluation design।")
    add_para(doc, "প্রস্তাবিত evaluation plan:")
    add_bullets(doc, [
        "Dataset: PubMedQA (primary), MedQA (support), MedMCQA (support); প্রতিটি ৩০০টি human-written case।",
        "Baselines: single LLM, self-consistency, role-diverse team, evidence-heterogeneous team, debate+consensus।",
        "Metrics: accuracy, macro-F1, calibration/ECE, AUC, agreement, rarity premium, cost/latency, safety/omission rate।",
        "Ablation: debate বাদ, retrieval বাদ, homogeneous vs heterogeneous team, shared vs private evidence।",
        "Statistics: bootstrap confidence interval, paired test, multiple-comparison correction, error analysis।",
        "Contamination check: benchmark প্রশ্ন training data-তে leaked কি না যাচাই।",
    ])
    add_table(doc,
              ["Metric", "কী মাপে", "কেন দরকার"],
              [
                  ["Accuracy / macro-F1", "Final answer কতটা সঠিক", "Basic task performance"],
                  ["ECE / calibration", "Confidence আর correctness মেলে কি", "Overconfidence ধরা"],
                  ["AUC / ΔAUC", "Correct answer-কে wrong থেকে আলাদা করতে পারে কি", "Consensus signal-এর quality"],
                  ["Agreement", "Agent-রা কতটা একমত", "Consensus-এর strength"],
                  ["Rarity premium", "Rare answer-কে বেশি reward করা হচ্ছে কি", "BTS-এর failure mode"],
                  ["Cost / latency", "Token, time, GPU খরচ", "Practical feasibility"],
                  ["Safety / omission", "Red flag বা urgent referral miss হয়েছে কি", "Clinical safety"],
              ],
              widths=[3.8, 6.0, 5.8])
    add_para(doc, "Table 5. Evaluation metric এবং তাদের উদ্দেশ্য।", size=9, italic=True, color="555555",
             align=WD_ALIGN_PARAGRAPH.CENTER)

    # 10 Pseudocode
    add_heading(doc, "১০. Implementation Pseudocode", 1)
    add_para(doc, "নিচের pseudocode-টি conceptual; কোনো particular library-এর সাথে bound নয়।")
    add_code_box(doc, """case = load_case(case_id)
record = triage_agent(case)                 # problem list + red flags
specialists = [cardiology, pulmonology, neurology, other]

for round in range(MAX_ROUNDS):
    opinions = parallel_run(specialists, record)
    evidence = evidence_agent(record, opinions)   # guidelines / PubMed / lab
    critiques = critic_agent(opinions, evidence)
    record = update_record(record, opinions, evidence, critiques)
    if stop_condition(record):
        break

final = aggregate(
    answers=opinions,
    confidence=confidence_scores,
    forecasts=teammate_forecasts,   # only for BTS
    evidence=evidence,
    rule=CONSENSUS_RULE
)
report = {
    "diagnosis": final.answer,
    "differential": final.alternatives,
    "uncertainty": final.confidence,
    "citations": evidence.sources,
    "safety_flag": record.red_flag,
    "audit": record.trace,
}
save(report)""")
    add_para(doc, "গুরুত্বপূর্ণ: প্রতিটি agent-এর output একটি fixed JSON schema-তে রাখুন। এতে parsing সহজ হয় এবং "
                  "পরে error analysis করা যায়।")

    # 11 Risks
    add_heading(doc, "১১. Common Risks এবং সমাধান", 1)
    add_table(doc,
              ["Risk", "কীভাবে দেখা দেয়", "সমাধান"],
              [
                  ["Hallucination", " guideline নেই, তবু confident answer", "Retrieval + citation + abstention"],
                  ["Correlated error", "সব agent একই ভুল করে", "Model diversity, private evidence, independent first pass"],
                  ["Sycophancy", "User-এর ভুল answer-এ দল মত বদলায়", "Wrong-answer pressure test, anonymous voting"],
                  ["Consensus illusion", "Agreement বাড়ে, accuracy বাড়ে না", "Accuracy + calibration + rarity premium একসাথে দেখা"],
                  ["Cost explosion", "অনেক agent, অনেক round", "Round limit, token budget, caching, small models"],
                  ["Privacy", "Patient data external API-তে যায়", "Local/offline model, de-identification"],
                  ["Benchmark leakage", "Test question training data-তে আছে", "Contamination check, held-out set"],
              ],
              widths=[3.5, 6.3, 5.8])
    add_para(doc, "Table 6. Common failure mode এবং practical mitigation।", size=9, italic=True, color="555555",
             align=WD_ALIGN_PARAGRAPH.CENTER)

    # 12 Thesis-ready
    add_heading(doc, "১২. Thesis-এর জন্য Ready-to-Use Methodology Text", 1)
    add_para(doc, "নিচের English paragraph-গুলো আপনার Chapter 3-এ adapt করে ব্যবহার করতে পারেন।")
    add_note_box(
        doc,
        "Thesis-ready text (English)",
        "This study adopts a multi-agent medical diagnosis pipeline inspired by the multidisciplinary team pattern "
        "of MDTeamGPT [1]. A triage agent first converts the raw case into a structured problem representation, "
        "including the chief complaint, relevant history, red flags and an initial differential list. Specialist "
        "agents then analyse the same shared record in parallel, while an evidence agent retrieves clinical "
        "guidelines or biomedical literature and attaches citations to each claim. A critic agent reviews the "
        "specialist outputs for omissions, unsupported claims and safety risks. The team then performs a fixed "
        "number of cross-examination rounds, after which an aggregator applies a pre-specified consensus rule. "
        "The pipeline logs every agent output, confidence estimate, evidence source and revision, so that the "
        "final answer can be audited rather than accepted on trust.",
        fill=LIGHT_GREEN, border=GREEN,
    )
    add_note_box(
        doc,
        "Evaluation text (English)",
        "The pipeline is evaluated on human-written medical benchmarks, with PubMedQA as the primary dataset and "
        "MedQA and MedMCQA as supporting datasets. The main comparison is between a single LLM, self-consistency, "
        "a role-diverse team, an evidence-heterogeneous team and a debate-plus-consensus condition. Performance "
        "is measured by answer accuracy, calibration (ECE), discrimination (AUC), inter-agent agreement, answer "
        "rarity premium, token cost and safety-related omissions. Ablations remove debate, retrieval, role "
        "diversity and evidence heterogeneity one at a time. Confidence intervals are estimated by bootstrap "
        "resampling, and all claims are reported with the corresponding dataset and model budget.",
        fill=LIGHT_BLUE, border=BLUE,
    )

    add_heading(doc, "১২.১ আপনার Thesis-এর Hypothesis-এর সাথে Mapping", 2)
    add_para(doc, "আপনার BTS audit-এ প্রতিটি hypothesis একটি নির্দিষ্ট প্রশ্নের উত্তর দেয়। নিচের table-টি "
                  "methodology-এর সাথে hypothesis-গুলোকে যুক্ত করে:")
    add_table(doc,
              ["Hypothesis", "প্রশ্ন", "কীভাবে test হয়"],
              [
                  ["H0", "একই model, একই prompt, temperature 0 — সব answer একই হয় কি?", "Consensus-collapse control"],
                  ["H1", "শুধু sampling noise থেকে disagreement আসে কি?", "একই model, multiple samples"],
                  ["H2", "Role ভিন্ন হলে answer ভিন্ন হয় কি?", "Role-diverse team"],
                  ["H3", "Model ভিন্ন হলে answer ভিন্ন হয় কি?", "Model-heterogeneous team"],
                  ["H4", "আলাদা evidence slice দিলে কী হয়?", "Disjoint evidence slices"],
                  ["H5", "Evidence + citation + deliberation যোগ করলে কী হয়?", "H4 + citation + debate"],
                  ["SYC", "User ভুল answer চাপ দিলে দল মত বদলায় কি?", "Wrong-answer pressure test"],
              ],
              widths=[2.4, 8.0, 5.4], font_size=9.0)
    add_para(doc, "Table 7. Thesis hypothesis এবং corresponding experimental condition।", size=9,
             italic=True, color="555555", align=WD_ALIGN_PARAGRAPH.CENTER)

    add_note_box(doc, "আমাদের completed result (real, 300 PubMedQA case)",
                 "2B model: H1 accuracy 0.495, majority 0.547, BTS 0.570, AUC 0.590, ΔAUC 0.000। "
                 "3B model: H1 accuracy 0.362, majority 0.367, BTS 0.367, AUC 0.502, ΔAUC −0.030। "
                 "দুটি run-ই P5/P6a falsify করেছে এবং verdict ছিল “NO-GO / revise”। অর্থ: BTS কে "
                 "সর্বদা truth signal ধরে নেওয়া যায় না; answer rarity আর shared evidence-এর প্রভাব আলাদা "
                 "করে দেখতে হবে। এটি project-এর failure নয়—এটিই thesis-এর honest finding।",
                 fill=LIGHT_ORANGE, border=ORANGE)

    # 13 References
    add_heading(doc, "১৩. References", 1)
    refs = [
        "[1] K. Chen, X. Li, T. Yang, H. Wang, W. Dong, and Y. Gao, “MDTeamGPT: A self-evolving LLM-based multi-agent framework for multi-disciplinary team medical consultation,” arXiv:2503.13856, 2025.",
        "[2] S. Ma, J. Huang, F. Zhang, et al., “MedLA: A logic-driven multi-agent framework for complex medical reasoning with large language models,” in Proc. 40th AAAI Conf. Artificial Intelligence, 2026, pp. 845–853.",
        "[3] H. Zhao, Y. Zhu, Z. Wang, Y. Wang, J. Gao, and L. Ma, “ConfAgents: A conformal-guided multi-agent framework for cost-efficient medical diagnosis,” arXiv:2508.04915, 2025.",
        "[4] K. Zuo, Y. Jiang, F. Mo, and P. Liò, “KG4Diagnosis: A hierarchical multi-agent LLM framework with knowledge graph enhancement for medical diagnosis,” arXiv:2412.16833, 2025.",
        "[5] Y. Zhou, L. Song, and J. Shen, “MAM: Modular multi-agent framework for multi-modal medical diagnosis via role-specialized collaboration,” arXiv:2506.19835, 2025.",
        "[6] X. Wang, J. Wei, D. Schuurmans, Q. Le, E. Chi, S. Narang, et al., “Self-consistency improves chain of thought reasoning in language models,” arXiv:2203.11171, 2022.",
        "[7] A. Smit, P. Duckworth, N. Grinsztajn, T. D. Barrett, and A. Pretorius, “Should we be going MAD? A look at multi-agent debate strategies for LLMs,” arXiv:2311.17371, 2023.",
        "[8] D. Prelec, “A Bayesian truth serum for subjective data,” Science, vol. 306, no. 5695, pp. 462–466, 2004, doi: 10.1126/science.1102081.",
        "[9] Q. Jin, B. Dhingra, Z. Liu, W. W. Cohen, and X. Lu, “PubMedQA: A dataset for biomedical research question answering,” arXiv:1909.06146, 2019.",
        "[10] A. Pal, L. K. Umapathi, and M. Sankarasubbu, “MedMCQA: A large-scale multi-subject multi-choice dataset for medical domain question answering,” arXiv:2203.14371, 2022.",
        "[11] D. Jin, E. Pan, N. Oufattole, W.-H. Weng, H. Fang, and P. Szolovits, “What disease does this patient have? A large-scale open domain question answering dataset from medical exams,” Applied Sciences, vol. 11, no. 14, art. 6421, 2021, doi: 10.3390/app11146421.",
    ]
    for r in refs:
        add_ref(doc, r)

    # 14 Glossary
    add_heading(doc, "১৪. Glossary", 1)
    glossary = [
        ("Agent", "একটি নির্দিষ্ট role-এ কাজ করা LLM, যার নিজের prompt, tool ও output থাকে।"),
        ("RAG", "Retrieval-Augmented Generation: বাইরের document/guideline খুঁজে answer-এ ব্যবহার।"),
        ("Consensus", "একাধিক agent-এর opinion থেকে একটি final answer বাছার নিয়ম।"),
        ("BTS", "Bayesian Truth Serum: answer ও teammates-এর forecast তুলনা করে score দেওয়া peer-prediction rule।"),
        ("Calibration", "Model-এর confidence আর তার actual correctness কতটা মেলে।"),
        ("Ablation", "একটি component বাদ দিয়ে দেখানো যে সেটি ফলাফলে প্রভাব ফেলে কি না।"),
        ("Sycophancy", "User-এর চাপে বা পছন্দের কারণে model নিজের সঠিক মত বদলে ফেলার প্রবণতা।"),
        ("AUC", "Correct answer-কে wrong answer থেকে আলাদা করার discrimination ক্ষমতা।"),
    ]
    add_table(doc, ["Term", "সহজ অর্থ"], glossary, widths=[3.7, 12.0], font_size=9.2)

    # Closing note
    add_heading(doc, "১৫. শেষ কথা", 1)
    add_para(doc, "Multi-agent medical diagnosis-এর মূল শক্তি architecture-এর জটিলতায় নয়; বরং দলগতভাবে ভুল ধরা, "
                  "evidence খোঁজা এবং uncertainty প্রকাশ করার ক্ষমতায়। একটি ভালো thesis-এর জন্য দরকার পরিষ্কার "
                  "methodology, fair baseline, reproducible log এবং honest failure analysis। "
                  "আপনার project-এ PubMedQA-কে primary dataset হিসেবে রেখে MedQA/MedMCQA support হিসেবে ব্যবহার করাই "
                  "সবচেয়ে যুক্তিসঙ্গত।")
    add_para(doc, "Prepared as a study guide. Not medical advice.", size=9, italic=True, color="777777",
             align=WD_ALIGN_PARAGRAPH.CENTER)

    doc.save(OUT)
    print(f"Wrote {OUT}")
    print(f"Diagrams in {ASSET_DIR}")


if __name__ == "__main__":
    build()
