"""Generate and maintain the living CAMEO-R technical Word documentation.

Produces ``docs/CAMEO-R_Code_Documentation.docx`` directly from verified source
code, JSON artifacts, terminal verification logs, and matplotlib figures.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC_OUTPUT = os.path.join(PROJECT_ROOT, "docs", "CAMEO-R_Code_Documentation.docx")

# Academic palette
NAVY_HEX = "123B5D"
BORDER_HEX = "CBD5E1"
CODE_BG_HEX = "F4F6F8"
ZEBRA_HEX = "F8FAFC"
ACCENT_BG_HEX = "EEF4F9"

NAVY = RGBColor(0x12, 0x3B, 0x5D)
SLATE = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
BODY_DARK = RGBColor(0x1E, 0x29, 0x3B)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_cell_shading(cell: Any, fill_hex: str) -> None:
    cell._tc.get_or_add_tcPr().append(
        parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    )


def set_cell_margins(
    cell: Any, top: int = 80, bottom: int = 80, left: int = 120, right: int = 120
) -> None:
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    cell._tc.get_or_add_tcPr().append(tc_mar)


def set_table_borders(table: Any, color: str = BORDER_HEX, sz: str = "4") -> None:
    table._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'  <w:top w:val="single" w:sz="{sz}" w:space="0" w:color="{NAVY_HEX}"/>'
            f'  <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{NAVY_HEX}"/>'
            f'  <w:left w:val="none"/>'
            f'  <w:right w:val="none"/>'
            f'  <w:insideH w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>'
            f'  <w:insideV w:val="single" w:sz="{sz}" w:space="0" w:color="E2E8F0"/>'
            f'</w:tblBorders>'
        )
    )


def prevent_row_split(row: Any) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))


def set_repeat_header(row: Any) -> None:
    row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))


def add_bottom_border(paragraph: Any, color_hex: str = NAVY_HEX, sz: str = "10") -> None:
    paragraph._p.get_or_add_pPr().append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            f'  <w:bottom w:val="single" w:sz="{sz}" w:space="4" w:color="{color_hex}"/>'
            f'</w:pBdr>'
        )
    )


def add_field(run: Any, field_name: str) -> None:
    run._r.extend(
        [
            parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'),
            parse_xml(
                f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_name} </w:instrText>'
            ),
            parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'),
            parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'),
        ]
    )


def init_document() -> Document:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.5)
    sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.75)
    sec.bottom_margin = Inches(0.70)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)
    sec.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10)
    normal.font.color.rgb = BODY_DARK
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.15

    # Running header (pages 2+)
    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("CAMEO-R  |  Living Technical & Code Documentation")
    hr.font.name, hr.font.size, hr.font.color.rgb = "Calibri", Pt(8.5), MUTED
    add_bottom_border(hp, color_hex=BORDER_HEX, sz="4")

    # Running footer (pages 2+)
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for txt, fld in [
        ("Causal-Aware Memory Evolution for Robotic Manipulation   •   Page ", None),
        ("", "PAGE"),
        (" of ", None),
        ("", "NUMPAGES"),
    ]:
        r = fp.add_run(txt)
        r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(8.5), MUTED
        if fld:
            add_field(r, fld)

    return doc


def add_heading(doc: Document, title: str, level: int = 1) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.font.name = "Calibri"
    r.font.bold = True
    if level == 1:
        p.paragraph_format.space_before = Pt(14)
        p.paragraph_format.space_after = Pt(6)
        r.font.size, r.font.color.rgb = Pt(15), NAVY
        add_bottom_border(p, color_hex=NAVY_HEX, sz="10")
    elif level == 2:
        p.paragraph_format.space_before = Pt(11)
        p.paragraph_format.space_after = Pt(4)
        r.font.size, r.font.color.rgb = Pt(12), NAVY
    else:
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(3)
        r.font.size, r.font.color.rgb = Pt(10.5), SLATE


def add_body(doc: Document, text: str, bold_prefix: Optional[str] = None) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4.5)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        rp.font.name, rp.font.size, rp.font.bold, rp.font.color.rgb = (
            "Calibri",
            Pt(9.8),
            True,
            NAVY,
        )
    r = p.add_run(text)
    r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(9.8), BODY_DARK


def add_bullet(doc: Document, text: str, bold_prefix: Optional[str] = None) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        rp = p.add_run(bold_prefix)
        rp.font.name, rp.font.size, rp.font.bold, rp.font.color.rgb = (
            "Calibri",
            Pt(9.5),
            True,
            NAVY,
        )
    r = p.add_run(text)
    r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(9.5), BODY_DARK


def add_callout(doc: Document, title: str, text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    cell = tbl.cell(0, 0)
    cell.width = Inches(7.0)
    set_cell_shading(cell, ACCENT_BG_HEX)
    set_cell_margins(cell, top=100, bottom=100, left=160, right=140)
    cell._tc.get_or_add_tcPr().append(
        parse_xml(
            f'<w:tcBorders {nsdecls("w")}>'
            f'  <w:top w:val="none"/><w:bottom w:val="none"/>'
            f'  <w:left w:val="single" w:sz="20" w:space="0" w:color="{NAVY_HEX}"/>'
            f'  <w:right w:val="none"/>'
            f'</w:tcBorders>'
        )
    )
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    rt = p.add_run(f"{title}: ")
    rt.font.name, rt.font.size, rt.font.bold, rt.font.color.rgb = (
        "Calibri",
        Pt(9.5),
        True,
        NAVY,
    )
    rb = p.add_run(text)
    rb.font.name, rb.font.size, rb.font.color.rgb = "Calibri", Pt(9.5), BODY_DARK
    prevent_row_split(tbl.rows[0])
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_styled_table(
    doc: Document,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Optional[Sequence[float]] = None,
    alignments: Optional[Sequence[Any]] = None,
) -> None:
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    hrow = tbl.rows[0]
    set_repeat_header(hrow)
    prevent_row_split(hrow)
    for j, h in enumerate(headers):
        cell = hrow.cells[j]
        if col_widths:
            cell.width = Inches(col_widths[j])
        set_cell_shading(cell, NAVY_HEX)
        set_cell_margins(cell, top=80, bottom=80, left=100, right=100)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = alignments[j] if alignments else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = (
            "Calibri",
            Pt(9.2),
            True,
            WHITE,
        )

    for i, rdata in enumerate(rows):
        row = tbl.rows[i + 1]
        prevent_row_split(row)
        bg = ZEBRA_HEX if i % 2 == 1 else "FFFFFF"
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if col_widths:
                cell.width = Inches(col_widths[j])
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=100, right=100)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = alignments[j] if alignments else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name, r.font.size, r.font.color.rgb = "Calibri", Pt(9.0), BODY_DARK

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_code_block(
    doc: Document, label: str, code: str, font_size: float = 7.2
) -> None:
    lbl = doc.add_paragraph()
    lbl.paragraph_format.space_before = Pt(6)
    lbl.paragraph_format.space_after = Pt(1.5)
    lbl.paragraph_format.keep_with_next = True
    rl = lbl.add_run(label)
    rl.font.name, rl.font.size, rl.font.bold, rl.font.color.rgb = (
        "Consolas",
        Pt(8.5),
        True,
        NAVY,
    )

    lines = code.rstrip("\n").splitlines()
    chunk_size = 48
    n_rows = max(1, (len(lines) + chunk_size - 1) // chunk_size)
    tbl = doc.add_table(rows=n_rows, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    for r_idx in range(n_rows):
        chunk = lines[r_idx * chunk_size : (r_idx + 1) * chunk_size]
        cell = tbl.cell(r_idx, 0)
        cell.width = Inches(7.0)
        set_cell_shading(cell, CODE_BG_HEX)
        top_pad = 75 if r_idx == 0 else 10
        bot_pad = 75 if r_idx == n_rows - 1 else 10
        set_cell_margins(cell, top=top_pad, bottom=bot_pad, left=110, right=90)
        top_bdr = (
            f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            if r_idx == 0
            else '<w:top w:val="none"/>'
        )
        bot_bdr = (
            f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
            if r_idx == n_rows - 1
            else '<w:bottom w:val="none"/>'
        )
        cell._tc.get_or_add_tcPr().append(
            parse_xml(
                f'<w:tcBorders {nsdecls("w")}>'
                f"  {top_bdr}{bot_bdr}"
                f'  <w:left w:val="single" w:sz="16" w:space="0" w:color="{NAVY_HEX}"/>'
                f'  <w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
                f"</w:tcBorders>"
            )
        )
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.03
        run = p.add_run("\n".join(chunk))
        run.font.name, run.font.size, run.font.color.rgb = (
            "Consolas",
            Pt(font_size),
            BODY_DARK,
        )

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(
    doc: Document, img_path: str, caption: str, width_in: float = 6.75
) -> None:
    if not os.path.exists(img_path):
        add_body(doc, f"[Figure not found: {img_path}]")
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(img_path, width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.font.name, rc.font.size, rc.font.italic, rc.font.color.rgb = (
        "Calibri",
        Pt(8.8),
        True,
        SLATE,
    )


def read_text(rel_path: str) -> Optional[str]:
    full = os.path.join(PROJECT_ROOT, rel_path)
    if not os.path.exists(full):
        return None
    with open(full, "r", encoding="utf-8") as f:
        return f.read()


def read_json(rel_path: str) -> Optional[Dict[str, Any]]:
    full = os.path.join(PROJECT_ROOT, rel_path)
    if not os.path.exists(full):
        return None
    with open(full, "r", encoding="utf-8") as f:
        return json.load(f)


def build_title_page(doc: Document, cal: Optional[Dict[str, Any]]) -> None:
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    banner.autofit = False
    cell = banner.cell(0, 0)
    cell.width = Inches(7.0)
    set_cell_shading(cell, NAVY_HEX)
    set_cell_margins(cell, top=320, bottom=280, left=280, right=280)

    pk = cell.paragraphs[0]
    pk.paragraph_format.space_after = Pt(6)
    rk = pk.add_run("LIVING TECHNICAL & CODE DOCUMENTATION")
    rk.font.name, rk.font.size, rk.font.bold = "Calibri", Pt(9.5), True
    rk.font.color.rgb = RGBColor(0x93, 0xC5, 0xFD)

    pt = cell.add_paragraph()
    pt.paragraph_format.space_after = Pt(8)
    rt = pt.add_run("CAMEO-R")
    rt.font.name, rt.font.size, rt.font.bold, rt.font.color.rgb = (
        "Calibri",
        Pt(34),
        True,
        WHITE,
    )

    ps = cell.add_paragraph()
    ps.paragraph_format.space_after = Pt(2)
    rs = ps.add_run("Causal-Aware Memory Evolution for Robotic Manipulation")
    rs.font.name, rs.font.size = "Calibri", Pt(15)
    rs.font.color.rgb = RGBColor(0xE2, 0xE8, 0xF0)

    ps2 = cell.add_paragraph()
    ps2.paragraph_format.space_after = Pt(0)
    rs2 = ps2.add_run(
        "Mechanism-Specific Transferability Assessment, Selective Revision, and Active Diagnosis"
    )
    rs2.font.name, rs2.font.size, rs2.font.italic = "Calibri", Pt(10.5), True
    rs2.font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

    doc.add_paragraph().paragraph_format.space_after = Pt(14)

    cal_summary = (
        f"η = {cal['eta']:.4f}, τ = {cal['tau']:.4f} (n = {cal['metrics']['n_total']} rollouts)"
        if cal
        else "Pending calibration"
    )
    meta_rows = [
        ("Current Milestone", "Phase 0 & Phase 1 Complete (Bootstrap, Simulator, Calibration)"),
        ("Last Updated", datetime.now().strftime("%Y-%m-%d %H:%M")),
        ("Platform & Python", "Native Windows — .\\venv\\Scripts\\python.exe (Python 3.11)"),
        ("Simulation Stack", "MuJoCo 3.9.0 / robosuite 1.5.2 (Franka Panda Lift)"),
        ("Stage 1 Calibration", cal_summary),
        ("Video Archive", "results/videos/01_healthy_vs_worn_lift.mp4"),
        ("Workspace Root", PROJECT_ROOT),
    ]
    add_styled_table(
        doc, headers=["Field", "Value"], rows=meta_rows, col_widths=[2.1, 4.9]
    )

    add_callout(
        doc,
        "Core Research Question",
        "After a physical change (Stage 1: gripper pad wear κ; Stage 2: object mass m), can a "
        "robot selectively determine which stored manipulation actions remain physically safe "
        "to reuse—avoiding unsafe blind semantic retrieval and wasteful global memory resets?",
    )

    add_heading(doc, "Phased Execution Roadmap", level=2)
    add_styled_table(
        doc,
        headers=["Phase", "Milestone", "Key Artifacts", "Status"],
        rows=[
            ("Phase 0", "Workspace Bootstrap", "venv, git, test_grasp.py, 01_healthy_vs_worn_lift.mp4", "COMPLETE"),
            ("Phase 1", "Simulator & Calibration", "panda_env.py, collect_rollouts.py, calibrate.py", "COMPLETE" if cal else "IN PROGRESS"),
            ("Phase 2", "Adaptive Grip Baseline", "scripts/adaptive_baseline.py, video 02", "PENDING"),
            ("Phase 3", "Core CAMEO-R Modules", "posterior, store, eligibility, revision, probes, run_loop", "PENDING"),
            ("Phase 4", "Fair Multi-Seed Eval", "scripts/run_eval.py (≥20 seeds, paired 95% CIs)", "PENDING"),
            ("Phase 5", "Stage 2 Joint (κ, m)", "2D posterior, wrist-force lift & reference probes", "PENDING"),
        ],
        col_widths=[0.85, 1.85, 3.25, 1.05],
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
    )
    doc.add_page_break()


def build_math_and_rules_section(doc: Document) -> None:
    add_heading(doc, "1. Authoritative Mathematics & Physics Constraints", level=1)
    add_body(
        doc,
        "All formulations follow the CAMEO-R Research Proposal PDF directly, with hyperparameters "
        "stored in configs/stage1.json (to be tuned on validation seeds only, then frozen):",
    )
    add_styled_table(
        doc,
        headers=["Component", "PDF Ref.", "Equation / Rule"],
        rows=[
            ("Episode Record", "Eq. (1)", "m_i = (task_i, x_i, a_i, y_i, e_i, v_i); FAISS cosine R_i selects candidates only"),
            ("Spike-and-Slab Prior", "Eq. (2)", "P(κ) = (1 − h)δ₁(κ) + h Uniform(κ; κ_min, 1),  κ_min=0.3, h=0.2, 141-pt grid"),
            ("Grid Posterior Update", "Eq. (3)", "P(κ | D_t) ∝ P(y_t | x_t, a_t, κ) P(κ | D_{t−1})"),
            ("Causal Outcome Model", "Eqs. (4–5)", "M = 2κμF/(mg) − η,  p = σ(M/τ),  Y = 1{U ≤ p},  U ~ Uniform(0,1)"),
            ("Beta Transfer Check", "Eqs. (6–8)", "n_i = min{p̄(1−p̄)/V_i − 1, n_max};  q_i = Q_δ[Beta(n_i p̄ + s_i, n_i(1−p̄) + f_i)]"),
            ("Selective Revision", "Eq. (9)", "d_i = E[max{0, p(x_i,a_i,1) − p(x_i,a_i,κ)}]; flag d_i ≥ τ_d; fork P(κ<1−ε) ≥ τ_c"),
            ("Active EIG Diagnosis", "Eqs. (10–11)", "EIG(u) = H_b(E[p_u]) − E[H_b(p_u)];  u* = argmax [EIG(u) − λC(u)]"),
        ],
        col_widths=[1.65, 0.90, 4.45],
    )
    add_heading(doc, "Non-Negotiable Physics & Integrity Rules", level=2)
    add_bullet(
        doc,
        "gripper0_right_finger1_pad_collision and gripper0_right_finger2_pad_collision have "
        "geom_priority = 1 and geom_friction[pad_id, 0] = κ · μ so MuJoCo uses pad friction "
        "instead of max(μ_pad, μ_obj).",
        bold_prefix="Pad Contact Priority: ",
    )
    add_bullet(
        doc,
        "Gripper actuators are clamped via actuator_forcelimited = 1 and "
        "actuator_forcerange = [−actual_force, actual_force]; pad normal forces are summed "
        "via mujoco.mj_contactForce.",
        bold_prefix="Grip Force Control & Measurement: ",
    )
    add_bullet(
        doc,
        "Ground-truth κ (and m in Stage 2) enters only evaluation logs and calibration scripts. "
        "CAMEO-R belief, memory, and diagnosis modules never inspect ground truth.",
        bold_prefix="Zero Information Leakage: ",
    )


def build_phase0_section(doc: Document) -> None:
    add_heading(doc, "2. Phase 0 — Workspace Bootstrap & Physics Verification", level=1)
    add_body(
        doc,
        "Verified the native Windows Python 3.11 environment (.\\venv), MuJoCo 3.9.0, "
        "robosuite 1.5.2, and the mandatory pad-priority wear mechanism using "
        "scripts/test_grasp.py (0.5 kg, μ=0.50, F=10.0 N, fixed cube yaw, priority=1). "
        "Rendered demo saved to results/videos/01_healthy_vs_worn_lift.mp4.",
    )
    p0_log = read_text("results/phase0_verification.txt")
    if p0_log:
        add_code_block(doc, "Terminal Output — results/phase0_verification.txt", p0_log, 7.6)
    src = read_text("scripts/test_grasp.py")
    if src:
        add_body(
            doc,
            "Phase 0 physics sanity check and side-by-side healthy-vs-worn lift video recorder.",
            bold_prefix="scripts/test_grasp.py — ",
        )
        add_code_block(doc, "File: scripts/test_grasp.py", src, 7.1)


def build_phase1_section(doc: Document, cal: Optional[Dict[str, Any]]) -> None:
    add_heading(doc, "3. Phase 1 — Simulator & Causal Outcome Calibration", level=1)
    add_body(
        doc,
        "Implemented the reusable PandaGraspEnv wrapper (envs/panda_env.py), collected noisy "
        "rollouts spanning the slip/lift boundary (scripts/collect_rollouts.py), and calibrated "
        "(η, τ) from PDF Eqs. (4–5) on a stratified 75/25 split (scripts/calibrate.py). "
        "Fitting uses commanded_force so τ absorbs unobservable 10% grip-force noise, 3 mm XY "
        "grasp offset noise, and dynamic lift effects.",
    )

    if cal is not None:
        m = cal["metrics"]
        fi = cal["fit_info"]
        add_heading(doc, "3.1 Fitted Parameters & Held-Out Metrics", level=2)
        add_styled_table(
            doc,
            headers=["Metric / Parameter", "Value"],
            rows=[
                ("Fitted η (commanded_force)", f"{cal['eta']:.4f}  (SE ± {fi['eta_se']:.4f})"),
                ("Fitted τ (commanded_force)", f"{cal['tau']:.4f}  (SE ± {fi['tau_se']:.4f})"),
                ("Total Rollouts / Split", f"{m['n_total']} valid ({m['n_excluded_deadzone']} < {m['min_force_filter_n']:.1f} N deadzone excluded from {m['n_raw']} raw); {m['n_train']} train / {m['n_test']} held-out"),
                ("Success Rate (Train / Held-Out)", f"{m['train_success_rate']:.3f}  /  {m['test_success_rate']:.3f}"),
                ("Train Log-Loss", f"{m['train_log_loss']:.4f}"),
                ("Held-Out Log-Loss (vs. Constant)", f"{m['test_log_loss']:.4f}  (baseline: {m['constant_baseline_log_loss']:.4f})"),
                ("Held-Out Accuracy (@ 0.5)", f"{m['test_accuracy']:.4f}"),
                ("Held-Out Brier Score", f"{m['test_brier']:.4f}"),
                ("Held-Out ECE (5-bin / 10-bin)", f"{m['ece_5bin']:.4f}  /  {m['ece_10bin']:.4f}"),
                ("5-Fold CV η / τ", f"η = {m['cv5_eta_mean']:.4f} ± {m['cv5_eta_std']:.4f}, τ = {m['cv5_tau_mean']:.4f} ± {m['cv5_tau_std']:.4f}"),
                ("5-Fold CV Log-Loss / Acc / OOF ECE", f"LL = {m['cv5_log_loss_mean']:.4f} ± {m['cv5_log_loss_std']:.4f}, Acc = {m['cv5_accuracy_mean']:.4f}, ECE = {m['cv5_oof_ece_5bin']:.4f}"),
                ("Diagnostic (actual_force): η, τ", f"η = {m['diagnostic_actual_force_eta']:.4f}, τ = {m['diagnostic_actual_force_tau']:.4f} (LL={m['diagnostic_actual_force_test_log_loss']:.4f})"),
                ("Calibrated X_cal: mass m", f"[{cal['x_cal']['object_mass'][0]:.3f}, {cal['x_cal']['object_mass'][1]:.3f}] kg"),
                ("Calibrated X_cal: friction μ", f"[{cal['x_cal']['object_mu'][0]:.3f}, {cal['x_cal']['object_mu'][1]:.3f}]"),
                ("Calibrated X_cal: force F", f"[{cal['x_cal']['commanded_force'][0]:.2f}, {cal['x_cal']['commanded_force'][1]:.2f}] N"),
            ],
            col_widths=[3.1, 3.9],
        )

        add_heading(doc, "3.2 Held-Out Calibration Bin Table", level=2)
        bin_rows = []
        for b in cal["calibration_bins_5"]:
            if b["count"] > 0:
                bin_rows.append(
                    (
                        b["bin"],
                        str(b["count"]),
                        f"{b['mean_pred']:.3f}",
                        f"{b['obs_rate']:.3f}",
                        f"{b['abs_gap']:.3f}",
                        f"[{b['ci_low']:.3f}, {b['ci_high']:.3f}]",
                    )
                )
            else:
                bin_rows.append((b["bin"], "0", "—", "—", "—", "—"))
        add_styled_table(
            doc,
            headers=["Prob. Bin", "N", "Mean Pred.", "Obs. Rate", "|Diff|", "95% Wilson CI"],
            rows=bin_rows,
            col_widths=[1.15, 0.65, 1.15, 1.15, 0.90, 2.00],
            alignments=[
                WD_ALIGN_PARAGRAPH.CENTER,
                WD_ALIGN_PARAGRAPH.RIGHT,
                WD_ALIGN_PARAGRAPH.RIGHT,
                WD_ALIGN_PARAGRAPH.RIGHT,
                WD_ALIGN_PARAGRAPH.RIGHT,
                WD_ALIGN_PARAGRAPH.CENTER,
            ],
        )

        add_heading(doc, "3.3 Held-Out Calibration Figure", level=2)
        add_figure(
            doc,
            os.path.join(PROJECT_ROOT, cal["figure_file"]),
            "Figure 1: Stage 1 MuJoCo Franka Panda outcome calibration. Panel A compares the "
            "fitted logistic curve p(r) = σ((r − η)/τ) against held-out outcomes and binned "
            "empirical success rates. Panel B shows the held-out reliability diagram (95% Wilson CI).",
        )

    p1_log = read_text("results/phase1_verification.txt")
    if p1_log:
        add_heading(doc, "3.4 Calibration Terminal Output", level=2)
        add_code_block(doc, "Terminal Output — results/phase1_verification.txt", p1_log, 7.3)

    add_heading(doc, "3.5 Complete Verified Source Code (Phase 1)", level=2)
    files: List[Tuple[str, str]] = [
        ("envs/panda_env.py", "Reusable MuJoCo/robosuite Panda grasp simulator with pad priority, inertia scaling, actuator clamping, mj_contactForce telemetry, and XY/force noise."),
        ("scripts/collect_rollouts.py", "Multiprocess rollout collector sampling (m, μ, κ, F) across the slip/lift boundary into data/rollouts_stage1.csv."),
        ("scripts/calibrate.py", "Stratified 75/25 log-loss MLE calibration of (η, τ), Hessian SEs, bin table, reliability diagram, and JSON artifact export."),
        ("configs/stage1.json", "Starting hyperparameters per the CAMEO-R directive."),
        ("scripts/update_doc.py", "Living Word documentation generator maintaining this report."),
    ]
    for rel_path, desc in files:
        src = read_text(rel_path)
        if src:
            add_body(doc, desc, bold_prefix=f"{rel_path} — ")
            add_code_block(doc, f"File: {rel_path}", src, 7.0)


def main() -> None:
    os.makedirs(os.path.dirname(DOC_OUTPUT), exist_ok=True)
    cal = read_json("results/stage1_calibration.json")
    doc = init_document()
    build_title_page(doc, cal)
    build_math_and_rules_section(doc)
    build_phase0_section(doc)
    build_phase1_section(doc, cal)
    doc.save(DOC_OUTPUT)
    print(f"Generated {DOC_OUTPUT} ({os.path.getsize(DOC_OUTPUT) / 1024.0:.1f} KB)")


if __name__ == "__main__":
    main()
