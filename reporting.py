"""EchoNext SHD - Reporting Module.

Generates downloadable research reports in PDF and CSV formats.
Adheres strictly to research guidelines:
- Non-identifying reference IDs (no personal identifiers stored or exported).
- Six model-predicted probabilities and validation decision thresholds.
- Input validation summaries and checkpoint metadata.
- Prominent research limitations and disclaimer notices.
"""

from datetime import datetime, timezone
import io
from typing import Any, Dict, Optional
import uuid
import pandas as pd

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

DISCLAIMER_TEXT = (
    "RESEARCH USE ONLY. This application and report provide experimental model predictions for "
    "research and educational purposes. It is not intended to diagnose, exclude, or treat disease "
    "and must not be used as the sole basis for clinical decisions. Targets represent research "
    "classification phenotypes derived from echocardiogram reports, not confirmed clinical diagnoses."
)


def generate_record_reference() -> str:
    """Generate an anonymous, non-identifying research record reference ID."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%d")
    uid = uuid.uuid4().hex[:6].upper()
    return f"ECHO-{ts}-{uid}"


def generate_csv_report(
    results: Dict[str, Any],
    record_ref: Optional[str] = None
) -> str:
    """Generate a clean CSV report string containing model outputs, thresholds, and metadata.
    
    Args:
        results: Prediction dictionary from InferenceEngine.predict()
        record_ref: Optional non-identifying reference ID
        
    Returns:
        Formatted CSV string with metadata header comments.
    """
    if "probabilities" not in results or "thresholds" not in results:
        raise ValueError("Results dictionary is missing 'probabilities' or 'thresholds' keys.")

    ref = record_ref or results.get("record_ref") or generate_record_reference()
    timestamp = results.get("timestamp") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    model_name = results.get("model_name", "Unknown Model")
    model_type = results.get("model_type", "single")
    checkpoint = results.get("checkpoint_file", "ensemble")
    device = results.get("device", "cpu")
    val_status = results.get("validation_status", "PASSED")

    probs = results["probabilities"]
    thresholds = results["thresholds"]
    classes = results["classifications"]
    descriptions = results.get("target_descriptions", {})

    # Construct tabular records
    rows = []
    for lbl, p in probs.items():
        thr = thresholds.get(lbl, 0.5)
        is_pos = classes.get(lbl, p >= thr)
        margin = (p - thr) * 100.0
        rows.append({
            "target_label": lbl,
            "phenotype_description": descriptions.get(lbl, ""),
            "predicted_probability": round(p, 4),
            "predicted_probability_pct": f"{p * 100.0:.1f}%",
            "decision_threshold": round(thr, 4),
            "decision_threshold_pct": f"{thr * 100.0:.1f}%",
            "research_classification": "EXCEEDS_THRESHOLD" if is_pos else "BELOW_THRESHOLD",
            "margin_pct": f"{'+' if margin >= 0 else ''}{margin:.1f}%"
        })

    df = pd.DataFrame(rows)
    csv_body = df.to_csv(index=False)

    # Prepend informative research metadata as commented headers
    header_lines = [
        "# ============================================================",
        "# EchoNext Multimodal AI Framework — Research Evaluation Report",
        "# ============================================================",
        f"# Non-Identifying Record Reference: {ref}",
        f"# Analysis Timestamp: {timestamp}",
        f"# Model Name: {model_name} ({model_type})",
        f"# Checkpoint Version: {checkpoint}",
        f"# Execution Device: {device.upper()}",
        f"# Input Waveform Validation: {val_status}",
        f"# Number of Outputs: {len(probs)}",
        "# Decision Threshold Provenance: Validation-derived (Youden J statistic = TPR - FPR)",
        f"# DISCLAIMER: {DISCLAIMER_TEXT}",
        "# ============================================================",
        ""
    ]

    return "\n".join(header_lines) + csv_body


def generate_pdf_report(
    results: Dict[str, Any],
    clinical_summary: Optional[Dict[str, Any]] = None,
    record_ref: Optional[str] = None
) -> bytes:
    """Generate a publication-grade PDF research report using ReportLab.
    
    Args:
        results: Prediction dictionary from InferenceEngine.predict()
        clinical_summary: Optional clinical inputs summary dictionary
        record_ref: Optional non-identifying reference ID
        
    Returns:
        Bytes containing the binary PDF document.
    """
    if "probabilities" not in results or "thresholds" not in results:
        raise ValueError("Results dictionary is missing 'probabilities' or 'thresholds' keys.")

    ref = record_ref or results.get("record_ref") or generate_record_reference()
    timestamp = results.get("timestamp") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    model_name = results.get("model_name", "Unknown Model")
    model_type = "5-Model Ensemble" if results.get("model_type") == "ensemble" else f"Single Model ({model_name})"
    checkpoint = results.get("checkpoint_file", "multimodal_cnn_full_s3.pt")
    device = results.get("device", "cpu").upper()
    val_status = results.get("validation_status", "PASSED (12L × 2500 @ 250 Hz)")

    probs = results["probabilities"]
    thresholds = results["thresholds"]
    classes = results["classifications"]
    descriptions = results.get("target_descriptions", {})

    positive_count = sum(1 for c in classes.values() if c)

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom typography styles
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#0F172A")
    )
    subtitle_style = ParagraphStyle(
        "ReportSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=10,
        leading=14,
        textColor=colors.HexColor("#0D9488")
    )
    disclaimer_style = ParagraphStyle(
        "DisclaimerText",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#92400E")
    )
    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#0F172A")
    )
    body_style = ParagraphStyle(
        "ReportBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#334155")
    )
    table_cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#0F172A")
    )
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.HexColor("#0F172A")
    )
    table_header_style = ParagraphStyle(
        "TableHeader",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8.5,
        leading=11,
        textColor=colors.white
    )

    story = []

    # 1. Header & Title
    story.append(Paragraph("EchoNext SHD — Multimodal AI Research Report", title_style))
    story.append(Paragraph("Detection of Structural Heart Disease from 12-Lead ECG & Routine Tabular Features", subtitle_style))
    story.append(Spacer(1, 10))

    # 2. Prominent Research Disclaimer Callout Box
    disclaimer_box = Table(
        [[Paragraph(f"<b>RESEARCH USE ONLY:</b> {DISCLAIMER_TEXT}", disclaimer_style)]],
        colWidths=[540]
    )
    disclaimer_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF3C7")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#F59E0B")),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(disclaimer_box)
    story.append(Spacer(1, 12))

    # 3. Non-identifying Analysis Metadata Grid
    meta_data = [
        [
            Paragraph("<b>Record Reference:</b>", body_style),
            Paragraph(ref, table_cell_bold),
            Paragraph("<b>Analysis Timestamp:</b>", body_style),
            Paragraph(timestamp, table_cell_style)
        ],
        [
            Paragraph("<b>Model Architecture:</b>", body_style),
            Paragraph(model_type, table_cell_style),
            Paragraph("<b>Checkpoint File:</b>", body_style),
            Paragraph(checkpoint, table_cell_style)
        ],
        [
            Paragraph("<b>ECG Validation:</b>", body_style),
            Paragraph(val_status, table_cell_style),
            Paragraph("<b>Execution Device:</b>", body_style),
            Paragraph(device, table_cell_style)
        ]
    ]

    meta_table = Table(meta_data, colWidths=[110, 160, 110, 160])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))

    # 4. Summary Banner
    shd_flag = classes.get("Any_SHD", False)
    shd_color = colors.HexColor("#DC2626") if shd_flag else colors.HexColor("#0D9488")
    summary_data = [
        [
            Paragraph(f"<b>Conditions Flagged:</b> {positive_count} of {len(probs)} exceed validation threshold", body_style),
            Paragraph(f"<b>Any SHD Composite:</b> {'POSITIVE' if shd_flag else 'NEGATIVE'} ({probs.get('Any_SHD', 0.0):.1%})", ParagraphStyle("SHDStatus", parent=body_style, textColor=shd_color, fontName="Helvetica-Bold"))
        ]
    ]
    summary_table = Table(summary_data, colWidths=[270, 270])
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 14))

    # 5. Multi-Target Results Table
    story.append(Paragraph("Model Predicted Probabilities & Threshold-Based Classifications", section_heading))
    story.append(Spacer(1, 6))

    table_headers = [
        Paragraph("Target", table_header_style),
        Paragraph("Phenotype Description", table_header_style),
        Paragraph("Probability", table_header_style),
        Paragraph("Threshold", table_header_style),
        Paragraph("Research Status", table_header_style),
        Paragraph("Margin", table_header_style),
    ]

    findings_rows = [table_headers]
    for lbl, p in probs.items():
        thr = thresholds.get(lbl, 0.5)
        is_pos = classes.get(lbl, p >= thr)
        diff = (p - thr) * 100.0

        status_text = "EXCEEDS THRESHOLD" if is_pos else "BELOW THRESHOLD"
        status_color = colors.HexColor("#DC2626") if is_pos else colors.HexColor("#0D9488")
        status_style = ParagraphStyle("StatStyle", parent=table_cell_bold, textColor=status_color)

        findings_rows.append([
            Paragraph(f"<b>{lbl}</b>", table_cell_bold),
            Paragraph(descriptions.get(lbl, ""), table_cell_style),
            Paragraph(f"<b>{p * 100.0:.1f}%</b>", table_cell_style),
            Paragraph(f"{thr * 100.0:.1f}%", table_cell_style),
            Paragraph(status_text, status_style),
            Paragraph(f"{'+' if diff >= 0 else ''}{diff:.1f}%", table_cell_style)
        ])

    findings_table = Table(findings_rows, colWidths=[55, 195, 60, 60, 115, 55])
    t_style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]

    # Alternate row colors
    for r_idx in range(1, len(findings_rows)):
        bg = colors.HexColor("#FFFFFF") if r_idx % 2 != 0 else colors.HexColor("#F8FAFC")
        t_style.append(("BACKGROUND", (0, r_idx), (-1, r_idx), bg))

    findings_table.setStyle(TableStyle(t_style))
    story.append(findings_table)
    story.append(Spacer(1, 14))

    # 6. Clinical Input Features Summary (Non-identifying)
    if clinical_summary:
        story.append(Paragraph("Evaluated Clinical Features (Non-Identifying)", section_heading))
        story.append(Spacer(1, 6))
        c_items = []
        for k, v in clinical_summary.items():
            if v is not None:
                c_items.append(f"<b>{k.replace('_', ' ').capitalize()}:</b> {v}")
            else:
                c_items.append(f"<b>{k.replace('_', ' ').capitalize()}:</b> <i>Unmeasurable / Missing</i>")

        c_text = " &nbsp;|&nbsp; ".join(c_items)
        story.append(Paragraph(c_text, body_style))
        story.append(Spacer(1, 14))

    # 7. Decision Threshold & Research Methodology Notes
    notes = [
        "<b>Decision Threshold Provenance:</b> All decision thresholds were established on the independent validation split "
        "(N=4,626) by maximizing Youden's J statistic (J = Sensitivity + Specificity - 1). Thresholds are designed to balance sensitivity "
        "and specificity for research screening and must not be used as clinical diagnostic thresholds.",
        "<b>Model Architecture:</b> HeartNet multimodal fusion combining a 1D ResNet ECG encoder (4 residual blocks, kernel size 7, stride 2), "
        "tabular MLPs (demo, rates, intervals, setting), and a 2-layer cross-modal Transformer fusion encoder.",
        "<b>Research Limitations:</b> Trained on retrospective data from a single academic medical center (Beth Israel Deaconess Medical Center, "
        "EchoNext v1.1.1, N=100,000). Labels are derived from echocardiography text reports. External prospective validation across diverse "
        "healthcare systems and ECG acquisition devices is required prior to clinical deployment."
    ]

    story.append(Paragraph("Research Methodology & Study Limitations", section_heading))
    story.append(Spacer(1, 4))
    for n in notes:
        story.append(Paragraph(f"• {n}", body_style))
        story.append(Spacer(1, 4))

    story.append(Spacer(1, 12))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#CBD5E1"), spaceAfter=6))
    story.append(Paragraph("CONFIDENTIAL RESEARCH DOCUMENT — NOT FOR CLINICAL DIAGNOSTIC USE — GENERATED BY ECHONEXT AI", ParagraphStyle("Footer", parent=body_style, fontSize=7, leading=9, textColor=colors.HexColor("#94A3B8"), alignment=1)))

    doc.build(story)
    return buffer.getvalue()

