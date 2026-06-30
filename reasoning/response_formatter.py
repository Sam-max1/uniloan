"""reasoning/response_formatter.py

Formats the final output: a structured JSON decision packet and a PDF
review packet export. Per output_filter.py (Phase 7), every cited
source_ref in the rendered packet must resolve to a real chunk/edge before
export — that check runs downstream of this module, not inside it.
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from reasoning.schemas import DecisionPacket


def render_json(packet: DecisionPacket) -> dict:
    return json.loads(packet.model_dump_json())


def render_pdf(packet: DecisionPacket, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(output_path), pagesize=LETTER)
    story = []

    story.append(Paragraph(f"UNILOAN Decision Packet — Case {packet.case_id}", styles["Title"]))
    story.append(Spacer(1, 12))

    summary_table_data = [
        ["Borrower ID", packet.borrower_id],
        ["Decision", packet.decision],
        ["Risk Band", packet.risk_band],
        ["Confidence", f"{packet.confidence:.2f}"],
        ["Generated At", packet.generated_at.isoformat()],
    ]
    summary_table = Table(summary_table_data, colWidths=[150, 300])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), "#f0f0f0"),
                ("GRID", (0, 0), (-1, -1), 0.5, "#cccccc"),
                ("FONTSIZE", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 18))

    if packet.compliance_flags:
        story.append(Paragraph("Compliance Flags", styles["Heading2"]))
        for flag in packet.compliance_flags:
            story.append(
                Paragraph(
                    f"[{flag.get('severity', 'info')}] {flag.get('description', '')} "
                    f"(clause: {flag.get('clause_id', 'n/a')})",
                    styles["Normal"],
                )
            )
        story.append(Spacer(1, 12))

    if packet.cited_evidence:
        story.append(Paragraph("Cited Evidence", styles["Heading2"]))
        for claim in packet.cited_evidence:
            story.append(Paragraph(f"[{claim.source_ref}] {claim.text}", styles["Normal"]))
        story.append(Spacer(1, 12))

    if packet.unresolved_contradictions:
        story.append(Paragraph("Unresolved Contradictions", styles["Heading2"]))
        for c in packet.unresolved_contradictions:
            story.append(Paragraph(str(c), styles["Normal"]))
        story.append(Spacer(1, 12))

    if packet.counterfactuals:
        story.append(Paragraph("Counterfactual Explanations", styles["Heading2"]))
        for cf in packet.counterfactuals:
            story.append(
                Paragraph(
                    f"If {cf.perturbed_field} had been '{cf.hypothetical_value}' "
                    f"instead of '{cf.original_value}': {cf.hypothetical_outcome} "
                    f"(grounded in {cf.grounded_in_source_ref})",
                    styles["Normal"],
                )
            )

    doc.build(story)
    return output_path
