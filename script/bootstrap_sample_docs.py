from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas


def main() -> None:
    sample_dir = Path("sample_docs")
    sample_dir.mkdir(parents=True, exist_ok=True)

    pdf_path = sample_dir / "sample_report.pdf"
    if pdf_path.exists():
        print(f"[bootstrap] PDF already exists: {pdf_path}")
        return

    c = canvas.Canvas(str(pdf_path), pagesize=LETTER)
    width, height = LETTER

    c.setFont("Helvetica-Bold", 14)
    c.drawString(72, height - 72, "Sample Report (Demo PDF)")

    c.setFont("Helvetica", 11)
    y = height - 110
    lines = [
        "This PDF is used to demo ingestion and page-based citations.",
        "",
        "Key facts:",
        "- The Q4 2025 revenue was $2.4M.",
        "- The customer satisfaction score (CSAT) was 92%.",
        "- The primary support email is support@acme.example.",
        "",
        "Security note:",
        "Remote access requires VPN and multi-factor authentication (MFA).",
    ]

    for line in lines:
        c.drawString(72, y, line)
        y -= 16

    c.showPage()

    c.setFont("Helvetica-Bold", 12)
    c.drawString(72, height - 72, "Appendix A: Definitions")
    c.setFont("Helvetica", 11)
    y = height - 100
    lines2 = [
        "CSAT: Customer Satisfaction Score measured via post-ticket surveys.",
        "VPN: Virtual Private Network required for secure remote access.",
    ]
    for line in lines2:
        c.drawString(72, y, line)
        y -= 16

    c.save()
    print(f"[bootstrap] Created: {pdf_path}")


if __name__ == "__main__":
    main()
