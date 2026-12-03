"""Render the project report from HTML to PDF.

    python src/build_report.py

The source is ``reports/report/report.html`` and the output is
``reports/report/Readmission_Project_Report.pdf``. Images are resolved
relative to the HTML file, so the report folder is self-contained.
"""

from __future__ import annotations

from pathlib import Path

from weasyprint import HTML

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "report" / "report.html"
OUTPUT = ROOT / "reports" / "report" / "Readmission_Project_Report.pdf"


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"report source not found: {SOURCE}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    HTML(filename=str(SOURCE), base_url=str(SOURCE.parent)).write_pdf(OUTPUT)
    print(f"wrote {OUTPUT}")


if __name__ == "__main__":
    main()
