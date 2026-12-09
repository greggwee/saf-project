"""Build the two-part strategy research report and record its input provenance."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from saf.evaluation.corrlib import file_digest


def export_complete_strategy_report(
    primary_study: Path, native_study: Path, audit_json: Path, output_path: Path
) -> None:
    """Combine the primary study and native supplement, preserving section pages.

    All numbers are read from saved CSV/JSON inputs. PDF bookmarks distinguish
    the eight-page original study from the four-page supplementary checks.
    A sibling JSON records rendering dependencies, input hashes and source hashes.
    """
    from pypdf import PdfReader, PdfWriter

    from saf.evaluation.strategy_report import export_strategy_report
    from saf.evaluation.strategy_supplement_report import export_strategy_supplement

    primary_study, native_study = Path(primary_study), Path(native_study)
    audit_json, output_path = Path(audit_json), Path(output_path)
    if (primary_study / ".incomplete_study").exists() or (
        native_study / ".incomplete_native_extension"
    ).exists():
        raise ValueError("Complete both studies before generating the combined report.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="strategy-report-", dir=output_path.parent) as temporary:
        main_pdf = Path(temporary) / "main.pdf"
        native_pdf = Path(temporary) / "native.pdf"
        export_strategy_report(primary_study, main_pdf)
        export_strategy_supplement(primary_study, native_study, audit_json, native_pdf)
        if len(PdfReader(main_pdf).pages) != 8 or len(PdfReader(native_pdf).pages) != 4:
            raise ValueError("Unexpected study/supplement page count.")
        writer = PdfWriter()
        writer.append(main_pdf, outline_item="Part 1: strategy study, 2023-2025")
        writer.append(native_pdf, outline_item="Part 2: native data, 2026 and additional checks")
        writer.add_metadata(
            {
                "/Title": "Correlation forecasts: strategy research and data checks",
                "/Author": "SAF correlation project",
                "/Subject": "Actual forecasts, prespecified strategies, native returns and limitations",
            }
        )
        with output_path.open("wb") as stream:
            writer.write(stream)
    files = [
        *primary_study.glob("*.csv"),
        *native_study.glob("*.csv"),
        primary_study / "manifest.json",
        native_study / "manifest.json",
        audit_json,
    ]
    sources = [
        "report.py",
        "strategy_report.py",
        "strategy_supplement_report.py",
        "strategy_reporting.py",
    ]
    metadata = {
        "report": str(output_path.resolve()),
        "pages": 12,
        "sections": "Original study 1-8, native supplement 1-4; PDF bookmarks identify both parts",
        "input_sha256": {str(p.resolve()): file_digest(p) for p in sorted(files)},
        "report_source_sha256": {
            name: file_digest(Path(__file__).parent / name) for name in sources
        },
        "package_versions": {name: version(name) for name in ["reportlab", "pypdf"]},
        "pdf_sha256": file_digest(output_path),
    }
    output_path.with_suffix(".manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
