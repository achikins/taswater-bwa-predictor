"""
parse_pdfs.py
-------------
Downloads TasWater Annual Drinking Water Quality Report PDFs and extracts:
  - BWA (Boil Water Alert) events
  - Microbiological compliance rates
  - Complaint counts

Run from the aquaguard/ directory:
    python src/data/parse_pdfs.py
"""

import sys
import re
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import requests
import pandas as pd
import pdfplumber

from config import DATA_RAW

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PDF source URLs
# ---------------------------------------------------------------------------
PDF_URLS = {
    "2023-24": "https://www.taswater.com.au/ArticleDocuments/286/TasWater%20Annual%20Drinking%20Water%20Quality%20Report%202023-24.pdf.aspx",
    "2022-23": "https://www.taswater.com.au/ArticleDocuments/286/TasWater%20Annual%20Drinking%20Water%20Quality%20Report%202022-23.pdf.aspx",
    "2021-22": "https://www.taswater.com.au/ArticleDocuments/286/TasWater%20Annual%20Drinking%20Water%20Quality%20Report%202021-22.pdf.aspx",
    "2020-21": "https://www.taswater.com.au/ArticleDocuments/286/ADWQR%20FY2021%20Final%20Report.PDF.aspx",
    "2019-20": "https://www.health.tas.gov.au/sites/default/files/2022-07/environmental_health_annual_drinking_water_quality_report_19-20_doh_tasmania.pdf",
    "2018-19": "https://www.health.tas.gov.au/sites/default/files/2021-12/Annual_drinking_water_quality_report_DoHTasmania2018-19.pdf",
    "2017-18": "https://www.health.tas.gov.au/sites/default/files/2021-12/Annual_drinking_water_quality_report_DoHTasmania2017-18.pdf",
    "2016-17": "https://www.health.tas.gov.au/sites/default/files/2021-12/Annual_drinking_water_quality_report_DoHTasmania2016-17.pdf",
    "2015-16": "https://www.health.tas.gov.au/sites/default/files/2021-12/Annual_drinking_water_quality_report_DoHTasmania2015-16.pdf",
    "2014-15": "https://www.health.tas.gov.au/sites/default/files/2021-12/Annual_drinking_water_quality_report_DoHTasmania2014-15.pdf",
}

# ---------------------------------------------------------------------------
# Regex helpers
# ---------------------------------------------------------------------------
_DATE_RE = re.compile(
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"
    r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s*\d{2,4}"
    r"|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s*\d{2,4})\b",
    re.IGNORECASE,
)

_BWA_KEYWORDS_RE = re.compile(r"boil\s+water|bwa|\balert\b", re.IGNORECASE)
_ALERT_TYPE_RE = re.compile(r"temporary|precautionary|long.?term", re.IGNORECASE)

_COMPLIANCE_KEYWORDS_RE = re.compile(
    r"compliance|microbiological|samples\s+taken|e\.\s*coli|thermotolerant",
    re.IGNORECASE,
)
_COMPLIANCE_HEADER_RE = re.compile(
    r"supply\s+system|samples|compliance",
    re.IGNORECASE,
)

_COMPLAINT_PATTERNS = [
    re.compile(r"(\d[\d,]*)\s+(?:water\s+quality\s+)?complaints?", re.IGNORECASE),
    re.compile(r"complaints?[:\s]+(\d[\d,]*)", re.IGNORECASE),
    re.compile(r"received\s+(\d[\d,]*)\s+complaints?", re.IGNORECASE),
]


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _safe_int(value) -> int | None:
    """Convert a string to int, stripping commas; return None on failure."""
    if value is None:
        return None
    try:
        return int(str(value).replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def _safe_float(value) -> float | None:
    """Convert a string to float, stripping % signs; return None on failure."""
    if value is None:
        return None
    try:
        return float(str(value).replace("%", "").replace(",", "").strip())
    except (ValueError, TypeError):
        return None


def _row_text(row: list) -> str:
    """Concatenate all non-None cells in a table row into a single string."""
    return " ".join(str(cell) for cell in row if cell is not None)


def _extract_dates_from_text(text: str) -> list:
    """Return all date-like strings found in *text*."""
    return _DATE_RE.findall(text)


def _extract_alert_type(text: str) -> str:
    """Return the alert type keyword found in *text*, or empty string."""
    match = _ALERT_TYPE_RE.search(text)
    return match.group(0).lower() if match else ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def download_pdf(url: str, save_path: Path) -> bool:
    """Download a PDF from *url* to *save_path*.

    Skips the download if *save_path* already exists (cache).

    Returns True on success, False on any failure.
    """
    if save_path.exists():
        logger.info("Cache hit — skipping download: %s", save_path.name)
        return True

    headers = {"User-Agent": "AquaGuard/1.0 (water quality research)"}
    try:
        response = requests.get(url, stream=True, timeout=60, headers=headers)
        if response.status_code == 200:
            content_type = response.headers.get("Content-Type", "")
            if "pdf" in content_type.lower() or "application" in content_type.lower():
                save_path.write_bytes(response.content)
                logger.info("Downloaded: %s", save_path.name)
                return True
            else:
                # Some servers return HTML for a missing resource — treat as failure.
                logger.warning(
                    "WARNING: Unexpected content-type '%s' for %s",
                    content_type,
                    save_path.name,
                )
                return False
        else:
            print(
                f"WARNING: Could not download PDF: {response.status_code} — {url}"
            )
            return False
    except Exception as exc:
        print(f"WARNING: Exception while downloading {url}: {exc}")
        return False


def extract_bwa_events(pdf_path: Path, financial_year: str) -> list:
    """Extract Boil Water Alert events from a TasWater annual report PDF.

    Searches every page for tables whose content matches BWA-related keywords
    (case-insensitive: "boil water", "bwa", "alert").

    Returns a list of dicts with keys:
        financial_year, system_name, alert_type,
        start_date_raw, end_date_raw, reason

    Returns an empty list if no matching data is found or on any exception.
    """
    results = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""

                # Quick page-level filter — skip pages with no BWA-related text.
                if not _BWA_KEYWORDS_RE.search(page_text):
                    continue

                tables = page.extract_tables()
                for table in tables:
                    if not table:
                        continue

                    # Check if *any* cell in the table matches BWA keywords.
                    table_text = " ".join(_row_text(row) for row in table)
                    if not _BWA_KEYWORDS_RE.search(table_text):
                        continue

                    # Iterate data rows (skip first row assumed to be header).
                    for row in table[1:]:
                        if not any(cell for cell in row if cell):
                            continue  # skip blank rows

                        row_str = _row_text(row)

                        cells = [
                            str(c).strip()
                            for c in row
                            if c is not None and str(c).strip()
                        ]
                        if not cells:
                            continue

                        dates = _extract_dates_from_text(row_str)
                        start_date_raw = dates[0] if len(dates) > 0 else ""
                        end_date_raw = dates[1] if len(dates) > 1 else ""

                        alert_type = _extract_alert_type(row_str)

                        # First non-date, non-BWA-keyword cell is the system name.
                        system_name = ""
                        reason_parts = []
                        for cell in cells:
                            if _DATE_RE.fullmatch(cell.strip()):
                                continue  # pure date cell
                            if not system_name and not _BWA_KEYWORDS_RE.search(cell):
                                system_name = cell
                            else:
                                reason_parts.append(cell)

                        reason = " | ".join(reason_parts)

                        results.append(
                            {
                                "financial_year": financial_year,
                                "system_name": system_name,
                                "alert_type": alert_type,
                                "start_date_raw": start_date_raw,
                                "end_date_raw": end_date_raw,
                                "reason": reason,
                            }
                        )

        if not results:
            print(
                f"WARNING: Could not extract BWA table from {financial_year} PDF. Skipping."
            )
    except Exception as exc:
        logger.error("Error extracting BWA events from %s: %s", pdf_path.name, exc)

    return results


def extract_compliance_rates(pdf_path: Path, financial_year: str) -> list:
    """Extract per-system microbiological compliance rates from an annual report PDF.

    Searches every page for tables whose headers/content mention compliance,
    microbiological testing, samples, E. coli, or thermotolerant coliforms.

    Returns a list of dicts with keys:
        financial_year, system_name, samples_taken,
        samples_compliant, compliance_rate_pct

    Returns an empty list if no matching data is found or on any exception.
    """
    results = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                if not _COMPLIANCE_KEYWORDS_RE.search(page_text):
                    continue

                tables = page.extract_tables()
                for table in tables:
                    if not table or len(table) < 2:
                        continue

                    header_row = _row_text(table[0])
                    if not _COMPLIANCE_HEADER_RE.search(header_row):
                        continue

                    # Map column indices by scanning the header row.
                    headers = [
                        str(c).lower().strip() if c else "" for c in table[0]
                    ]

                    def _col_index(*keywords):
                        for i, h in enumerate(headers):
                            if any(kw in h for kw in keywords):
                                return i
                        return None

                    idx_system = _col_index("system", "supply", "scheme", "zone")
                    idx_taken = _col_index("taken", "total", "number")
                    idx_compliant = _col_index("compliant", "pass", "meet")
                    idx_rate = _col_index("rate", "%", "percent", "compliance")

                    if idx_system is None:
                        # Fall back: assume column 0 is the system name.
                        idx_system = 0

                    for row in table[1:]:
                        cells = [
                            str(c).strip() if c is not None else "" for c in row
                        ]
                        if not any(cells):
                            continue

                        system_name = (
                            cells[idx_system] if idx_system < len(cells) else ""
                        )
                        if not system_name:
                            continue

                        samples_taken = (
                            _safe_int(cells[idx_taken])
                            if idx_taken is not None and idx_taken < len(cells)
                            else None
                        )
                        samples_compliant = (
                            _safe_int(cells[idx_compliant])
                            if idx_compliant is not None and idx_compliant < len(cells)
                            else None
                        )
                        compliance_rate_pct = (
                            _safe_float(cells[idx_rate])
                            if idx_rate is not None and idx_rate < len(cells)
                            else None
                        )

                        # Attempt to derive missing rate from counts.
                        if (
                            compliance_rate_pct is None
                            and samples_taken
                            and samples_compliant is not None
                        ):
                            try:
                                compliance_rate_pct = round(
                                    samples_compliant / samples_taken * 100, 2
                                )
                            except ZeroDivisionError:
                                pass

                        results.append(
                            {
                                "financial_year": financial_year,
                                "system_name": system_name,
                                "samples_taken": samples_taken,
                                "samples_compliant": samples_compliant,
                                "compliance_rate_pct": compliance_rate_pct,
                            }
                        )

        if not results:
            logger.warning(
                "WARNING: Could not extract compliance table from %s PDF.",
                financial_year,
            )
    except Exception as exc:
        logger.error(
            "Error extracting compliance rates from %s: %s", pdf_path.name, exc
        )

    return results


def extract_complaint_count(pdf_path: Path, financial_year: str) -> dict:
    """Extract the total water quality complaint count from an annual report PDF.

    Scans all page text for numeric complaint references using several regex
    patterns, returning the first match found.

    Returns a dict with keys: financial_year, complaint_count (int or None).
    """
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text() or ""
                for pattern in _COMPLAINT_PATTERNS:
                    match = pattern.search(page_text)
                    if match:
                        raw = match.group(1).replace(",", "")
                        count = int(raw)
                        logger.info(
                            "%s — complaint count found: %d", financial_year, count
                        )
                        return {
                            "financial_year": financial_year,
                            "complaint_count": count,
                        }
    except Exception as exc:
        logger.error(
            "Error extracting complaint count from %s: %s", pdf_path.name, exc
        )

    return {"financial_year": financial_year, "complaint_count": None}


def process_all_pdfs(
    pdf_urls: dict,
    pdf_dir: Path,
    output_path: Path,
) -> pd.DataFrame:
    """Download all annual report PDFs and extract BWA, compliance and complaint data.

    For each financial year:
      1. Download the PDF (skipped if already cached).
      2. Extract BWA events, compliance rates, and complaint counts.
      3. Persist three CSVs alongside *output_path*.

    Returns the BWA events DataFrame.
    """
    bwa_rows = []
    compliance_rows = []
    complaint_rows = []

    n_total = len(pdf_urls)
    n_downloaded = 0
    years_with_bwa = []

    for financial_year, url in pdf_urls.items():
        pdf_path = pdf_dir / f"taswater_{financial_year.replace('-', '_')}.pdf"

        success = download_pdf(url, pdf_path)
        if not success:
            logger.warning("Skipping %s — PDF unavailable.", financial_year)
            continue

        n_downloaded += 1

        # --- BWA events ---
        bwa_events = extract_bwa_events(pdf_path, financial_year)
        if bwa_events:
            years_with_bwa.append(financial_year)
            bwa_rows.extend(bwa_events)

        # --- Compliance rates ---
        compliance_rows.extend(extract_compliance_rates(pdf_path, financial_year))

        # --- Complaint count ---
        complaint_rows.append(extract_complaint_count(pdf_path, financial_year))

    out_dir = output_path.parent

    # --- Save BWA CSV ---
    bwa_columns = [
        "financial_year",
        "system_name",
        "alert_type",
        "start_date_raw",
        "end_date_raw",
        "reason",
    ]
    if bwa_rows:
        bwa_df = pd.DataFrame(bwa_rows, columns=bwa_columns)
    else:
        bwa_df = pd.DataFrame(columns=bwa_columns)

    bwa_csv_path = out_dir / "taswater_bwa_history.csv"
    bwa_df.to_csv(bwa_csv_path, index=False)
    logger.info("BWA history saved to: %s", bwa_csv_path)

    # --- Save compliance CSV ---
    compliance_columns = [
        "financial_year",
        "system_name",
        "samples_taken",
        "samples_compliant",
        "compliance_rate_pct",
    ]
    compliance_df = (
        pd.DataFrame(compliance_rows, columns=compliance_columns)
        if compliance_rows
        else pd.DataFrame(columns=compliance_columns)
    )
    compliance_csv_path = out_dir / "taswater_compliance.csv"
    compliance_df.to_csv(compliance_csv_path, index=False)
    logger.info("Compliance data saved to: %s", compliance_csv_path)

    # --- Save complaints CSV ---
    complaints_columns = ["financial_year", "complaint_count"]
    complaints_df = (
        pd.DataFrame(complaint_rows, columns=complaints_columns)
        if complaint_rows
        else pd.DataFrame(columns=complaints_columns)
    )
    complaints_csv_path = out_dir / "taswater_complaints.csv"
    complaints_df.to_csv(complaints_csv_path, index=False)
    logger.info("Complaints data saved to: %s", complaints_csv_path)

    # --- Summary ---
    print("PDF processing complete.")
    print(f"PDFs downloaded: {n_downloaded} / {n_total}")
    print(f"Years with BWA data extracted: {years_with_bwa}")
    print(f"Total BWA events found: {len(bwa_rows)}")
    print(f"Total compliance records: {len(compliance_rows)}")

    return bwa_df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pdf_dir = DATA_RAW / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    output_path = DATA_RAW / "taswater_bwa_history.csv"
    process_all_pdfs(PDF_URLS, pdf_dir, output_path)
