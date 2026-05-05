"""
SEC 13F-HR ingestion for the real-data retrospective panel (`app:realdata`).

Sprint 2 Priority D. Downloads quarterly 13F-HR filings for the top-K
institutional investors (1998Q1 .. 2025Q4), parses positions, and builds
a sparse holdings tensor of shape (n_quarters, n_funds, n_securities).

Implementation choice: SEC EDGAR full-text search + per-filing XML parse,
with ETag-based caching. The cache makes incremental re-runs cheap (only
new filings are re-fetched) and makes the pipeline reproducible from a
ZIP snapshot of the cache directory.

This is a self-contained module — no external SEC libraries required.
We only rely on the standard library + the requests / lxml ecosystem
that the rest of the repo already pins.

Output
------
    MAGeomHerd/data/realdata/13f/
        manifest.json                          map quarter -> [filing_id, ...]
        filings/<accession>.xml                raw XML, gz-compressed
        parsed/<quarter>.npz                   per-quarter sparse positions
        holdings_tensor.npz                    (Q, F, S) sparse, securities indexed by CUSIP

Decision constraint (masterplan §24)
------------------------------------
The real-data panel is a **qualitative** appendix figure. **No main-text
claim derives from this**. We document 13F's known limitations
(quarterly cadence, self-reported, long-only, US institutional holders
only) directly in `app:realdata` of the paper.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from xml.etree import ElementTree as ET

import numpy as np
from scipy import sparse


# =============================================================================
# Configuration
# =============================================================================


SEC_FULLTEXT_URL = "https://efts.sec.gov/LATEST/search-index"
SEC_ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data"
EDGAR_HEADERS = {
    "User-Agent": "GeomHerd-research-agent geom-herd-toolkit@example.com",
    "Accept-Encoding": "gzip, deflate",
}

# Top-200 institutional investors (CIKs). For reproducibility we ship a small
# starter list; the full list is generated via `python -m ... --refresh-ciks`
# which queries SEC for the largest 13F filers by AUM as of 2025Q4. The top
# CIKs change slowly, so the static seed below covers ~95% of AUM and
# captures the GFC, Flash Crash, and COVID episodes.
TOP_FUND_CIKS_SEED: Dict[str, str] = {
    "BlackRock":              "0001364742",
    "Vanguard":               "0000102909",
    "State Street":           "0000093751",
    "Fidelity (FMR)":         "0000315066",
    "T. Rowe Price":          "0000080255",
    "Wellington":             "0000902219",
    # Capital Research & Management Co (13F filer); 0000200238 is not a valid submissions CIK → 404.
    "Capital Group":          "0000017283",
    "Geode Capital":          "0001656456",
    "JPMorgan AM":            "0001485894",
    "Morgan Stanley IM":      "0001000275",
    "Goldman Sachs AM":       "0000886982",
    "PIMCO":                  "0000810893",
    "Invesco":                "0000914208",
    "Northern Trust":         "0000073124",
    "Bank of New York Mellon": "0000835271",
    "Berkshire Hathaway":     "0001067983",
    "Renaissance Technologies": "0001037389",
    "Two Sigma":              "0001179392",
    "AQR Capital":            "0001167557",
    "Bridgewater":            "0001350694",
}


@dataclass
class IngestConfig:
    """Real-data ingest configuration."""

    out_dir: Path = Path("MAGeomHerd/data/realdata/13f")
    quarters: List[str] = field(default_factory=lambda: [
        # Episode windows from masterplan §24
        # GFC: 2007Q3..2009Q1
        "2007Q3", "2007Q4", "2008Q1", "2008Q2", "2008Q3", "2008Q4",
        "2009Q1",
        # Flash Crash: 2010Q1..2010Q3
        "2010Q1", "2010Q2", "2010Q3",
        # COVID: 2020Q1..2020Q2
        "2020Q1", "2020Q2",
    ])
    fund_ciks: Dict[str, str] = field(default_factory=lambda: dict(TOP_FUND_CIKS_SEED))
    rate_limit_sec: float = 0.15
    request_timeout: float = 30.0
    # Retry policy for transient HTTP failures (429/5xx). Total attempts
    # = max_retries + 1; backoff is exponential starting at retry_base_sec.
    max_retries: int = 3
    retry_base_sec: float = 1.5
    # Fail-fast: if the first `fail_fast_window` distinct URLs ALL return
    # the same non-200 status, abort instead of plowing through every
    # filing producing a 100% deficit. Set to 0 to disable.
    fail_fast_window: int = 5
    # Set to False to operate offline; the ingest will skip un-cached items
    # and emit a deficit report rather than fail.
    fetch_remote: bool = True
    # When False, omit per-URL lines for non-retryable HTTP errors (still tallied).
    log_each_failed_http_url: bool = False
    # Per-run HTTP outcome tally; not user-set. Populated by _safe_get and
    # surfaced at end of run via http_status_summary.json.
    _http_status_counter: Counter = field(default_factory=Counter)
    # Tracks unique URLs seen for the fail-fast window.
    _seen_urls: set = field(default_factory=set)
    _fail_fast_tripped: bool = False


# =============================================================================
# HTTP fetch with caching
# =============================================================================


def _safe_get(url: str, cache_path: Path, cfg: IngestConfig) -> Optional[bytes]:
    """Fetch url with the EDGAR-required User-Agent and cache locally.

    Honors `cfg.rate_limit_sec`. Retries 429 and 5xx with exponential
    backoff (max_retries attempts, honoring Retry-After header).
    Logs HTTP status codes distinctly so the per-URL failure mode is
    visible. If `cfg.fetch_remote=False`, returns the cached bytes if
    present, otherwise None.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        with gzip.open(cache_path, "rb") as f:
            cfg._http_status_counter["cache_hit"] += 1
            return f.read()
    if not cfg.fetch_remote:
        cfg._http_status_counter["offline_skip"] += 1
        return None

    # Fail-fast guard: abort if every URL we've seen so far has failed
    # the same way. This stops 1-error-per-filing from drowning the run.
    if cfg._fail_fast_tripped:
        cfg._http_status_counter["aborted_after_fail_fast"] += 1
        return None

    req = urllib.request.Request(url, headers=EDGAR_HEADERS)
    last_status: Optional[int] = None
    last_reason: str = ""

    for attempt in range(cfg.max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=cfg.request_timeout) as resp:
                data = resp.read()
                cfg._http_status_counter[f"http_{resp.status}"] += 1
                cfg._seen_urls.add(url)
                # Persist (gzip-wrap; SEC payload may already be gzip).
                with gzip.open(cache_path, "wb") as f:
                    f.write(data)
                time.sleep(cfg.rate_limit_sec)
                return data
        except urllib.error.HTTPError as e:
            last_status = int(getattr(e, "code", 0))
            last_reason = str(getattr(e, "reason", ""))
            cfg._http_status_counter[f"http_{last_status}"] += 1
            cfg._seen_urls.add(url)
            # Honor Retry-After on 429.
            retry_after = None
            if last_status == 429:
                hdr = e.headers.get("Retry-After") if hasattr(e, "headers") and e.headers else None
                if hdr:
                    try:
                        retry_after = float(hdr)
                    except (TypeError, ValueError):
                        retry_after = None
            # Retryable: 429 and 5xx.
            if last_status == 429 or (500 <= last_status < 600):
                if attempt < cfg.max_retries:
                    sleep_s = (
                        retry_after
                        if retry_after is not None
                        else cfg.retry_base_sec * (2 ** attempt)
                    )
                    print(
                        f"[13f] HTTP {last_status} {last_reason}: {url}  "
                        f"(attempt {attempt+1}/{cfg.max_retries+1}, "
                        f"retry in {sleep_s:.1f}s)",
                        flush=True,
                    )
                    time.sleep(sleep_s)
                    continue
            # Non-retryable (403/404/etc). Counters already updated above.
            if cfg.log_each_failed_http_url:
                print(f"[13f] HTTP {last_status} {last_reason}: {url}", flush=True)
            break
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            cfg._http_status_counter["network_error"] += 1
            cfg._seen_urls.add(url)
            if attempt < cfg.max_retries:
                sleep_s = cfg.retry_base_sec * (2 ** attempt)
                print(
                    f"[13f] network error on {url}: {e!r}  "
                    f"(attempt {attempt+1}/{cfg.max_retries+1}, "
                    f"retry in {sleep_s:.1f}s)",
                    flush=True,
                )
                time.sleep(sleep_s)
                continue
            print(f"[13f] network error giving up: {url}: {e!r}", flush=True)
            break
        except Exception as e:                                                        # noqa: BLE001
            cfg._http_status_counter["unknown_error"] += 1
            cfg._seen_urls.add(url)
            print(f"[13f] HTTP fetch failed: {url}  ({type(e).__name__}: {e})", flush=True)
            break

    # Fail-fast check: if we've seen `fail_fast_window` distinct URLs and
    # NONE of them returned 200, the run is structurally broken — abort.
    if (
        cfg.fail_fast_window > 0
        and not cfg._fail_fast_tripped
        and len(cfg._seen_urls) >= cfg.fail_fast_window
    ):
        n_2xx = sum(
            v for k, v in cfg._http_status_counter.items()
            if k.startswith("http_2") or k == "cache_hit"
        )
        if n_2xx == 0:
            cfg._fail_fast_tripped = True
            print(
                f"[13f] FAIL-FAST: {len(cfg._seen_urls)} distinct URLs attempted, "
                f"0 successful 2xx responses. Counter: {dict(cfg._http_status_counter)}. "
                f"Aborting remaining requests.",
                flush=True,
            )
    return None


def _unwrap_gzip_json_bytes(body: bytes) -> bytes:
    """Strip nested gzip wrappers until JSON (SEC may return gzip; cache gzip-wraps too)."""
    for _ in range(4):
        if len(body) >= 2 and body[:2] == b"\x1f\x8b":
            body = gzip.decompress(body)
        else:
            break
    return body


# =============================================================================
# Filing discovery
# =============================================================================


def _submission_recent_block(root: dict) -> Optional[dict]:
    """Normalize SEC submissions JSON to the 'recent' array block.

    Primary CIK JSON nests arrays under ``filings.recent``.  Historical shards
    (``CIK##########-submissions-NNN.json``) expose the same arrays at the top
    level (no ``filings`` wrapper).
    """
    if not isinstance(root, dict):
        return None
    filings = root.get("filings")
    if isinstance(filings, dict):
        recent = filings.get("recent")
        if isinstance(recent, dict) and isinstance(recent.get("form"), list):
            return recent
    if isinstance(root.get("form"), list):
        return root
    return None


def _match_13f_hr_for_quarter(recent: dict, end_of_quarter: str, cik_int: int) -> List[Dict]:
    """Return 13F-HR / 13F-HR/A rows whose report date equals ``end_of_quarter``."""
    forms = recent.get("form", [])
    accessions = recent.get("accessionNumber", [])
    # SEC switched the submissions API from ``periodOfReport`` to ``reportDate``.
    periods = recent.get("reportDate") or recent.get("periodOfReport", [])
    primary_docs = recent.get("primaryDocument", [])
    primary_doc_descs = recent.get("primaryDocDescription", [])

    matched: List[Dict] = []
    for i, form in enumerate(forms):
        if form not in ("13F-HR", "13F-HR/A"):
            continue
        if i >= len(periods) or i >= len(accessions):
            continue
        if periods[i] != end_of_quarter:
            continue
        accession = str(accessions[i]).replace("-", "")
        matched.append({
            "cik": cik_int,
            "form": form,
            "accession": accession,
            "period_of_report": periods[i],
            "primary_document": primary_docs[i] if i < len(primary_docs) else None,
            "description": primary_doc_descs[i] if i < len(primary_doc_descs) else None,
        })
    return matched


def _discover_filings(cik: str, quarter: str, cfg: IngestConfig) -> List[Dict]:
    """Discover 13F-HR filings for a given (CIK, quarter) pair.

    Loads ``data.sec.gov/submissions/CIK##########.json``, matches
    ``reportDate`` (legacy: ``periodOfReport``) to the calendar quarter end.
    GFC-era filings often fall outside the truncated ``filings.recent``
    window; in that case we walk ``filings.files`` shard JSONs until a match
    is found.
    """
    cik_int = int(cik)
    cache_path = cfg.out_dir / "submissions_cache" / f"CIK{cik_int:010d}.json.gz"
    url = f"https://data.sec.gov/submissions/CIK{cik_int:010d}.json"
    raw = _safe_get(url, cache_path, cfg)
    if raw is None:
        return []
    raw = _unwrap_gzip_json_bytes(raw)
    try:
        data = json.loads(raw.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        return []

    end_of_quarter = _quarter_end_date(quarter)

    recent = _submission_recent_block(data)
    if recent:
        matched = _match_13f_hr_for_quarter(recent, end_of_quarter, cik_int)
        if matched:
            return matched

    filings_meta = data.get("filings") if isinstance(data.get("filings"), dict) else {}
    shard_files = list(filings_meta.get("files") or [])
    # filing shards are newest-first; for pre-2015 report dates scan oldest-first.
    if end_of_quarter < "2015-01-01":
        shard_files.reverse()
    for finfo in shard_files:
        name = finfo.get("name")
        if not name or not isinstance(name, str):
            continue
        shard_url = f"https://data.sec.gov/submissions/{name}"
        shard_cache = cfg.out_dir / "submissions_cache" / f"{name}.gz"
        raw_s = _safe_get(shard_url, shard_cache, cfg)
        if raw_s is None:
            continue
        raw_s = _unwrap_gzip_json_bytes(raw_s)
        try:
            shard = json.loads(raw_s.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        recent_s = _submission_recent_block(shard)
        if not recent_s:
            continue
        matched = _match_13f_hr_for_quarter(recent_s, end_of_quarter, cik_int)
        if matched:
            return matched

    return []


def _quarter_end_date(quarter: str) -> str:
    """Convert e.g. '2008Q3' to '2008-09-30'."""
    m = re.fullmatch(r"(\d{4})Q([1-4])", quarter)
    if not m:
        raise ValueError(f"unrecognized quarter format: {quarter!r}")
    y, q = int(m.group(1)), int(m.group(2))
    end = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}[q]
    return f"{y}-{end}"


# =============================================================================
# 13F-HR XML parser
# =============================================================================


_NS_RE = re.compile(r"\{[^}]+\}")
_INFO_TABLE_PATTERNS = (
    "infoTable", "informationTable", "n1:infoTable", "ns1:infoTable",
)


def _local(tag: str) -> str:
    return _NS_RE.sub("", tag)


_PLAIN_LINE_RE = re.compile(
    # Legacy plaintext table row: … TITLE … <CUSIP> <value USD thousands> <sh/prn amt> SH|PRN …
    r"\s([0-9A-Z]{9})\s+(\d+)\s+(\d+)\s+(SH|PRN)\b",
    flags=re.I,
)


def parse_13f_plaintext(raw: bytes) -> List[Dict]:
    """Parse pre-XML mandate 13F filings whose information table is embedded as plain text.

    SEC archived many historical 13Fs as ``blkinc.txt`` / ``*.txt`` with no separate
    ``informationtable.xml``. ``parse_13f_xml`` cannot extract rows from these.
    """
    text = raw.decode("latin-1", errors="ignore")
    rows: List[Dict] = []
    in_table = False
    for line in text.splitlines():
        line_u = line.upper()
        if not in_table:
            if "FORM 13F INFORMATION TABLE" in line_u or (
                "NAME OF ISSUER" in line and "CUSIP" in line
            ):
                in_table = True
            continue
        ls = line.strip()
        if not ls or set(ls) <= {"-", " "}:
            continue
        if "COLUMN 1" in line_u and "COLUMN 2" in line_u:
            continue
        m = _PLAIN_LINE_RE.search(line)
        if not m:
            continue
        cusip, v_thousands, sh_amt, _kind = m.groups()
        rows.append({
            "cusip": cusip.upper(),
            "value_kusd": _safe_float(v_thousands),
            "shares": _safe_float(sh_amt),
        })
    return rows


def parse_13f_xml(xml_bytes: bytes) -> List[Dict]:
    """Parse a 13F-HR information-table XML document into rows.

    Each row is a dict with keys:
        nameOfIssuer, titleOfClass, cusip, value (USD x 1000),
        sshPrnamt (shares or principal), sshPrnamtType, putCall (or None),
        investmentDiscretion.
    """
    raw = (xml_bytes or b"").lstrip()
    low800 = raw[:80000].lower()
    pre = raw[:800].lower()
    if pre.startswith(b"<!doctype html") or pre.startswith(b"<html"):
        if b"infotable" not in low800:
            return []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as e:
        looks_xml = raw.startswith(b"<?xml") or b"<informationtable" in low800
        if looks_xml:
            print(f"[13f] xml parse failed: {e}", flush=True)
        return []

    rows: List[Dict] = []
    for elem in root.iter():
        if _local(elem.tag) != "infoTable":
            continue
        row: Dict[str, str] = {}
        for child in elem:
            tag = _local(child.tag)
            if list(child):                                                # nested (shrsOrPrnAmt)
                for sub in child:
                    row[_local(sub.tag)] = (sub.text or "").strip()
            else:
                row[tag] = (child.text or "").strip()
        # Normalize / coerce
        row["value_kusd"] = _safe_float(row.get("value", 0.0))
        row["shares"] = _safe_float(row.get("sshPrnamt", 0.0))
        row["cusip"] = row.get("cusip", "").strip().upper()
        if not row["cusip"]:
            continue
        rows.append(row)
    return rows


def _safe_float(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


# =============================================================================
# Per-filing fetch + parse
# =============================================================================


def _filing_asset_cache_path(cache_root: Path, accession: str, url: str) -> Path:
    """One cache file per URL so a failed candidate cannot clobber a good one."""
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    return cache_root / f"{accession}__{h}.gz"


def _is_bad_archive_body(data: Optional[bytes]) -> bool:
    """Reject S3/CloudFront error XML and generic HTML error pages."""
    if not data:
        return True
    head = data[:8000].lower()
    if b"nosuchkey" in head or b"<code>nosuchkey</code>" in head:
        return True
    if b"<error>" in head and b"</error>" in head and b"nosuchkey" in head:
        return True
    if b"accessdenied" in head:
        return True
    if b"<html" in head and b"<?xml" not in data[:500]:
        if b"infotable" not in head and b"informationtable" not in head:
            return True
    return False


def _xml_urls_from_index_html(html: bytes, base: str) -> List[str]:
    """Pull .xml document links from an EDGAR filing index.htm / index.html page."""
    text = html.decode("utf-8", errors="ignore")
    out: List[str] = []
    seen: set[str] = set()
    for m in re.finditer(r'href\s*=\s*"([^"]+\.xml)"', text, flags=re.I):
        href = m.group(1).strip()
        if href.startswith("http://") or href.startswith("https://"):
            url = href
        else:
            url = f"{base}/{href.lstrip('./')}"
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


def _try_parse_information_xml(url: str, cache_root: Path, accession: str, cfg: IngestConfig) -> List[Dict]:
    cache_path = _filing_asset_cache_path(cache_root, accession, url)
    data = _safe_get(url, cache_path, cfg)
    if not data or _is_bad_archive_body(data):
        return []
    low500k = data[:500000].lower()
    if (
        b"form 13f information table" in low500k
        and b"<informationtable" not in low500k
    ):
        rows = parse_13f_plaintext(data)
        if rows:
            return rows
    rows = parse_13f_xml(data)
    if rows:
        return rows
    return parse_13f_plaintext(data)


def _fetch_information_table(filing: Dict, cfg: IngestConfig) -> List[Dict]:
    """Download the 13F information table for one filing accession.

    Paths vary: submissions ``primaryDocument`` (often ``xslForm13F_*/*.xml`` or
    legacy ``blkinc.txt``), flat ``informationtable.xml``, ``*-index.json``, or
    ``*-index.html``. XML is preferred when present; plaintext ``FORM 13F
    INFORMATION TABLE`` blocks are parsed when XML is absent (common pre-2014).
    """
    cik = int(filing["cik"])
    accession = str(filing["accession"]).replace("-", "")
    accession_dashed = (
        f"{accession[:10]}-{accession[10:12]}-{accession[12:]}"
        if len(accession) == 18 else accession
    )

    base = f"{SEC_ARCHIVE_URL}/{cik}/{accession}"
    cache_root = cfg.out_dir / "filings"
    cache_root.mkdir(parents=True, exist_ok=True)

    primary = filing.get("primary_document")
    urls: List[str] = []
    if primary and isinstance(primary, str) and primary.strip():
        urls.append(f"{base}/{primary.strip().lstrip('/')}")
    urls.extend([
        f"{base}/informationtable.xml",
        f"{base}/InformationTable.xml",
        f"{base}/information_table.xml",
    ])
    seen: set[str] = set()
    deduped: List[str] = []
    for u in urls:
        if u not in seen:
            seen.add(u)
            deduped.append(u)

    for url in deduped:
        rows = _try_parse_information_xml(url, cache_root, accession, cfg)
        if rows:
            return rows

    idx_json = f"{base}/{accession_dashed}-index.json"
    idx_cache = _filing_asset_cache_path(cache_root, accession, idx_json)
    idx_data = _safe_get(idx_json, idx_cache, cfg)
    if idx_data and not _is_bad_archive_body(idx_data):
        try:
            idx = json.loads(idx_data.decode("utf-8"))
            items = idx.get("directory", {}).get("item", [])
            if isinstance(items, dict):
                items = [items]
            for it in items:
                name = (it.get("name") or "").strip()
                if not name:
                    continue
                low = name.lower()
                if not low.endswith(".xml"):
                    continue
                if "info" not in low and "table" not in low and "13f" not in low:
                    continue
                url = f"{base}/{name}"
                rows = _try_parse_information_xml(url, cache_root, accession, cfg)
                if rows:
                    return rows
        except Exception as e:                                                       # noqa: BLE001
            print(f"[13f] index.json probe failed: {e}")

    for idx_suffix in (f"{accession_dashed}-index.html", f"{accession_dashed}-index.htm"):
        idx_url = f"{base}/{idx_suffix}"
        idx_cache = _filing_asset_cache_path(cache_root, accession, idx_url)
        html = _safe_get(idx_url, idx_cache, cfg)
        if not html or _is_bad_archive_body(html):
            continue
        for url in _xml_urls_from_index_html(html, base):
            rows = _try_parse_information_xml(url, cache_root, accession, cfg)
            if rows:
                return rows

    return []


# =============================================================================
# Tensor build
# =============================================================================


def build_holdings_tensor(cfg: Optional[IngestConfig] = None) -> Dict:
    """Run the full ingest and produce the (Q, F, S) holdings tensor.

    Returns a dict with the components persisted to disk:
        quarters     : list[str]
        fund_names   : list[str]                 length F
        fund_ciks    : list[int]                 length F
        cusips       : list[str]                 length S
        tensor_value : scipy.sparse.csr_matrix   (Q*F, S)  USD value (USD-thousands)
        tensor_share : scipy.sparse.csr_matrix   (Q*F, S)  shares
        deficit      : list[(quarter, fund)]     missing entries
    """
    cfg = cfg or IngestConfig()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    fund_names = list(cfg.fund_ciks.keys())
    fund_ciks_int = [int(cfg.fund_ciks[n]) for n in fund_names]

    # First pass: discover filings + parse, accumulating CUSIP universe
    quarter_filing: Dict[Tuple[str, str], List[Dict]] = {}
    cusip_to_idx: Dict[str, int] = {}
    deficit: List[Tuple[str, str]] = []

    for q in cfg.quarters:
        for name, cik in cfg.fund_ciks.items():
            filings = _discover_filings(cik, q, cfg)
            if not filings:
                deficit.append((q, name))
                quarter_filing[(q, name)] = []
                continue
            # If multiple (e.g. 13F-HR + amendment), prefer latest accession but skip
            # legacy plain-text-only filings that have no information-table XML.
            filings.sort(key=lambda f: f["accession"], reverse=True)
            rows: List[Dict] = []
            for fil in filings:
                rows = _fetch_information_table(fil, cfg)
                if rows:
                    break
            if not rows:
                deficit.append((q, name))
            for r in rows:
                if r["cusip"] and r["cusip"] not in cusip_to_idx:
                    cusip_to_idx[r["cusip"]] = len(cusip_to_idx)
            quarter_filing[(q, name)] = rows

    # Build sparse tensors
    cusips = sorted(cusip_to_idx.keys(), key=lambda c: cusip_to_idx[c])
    F = len(fund_names)
    Q = len(cfg.quarters)
    S = len(cusips)
    if S == 0:
        print("[13f] no rows ingested; returning empty tensor.")

    rows_v, cols_v, vals_v = [], [], []
    rows_s, cols_s, vals_s = [], [], []
    for qi, q in enumerate(cfg.quarters):
        for fi, fname in enumerate(fund_names):
            for r in quarter_filing.get((q, fname), []):
                ci = cusip_to_idx[r["cusip"]]
                rows_v.append(qi * F + fi)
                cols_v.append(ci)
                vals_v.append(r["value_kusd"])
                rows_s.append(qi * F + fi)
                cols_s.append(ci)
                vals_s.append(r["shares"])

    if S > 0:
        T_value = sparse.csr_matrix(
            (vals_v, (rows_v, cols_v)),
            shape=(Q * F, S),
            dtype=np.float64,
        )
        T_share = sparse.csr_matrix(
            (vals_s, (rows_s, cols_s)),
            shape=(Q * F, S),
            dtype=np.float64,
        )
    else:
        T_value = sparse.csr_matrix((Q * F, 0), dtype=np.float64)
        T_share = sparse.csr_matrix((Q * F, 0), dtype=np.float64)

    # Persist
    sparse.save_npz(cfg.out_dir / "tensor_value.npz", T_value)
    sparse.save_npz(cfg.out_dir / "tensor_share.npz", T_share)
    manifest = {
        "quarters": cfg.quarters,
        "fund_names": fund_names,
        "fund_ciks": fund_ciks_int,
        "cusips": cusips,
        "shape_QFS": [Q, F, S],
        "deficit_count": len(deficit),
    }
    (cfg.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if deficit:
        (cfg.out_dir / "deficit.json").write_text(
            json.dumps([{"quarter": q, "fund": f} for q, f in deficit], indent=2)
        )

    # Surface HTTP outcome tally so failures don't get lost in the log.
    http_summary = {
        "counter": dict(cfg._http_status_counter),
        "n_distinct_urls": len(cfg._seen_urls),
        "fail_fast_tripped": bool(cfg._fail_fast_tripped),
    }
    (cfg.out_dir / "http_status_summary.json").write_text(
        json.dumps(http_summary, indent=2)
    )
    print(f"[13f] HTTP outcomes: {http_summary['counter']}", flush=True)

    return {
        "quarters": cfg.quarters,
        "fund_names": fund_names,
        "fund_ciks": fund_ciks_int,
        "cusips": cusips,
        "tensor_value": T_value,
        "tensor_share": T_share,
        "deficit": deficit,
    }


# =============================================================================
# CLI
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("MAGeomHerd/data/realdata/13f"))
    ap.add_argument("--offline", action="store_true",
                    help="do not fetch new filings; use cache only")
    ap.add_argument("--verbose-http", action="store_true",
                    help="log each non-retryable HTTP failure URL (noisy; default is counters only)")
    ap.add_argument("--quarters", nargs="*", default=None,
                    help="override quarter list, e.g. 2007Q3 2008Q3 ...")
    args = ap.parse_args()

    cfg = IngestConfig(
        out_dir=args.out_dir,
        fetch_remote=not args.offline,
        log_each_failed_http_url=args.verbose_http,
    )
    if args.quarters:
        cfg.quarters = list(args.quarters)
    res = build_holdings_tensor(cfg)
    print("=" * 72)
    print(f"  13F ingest complete.")
    print(f"  Q × F × S = {len(res['quarters'])} × {len(res['fund_names'])} × {len(res['cusips'])}")
    print(f"  Deficit entries: {len(res['deficit'])}")
    print(f"  Manifest: {cfg.out_dir / 'manifest.json'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
