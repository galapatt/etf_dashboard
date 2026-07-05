from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations
from time import sleep

import pandas as pd
import requests
from bs4 import BeautifulSoup


ETFRC_OVERLAP_URL = "https://www.etfrc.com/funds/overlap.php"


@dataclass(frozen=True)
class FundOverlap:
    fund1: str
    fund2: str
    overlap_by_weight: float
    overlapping_holdings: int
    fund1_holdings: int | None
    fund2_holdings: int | None
    fund1_also_in_fund2: float | None
    fund2_also_in_fund1: float | None
    source_url: str = ETFRC_OVERLAP_URL


class ETFRCOverlapClient:
    """Small client for ETFRC's public fund overlap form."""

    def __init__(self, timeout: int = 20):
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/126.0 Safari/537.36"
                ),
                "Referer": ETFRC_OVERLAP_URL,
            }
        )
        self._cache: dict[tuple[str, str], FundOverlap] = {}

    def get_pair(self, fund1: str, fund2: str) -> FundOverlap:
        fund1 = normalize_ticker(fund1)
        fund2 = normalize_ticker(fund2)

        if not fund1 or not fund2:
            raise ValueError("Both fund tickers are required.")

        if fund1 == fund2:
            return FundOverlap(
                fund1=fund1,
                fund2=fund2,
                overlap_by_weight=100.0,
                overlapping_holdings=0,
                fund1_holdings=None,
                fund2_holdings=None,
                fund1_also_in_fund2=100.0,
                fund2_also_in_fund1=100.0,
            )

        cache_key = (fund1, fund2)
        if cache_key not in self._cache:
            response = self.session.post(
                ETFRC_OVERLAP_URL,
                data={"f1": fund1, "f2": fund2},
                timeout=self.timeout,
            )
            response.raise_for_status()
            self._cache[cache_key] = parse_etfrc_overlap_html(response.text, fund1, fund2)

        return self._cache[cache_key]


def normalize_ticker(ticker: str) -> str:
    return str(ticker or "").strip().upper()


def parse_etfrc_overlap_html(html: str, fund1: str, fund2: str) -> FundOverlap:
    soup = BeautifulSoup(html, "html.parser")
    panel = _find_overlap_panel(soup)
    if panel is None:
        raise ValueError(f"Could not find ETFRC overlap data for {fund1}/{fund2}.")

    feature_values = [
        node.get_text(" ", strip=True)
        for node in panel.select(".feature-data")
    ]
    if len(feature_values) < 2:
        raise ValueError(f"ETFRC overlap summary was not in the expected format for {fund1}/{fund2}.")

    fund_blocks = []
    for block in panel.select(".col-sm-6.col-xs-12.mt-10"):
        values = [node.get_text(" ", strip=True) for node in block.select(".feature-data-sm")]
        labels = [node.get_text(" ", strip=True) for node in block.select(".small")]
        if len(values) >= 3 and any("ALSO IN" in label for label in labels):
            fund_blocks.append(values[:3])

    if len(fund_blocks) < 2:
        raise ValueError(f"ETFRC fund detail data was not in the expected format for {fund1}/{fund2}.")

    first = fund_blocks[0]
    second = fund_blocks[1]
    return FundOverlap(
        fund1=normalize_ticker(first[0]) or normalize_ticker(fund1),
        fund2=normalize_ticker(second[0]) or normalize_ticker(fund2),
        overlap_by_weight=_parse_percent(feature_values[0]),
        overlapping_holdings=_parse_int(feature_values[1]),
        fund1_holdings=_parse_optional_int(first[1]),
        fund2_holdings=_parse_optional_int(second[1]),
        fund1_also_in_fund2=_parse_optional_percent(first[2]),
        fund2_also_in_fund1=_parse_optional_percent(second[2]),
    )


def get_fund_overlap(fund1: str, fund2: str, client: ETFRCOverlapClient | None = None) -> FundOverlap:
    client = client or ETFRCOverlapClient()
    return client.get_pair(fund1, fund2)


def get_fund_overlap_matrix(
    tickers: list[str],
    *,
    metric: str = "overlap_by_weight",
    include_details: bool = False,
    delay_seconds: float = 0.25,
    client: ETFRCOverlapClient | None = None,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """
    Return a pairwise ETF overlap matrix from ETFRC.

    metric options:
    - "overlap_by_weight": symmetric percent overlap by portfolio weight.
    - "overlapping_holdings": symmetric count of shared holdings.
    - "also_in": directional percent of row fund holdings also in column fund.
    """
    normalized_tickers = list(dict.fromkeys(normalize_ticker(ticker) for ticker in tickers if ticker))
    if len(normalized_tickers) < 2:
        raise ValueError("Pass at least two ETF tickers.")

    allowed_metrics = {"overlap_by_weight", "overlapping_holdings", "also_in"}
    if metric not in allowed_metrics:
        raise ValueError(f"metric must be one of: {', '.join(sorted(allowed_metrics))}")

    client = client or ETFRCOverlapClient()
    diagonal = 100.0 if metric != "overlapping_holdings" else pd.NA
    matrix = pd.DataFrame(diagonal, index=normalized_tickers, columns=normalized_tickers, dtype="object") # type: ignore
    details: list[dict] = []

    pairs = list(combinations(normalized_tickers, 2))
    for index, (fund1, fund2) in enumerate(pairs):
        overlap = client.get_pair(fund1, fund2)
        details.append(asdict(overlap))

        if metric == "also_in":
            matrix.loc[fund1, fund2] = overlap.fund1_also_in_fund2
            matrix.loc[fund2, fund1] = overlap.fund2_also_in_fund1
        else:
            value = getattr(overlap, metric)
            matrix.loc[fund1, fund2] = value
            matrix.loc[fund2, fund1] = value

        if delay_seconds and index < len(pairs) - 1:
            sleep(delay_seconds)

    for column in matrix.columns:
        matrix[column] = pd.to_numeric(matrix[column], errors="coerce")
    if include_details:
        return matrix, pd.DataFrame(details)
    return matrix


def _find_overlap_panel(soup: BeautifulSoup):
    for panel in soup.select("div.panel.panel-filled"):
        text = panel.get_text(" ", strip=True)
        heading = panel.select_one(".panel-heading")
        heading_text = heading.get_text(" ", strip=True).upper() if heading else ""
        if heading_text == "OVERLAP" and "# OF OVERLAPPING" in text and "ALSO IN" in text:
            return panel
    return None


def _parse_percent(value: str) -> float:
    cleaned = str(value).replace("%", "").replace(",", "").strip()
    return float(cleaned)


def _parse_optional_percent(value: str) -> float | None:
    try:
        return _parse_percent(value)
    except (TypeError, ValueError):
        return None


def _parse_int(value: str) -> int:
    return int(str(value).replace(",", "").strip())


def _parse_optional_int(value: str) -> int | None:
    try:
        return _parse_int(value)
    except (TypeError, ValueError):
        return None
