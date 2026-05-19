"""
Insider Scanner Service — Detect insider buying clusters from SEC Form 4 filings.

Scans recent insider transactions, identifies cluster buying patterns,
and calculates signal strength for actionable investment signals.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EDGAR_IDENTITY = (
    os.getenv("EDGAR_IDENTITY")
    or "MarketIntelligenceAgent rafiimanggala3@gmail.com"
)

FINNHUB_API_KEY: Optional[str] = os.getenv("FINNHUB_API_KEY")

# Rate limiting: SEC EDGAR fair-use = 10 req/sec
MAX_REQUESTS_PER_SECOND = 10

# Scan window
DEFAULT_LOOKBACK_DAYS = 30
CLUSTER_WINDOW_DAYS = 14

# Signal thresholds
LARGE_PURCHASE_THRESHOLD = 100_000  # USD
SIGNAL_SINGLE_BUY = 0.3
SIGNAL_CLUSTER_2 = 0.6
SIGNAL_CLUSTER_3_PLUS = 0.9
OFFICER_DIRECTOR_BONUS = 0.1
LARGE_PURCHASE_BONUS = 0.1


class SignalStrength(str, Enum):
    WEAK = "WEAK"
    MEDIUM = "MEDIUM"
    STRONG = "STRONG"


class InsiderRole(str, Enum):
    OFFICER = "OFFICER"
    DIRECTOR = "DIRECTOR"
    OFFICER_DIRECTOR = "OFFICER_DIRECTOR"
    TEN_PCT_OWNER = "10%_OWNER"
    OTHER = "OTHER"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InsiderTransaction:
    """Single insider transaction from Form 4."""

    ticker: str
    issuer: str
    insider_name: str
    position: str
    role: InsiderRole
    transaction_type: str  # Purchase, Sale, Exercise, etc.
    transaction_code: str  # P=purchase, S=sale, M=exercise, etc.
    shares: int
    price: float
    value: float  # shares * price
    date: str  # YYYY-MM-DD
    filing_date: str
    remaining_shares: int
    accession_number: str


@dataclass
class ClusterSignal:
    """Cluster buying signal for a single ticker."""

    ticker: str
    issuer: str
    insiders: list[dict] = field(default_factory=list)
    total_buy_value: float = 0.0
    total_shares_bought: int = 0
    signal_score: float = 0.0
    signal_strength: SignalStrength = SignalStrength.WEAK
    cluster_window_start: str = ""
    cluster_window_end: str = ""
    has_officer_director: bool = False
    has_large_purchase: bool = False


@dataclass
class FinnhubInsiderSentiment:
    """Optional MSPR data from Finnhub."""

    ticker: str
    mspr: float  # Monthly Share Purchase Ratio
    change: float
    period: str


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


class _RateLimiter:
    """Simple async token-bucket rate limiter."""

    def __init__(self, max_per_sec: int = MAX_REQUESTS_PER_SECOND) -> None:
        self._max = max_per_sec
        self._tokens = float(max_per_sec)
        self._last_refill = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_refill
            self._tokens = min(self._max, self._tokens + elapsed * self._max)
            self._last_refill = now

            if self._tokens < 1.0:
                wait = (1.0 - self._tokens) / self._max
                await asyncio.sleep(wait)
                self._tokens = 0.0
                self._last_refill = time.monotonic()
            else:
                self._tokens -= 1.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_date(date_str: str) -> Optional[datetime]:
    """Parse date string robustly — handles YYYY-MM-DD and YYYY-MM-DD HH:MM:SS."""
    if not date_str or len(date_str) < 10:
        return None
    # Take only the date portion (first 10 chars)
    date_only = date_str[:10]
    try:
        return datetime.strptime(date_only, "%Y-%m-%d")
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Role classifier
# ---------------------------------------------------------------------------


def _classify_role(position: str) -> InsiderRole:
    """Classify insider role from their position title."""
    import re

    pos = position.upper()

    # Use word-boundary regex to avoid "DIRECTOR" matching "OFFICER"
    _OFFICER_PATTERNS = [
        r"\bCEO\b",
        r"\bCFO\b",
        r"\bCOO\b",
        r"\bCTO\b",
        r"\bCIO\b",
        r"\bPRESIDENT\b",
        r"\bVICE PRESIDENT\b",
        r"\bVP\b",
        r"\bOFFICER\b",
        r"\bSECRETARY\b",
        r"\bTREASURER\b",
        r"\bGENERAL COUNSEL\b",
        r"\bCONTROLLER\b",
        r"\bCOMPTROLLER\b",
        r"\bCHIEF\b",
    ]
    is_officer = any(re.search(pat, pos) for pat in _OFFICER_PATTERNS)
    is_director = bool(re.search(r"\bDIRECTOR\b", pos)) or "BOARD" in pos
    is_10pct = "10%" in pos or "BENEFICIAL" in pos

    if is_officer and is_director:
        return InsiderRole.OFFICER_DIRECTOR
    if is_officer:
        return InsiderRole.OFFICER
    if is_director:
        return InsiderRole.DIRECTOR
    if is_10pct:
        return InsiderRole.TEN_PCT_OWNER
    return InsiderRole.OTHER


# ---------------------------------------------------------------------------
# Main service
# ---------------------------------------------------------------------------


class InsiderScanner:
    """Scan SEC Form 4 filings to detect insider buying clusters."""

    def __init__(
        self,
        lookback_days: int = DEFAULT_LOOKBACK_DAYS,
        cluster_window_days: int = CLUSTER_WINDOW_DAYS,
        finnhub_api_key: Optional[str] = None,
    ) -> None:
        self._lookback_days = lookback_days
        self._cluster_window_days = cluster_window_days
        self._finnhub_key = finnhub_api_key or FINNHUB_API_KEY
        self._limiter = _RateLimiter()
        self._edgar_ready = False

        # Cache
        self._transactions_cache: list[InsiderTransaction] = []
        self._cache_fetched_at: float = 0.0
        self._cache_ttl = 3600  # 1 hour
        self._finnhub_cache: dict[str, FinnhubInsiderSentiment] = {}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_edgar(self) -> None:
        if self._edgar_ready:
            return
        import edgar

        edgar.set_identity(EDGAR_IDENTITY)
        self._edgar_ready = True

    def _cache_valid(self) -> bool:
        return (
            len(self._transactions_cache) > 0
            and (time.time() - self._cache_fetched_at) < self._cache_ttl
        )

    def _is_purchase(self, tx: InsiderTransaction) -> bool:
        """Check if transaction is an open-market purchase (code P)."""
        return tx.transaction_code.upper() == "P"

    def _compute_signal_score(
        self,
        insider_count: int,
        has_officer_director: bool,
        has_large_purchase: bool,
    ) -> float:
        """Calculate signal score (0.0 - 1.0) based on cluster characteristics."""
        if insider_count >= 3:
            base = SIGNAL_CLUSTER_3_PLUS
        elif insider_count == 2:
            base = SIGNAL_CLUSTER_2
        else:
            base = SIGNAL_SINGLE_BUY

        if has_officer_director:
            base = min(1.0, base + OFFICER_DIRECTOR_BONUS)
        if has_large_purchase:
            base = min(1.0, base + LARGE_PURCHASE_BONUS)

        return round(base, 2)

    def _score_to_strength(self, score: float) -> SignalStrength:
        if score >= 0.7:
            return SignalStrength.STRONG
        if score >= 0.5:
            return SignalStrength.MEDIUM
        return SignalStrength.WEAK

    # ------------------------------------------------------------------
    # Edgar data fetching
    # ------------------------------------------------------------------

    async def _fetch_recent_form4_filings(
        self, max_filings: int = 500
    ) -> list[InsiderTransaction]:
        """Pull recent Form 4 filings from SEC EDGAR."""
        self._ensure_edgar()
        import edgar

        transactions: list[InsiderTransaction] = []
        errors = 0

        await self._limiter.acquire()
        filings = edgar.get_insider_transaction_filings()

        # Filter by recent date
        cutoff_date = (
            datetime.utcnow() - timedelta(days=self._lookback_days)
        ).strftime("%Y-%m-%d")

        processed = 0
        for filing in filings:
            if processed >= max_filings:
                break

            filing_date_str = str(filing.filing_date)
            if filing_date_str < cutoff_date:
                break  # Filings are in reverse chronological order

            await self._limiter.acquire()
            processed += 1

            try:
                form4 = filing.obj()

                # Extract issuer info
                issuer = form4.issuer
                ticker = str(getattr(issuer, "ticker", "") or "")
                issuer_name = str(getattr(issuer, "name", "") or "")

                if not ticker:
                    continue

                insider_name = str(form4.insider_name or "")
                position = str(form4.position or "")
                role = _classify_role(position)
                accession = str(filing.accession_no or "")

                # Parse transactions via to_dataframe
                try:
                    df = form4.to_dataframe()
                except Exception:
                    continue

                if df is None or df.empty:
                    continue

                for _, row in df.iterrows():
                    tx_type = str(row.get("Transaction Type", ""))
                    tx_code = str(row.get("Code", ""))

                    # NaN-safe numeric extraction: pandas NaN passes
                    # truthiness checks, so `val or 0` doesn't work.
                    def _safe_float(v: object, default: float = 0.0) -> float:
                        if v is None:
                            return default
                        try:
                            f = float(v)
                            return default if math.isnan(f) else f
                        except (TypeError, ValueError):
                            return default

                    def _safe_int(v: object, default: int = 0) -> int:
                        return int(_safe_float(v, float(default)))

                    shares = _safe_int(row.get("Shares", 0))
                    price = _safe_float(row.get("Price", 0))
                    value = _safe_float(row.get("Value", 0))
                    tx_date = str(row.get("Date", filing_date_str) or filing_date_str)
                    remaining = _safe_int(row.get("Remaining Shares", 0))

                    if shares <= 0:
                        continue

                    transactions.append(
                        InsiderTransaction(
                            ticker=ticker.upper(),
                            issuer=issuer_name,
                            insider_name=insider_name,
                            position=position,
                            role=role,
                            transaction_type=tx_type,
                            transaction_code=tx_code,
                            shares=shares,
                            price=price,
                            value=value,
                            date=tx_date,
                            filing_date=filing_date_str,
                            remaining_shares=remaining,
                            accession_number=accession,
                        )
                    )

            except Exception as exc:
                errors += 1
                if errors > 20:
                    logger.warning(
                        "Too many Form 4 parse errors (%d), stopping early", errors
                    )
                    break
                logger.debug("Error parsing Form 4 filing: %s", exc)
                continue

        logger.info(
            "Fetched %d transactions from %d Form 4 filings (%d errors)",
            len(transactions),
            processed,
            errors,
        )
        return transactions

    async def _fetch_transactions(self, force: bool = False) -> list[InsiderTransaction]:
        """Fetch transactions with caching."""
        if not force and self._cache_valid():
            logger.debug("Using cached insider transactions")
            return self._transactions_cache

        txns = await self._fetch_recent_form4_filings()
        self._transactions_cache = txns
        self._cache_fetched_at = time.time()
        return txns

    # ------------------------------------------------------------------
    # Finnhub integration (optional)
    # ------------------------------------------------------------------

    async def get_finnhub_sentiment(
        self, ticker: str
    ) -> Optional[FinnhubInsiderSentiment]:
        """Fetch MSPR from Finnhub. Graceful fallback if no API key."""
        if not self._finnhub_key:
            return None

        cache_key = ticker.upper()
        if cache_key in self._finnhub_cache:
            return self._finnhub_cache[cache_key]

        try:
            import finnhub

            client = finnhub.Client(api_key=self._finnhub_key)

            end_date = datetime.utcnow().strftime("%Y-%m-%d")
            start_date = (
                datetime.utcnow() - timedelta(days=90)
            ).strftime("%Y-%m-%d")

            sentiment = await asyncio.to_thread(
                client.stock_insider_sentiment, ticker, start_date, end_date
            )

            if not sentiment or "data" not in sentiment or not sentiment["data"]:
                return None

            latest = sentiment["data"][-1]
            result = FinnhubInsiderSentiment(
                ticker=cache_key,
                mspr=float(latest.get("mspr", 0)),
                change=float(latest.get("change", 0)),
                period=f"{latest.get('year', '')}-{latest.get('month', '')}",
            )
            self._finnhub_cache[cache_key] = result
            return result

        except ImportError:
            logger.warning("finnhub-python not installed, skipping MSPR")
            return None
        except Exception as exc:
            logger.debug("Finnhub error for %s: %s", ticker, exc)
            return None

    # ------------------------------------------------------------------
    # Cluster detection
    # ------------------------------------------------------------------

    async def detect_clusters(
        self, min_insiders: int = 2
    ) -> list[ClusterSignal]:
        """
        Detect cluster buying: 2+ insiders buying same stock within cluster window.

        Returns ClusterSignal list sorted by signal score descending.
        """
        all_txns = await self._fetch_transactions()

        # Filter to purchases only
        purchases = [tx for tx in all_txns if self._is_purchase(tx)]

        if not purchases:
            logger.info("No insider purchases found in lookback window")
            return []

        # Group purchases by ticker
        by_ticker: dict[str, list[InsiderTransaction]] = defaultdict(list)
        for tx in purchases:
            by_ticker[tx.ticker].append(tx)

        clusters: list[ClusterSignal] = []

        for ticker, txns in by_ticker.items():
            # Sort by date
            txns_sorted = sorted(txns, key=lambda t: t.date)

            # Deduplicate by insider name (keep latest per insider)
            unique_insiders: dict[str, InsiderTransaction] = {}
            for tx in txns_sorted:
                key = tx.insider_name.lower().strip()
                if key not in unique_insiders:
                    unique_insiders[key] = tx
                else:
                    # Keep the one with higher value (aggregate later)
                    existing = unique_insiders[key]
                    if tx.value > existing.value:
                        unique_insiders[key] = tx

            # Check if purchases fall within cluster window
            insider_list = list(unique_insiders.values())
            if len(insider_list) < min_insiders:
                continue

            # Check date proximity: all purchases within cluster_window_days
            dates = sorted(
                [
                    dt
                    for tx in insider_list
                    if (dt := _parse_date(tx.date)) is not None
                ]
            )
            if not dates:
                continue

            # Sliding window: find max cluster within window
            best_cluster: list[InsiderTransaction] = []
            for i, anchor_date in enumerate(dates):
                window_end = anchor_date + timedelta(days=self._cluster_window_days)
                window_txns = [
                    tx
                    for tx in insider_list
                    if (dt := _parse_date(tx.date)) is not None
                    and anchor_date <= dt <= window_end
                ]
                if len(window_txns) > len(best_cluster):
                    best_cluster = window_txns

            if len(best_cluster) < min_insiders:
                continue

            # Aggregate all purchases for this ticker (not just unique per insider)
            all_ticker_purchases = [tx for tx in txns if self._is_purchase(tx)]
            total_value = sum(tx.value for tx in all_ticker_purchases)
            total_shares = sum(tx.shares for tx in all_ticker_purchases)

            has_officer_director = any(
                tx.role
                in (
                    InsiderRole.OFFICER,
                    InsiderRole.DIRECTOR,
                    InsiderRole.OFFICER_DIRECTOR,
                )
                for tx in best_cluster
            )
            has_large = any(
                tx.value >= LARGE_PURCHASE_THRESHOLD for tx in best_cluster
            )

            score = self._compute_signal_score(
                len(best_cluster), has_officer_director, has_large
            )
            strength = self._score_to_strength(score)

            cluster_dates = sorted(tx.date for tx in best_cluster if tx.date)

            signal = ClusterSignal(
                ticker=ticker,
                issuer=best_cluster[0].issuer if best_cluster else "",
                insiders=[
                    {
                        "name": tx.insider_name,
                        "position": tx.position,
                        "role": tx.role.value,
                        "shares": tx.shares,
                        "value": tx.value,
                        "price": tx.price,
                        "date": tx.date,
                    }
                    for tx in best_cluster
                ],
                total_buy_value=total_value,
                total_shares_bought=total_shares,
                signal_score=score,
                signal_strength=strength,
                cluster_window_start=cluster_dates[0] if cluster_dates else "",
                cluster_window_end=cluster_dates[-1] if cluster_dates else "",
                has_officer_director=has_officer_director,
                has_large_purchase=has_large,
            )
            clusters.append(signal)

        # Sort by signal score descending, then value
        clusters.sort(key=lambda c: (c.signal_score, c.total_buy_value), reverse=True)
        logger.info("Detected %d cluster buying signals", len(clusters))
        return clusters

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    async def get_all_purchases(self) -> list[dict]:
        """Return all insider purchases in lookback window."""
        txns = await self._fetch_transactions()
        purchases = [tx for tx in txns if self._is_purchase(tx)]
        return [
            {
                "ticker": tx.ticker,
                "issuer": tx.issuer,
                "insider": tx.insider_name,
                "position": tx.position,
                "role": tx.role.value,
                "shares": tx.shares,
                "price": tx.price,
                "value": tx.value,
                "date": tx.date,
            }
            for tx in sorted(purchases, key=lambda t: t.value, reverse=True)
        ]

    async def get_purchases_for_ticker(self, ticker: str) -> list[dict]:
        """Return all insider purchases for a specific ticker."""
        txns = await self._fetch_transactions()
        ticker_upper = ticker.upper()
        purchases = [
            tx
            for tx in txns
            if self._is_purchase(tx) and tx.ticker == ticker_upper
        ]
        return [
            {
                "insider": tx.insider_name,
                "position": tx.position,
                "role": tx.role.value,
                "shares": tx.shares,
                "price": tx.price,
                "value": tx.value,
                "date": tx.date,
                "remaining_shares": tx.remaining_shares,
            }
            for tx in sorted(purchases, key=lambda t: t.date, reverse=True)
        ]

    async def get_large_purchases(
        self, min_value: float = LARGE_PURCHASE_THRESHOLD
    ) -> list[dict]:
        """Return insider purchases above a value threshold."""
        txns = await self._fetch_transactions()
        large = [
            tx
            for tx in txns
            if self._is_purchase(tx) and tx.value >= min_value
        ]
        return [
            {
                "ticker": tx.ticker,
                "issuer": tx.issuer,
                "insider": tx.insider_name,
                "position": tx.position,
                "role": tx.role.value,
                "shares": tx.shares,
                "price": tx.price,
                "value": tx.value,
                "date": tx.date,
            }
            for tx in sorted(large, key=lambda t: t.value, reverse=True)
        ]

    async def get_officer_director_buys(self) -> list[dict]:
        """Return purchases by officers and directors only (higher signal)."""
        txns = await self._fetch_transactions()
        od_buys = [
            tx
            for tx in txns
            if self._is_purchase(tx)
            and tx.role
            in (
                InsiderRole.OFFICER,
                InsiderRole.DIRECTOR,
                InsiderRole.OFFICER_DIRECTOR,
            )
        ]
        return [
            {
                "ticker": tx.ticker,
                "issuer": tx.issuer,
                "insider": tx.insider_name,
                "position": tx.position,
                "shares": tx.shares,
                "price": tx.price,
                "value": tx.value,
                "date": tx.date,
            }
            for tx in sorted(od_buys, key=lambda t: t.value, reverse=True)
        ]

    def invalidate_cache(self) -> None:
        """Clear all cached data."""
        self._transactions_cache.clear()
        self._cache_fetched_at = 0.0
        self._finnhub_cache.clear()
        logger.info("Insider scanner cache invalidated")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    async def get_summary(self) -> dict:
        """
        Comprehensive summary for API/AI consumption.

        Returns a dict with:
        - cluster_signals: detected cluster buying events
        - top_purchases: largest single insider purchases
        - officer_director_buys: purchases by C-suite/board
        - stats: aggregated statistics
        - finnhub_sentiment: MSPR data for top clusters (if available)
        - meta: timestamps, config
        """
        clusters = await self.detect_clusters()
        all_txns = await self._fetch_transactions()

        purchases = [tx for tx in all_txns if self._is_purchase(tx)]
        sales = [
            tx for tx in all_txns if tx.transaction_code.upper() == "S"
        ]

        # Unique tickers with purchases
        buy_tickers = {tx.ticker for tx in purchases}
        sell_tickers = {tx.ticker for tx in sales}

        # Top purchases by value
        top_purchases = sorted(purchases, key=lambda t: t.value, reverse=True)[:15]

        # Officer/Director buys
        od_buys = [
            tx
            for tx in purchases
            if tx.role
            in (
                InsiderRole.OFFICER,
                InsiderRole.DIRECTOR,
                InsiderRole.OFFICER_DIRECTOR,
            )
        ]

        # Cluster signals
        cluster_data: list[dict] = []
        for c in clusters[:20]:
            entry: dict = {
                "ticker": c.ticker,
                "issuer": c.issuer,
                "signal_score": c.signal_score,
                "signal_strength": c.signal_strength.value,
                "insider_count": len(c.insiders),
                "insiders": c.insiders,
                "total_buy_value": c.total_buy_value,
                "total_shares": c.total_shares_bought,
                "window": f"{c.cluster_window_start} to {c.cluster_window_end}",
                "has_officer_director": c.has_officer_director,
                "has_large_purchase": c.has_large_purchase,
            }

            # Optionally enrich with Finnhub MSPR
            if self._finnhub_key:
                sentiment = await self.get_finnhub_sentiment(c.ticker)
                if sentiment:
                    entry["finnhub_mspr"] = {
                        "mspr": sentiment.mspr,
                        "change": sentiment.change,
                        "period": sentiment.period,
                    }

            cluster_data.append(entry)

        return {
            "cluster_signals": cluster_data,
            "top_purchases": [
                {
                    "ticker": tx.ticker,
                    "issuer": tx.issuer,
                    "insider": tx.insider_name,
                    "position": tx.position,
                    "role": tx.role.value,
                    "shares": tx.shares,
                    "price": tx.price,
                    "value": tx.value,
                    "date": tx.date,
                }
                for tx in top_purchases
            ],
            "officer_director_buys": [
                {
                    "ticker": tx.ticker,
                    "issuer": tx.issuer,
                    "insider": tx.insider_name,
                    "position": tx.position,
                    "shares": tx.shares,
                    "value": tx.value,
                    "date": tx.date,
                }
                for tx in sorted(od_buys, key=lambda t: t.value, reverse=True)[:15]
            ],
            "stats": {
                "total_transactions": len(all_txns),
                "total_purchases": len(purchases),
                "total_sales": len(sales),
                "unique_tickers_bought": len(buy_tickers),
                "unique_tickers_sold": len(sell_tickers),
                "total_purchase_value": sum(tx.value for tx in purchases),
                "total_sale_value": sum(tx.value for tx in sales),
                "cluster_count": len(clusters),
                "strong_signals": sum(
                    1 for c in clusters if c.signal_strength == SignalStrength.STRONG
                ),
                "medium_signals": sum(
                    1 for c in clusters if c.signal_strength == SignalStrength.MEDIUM
                ),
            },
            "meta": {
                "lookback_days": self._lookback_days,
                "cluster_window_days": self._cluster_window_days,
                "finnhub_available": self._finnhub_key is not None,
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "data_source": "SEC EDGAR Form 4 filings",
            },
        }
