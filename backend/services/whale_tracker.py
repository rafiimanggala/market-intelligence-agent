"""
Whale Tracker Service — Track top hedge fund 13F filings via SEC EDGAR.

Monitors institutional portfolio changes, detects conviction signals,
and identifies consensus picks across major funds.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EDGAR_IDENTITY = (
    os.getenv("EDGAR_IDENTITY")
    or "MarketIntelligenceAgent rafiimanggala3@gmail.com"
)

# Top hedge funds: (display_name, CIK, optional ticker for Company lookup)
TRACKED_FUNDS: list[tuple[str, int, Optional[str]]] = [
    ("Berkshire Hathaway", 1067983, "BRK-A"),
    ("Bridgewater Associates", 1341317, None),
    ("Citadel Advisors", 1423053, None),
    ("D.E. Shaw", 1009207, None),
    ("Renaissance Technologies", 1017303, None),
    ("AQR Capital", 1287750, None),
    ("Third Point", 1040273, None),
    ("Pershing Square", 1336528, None),
    ("ValueAct Capital", 1418814, None),
    ("Elliott Management", 1791786, None),
]

# Rate limiting: SEC EDGAR fair-use = 10 req/sec
MAX_REQUESTS_PER_SECOND = 10
CACHE_TTL_SECONDS = 7 * 24 * 3600  # 1 week


class PositionChange(str, Enum):
    NEW = "NEW"
    INCREASED = "INCREASED"
    DECREASED = "DECREASED"
    CLOSED = "CLOSED"
    UNCHANGED = "UNCHANGED"


class ConvictionLevel(str, Enum):
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Holding:
    ticker: str
    issuer: str
    cusip: str
    shares: int
    value: float  # USD
    pct_of_portfolio: float  # 0-100


@dataclass(frozen=True)
class PositionDelta:
    ticker: str
    issuer: str
    change: PositionChange
    current_shares: int
    previous_shares: int
    share_change_pct: float
    current_value: float
    value_change: float
    conviction: ConvictionLevel
    rank_in_portfolio: int  # 1-based rank by value


@dataclass
class FundSnapshot:
    fund_name: str
    cik: int
    report_period: str
    filing_date: str
    total_value: float
    total_holdings: int
    holdings: list[Holding] = field(default_factory=list)
    deltas: list[PositionDelta] = field(default_factory=list)
    fetched_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class ConsensusPick:
    ticker: str
    issuer: str
    fund_count: int
    funds: list[str]
    total_value_across_funds: float
    avg_pct_of_portfolio: float


# ---------------------------------------------------------------------------
# Rate limiter (token bucket)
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
# Main service
# ---------------------------------------------------------------------------


class WhaleTracker:
    """Track institutional 13F filings and detect smart-money signals."""

    def __init__(
        self,
        funds: list[tuple[str, int, Optional[str]]] | None = None,
        cache_ttl: int = CACHE_TTL_SECONDS,
    ) -> None:
        self._funds = funds or TRACKED_FUNDS
        self._cache_ttl = cache_ttl
        self._cache: dict[int, FundSnapshot] = {}
        self._limiter = _RateLimiter()
        self._edgar_ready = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_edgar(self) -> None:
        """Lazy-init edgartools identity (import is heavy)."""
        if self._edgar_ready:
            return
        import edgar

        edgar.set_identity(EDGAR_IDENTITY)
        self._edgar_ready = True

    def _cache_valid(self, cik: int) -> bool:
        snap = self._cache.get(cik)
        if snap is None:
            return False
        return (time.time() - snap.fetched_at) < self._cache_ttl

    def _compute_conviction(
        self,
        change: PositionChange,
        share_change_pct: float,
        rank: int,
    ) -> ConvictionLevel:
        """Score conviction based on position change type and portfolio rank."""
        if change == PositionChange.NEW and rank <= 10:
            return ConvictionLevel.HIGH
        if change == PositionChange.INCREASED and share_change_pct > 20.0:
            return ConvictionLevel.HIGH
        if change == PositionChange.NEW and rank <= 25:
            return ConvictionLevel.MEDIUM
        if change == PositionChange.INCREASED and share_change_pct > 5.0:
            return ConvictionLevel.MEDIUM
        return ConvictionLevel.LOW

    def _parse_holdings(
        self, holdings_df: pd.DataFrame | None, total_value: float
    ) -> list[Holding]:
        """Convert edgartools holdings DataFrame to Holding list."""
        if holdings_df is None or holdings_df.empty:
            return []
        results: list[Holding] = []
        for _, row in holdings_df.iterrows():
            ticker = str(row.get("Ticker", "") or "")
            issuer = str(row.get("Issuer", "") or "")
            cusip = str(row.get("Cusip", "") or "")
            shares = int(row.get("SharesPrnAmount", 0) or 0)
            value = float(row.get("Value", 0) or 0)
            pct = (value / total_value * 100) if total_value > 0 else 0.0
            results.append(
                Holding(
                    ticker=ticker,
                    issuer=issuer,
                    cusip=cusip,
                    shares=shares,
                    value=value,
                    pct_of_portfolio=round(pct, 4),
                )
            )
        return results

    @staticmethod
    def _safe_int(val: object, default: int = 0) -> int:
        """Convert to int, treating NaN/None as default."""
        if val is None:
            return default
        try:
            f = float(val)
            if pd.isna(f):
                return default
            return int(f)
        except (ValueError, TypeError):
            return default

    @staticmethod
    def _safe_float(val: object, default: float = 0.0) -> float:
        """Convert to float, treating NaN/None as default."""
        if val is None:
            return default
        try:
            f = float(val)
            if pd.isna(f):
                return default
            return f
        except (ValueError, TypeError):
            return default

    def _parse_deltas(
        self,
        comparison_df: pd.DataFrame,
        total_value: float,
    ) -> list[PositionDelta]:
        """Convert edgartools HoldingsComparison DataFrame to PositionDelta list."""
        results: list[PositionDelta] = []

        # Sort by current value descending for ranking
        sorted_df = comparison_df.sort_values("Value", ascending=False).reset_index(
            drop=True
        )

        for rank_idx, (_, row) in enumerate(sorted_df.iterrows()):
            status_raw = str(row.get("Status", "UNCHANGED")).upper()
            try:
                change = PositionChange(status_raw)
            except ValueError:
                change = PositionChange.UNCHANGED

            ticker = str(row.get("Ticker", "") or "")
            issuer = str(row.get("Issuer", "") or "")
            current_shares = self._safe_int(row.get("Shares"))
            prev_shares = self._safe_int(row.get("PrevShares"))
            share_change_pct = self._safe_float(row.get("ShareChangePct"))
            current_value = self._safe_float(row.get("Value"))
            value_change = self._safe_float(row.get("ValueChange"))
            rank = rank_idx + 1

            conviction = self._compute_conviction(change, share_change_pct, rank)

            results.append(
                PositionDelta(
                    ticker=ticker,
                    issuer=issuer,
                    change=change,
                    current_shares=current_shares,
                    previous_shares=prev_shares,
                    share_change_pct=round(share_change_pct, 2),
                    current_value=current_value,
                    value_change=value_change,
                    conviction=conviction,
                    rank_in_portfolio=rank,
                )
            )
        return results

    # ------------------------------------------------------------------
    # Core async methods
    # ------------------------------------------------------------------

    async def fetch_fund(self, fund_name: str, cik: int, ticker: Optional[str] = None) -> Optional[FundSnapshot]:
        """Fetch latest 13F for a single fund. Returns cached if fresh."""
        if self._cache_valid(cik):
            logger.debug("Cache hit for %s (CIK %d)", fund_name, cik)
            return self._cache[cik]

        self._ensure_edgar()
        await self._limiter.acquire()

        try:
            import edgar

            entity = edgar.get_entity(cik)
            filings = entity.get_filings(form="13F-HR")

            if filings is None or len(filings) == 0:
                logger.warning("No 13F filings found for %s (CIK %d) — skipping", fund_name, cik)
                return None

            latest = filings[0]
            await self._limiter.acquire()

            tf = edgar.ThirteenF(latest)
            holdings_df = tf.holdings
            total_value = float(tf.total_value or 0)
            total_holdings = int(tf.total_holdings or 0)
            report_period = str(tf.report_period or "")
            filing_date = str(latest.filing_date or "")

            if holdings_df is None:
                logger.warning(
                    "No holdings data in 13F for %s (CIK %d) — skipping",
                    fund_name, cik,
                )
                return None

            holdings = self._parse_holdings(holdings_df, total_value)

            # Quarter-over-quarter comparison
            deltas: list[PositionDelta] = []
            await self._limiter.acquire()
            try:
                comparison = tf.compare_holdings()
                if comparison is not None:
                    deltas = self._parse_deltas(comparison.data, total_value)
            except Exception as exc:
                logger.warning(
                    "Could not compare holdings for %s: %s", fund_name, exc
                )

            snapshot = FundSnapshot(
                fund_name=fund_name,
                cik=cik,
                report_period=report_period,
                filing_date=filing_date,
                total_value=total_value,
                total_holdings=total_holdings,
                holdings=holdings,
                deltas=deltas,
            )
            self._cache[cik] = snapshot
            logger.info(
                "Fetched %s: %d holdings, $%.1fB total",
                fund_name,
                len(holdings),
                total_value / 1e9,
            )
            return snapshot

        except Exception as exc:
            logger.error("Failed to fetch %s (CIK %d): %s", fund_name, cik, exc)
            return None

    async def fetch_all_funds(self) -> list[FundSnapshot]:
        """Fetch 13F data for all tracked funds. Sequential to respect rate limits."""
        results: list[FundSnapshot] = []
        for fund_name, cik, ticker in self._funds:
            try:
                snap = await self.fetch_fund(fund_name, cik, ticker)
                if snap is not None:
                    results.append(snap)
            except Exception as exc:
                logger.error(
                    "Unexpected error fetching %s (CIK %d), continuing: %s",
                    fund_name, cik, exc,
                )
        return results

    async def get_new_positions(self) -> list[dict]:
        """Return all NEW positions across all tracked funds."""
        snapshots = await self.fetch_all_funds()
        new_positions: list[dict] = []
        for snap in snapshots:
            for delta in snap.deltas:
                if delta.change == PositionChange.NEW:
                    new_positions.append(
                        {
                            "fund": snap.fund_name,
                            "ticker": delta.ticker,
                            "issuer": delta.issuer,
                            "shares": delta.current_shares,
                            "value": delta.current_value,
                            "conviction": delta.conviction.value,
                            "rank": delta.rank_in_portfolio,
                            "report_period": snap.report_period,
                        }
                    )
        return sorted(new_positions, key=lambda x: x["value"], reverse=True)

    async def get_increased_positions(self, min_change_pct: float = 5.0) -> list[dict]:
        """Return positions where funds are accumulating shares."""
        snapshots = await self.fetch_all_funds()
        increased: list[dict] = []
        for snap in snapshots:
            for delta in snap.deltas:
                if (
                    delta.change == PositionChange.INCREASED
                    and delta.share_change_pct >= min_change_pct
                ):
                    increased.append(
                        {
                            "fund": snap.fund_name,
                            "ticker": delta.ticker,
                            "issuer": delta.issuer,
                            "shares": delta.current_shares,
                            "previous_shares": delta.previous_shares,
                            "change_pct": delta.share_change_pct,
                            "value": delta.current_value,
                            "conviction": delta.conviction.value,
                            "rank": delta.rank_in_portfolio,
                        }
                    )
        return sorted(increased, key=lambda x: x["change_pct"], reverse=True)

    async def get_closed_positions(self) -> list[dict]:
        """Return positions that funds completely exited."""
        snapshots = await self.fetch_all_funds()
        closed: list[dict] = []
        for snap in snapshots:
            for delta in snap.deltas:
                if delta.change == PositionChange.CLOSED:
                    closed.append(
                        {
                            "fund": snap.fund_name,
                            "ticker": delta.ticker,
                            "issuer": delta.issuer,
                            "previous_shares": delta.previous_shares,
                            "previous_value": abs(delta.value_change),
                            "report_period": snap.report_period,
                        }
                    )
        return sorted(closed, key=lambda x: x["previous_value"], reverse=True)

    async def get_consensus_picks(self, min_funds: int = 3) -> list[ConsensusPick]:
        """Find stocks owned by N+ tracked funds (consensus picks)."""
        snapshots = await self.fetch_all_funds()

        # Aggregate: ticker -> {funds, total_value, pct_sum, count}
        ticker_map: dict[str, dict] = {}

        for snap in snapshots:
            for h in snap.holdings:
                if not h.ticker:
                    continue
                key = h.ticker.upper()
                if key not in ticker_map:
                    ticker_map[key] = {
                        "issuer": h.issuer,
                        "funds": [],
                        "total_value": 0.0,
                        "pct_sum": 0.0,
                    }
                ticker_map[key]["funds"].append(snap.fund_name)
                ticker_map[key]["total_value"] += h.value
                ticker_map[key]["pct_sum"] += h.pct_of_portfolio

        results: list[ConsensusPick] = []
        for ticker, data in ticker_map.items():
            fund_count = len(data["funds"])
            if fund_count >= min_funds:
                results.append(
                    ConsensusPick(
                        ticker=ticker,
                        issuer=data["issuer"],
                        fund_count=fund_count,
                        funds=sorted(data["funds"]),
                        total_value_across_funds=data["total_value"],
                        avg_pct_of_portfolio=round(
                            data["pct_sum"] / fund_count, 4
                        ),
                    )
                )

        return sorted(results, key=lambda x: x.fund_count, reverse=True)

    async def get_high_conviction_signals(self) -> list[dict]:
        """Return only HIGH conviction moves across all funds."""
        snapshots = await self.fetch_all_funds()
        signals: list[dict] = []
        for snap in snapshots:
            for delta in snap.deltas:
                if delta.conviction == ConvictionLevel.HIGH:
                    signals.append(
                        {
                            "fund": snap.fund_name,
                            "ticker": delta.ticker,
                            "issuer": delta.issuer,
                            "change": delta.change.value,
                            "shares": delta.current_shares,
                            "previous_shares": delta.previous_shares,
                            "change_pct": delta.share_change_pct,
                            "value": delta.current_value,
                            "rank": delta.rank_in_portfolio,
                            "report_period": snap.report_period,
                        }
                    )
        return sorted(signals, key=lambda x: x["value"], reverse=True)

    def invalidate_cache(self, cik: Optional[int] = None) -> None:
        """Clear cache for a specific fund or all funds."""
        if cik is not None:
            self._cache.pop(cik, None)
        else:
            self._cache.clear()
        logger.info("Cache invalidated: %s", cik or "ALL")

    async def get_summary(self) -> dict:
        """
        Comprehensive summary for API/AI consumption.

        Returns a dict with:
        - tracked_funds: list of fund names + latest filing info
        - consensus_picks: stocks held by 3+ funds
        - high_conviction: HIGH conviction moves this quarter
        - new_positions: brand new positions
        - notable_exits: closed positions
        - meta: timestamps, cache status
        """
        snapshots = await self.fetch_all_funds()

        # Fund overview
        fund_summaries: list[dict] = []
        for snap in snapshots:
            new_count = sum(1 for d in snap.deltas if d.change == PositionChange.NEW)
            increased_count = sum(
                1 for d in snap.deltas if d.change == PositionChange.INCREASED
            )
            decreased_count = sum(
                1 for d in snap.deltas if d.change == PositionChange.DECREASED
            )
            closed_count = sum(
                1 for d in snap.deltas if d.change == PositionChange.CLOSED
            )
            top_holdings = sorted(snap.holdings, key=lambda h: h.value, reverse=True)[
                :5
            ]

            fund_summaries.append(
                {
                    "name": snap.fund_name,
                    "cik": snap.cik,
                    "report_period": snap.report_period,
                    "filing_date": snap.filing_date,
                    "total_value_usd": snap.total_value,
                    "total_value_display": f"${snap.total_value / 1e9:.1f}B",
                    "num_holdings": snap.total_holdings,
                    "changes": {
                        "new": new_count,
                        "increased": increased_count,
                        "decreased": decreased_count,
                        "closed": closed_count,
                    },
                    "top_5_holdings": [
                        {
                            "ticker": h.ticker,
                            "issuer": h.issuer,
                            "value": h.value,
                            "pct_of_portfolio": h.pct_of_portfolio,
                        }
                        for h in top_holdings
                    ],
                }
            )

        # Consensus picks
        consensus = await self.get_consensus_picks(min_funds=3)
        consensus_data = [
            {
                "ticker": c.ticker,
                "issuer": c.issuer,
                "fund_count": c.fund_count,
                "funds": c.funds,
                "total_value": c.total_value_across_funds,
                "avg_portfolio_pct": c.avg_pct_of_portfolio,
            }
            for c in consensus[:20]
        ]

        # High conviction signals
        high_conviction = await self.get_high_conviction_signals()

        # New positions
        new_positions = await self.get_new_positions()

        # Closed positions
        closed_positions = await self.get_closed_positions()

        return {
            "tracked_funds": fund_summaries,
            "consensus_picks": consensus_data,
            "high_conviction_signals": high_conviction[:20],
            "new_positions": new_positions[:20],
            "notable_exits": closed_positions[:20],
            "meta": {
                "funds_tracked": len(snapshots),
                "funds_failed": len(self._funds) - len(snapshots),
                "generated_at": datetime.utcnow().isoformat() + "Z",
                "cache_ttl_hours": self._cache_ttl / 3600,
                "data_source": "SEC EDGAR 13F-HR filings",
            },
        }
