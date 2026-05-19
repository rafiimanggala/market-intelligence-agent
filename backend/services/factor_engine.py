"""
Multi-factor stock scoring engine.

Scores stocks on VALUE, MOMENTUM, and QUALITY composites using Z-scores,
winsorized at +-3 sigma, ranked into quintiles. Data from yfinance (free).
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class Quintile(int, Enum):
    """1 = worst, 5 = best."""
    Q1 = 1
    Q2 = 2
    Q3 = 3
    Q4 = 4
    Q5 = 5


@dataclass(frozen=True)
class FactorDetail:
    """Single sub-factor result."""
    name: str
    raw_value: Optional[float]
    z_score: Optional[float]


@dataclass(frozen=True)
class CompositeScore:
    """Composite score for one factor category."""
    name: str
    z_score: Optional[float]
    details: list[FactorDetail] = field(default_factory=list)


@dataclass(frozen=True)
class StockScore:
    """Full scoring result for one ticker."""
    ticker: str
    value: CompositeScore
    momentum: CompositeScore
    quality: CompositeScore
    final_z: Optional[float] = None
    quintile: Optional[Quintile] = None
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class UniverseRanking:
    """Ranked universe of stocks."""
    scored_at: str
    universe_size: int
    scores: list[StockScore]
    failed_tickers: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_float(val: object) -> Optional[float]:
    """Extract a float from yfinance info, returning None on failure."""
    if val is None:
        return None
    try:
        f = float(val)
        if np.isnan(f) or np.isinf(f):
            return None
        return f
    except (TypeError, ValueError):
        return None


def _winsorize(series: pd.Series, sigma: float = 3.0) -> pd.Series:
    """Winsorize a series at +-sigma standard deviations from the mean."""
    if series.dropna().empty:
        return series
    mean = series.mean()
    std = series.std()
    if std == 0 or np.isnan(std):
        return series
    lower = mean - sigma * std
    upper = mean + sigma * std
    return series.clip(lower=lower, upper=upper)


def _zscore_series(series: pd.Series) -> pd.Series:
    """Compute Z-scores for a series, returning NaN where data is missing."""
    clean = series.dropna()
    if len(clean) < 2:
        return pd.Series(np.nan, index=series.index)
    mean = clean.mean()
    std = clean.std()
    if std == 0:
        return pd.Series(0.0, index=series.index)
    return (series - mean) / std


def _quintile_labels(series: pd.Series) -> pd.Series:
    """Assign quintile 1-5 (1=worst, 5=best) based on rank."""
    ranked = series.rank(method="first", na_option="keep")
    valid_count = ranked.dropna().shape[0]
    if valid_count == 0:
        return pd.Series(np.nan, index=series.index)
    return pd.cut(
        ranked,
        bins=5,
        labels=[Quintile.Q1, Quintile.Q2, Quintile.Q3, Quintile.Q4, Quintile.Q5],
    )


# ---------------------------------------------------------------------------
# Data fetching (rate-limited)
# ---------------------------------------------------------------------------

class _RateLimiter:
    """Simple token-bucket rate limiter for yfinance calls."""

    def __init__(self, calls_per_second: float = 2.0) -> None:
        self._min_interval = 1.0 / calls_per_second
        self._last_call: float = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._min_interval - (now - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_call = time.monotonic()


class _YFinanceFetcher:
    """Fetch and cache yfinance data with rate limiting."""

    def __init__(self, rate_limit: float = 2.0) -> None:
        self._limiter = _RateLimiter(rate_limit)
        self._info_cache: dict[str, dict] = {}
        self._hist_cache: dict[str, pd.DataFrame] = {}

    async def get_info(self, ticker: str) -> dict:
        if ticker in self._info_cache:
            return self._info_cache[ticker]
        await self._limiter.acquire()
        info = await asyncio.to_thread(self._fetch_info, ticker)
        self._info_cache[ticker] = info
        return info

    async def get_history(self, ticker: str, period: str = "13mo") -> pd.DataFrame:
        cache_key = f"{ticker}_{period}"
        if cache_key in self._hist_cache:
            return self._hist_cache[cache_key]
        await self._limiter.acquire()
        hist = await asyncio.to_thread(self._fetch_history, ticker, period)
        self._hist_cache[cache_key] = hist
        return hist

    @staticmethod
    def _fetch_info(ticker: str) -> dict:
        try:
            return yf.Ticker(ticker).info or {}
        except Exception as exc:
            logger.warning("Failed to fetch info for %s: %s", ticker, exc)
            return {}

    @staticmethod
    def _fetch_history(ticker: str, period: str) -> pd.DataFrame:
        try:
            hist = yf.Ticker(ticker).history(period=period)
            return hist if hist is not None else pd.DataFrame()
        except Exception as exc:
            logger.warning("Failed to fetch history for %s: %s", ticker, exc)
            return pd.DataFrame()


# ---------------------------------------------------------------------------
# Factor calculators
# ---------------------------------------------------------------------------

def _calc_value_raw(info: dict) -> dict[str, Optional[float]]:
    """Extract raw value factor inputs from yfinance info dict."""
    pe = _safe_float(info.get("trailingPE"))
    earnings_yield = (1.0 / pe) if pe and pe > 0 else None

    ev = _safe_float(info.get("enterpriseValue"))
    ebitda = _safe_float(info.get("ebitda"))
    ev_ebitda = (ev / ebitda) if ev and ebitda and ebitda > 0 else None
    ev_ebitda_inv = (1.0 / ev_ebitda) if ev_ebitda and ev_ebitda > 0 else None

    fcf = _safe_float(info.get("freeCashflow"))
    mcap = _safe_float(info.get("marketCap"))
    fcf_yield = (fcf / mcap) if fcf is not None and mcap and mcap > 0 else None

    pb = _safe_float(info.get("priceToBook"))
    pb_inv = (1.0 / pb) if pb and pb > 0 else None

    return {
        "earnings_yield": earnings_yield,
        "ev_ebitda_inv": ev_ebitda_inv,
        "fcf_yield": fcf_yield,
        "pb_inv": pb_inv,
    }


def _calc_momentum_raw(hist: pd.DataFrame) -> dict[str, Optional[float]]:
    """Calculate momentum factors from price history.

    Classic Jegadeesh-Titman: N-month return minus the most recent 1 month
    to strip short-term reversal.
    """
    results: dict[str, Optional[float]] = {
        "mom_12_1": None,
        "mom_6_1": None,
        "mom_3_1": None,
    }
    if hist.empty or "Close" not in hist.columns:
        return results

    close = hist["Close"].dropna()
    if len(close) < 25:
        return results

    trading_days_map = {"mom_12_1": 252, "mom_6_1": 126, "mom_3_1": 63}
    skip_days = 21  # ~1 month

    for key, lookback in trading_days_map.items():
        if len(close) < lookback:
            continue
        try:
            end_price = close.iloc[-skip_days - 1] if len(close) > skip_days else close.iloc[-1]
            start_idx = max(0, len(close) - lookback)
            start_price = close.iloc[start_idx]
            if start_price > 0:
                results[key] = (end_price / start_price) - 1.0
        except (IndexError, ZeroDivisionError):
            pass

    return results


def _calc_quality_raw(info: dict) -> dict[str, Optional[float]]:
    """Extract raw quality factor inputs."""
    roe = _safe_float(info.get("returnOnEquity"))
    gross_margins = _safe_float(info.get("grossMargins"))

    de = _safe_float(info.get("debtToEquity"))
    de_inv: Optional[float] = None
    if de is not None and de >= 0:
        de_inv = 1.0 / (1.0 + de)  # bounded inversion

    # Earnings stability: std(quarterly EPS) / |mean(quarterly EPS)|, inverted
    earnings_stability: Optional[float] = None
    quarterly_earnings = info.get("earningsQuarterly") or info.get("quarterlyEarnings")

    # yfinance doesn't always provide quarterly earnings in .info,
    # so we fall back to earningsHistory if present.
    if not quarterly_earnings:
        eh = info.get("earningsHistory")
        if isinstance(eh, list) and len(eh) >= 2:
            eps_vals = [
                _safe_float(q.get("epsActual"))
                for q in eh
                if _safe_float(q.get("epsActual")) is not None
            ]
            if len(eps_vals) >= 2:
                arr = np.array(eps_vals)
                mean_eps = np.abs(np.mean(arr))
                if mean_eps > 0:
                    earnings_stability = 1.0 / (1.0 + np.std(arr) / mean_eps)

    return {
        "roe": roe,
        "gross_margins": gross_margins,
        "de_inv": de_inv,
        "earnings_stability": earnings_stability,
    }


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class FactorEngine:
    """Multi-factor stock scoring engine.

    Usage:
        engine = FactorEngine()
        ranking = await engine.score_universe(["AAPL", "MSFT", "GOOG", ...])
    """

    def __init__(
        self,
        rate_limit: float = 2.0,
        winsorize_sigma: float = 3.0,
    ) -> None:
        self._fetcher = _YFinanceFetcher(rate_limit=rate_limit)
        self._winsorize_sigma = winsorize_sigma

    async def score_single(self, ticker: str) -> StockScore:
        """Score a single ticker (no cross-sectional Z-score, raw values only)."""
        errors: list[str] = []
        ticker = ticker.upper().strip()

        try:
            info = await self._fetcher.get_info(ticker)
        except Exception as exc:
            errors.append(f"info fetch failed: {exc}")
            info = {}

        try:
            hist = await self._fetcher.get_history(ticker, period="13mo")
        except Exception as exc:
            errors.append(f"history fetch failed: {exc}")
            hist = pd.DataFrame()

        if not info and hist.empty:
            return StockScore(
                ticker=ticker,
                value=CompositeScore(name="VALUE", z_score=None),
                momentum=CompositeScore(name="MOMENTUM", z_score=None),
                quality=CompositeScore(name="QUALITY", z_score=None),
                errors=["No data available for ticker"],
            )

        val_raw = _calc_value_raw(info)
        mom_raw = _calc_momentum_raw(hist)
        qual_raw = _calc_quality_raw(info)

        value_details = [
            FactorDetail("earnings_yield", val_raw["earnings_yield"], None),
            FactorDetail("ev_ebitda_inv", val_raw["ev_ebitda_inv"], None),
            FactorDetail("fcf_yield", val_raw["fcf_yield"], None),
            FactorDetail("pb_inv", val_raw["pb_inv"], None),
        ]
        momentum_details = [
            FactorDetail("mom_12_1", mom_raw["mom_12_1"], None),
            FactorDetail("mom_6_1", mom_raw["mom_6_1"], None),
            FactorDetail("mom_3_1", mom_raw["mom_3_1"], None),
        ]
        quality_details = [
            FactorDetail("roe", qual_raw["roe"], None),
            FactorDetail("gross_margins", qual_raw["gross_margins"], None),
            FactorDetail("de_inv", qual_raw["de_inv"], None),
            FactorDetail("earnings_stability", qual_raw["earnings_stability"], None),
        ]

        return StockScore(
            ticker=ticker,
            value=CompositeScore(name="VALUE", z_score=None, details=value_details),
            momentum=CompositeScore(name="MOMENTUM", z_score=None, details=momentum_details),
            quality=CompositeScore(name="QUALITY", z_score=None, details=quality_details),
            errors=errors,
        )

    async def score_universe(self, tickers: list[str]) -> UniverseRanking:
        """Score and rank a universe of stocks cross-sectionally.

        Steps:
        1. Fetch data for all tickers
        2. Compute raw factor values
        3. Z-score each sub-factor across the universe
        4. Winsorize at +-3 sigma
        5. Average sub-factor Z-scores into composite
        6. Equal-weight composites into final score
        7. Rank into quintiles
        """
        tickers = [t.upper().strip() for t in tickers if t.strip()]
        if not tickers:
            return UniverseRanking(
                scored_at=pd.Timestamp.now().isoformat(),
                universe_size=0,
                scores=[],
            )

        logger.info("Scoring universe of %d tickers", len(tickers))

        # --- Step 1: Fetch all data concurrently ---
        infos: dict[str, dict] = {}
        hists: dict[str, pd.DataFrame] = {}
        failed: list[str] = []

        async def _fetch_one(tkr: str) -> None:
            try:
                infos[tkr] = await self._fetcher.get_info(tkr)
                hists[tkr] = await self._fetcher.get_history(tkr, period="13mo")
            except Exception as exc:
                logger.error("Failed to fetch %s: %s", tkr, exc)
                failed.append(tkr)

        await asyncio.gather(*[_fetch_one(t) for t in tickers])

        scoreable = [t for t in tickers if t not in failed]
        if not scoreable:
            return UniverseRanking(
                scored_at=pd.Timestamp.now().isoformat(),
                universe_size=len(tickers),
                scores=[],
                failed_tickers=failed,
            )

        # --- Step 2: Raw factor values ---
        value_factors = ["earnings_yield", "ev_ebitda_inv", "fcf_yield", "pb_inv"]
        momentum_factors = ["mom_12_1", "mom_6_1", "mom_3_1"]
        quality_factors = ["roe", "gross_margins", "de_inv", "earnings_stability"]

        raw_data: dict[str, dict[str, Optional[float]]] = {}
        ticker_errors: dict[str, list[str]] = {t: [] for t in scoreable}

        for tkr in scoreable:
            info = infos.get(tkr, {})
            hist = hists.get(tkr, pd.DataFrame())
            val = _calc_value_raw(info)
            mom = _calc_momentum_raw(hist)
            qual = _calc_quality_raw(info)
            raw_data[tkr] = {**val, **mom, **qual}

        # --- Step 3 & 4: Z-score + winsorize each sub-factor ---
        all_factors = value_factors + momentum_factors + quality_factors
        z_scores: dict[str, dict[str, Optional[float]]] = {t: {} for t in scoreable}

        for factor in all_factors:
            series = pd.Series(
                {t: raw_data[t].get(factor) for t in scoreable},
                dtype=float,
            )
            z = _zscore_series(series)
            z = _winsorize(z, sigma=self._winsorize_sigma)
            for tkr in scoreable:
                z_scores[tkr][factor] = (
                    float(z[tkr]) if tkr in z.index and not np.isnan(z[tkr]) else None
                )

        # --- Step 5: Composite Z-scores (average of sub-factor Z-scores) ---
        composites: dict[str, dict[str, Optional[float]]] = {t: {} for t in scoreable}

        for tkr in scoreable:
            for comp_name, factors in [
                ("VALUE", value_factors),
                ("MOMENTUM", momentum_factors),
                ("QUALITY", quality_factors),
            ]:
                vals = [z_scores[tkr][f] for f in factors if z_scores[tkr].get(f) is not None]
                composites[tkr][comp_name] = float(np.mean(vals)) if vals else None

        # --- Step 6: Final score (equal-weight composites) ---
        final_series_data: dict[str, float] = {}
        for tkr in scoreable:
            comp_vals = [
                v for v in [
                    composites[tkr].get("VALUE"),
                    composites[tkr].get("MOMENTUM"),
                    composites[tkr].get("QUALITY"),
                ]
                if v is not None
            ]
            if comp_vals:
                final_series_data[tkr] = float(np.mean(comp_vals))

        final_series = pd.Series(final_series_data, dtype=float)

        # --- Step 7: Quintiles ---
        quintiles = _quintile_labels(final_series)

        # --- Build results ---
        scores: list[StockScore] = []
        for tkr in scoreable:
            val_details = [
                FactorDetail(f, raw_data[tkr].get(f), z_scores[tkr].get(f))
                for f in value_factors
            ]
            mom_details = [
                FactorDetail(f, raw_data[tkr].get(f), z_scores[tkr].get(f))
                for f in momentum_factors
            ]
            qual_details = [
                FactorDetail(f, raw_data[tkr].get(f), z_scores[tkr].get(f))
                for f in quality_factors
            ]

            q_val = quintiles.get(tkr) if tkr in quintiles.index else None
            q_enum: Optional[Quintile] = None
            if q_val is not None and not (isinstance(q_val, float) and np.isnan(q_val)):
                try:
                    q_enum = Quintile(int(q_val))
                except (ValueError, TypeError):
                    pass

            scores.append(
                StockScore(
                    ticker=tkr,
                    value=CompositeScore("VALUE", composites[tkr].get("VALUE"), val_details),
                    momentum=CompositeScore("MOMENTUM", composites[tkr].get("MOMENTUM"), mom_details),
                    quality=CompositeScore("QUALITY", composites[tkr].get("QUALITY"), qual_details),
                    final_z=final_series.get(tkr),
                    quintile=q_enum,
                    errors=ticker_errors.get(tkr, []),
                )
            )

        # Sort by final_z descending (best first)
        scores.sort(key=lambda s: s.final_z if s.final_z is not None else -999, reverse=True)

        return UniverseRanking(
            scored_at=pd.Timestamp.now().isoformat(),
            universe_size=len(tickers),
            scores=scores,
            failed_tickers=failed,
        )

    async def summarize(self, ranking: UniverseRanking) -> dict:
        """Produce an AI/API-friendly summary of the ranking.

        Returns a dict ready for JSON serialization.
        """
        top_quintile = [s for s in ranking.scores if s.quintile == Quintile.Q5]
        bottom_quintile = [s for s in ranking.scores if s.quintile == Quintile.Q1]

        def _score_summary(s: StockScore) -> dict:
            return {
                "ticker": s.ticker,
                "final_z": round(s.final_z, 3) if s.final_z is not None else None,
                "quintile": s.quintile.value if s.quintile else None,
                "value_z": round(s.value.z_score, 3) if s.value.z_score is not None else None,
                "momentum_z": round(s.momentum.z_score, 3) if s.momentum.z_score is not None else None,
                "quality_z": round(s.quality.z_score, 3) if s.quality.z_score is not None else None,
                "errors": s.errors if s.errors else None,
            }

        return {
            "scored_at": ranking.scored_at,
            "universe_size": ranking.universe_size,
            "scored_count": len(ranking.scores),
            "failed_tickers": ranking.failed_tickers or None,
            "top_quintile": [_score_summary(s) for s in top_quintile],
            "bottom_quintile": [_score_summary(s) for s in bottom_quintile],
            "all_scores": [_score_summary(s) for s in ranking.scores],
        }
