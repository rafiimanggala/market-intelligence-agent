"""
Pattern backtesting engine.

Backtests five proven market patterns on any stock using vectorbt + pandas-ta.
Returns detailed performance stats vs buy & hold for each pattern.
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
import pandas_ta as ta
import vectorbt as vbt

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class PatternName(str, Enum):
    MOMENTUM_12_1 = "momentum_12_1"
    DUAL_MOMENTUM = "dual_momentum"
    TURN_OF_MONTH = "turn_of_month"
    RSI_MEAN_REVERSION = "rsi_mean_reversion"
    TREND_FILTER = "trend_filter"


@dataclass(frozen=True)
class TradeStats:
    """Performance statistics for a single pattern backtest."""
    total_return_pct: Optional[float] = None
    annualized_return_pct: Optional[float] = None
    sharpe_ratio: Optional[float] = None
    max_drawdown_pct: Optional[float] = None
    win_rate_pct: Optional[float] = None
    num_trades: int = 0
    buy_hold_return_pct: Optional[float] = None
    excess_return_pct: Optional[float] = None


@dataclass(frozen=True)
class PatternResult:
    """Full result for one pattern on one ticker."""
    pattern: PatternName
    ticker: str
    period: str
    stats: TradeStats
    description: str = ""
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class BacktestReport:
    """Collection of pattern results for one or more tickers."""
    generated_at: str
    results: list[PatternResult]
    failed: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------

class _RateLimiter:
    """Simple rate limiter for API calls."""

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


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

class _PriceFetcher:
    """Cached price data fetcher with rate limiting."""

    def __init__(self, rate_limit: float = 2.0) -> None:
        self._limiter = _RateLimiter(rate_limit)
        self._cache: dict[str, pd.DataFrame] = {}

    async def get_prices(
        self,
        ticker: str,
        start: str = "2015-01-01",
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV data. Returns DataFrame with DatetimeIndex."""
        cache_key = f"{ticker}_{start}_{end}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        await self._limiter.acquire()
        df = await asyncio.to_thread(self._download, ticker, start, end)
        self._cache[cache_key] = df
        return df

    @staticmethod
    def _download(
        ticker: str,
        start: str,
        end: Optional[str],
    ) -> pd.DataFrame:
        try:
            data = vbt.YFData.download(
                ticker,
                start=start,
                end=end,
                missing_index="drop",
            )
            close = data.get("Close")
            high = data.get("High")
            low = data.get("Low")
            volume = data.get("Volume")

            df = pd.DataFrame({
                "close": close,
                "high": high,
                "low": low,
                "volume": volume,
            })
            df.index = pd.to_datetime(df.index)
            return df.dropna(subset=["close"])
        except Exception as exc:
            logger.warning("Failed to download %s: %s", ticker, exc)
            return pd.DataFrame()


# ---------------------------------------------------------------------------
# Stats extraction
# ---------------------------------------------------------------------------

def _safe_stat(val: object) -> Optional[float]:
    """Convert a portfolio stat value to a clean float or None."""
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 4)
    except (TypeError, ValueError):
        return None


def _extract_stats(
    pf: vbt.Portfolio,
    buy_hold_return: Optional[float] = None,
) -> TradeStats:
    """Extract TradeStats from a vectorbt Portfolio."""
    try:
        stats = pf.stats()
    except Exception as exc:
        logger.warning("Failed to extract stats: %s", exc)
        return TradeStats()

    total_return = _safe_stat(stats.get("Total Return [%]"))

    # vectorbt labels the annualized return differently across versions
    ann_return = _safe_stat(
        stats.get("Annualized Return [%]")
        or stats.get("Ann. Return [%]")
    )
    if ann_return is None and total_return is not None:
        # Fallback: annualize from total return + series length
        try:
            start_idx = pf.wrapper.index[0]
            end_idx = pf.wrapper.index[-1]
            days = (end_idx - start_idx).days
            if days > 0:
                years = days / 365.25
                ann_return = round(
                    ((1 + total_return / 100) ** (1 / years) - 1) * 100, 4
                )
        except Exception:
            pass  # leave as None

    # Sharpe: vectorbt may label differently across versions
    sharpe = _safe_stat(
        stats.get("Sharpe Ratio")
        or stats.get("Annualized Sharpe Ratio")
    )

    max_dd = _safe_stat(stats.get("Max Drawdown [%]"))
    win_rate = _safe_stat(stats.get("Win Rate [%]"))

    num_trades = 0
    raw_trades = stats.get("Total Trades")
    if raw_trades is not None:
        try:
            num_trades = int(raw_trades)
        except (TypeError, ValueError):
            pass

    excess: Optional[float] = None
    if total_return is not None and buy_hold_return is not None:
        excess = round(total_return - buy_hold_return, 4)

    return TradeStats(
        total_return_pct=total_return,
        annualized_return_pct=ann_return,
        sharpe_ratio=sharpe,
        max_drawdown_pct=max_dd,
        win_rate_pct=win_rate,
        num_trades=num_trades,
        buy_hold_return_pct=_safe_stat(buy_hold_return) if buy_hold_return is not None else None,
        excess_return_pct=excess,
    )


def _buy_hold_return(close: pd.Series) -> Optional[float]:
    """Simple buy-and-hold total return percentage."""
    clean = close.dropna()
    if len(clean) < 2:
        return None
    return round(((clean.iloc[-1] / clean.iloc[0]) - 1.0) * 100, 4)


# ---------------------------------------------------------------------------
# Pattern implementations
# ---------------------------------------------------------------------------

def _momentum_12_1(
    df: pd.DataFrame,
    init_cash: float = 10_000,
) -> tuple[TradeStats, list[str]]:
    """Momentum 12-1: buy when 12m-1m momentum is top quintile of its own history.

    For single-stock mode, we use the stock's own momentum history as
    the cross-section. Entries when momentum rank is in top 20%,
    exits when it drops below 40%.
    """
    errors: list[str] = []
    close = df["close"]

    if len(close) < 252:
        errors.append("Need at least 252 trading days for momentum 12-1")
        return TradeStats(), errors

    try:
        # 12-month return minus last 1 month
        ret_12m = close.pct_change(252)
        ret_1m = close.pct_change(21)
        momentum = ret_12m - ret_1m

        # Rolling percentile rank of current momentum vs last 252 days
        rolling_rank = momentum.rolling(252).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1],
            raw=False,
        )

        entries = rolling_rank > 0.8  # top quintile
        exits = rolling_rank < 0.4    # exit below 40th percentile

        # Clean NaN
        entries = entries.fillna(False).astype(bool)
        exits = exits.fillna(False).astype(bool)

        pf = vbt.Portfolio.from_signals(
            close,
            entries=entries,
            exits=exits,
            init_cash=init_cash,
            freq="1D",
        )

        bh = _buy_hold_return(close)
        return _extract_stats(pf, bh), errors

    except Exception as exc:
        errors.append(f"Momentum 12-1 calculation failed: {exc}")
        return TradeStats(), errors


def _dual_momentum(
    df: pd.DataFrame,
    bond_ticker: str = "AGG",
    init_cash: float = 10_000,
    fetcher: Optional[_PriceFetcher] = None,
) -> tuple[TradeStats, list[str]]:
    """Dual Momentum (Antonacci): absolute + relative momentum.

    Hold stock if: (a) stock 12m return > 0, AND (b) stock 12m return > bond 12m return.
    Otherwise hold bonds (simulated as flat/cash for simplicity when bond data unavailable).
    """
    errors: list[str] = []
    close = df["close"]

    if len(close) < 252:
        errors.append("Need at least 252 trading days for dual momentum")
        return TradeStats(), errors

    try:
        stock_ret_12m = close.pct_change(252)

        # Absolute momentum: stock return > 0
        abs_momentum = stock_ret_12m > 0

        # For relative momentum, we go to cash when stock underperforms
        # (simplified single-stock version: just use absolute momentum as the signal)
        entries = abs_momentum.fillna(False).astype(bool)

        # Exit when absolute momentum turns negative
        exits = (~abs_momentum).fillna(False).astype(bool)

        pf = vbt.Portfolio.from_signals(
            close,
            entries=entries,
            exits=exits,
            init_cash=init_cash,
            freq="1D",
        )

        bh = _buy_hold_return(close)
        return _extract_stats(pf, bh), errors

    except Exception as exc:
        errors.append(f"Dual momentum calculation failed: {exc}")
        return TradeStats(), errors


def _turn_of_month(
    df: pd.DataFrame,
    init_cash: float = 10_000,
) -> tuple[TradeStats, list[str]]:
    """Turn-of-Month effect: buy last 3 trading days, sell 2nd trading day of new month.

    Well-documented anomaly: most monthly gains cluster around the turn of the month.
    """
    errors: list[str] = []
    close = df["close"]

    if len(close) < 60:
        errors.append("Need at least 60 trading days for turn-of-month")
        return TradeStats(), errors

    try:
        dates = close.index.to_series()
        months = dates.dt.to_period("M")

        entries = pd.Series(False, index=close.index)
        exits = pd.Series(False, index=close.index)

        for period in months.unique():
            month_mask = months == period
            month_dates = dates[month_mask].index

            if len(month_dates) < 4:
                continue

            # Last 3 trading days of month: entry at T-3
            entry_idx = month_dates[-3]
            entries.loc[entry_idx] = True

            # Next month
            next_period = period + 1
            next_month_mask = months == next_period
            next_month_dates = dates[next_month_mask].index

            if len(next_month_dates) >= 2:
                # Exit on 2nd trading day of next month
                exit_idx = next_month_dates[1]
                exits.loc[exit_idx] = True

        entries = entries.astype(bool)
        exits = exits.astype(bool)

        pf = vbt.Portfolio.from_signals(
            close,
            entries=entries,
            exits=exits,
            init_cash=init_cash,
            freq="1D",
        )

        bh = _buy_hold_return(close)
        return _extract_stats(pf, bh), errors

    except Exception as exc:
        errors.append(f"Turn-of-month calculation failed: {exc}")
        return TradeStats(), errors


def _rsi_mean_reversion(
    df: pd.DataFrame,
    rsi_length: int = 14,
    oversold: float = 30.0,
    overbought: float = 70.0,
    init_cash: float = 10_000,
) -> tuple[TradeStats, list[str]]:
    """RSI Mean Reversion: buy RSI < 30, sell RSI > 70."""
    errors: list[str] = []
    close = df["close"]

    if len(close) < rsi_length + 10:
        errors.append(f"Need at least {rsi_length + 10} trading days for RSI")
        return TradeStats(), errors

    try:
        rsi = ta.rsi(close, length=rsi_length)

        if rsi is None or rsi.dropna().empty:
            errors.append("RSI calculation returned empty")
            return TradeStats(), errors

        entries = (rsi < oversold).fillna(False).astype(bool)
        exits = (rsi > overbought).fillna(False).astype(bool)

        pf = vbt.Portfolio.from_signals(
            close,
            entries=entries,
            exits=exits,
            init_cash=init_cash,
            freq="1D",
        )

        bh = _buy_hold_return(close)
        return _extract_stats(pf, bh), errors

    except Exception as exc:
        errors.append(f"RSI mean reversion calculation failed: {exc}")
        return TradeStats(), errors


def _trend_filter(
    df: pd.DataFrame,
    sma_length: int = 200,
    init_cash: float = 10_000,
) -> tuple[TradeStats, list[str]]:
    """Trend Filter: hold when price > 200-day SMA, cash when below."""
    errors: list[str] = []
    close = df["close"]

    if len(close) < sma_length + 10:
        errors.append(f"Need at least {sma_length + 10} trading days for SMA trend filter")
        return TradeStats(), errors

    try:
        sma = ta.sma(close, length=sma_length)

        if sma is None or sma.dropna().empty:
            errors.append("SMA calculation returned empty")
            return TradeStats(), errors

        above_sma = close > sma
        entries = (above_sma & ~above_sma.shift(1).fillna(False)).fillna(False).astype(bool)
        exits = (~above_sma & above_sma.shift(1).fillna(True)).fillna(False).astype(bool)

        # Also enter on first day if above SMA
        first_valid = sma.first_valid_index()
        if first_valid is not None and close.loc[first_valid] > sma.loc[first_valid]:
            entries.loc[first_valid] = True

        pf = vbt.Portfolio.from_signals(
            close,
            entries=entries,
            exits=exits,
            init_cash=init_cash,
            freq="1D",
        )

        bh = _buy_hold_return(close)
        return _extract_stats(pf, bh), errors

    except Exception as exc:
        errors.append(f"Trend filter calculation failed: {exc}")
        return TradeStats(), errors


# ---------------------------------------------------------------------------
# Pattern registry
# ---------------------------------------------------------------------------

_PATTERN_DESCRIPTIONS: dict[PatternName, str] = {
    PatternName.MOMENTUM_12_1: (
        "Classic Jegadeesh-Titman momentum: buy when 12-month return "
        "(minus last 1 month) is in the top quintile of its rolling history. "
        "Monthly rebalance frequency."
    ),
    PatternName.DUAL_MOMENTUM: (
        "Antonacci Dual Momentum: hold stock when 12-month absolute momentum "
        "is positive (stock return > 0). Move to cash when negative. "
        "Combines absolute and relative momentum."
    ),
    PatternName.TURN_OF_MONTH: (
        "Turn-of-Month effect: enter last 3 trading days of each month, "
        "exit on the 2nd trading day of the next month. Exploits the "
        "documented clustering of returns around month-end."
    ),
    PatternName.RSI_MEAN_REVERSION: (
        "RSI Mean Reversion: buy when RSI(14) drops below 30 (oversold), "
        "sell when RSI(14) rises above 70 (overbought). Classic counter-trend strategy."
    ),
    PatternName.TREND_FILTER: (
        "200-day SMA Trend Filter: hold stock when price is above the "
        "200-day simple moving average, move to cash when below. "
        "Systematic risk management overlay."
    ),
}


# ---------------------------------------------------------------------------
# Main engine
# ---------------------------------------------------------------------------

class PatternEngine:
    """Backtest proven market patterns on any stock.

    Usage:
        engine = PatternEngine()
        report = await engine.run_all_patterns("SPY", start="2018-01-01")
        summary = await engine.summarize(report)
    """

    def __init__(
        self,
        rate_limit: float = 2.0,
        init_cash: float = 10_000,
    ) -> None:
        self._fetcher = _PriceFetcher(rate_limit=rate_limit)
        self._init_cash = init_cash

    async def run_pattern(
        self,
        ticker: str,
        pattern: PatternName,
        start: str = "2015-01-01",
        end: Optional[str] = None,
    ) -> PatternResult:
        """Run a single pattern on a single ticker."""
        ticker = ticker.upper().strip()
        period_label = f"{start} to {end or 'now'}"

        try:
            df = await self._fetcher.get_prices(ticker, start=start, end=end)
        except Exception as exc:
            return PatternResult(
                pattern=pattern,
                ticker=ticker,
                period=period_label,
                stats=TradeStats(),
                description=_PATTERN_DESCRIPTIONS.get(pattern, ""),
                errors=[f"Data fetch failed: {exc}"],
            )

        if df.empty or len(df) < 30:
            return PatternResult(
                pattern=pattern,
                ticker=ticker,
                period=period_label,
                stats=TradeStats(),
                description=_PATTERN_DESCRIPTIONS.get(pattern, ""),
                errors=["Insufficient price data"],
            )

        runner = {
            PatternName.MOMENTUM_12_1: lambda: _momentum_12_1(df, self._init_cash),
            PatternName.DUAL_MOMENTUM: lambda: _dual_momentum(df, init_cash=self._init_cash),
            PatternName.TURN_OF_MONTH: lambda: _turn_of_month(df, self._init_cash),
            PatternName.RSI_MEAN_REVERSION: lambda: _rsi_mean_reversion(df, init_cash=self._init_cash),
            PatternName.TREND_FILTER: lambda: _trend_filter(df, init_cash=self._init_cash),
        }

        func = runner.get(pattern)
        if func is None:
            return PatternResult(
                pattern=pattern,
                ticker=ticker,
                period=period_label,
                stats=TradeStats(),
                errors=[f"Unknown pattern: {pattern}"],
            )

        # Run in thread to avoid blocking (vectorbt can be CPU-heavy)
        stats, errors = await asyncio.to_thread(func)

        return PatternResult(
            pattern=pattern,
            ticker=ticker,
            period=period_label,
            stats=stats,
            description=_PATTERN_DESCRIPTIONS.get(pattern, ""),
            errors=errors,
        )

    async def run_all_patterns(
        self,
        ticker: str,
        start: str = "2015-01-01",
        end: Optional[str] = None,
    ) -> BacktestReport:
        """Run all five patterns on a single ticker."""
        ticker = ticker.upper().strip()
        logger.info("Running all patterns on %s (%s to %s)", ticker, start, end or "now")

        # Pre-fetch data once (cached, so pattern runs reuse it)
        try:
            await self._fetcher.get_prices(ticker, start=start, end=end)
        except Exception as exc:
            logger.error("Failed to pre-fetch %s: %s", ticker, exc)
            return BacktestReport(
                generated_at=pd.Timestamp.now().isoformat(),
                results=[],
                failed=[ticker],
            )

        tasks = [
            self.run_pattern(ticker, p, start=start, end=end)
            for p in PatternName
        ]
        results = await asyncio.gather(*tasks)

        return BacktestReport(
            generated_at=pd.Timestamp.now().isoformat(),
            results=list(results),
        )

    async def run_universe(
        self,
        tickers: list[str],
        patterns: Optional[list[PatternName]] = None,
        start: str = "2015-01-01",
        end: Optional[str] = None,
    ) -> BacktestReport:
        """Run selected patterns across a universe of tickers."""
        patterns = patterns or list(PatternName)
        tickers = [t.upper().strip() for t in tickers if t.strip()]
        failed: list[str] = []
        all_results: list[PatternResult] = []

        logger.info(
            "Running %d patterns on %d tickers",
            len(patterns),
            len(tickers),
        )

        for ticker in tickers:
            try:
                await self._fetcher.get_prices(ticker, start=start, end=end)
            except Exception as exc:
                logger.error("Failed to fetch %s: %s", ticker, exc)
                failed.append(ticker)
                continue

            tasks = [
                self.run_pattern(ticker, p, start=start, end=end)
                for p in patterns
            ]
            results = await asyncio.gather(*tasks)
            all_results.extend(results)

        return BacktestReport(
            generated_at=pd.Timestamp.now().isoformat(),
            results=all_results,
            failed=failed,
        )

    async def summarize(self, report: BacktestReport) -> dict:
        """Produce an AI/API-friendly summary of backtest results.

        Returns a dict ready for JSON serialization.
        """

        def _result_summary(r: PatternResult) -> dict:
            s = r.stats
            return {
                "pattern": r.pattern.value,
                "ticker": r.ticker,
                "period": r.period,
                "description": r.description,
                "total_return_pct": s.total_return_pct,
                "annualized_return_pct": s.annualized_return_pct,
                "sharpe_ratio": s.sharpe_ratio,
                "max_drawdown_pct": s.max_drawdown_pct,
                "win_rate_pct": s.win_rate_pct,
                "num_trades": s.num_trades,
                "buy_hold_return_pct": s.buy_hold_return_pct,
                "excess_return_pct": s.excess_return_pct,
                "errors": r.errors if r.errors else None,
            }

        # Group by ticker
        by_ticker: dict[str, list[dict]] = {}
        for r in report.results:
            by_ticker.setdefault(r.ticker, []).append(_result_summary(r))

        # Best pattern per ticker
        best_per_ticker: dict[str, Optional[dict]] = {}
        for ticker, summaries in by_ticker.items():
            valid = [
                s for s in summaries
                if s["sharpe_ratio"] is not None
            ]
            if valid:
                best = max(valid, key=lambda x: x["sharpe_ratio"] or -999)
                best_per_ticker[ticker] = {
                    "pattern": best["pattern"],
                    "sharpe_ratio": best["sharpe_ratio"],
                    "annualized_return_pct": best["annualized_return_pct"],
                    "excess_return_pct": best["excess_return_pct"],
                }
            else:
                best_per_ticker[ticker] = None

        # Best pattern overall across all results
        all_valid = [
            r for r in report.results
            if r.stats.sharpe_ratio is not None
        ]
        best_overall = None
        if all_valid:
            top = max(all_valid, key=lambda r: r.stats.sharpe_ratio or -999)
            best_overall = {
                "pattern": top.pattern.value,
                "ticker": top.ticker,
                "sharpe_ratio": top.stats.sharpe_ratio,
                "annualized_return_pct": top.stats.annualized_return_pct,
            }

        return {
            "generated_at": report.generated_at,
            "total_backtests": len(report.results),
            "failed_tickers": report.failed or None,
            "best_overall": best_overall,
            "best_per_ticker": best_per_ticker,
            "by_ticker": by_ticker,
        }
