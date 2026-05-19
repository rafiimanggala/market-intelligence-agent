"""
Pattern backtesting API routes — run proven market patterns on stocks.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from backend.services.pattern_engine import PatternName

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/patterns", tags=["patterns"])


class BacktestRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=16)
    pattern: str = Field(..., description="Pattern name from PatternName enum")
    start_date: str = Field(default="2015-01-01", description="Start date YYYY-MM-DD")
    end_date: Optional[str] = Field(default=None, description="End date YYYY-MM-DD or null for today")


def _get_pattern_engine(request: Request):
    engine = getattr(request.app.state, "pattern_engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="PatternEngine not initialized")
    return engine


def _resolve_pattern(pattern_str: str) -> PatternName:
    """Resolve pattern name string to enum, case-insensitive."""
    pattern_str_lower = pattern_str.lower().strip()
    for p in PatternName:
        if p.value == pattern_str_lower or p.name.lower() == pattern_str_lower:
            return p
    available = [p.value for p in PatternName]
    raise HTTPException(
        status_code=400,
        detail=f"Unknown pattern '{pattern_str}'. Available: {available}",
    )


@router.post("/backtest")
async def run_custom_backtest(request: Request, body: BacktestRequest) -> dict:
    """Run a custom backtest — specify ticker, pattern, and date range."""
    engine = _get_pattern_engine(request)
    pattern = _resolve_pattern(body.pattern)
    ticker = body.ticker.upper().strip()

    try:
        result = await engine.run_pattern(
            ticker=ticker,
            pattern=pattern,
            start=body.start_date,
            end=body.end_date,
        )

        s = result.stats
        return {
            "pattern": result.pattern.value,
            "ticker": result.ticker,
            "period": result.period,
            "description": result.description,
            "stats": {
                "total_return_pct": s.total_return_pct,
                "annualized_return_pct": s.annualized_return_pct,
                "sharpe_ratio": s.sharpe_ratio,
                "max_drawdown_pct": s.max_drawdown_pct,
                "win_rate_pct": s.win_rate_pct,
                "num_trades": s.num_trades,
                "buy_hold_return_pct": s.buy_hold_return_pct,
                "excess_return_pct": s.excess_return_pct,
            },
            "errors": result.errors if result.errors else None,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Backtest failed for %s/%s: %s", ticker, pattern.value, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{ticker}")
async def get_all_patterns(request: Request, ticker: str) -> dict:
    """Run all five patterns on a single stock."""
    engine = _get_pattern_engine(request)
    ticker_upper = ticker.upper().strip()

    try:
        report = await engine.run_all_patterns(ticker_upper)
        summary = await engine.summarize(report)
        return summary
    except Exception as exc:
        logger.error("Pattern analysis failed for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{ticker}/{pattern_name}")
async def get_specific_pattern(
    request: Request,
    ticker: str,
    pattern_name: str,
) -> dict:
    """Run a specific pattern on a single stock."""
    engine = _get_pattern_engine(request)
    pattern = _resolve_pattern(pattern_name)
    ticker_upper = ticker.upper().strip()

    try:
        result = await engine.run_pattern(ticker=ticker_upper, pattern=pattern)
        s = result.stats

        return {
            "pattern": result.pattern.value,
            "ticker": result.ticker,
            "period": result.period,
            "description": result.description,
            "stats": {
                "total_return_pct": s.total_return_pct,
                "annualized_return_pct": s.annualized_return_pct,
                "sharpe_ratio": s.sharpe_ratio,
                "max_drawdown_pct": s.max_drawdown_pct,
                "win_rate_pct": s.win_rate_pct,
                "num_trades": s.num_trades,
                "buy_hold_return_pct": s.buy_hold_return_pct,
                "excess_return_pct": s.excess_return_pct,
            },
            "errors": result.errors if result.errors else None,
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Pattern %s failed for %s: %s", pattern_name, ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))
