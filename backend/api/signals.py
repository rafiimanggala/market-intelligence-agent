"""
Aggregated signals API routes — composite scoring from all data sources.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/signals", tags=["signals"])


def _get_signal_aggregator(request: Request):
    aggregator = getattr(request.app.state, "signal_aggregator", None)
    if aggregator is None:
        raise HTTPException(
            status_code=503,
            detail="SignalAggregator not initialized",
        )
    return aggregator


def _get_services(request: Request):
    return (
        getattr(request.app.state, "whale_tracker", None),
        getattr(request.app.state, "insider_scanner", None),
        getattr(request.app.state, "factor_engine", None),
        getattr(request.app.state, "pattern_engine", None),
    )


async def _collect_data(request: Request) -> tuple[dict, dict, dict, dict]:
    from backend.core.config import settings

    wt, ins, fe, pe = _get_services(request)
    whale_data = await wt.get_summary() if wt else {}
    insider_data = await ins.get_summary() if ins else {}

    factor_data = {}
    if fe:
        ranking = await fe.score_universe(settings.UNIVERSE_TICKERS[:10])
        factor_data = await fe.summarize(ranking)

    pattern_data = {}
    if pe:
        report = await pe.run_all_patterns("SPY")
        pattern_data = await pe.summarize(report)

    return whale_data, insider_data, factor_data, pattern_data


@router.get("")
async def get_all_signals(request: Request) -> dict:
    """All current signals ranked by composite score."""
    aggregator = _get_signal_aggregator(request)
    try:
        whale_data, insider_data, factor_data, pattern_data = await _collect_data(request)
        signals = aggregator.aggregate_signals(whale_data, insider_data, factor_data, pattern_data)
        return {
            "count": len(signals),
            "signals": [s.__dict__ if hasattr(s, "__dict__") else s for s in signals],
        }
    except Exception as exc:
        logger.error("Failed to aggregate signals: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/top")
async def get_top_signals(
    request: Request,
    limit: int = Query(default=10, ge=1, le=50, description="Number of top signals"),
) -> dict:
    """Top N highest conviction signals."""
    aggregator = _get_signal_aggregator(request)
    try:
        whale_data, insider_data, factor_data, pattern_data = await _collect_data(request)
        signals = aggregator.aggregate_signals(whale_data, insider_data, factor_data, pattern_data)
        actionable = [s for s in signals if s.action in ("BUY",)]
        top = actionable[:limit]
        return {
            "limit": limit,
            "count": len(top),
            "signals": [s.__dict__ if hasattr(s, "__dict__") else s for s in top],
        }
    except Exception as exc:
        logger.error("Failed to get top signals: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/changes")
async def get_signal_changes(request: Request) -> dict:
    """New and dropped signals since last run."""
    aggregator = _get_signal_aggregator(request)
    try:
        whale_data, insider_data, factor_data, pattern_data = await _collect_data(request)
        aggregator.aggregate_signals(whale_data, insider_data, factor_data, pattern_data)
        changes = aggregator.detect_signal_changes()

        return {
            "count": len(changes),
            "changes": [c.__dict__ if hasattr(c, "__dict__") else c for c in changes],
        }
    except Exception as exc:
        logger.error("Failed to get signal changes: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{ticker}")
async def get_signal_detail(request: Request, ticker: str) -> dict:
    """Signal detail for a specific stock — all component scores."""
    aggregator = _get_signal_aggregator(request)
    ticker_upper = ticker.upper().strip()

    try:
        whale_data, insider_data, factor_data, pattern_data = await _collect_data(request)
        signals = aggregator.aggregate_signals(whale_data, insider_data, factor_data, pattern_data)
        match = next(
            (s for s in signals if s.ticker == ticker_upper),
            None,
        )

        if match is None:
            return {
                "ticker": ticker_upper,
                "signal": None,
                "message": f"No active signal for {ticker_upper}",
            }

        return {
            "ticker": ticker_upper,
            "signal": match.__dict__ if hasattr(match, "__dict__") else match,
        }
    except Exception as exc:
        logger.error("Failed to get signal for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))
