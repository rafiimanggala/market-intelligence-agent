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


@router.get("")
async def get_all_signals(request: Request) -> dict:
    """All current signals ranked by composite score."""
    aggregator = _get_signal_aggregator(request)
    try:
        signals = await aggregator.aggregate_signals()
        return {
            "count": len(signals),
            "signals": signals,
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
        signals = await aggregator.get_actionable_signals()
        top = signals[:limit]
        return {
            "limit": limit,
            "count": len(top),
            "signals": top,
        }
    except Exception as exc:
        logger.error("Failed to get top signals: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/changes")
async def get_signal_changes(request: Request) -> dict:
    """New and dropped signals since last run."""
    aggregator = _get_signal_aggregator(request)
    try:
        current = await aggregator.aggregate_signals()
        previous = getattr(request.app.state, "previous_signals", None)

        current_tickers = {s.get("ticker") for s in current if s.get("ticker")}

        new_signals: list[dict] = []
        dropped_signals: list[dict] = []

        if previous is not None:
            previous_tickers = {s.get("ticker") for s in previous if s.get("ticker")}

            new_signals = [
                s for s in current if s.get("ticker") in (current_tickers - previous_tickers)
            ]
            dropped_signals = [
                s for s in previous if s.get("ticker") in (previous_tickers - current_tickers)
            ]

        # Update previous for next comparison
        request.app.state.previous_signals = current

        return {
            "new_count": len(new_signals),
            "dropped_count": len(dropped_signals),
            "new_signals": new_signals,
            "dropped_signals": dropped_signals,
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
        signals = await aggregator.aggregate_signals()
        match = next(
            (s for s in signals if s.get("ticker") == ticker_upper),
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
            "signal": match,
        }
    except Exception as exc:
        logger.error("Failed to get signal for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))
