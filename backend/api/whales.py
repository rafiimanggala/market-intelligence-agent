"""
Whale tracking API routes — 13F institutional holdings data.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/whales", tags=["whales"])


def _get_whale_tracker(request: Request):
    tracker = getattr(request.app.state, "whale_tracker", None)
    if tracker is None:
        raise HTTPException(status_code=503, detail="WhaleTracker not initialized")
    return tracker


@router.get("")
async def get_all_funds(request: Request) -> dict:
    """All tracked funds summary with holdings, changes, and consensus picks."""
    tracker = _get_whale_tracker(request)
    try:
        summary = await tracker.get_summary()
        return summary
    except Exception as exc:
        logger.error("Failed to get whale summary: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/consensus")
async def get_consensus_picks(
    request: Request,
    min_funds: int = Query(default=3, ge=2, le=10, description="Minimum funds holding"),
) -> dict:
    """Stocks held by N+ tracked funds — consensus smart-money picks."""
    tracker = _get_whale_tracker(request)
    try:
        picks = await tracker.get_consensus_picks(min_funds=min_funds)
        return {
            "min_funds": min_funds,
            "count": len(picks),
            "consensus_picks": [
                {
                    "ticker": p.ticker,
                    "issuer": p.issuer,
                    "fund_count": p.fund_count,
                    "funds": p.funds,
                    "total_value_across_funds": p.total_value_across_funds,
                    "avg_pct_of_portfolio": p.avg_pct_of_portfolio,
                }
                for p in picks
            ],
        }
    except Exception as exc:
        logger.error("Failed to get consensus picks: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/signals")
async def get_whale_signals(request: Request) -> dict:
    """High conviction whale signals — new positions, accumulation, exits."""
    tracker = _get_whale_tracker(request)
    try:
        high_conviction = await tracker.get_high_conviction_signals()
        new_positions = await tracker.get_new_positions()
        increased = await tracker.get_increased_positions(min_change_pct=5.0)
        closed = await tracker.get_closed_positions()

        return {
            "high_conviction": high_conviction[:20],
            "new_positions": new_positions[:20],
            "accumulation": increased[:20],
            "exits": closed[:20],
        }
    except Exception as exc:
        logger.error("Failed to get whale signals: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{fund_name}")
async def get_fund_holdings(
    request: Request,
    fund_name: str,
) -> dict:
    """Single fund holdings and quarter-over-quarter changes."""
    tracker = _get_whale_tracker(request)

    # Find the fund by name (case-insensitive partial match)
    matched_fund = None
    for name, cik, ticker in tracker._funds:
        if fund_name.lower() in name.lower():
            matched_fund = (name, cik, ticker)
            break

    if matched_fund is None:
        available = [name for name, _, _ in tracker._funds]
        raise HTTPException(
            status_code=404,
            detail=f"Fund '{fund_name}' not found. Available: {available}",
        )

    try:
        snapshot = await tracker.fetch_fund(
            matched_fund[0], matched_fund[1], matched_fund[2]
        )
        if snapshot is None:
            raise HTTPException(
                status_code=404,
                detail=f"No 13F data available for {matched_fund[0]}",
            )

        return {
            "fund_name": snapshot.fund_name,
            "cik": snapshot.cik,
            "report_period": snapshot.report_period,
            "filing_date": snapshot.filing_date,
            "total_value": snapshot.total_value,
            "total_holdings": snapshot.total_holdings,
            "holdings": [
                {
                    "ticker": h.ticker,
                    "issuer": h.issuer,
                    "shares": h.shares,
                    "value": h.value,
                    "pct_of_portfolio": h.pct_of_portfolio,
                }
                for h in sorted(
                    snapshot.holdings, key=lambda h: h.value, reverse=True
                )
            ],
            "changes": [
                {
                    "ticker": d.ticker,
                    "issuer": d.issuer,
                    "change": d.change.value,
                    "current_shares": d.current_shares,
                    "previous_shares": d.previous_shares,
                    "share_change_pct": d.share_change_pct,
                    "current_value": d.current_value,
                    "value_change": d.value_change,
                    "conviction": d.conviction.value,
                    "rank": d.rank_in_portfolio,
                }
                for d in snapshot.deltas
            ],
        }
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Failed to get fund %s: %s", fund_name, exc)
        raise HTTPException(status_code=500, detail=str(exc))
