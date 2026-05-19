"""
Insider trading API routes — SEC Form 4 filings and cluster detection.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/insiders", tags=["insiders"])


def _get_insider_scanner(request: Request):
    scanner = getattr(request.app.state, "insider_scanner", None)
    if scanner is None:
        raise HTTPException(status_code=503, detail="InsiderScanner not initialized")
    return scanner


@router.get("")
async def get_insider_summary(request: Request) -> dict:
    """Recent insider transactions summary — clusters, top purchases, stats."""
    scanner = _get_insider_scanner(request)
    try:
        summary = await scanner.get_summary()
        return summary
    except Exception as exc:
        logger.error("Failed to get insider summary: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/clusters")
async def get_cluster_signals(request: Request) -> dict:
    """Cluster buying signals — 2+ insiders buying same stock within window."""
    scanner = _get_insider_scanner(request)
    try:
        clusters = await scanner.detect_clusters(min_insiders=2)
        return {
            "count": len(clusters),
            "clusters": [
                {
                    "ticker": c.ticker,
                    "issuer": c.issuer,
                    "signal_score": c.signal_score,
                    "signal_strength": c.signal_strength.value,
                    "insider_count": len(c.insiders),
                    "insiders": c.insiders,
                    "total_buy_value": c.total_buy_value,
                    "total_shares_bought": c.total_shares_bought,
                    "window": f"{c.cluster_window_start} to {c.cluster_window_end}",
                    "has_officer_director": c.has_officer_director,
                    "has_large_purchase": c.has_large_purchase,
                }
                for c in clusters
            ],
        }
    except Exception as exc:
        logger.error("Failed to detect clusters: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{ticker}")
async def get_insider_activity(request: Request, ticker: str) -> dict:
    """Insider activity for a specific stock — purchases, sales, sentiment."""
    scanner = _get_insider_scanner(request)
    ticker_upper = ticker.upper().strip()

    try:
        purchases = await scanner.get_purchases_for_ticker(ticker_upper)
        sentiment = await scanner.get_finnhub_sentiment(ticker_upper)

        sentiment_data = None
        if sentiment is not None:
            sentiment_data = {
                "mspr": sentiment.mspr,
                "change": sentiment.change,
                "period": sentiment.period,
            }

        return {
            "ticker": ticker_upper,
            "purchase_count": len(purchases),
            "purchases": purchases,
            "finnhub_sentiment": sentiment_data,
        }
    except Exception as exc:
        logger.error("Failed to get insider activity for %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))
