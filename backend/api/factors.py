"""
Factor scoring API routes — multi-factor stock ranking.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/factors", tags=["factors"])


def _get_factor_engine(request: Request):
    engine = getattr(request.app.state, "factor_engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="FactorEngine not initialized")
    return engine


def _get_cached_ranking(request: Request) -> Optional[dict]:
    return getattr(request.app.state, "factor_ranking_cache", None)


@router.get("")
async def get_factor_scores(request: Request) -> dict:
    """Full universe factor scores — value, momentum, quality composites."""
    engine = _get_factor_engine(request)

    # Use cached ranking if available
    cached = _get_cached_ranking(request)
    if cached is not None:
        return cached

    try:
        from backend.core.config import settings

        ranking = await engine.score_universe(settings.UNIVERSE_TICKERS)
        summary = await engine.summarize(ranking)

        # Cache on app.state
        request.app.state.factor_ranking_cache = summary
        return summary
    except Exception as exc:
        logger.error("Failed to score universe: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/top")
async def get_top_quintile(request: Request) -> dict:
    """Top quintile (Q5) stocks — highest composite factor scores."""
    engine = _get_factor_engine(request)

    cached = _get_cached_ranking(request)
    if cached is not None:
        top = cached.get("top_quintile", [])
        return {
            "quintile": 5,
            "count": len(top),
            "stocks": top,
        }

    try:
        from backend.core.config import settings

        ranking = await engine.score_universe(settings.UNIVERSE_TICKERS)
        summary = await engine.summarize(ranking)
        request.app.state.factor_ranking_cache = summary

        top = summary.get("top_quintile", [])
        return {
            "quintile": 5,
            "count": len(top),
            "stocks": top,
        }
    except Exception as exc:
        logger.error("Failed to get top quintile: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/{ticker}")
async def get_factor_breakdown(request: Request, ticker: str) -> dict:
    """Single stock factor breakdown — raw values, z-scores, quintile."""
    engine = _get_factor_engine(request)
    ticker_upper = ticker.upper().strip()

    # Check cached ranking first
    cached = _get_cached_ranking(request)
    if cached is not None:
        all_scores = cached.get("all_scores", [])
        for score in all_scores:
            if score.get("ticker") == ticker_upper:
                return {"ticker": ticker_upper, "score": score}

    # Score individually (no cross-sectional z-score)
    try:
        score = await engine.score_single(ticker_upper)
        return {
            "ticker": ticker_upper,
            "score": {
                "ticker": score.ticker,
                "final_z": round(score.final_z, 3) if score.final_z is not None else None,
                "quintile": score.quintile.value if score.quintile else None,
                "value": {
                    "z_score": round(score.value.z_score, 3) if score.value.z_score is not None else None,
                    "details": [
                        {
                            "name": d.name,
                            "raw_value": round(d.raw_value, 4) if d.raw_value is not None else None,
                            "z_score": round(d.z_score, 3) if d.z_score is not None else None,
                        }
                        for d in score.value.details
                    ],
                },
                "momentum": {
                    "z_score": round(score.momentum.z_score, 3) if score.momentum.z_score is not None else None,
                    "details": [
                        {
                            "name": d.name,
                            "raw_value": round(d.raw_value, 4) if d.raw_value is not None else None,
                            "z_score": round(d.z_score, 3) if d.z_score is not None else None,
                        }
                        for d in score.momentum.details
                    ],
                },
                "quality": {
                    "z_score": round(score.quality.z_score, 3) if score.quality.z_score is not None else None,
                    "details": [
                        {
                            "name": d.name,
                            "raw_value": round(d.raw_value, 4) if d.raw_value is not None else None,
                            "z_score": round(d.z_score, 3) if d.z_score is not None else None,
                        }
                        for d in score.quality.details
                    ],
                },
                "errors": score.errors if score.errors else None,
            },
            "note": "Single-stock scoring without cross-sectional z-scores. Run full universe for quintile ranking.",
        }
    except Exception as exc:
        logger.error("Failed to score %s: %s", ticker, exc)
        raise HTTPException(status_code=500, detail=str(exc))
