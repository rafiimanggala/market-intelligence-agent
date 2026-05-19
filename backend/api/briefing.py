"""
AI briefing API routes — daily/weekly reports and on-demand analysis.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/briefing", tags=["briefing"])


class AnalyzeRequest(BaseModel):
    ticker: str = Field(..., min_length=1, max_length=16)


def _get_research_agent(request: Request):
    agent = getattr(request.app.state, "research_agent", None)
    if agent is None:
        raise HTTPException(status_code=503, detail="ResearchAgent not initialized")
    return agent


@router.get("/daily")
async def get_daily_brief(request: Request) -> dict:
    """Latest daily morning brief — market overview, top picks, risk alerts."""
    agent = _get_research_agent(request)
    try:
        brief = await agent.generate_morning_brief()
        return brief
    except Exception as exc:
        logger.error("Failed to generate daily brief: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/weekly")
async def get_weekly_report(request: Request) -> dict:
    """Latest weekly report — performance review, signal accuracy, outlook."""
    agent = _get_research_agent(request)

    # Weekly report via run_daily_scan with weekly flag or dedicated method
    try:
        # Use the daily scan as basis and enrich
        brief = await agent.generate_morning_brief()
        top_picks = await agent.get_top_picks()

        return {
            "type": "WEEKLY",
            "brief": brief,
            "top_picks": top_picks,
        }
    except Exception as exc:
        logger.error("Failed to generate weekly report: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/analyze")
async def analyze_ticker(request: Request, body: AnalyzeRequest) -> dict:
    """On-demand deep analysis for a specific ticker."""
    agent = _get_research_agent(request)
    ticker_upper = body.ticker.upper().strip()

    try:
        analysis = await agent.analyze_ticker(ticker_upper)
        return {
            "ticker": ticker_upper,
            "analysis": analysis,
        }
    except Exception as exc:
        logger.error("Failed to analyze %s: %s", ticker_upper, exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/performance")
async def get_agent_performance(request: Request) -> dict:
    """Agent self-tracking — signal hit rate, returns, accuracy metrics."""
    # Pull from DB: historical signals vs actual outcomes
    try:
        from sqlalchemy import desc, func, select

        from backend.core.database import async_session
        from backend.models.signal import AgentBriefing, Signal

        async with async_session() as session:
            # Count signals by type
            signal_counts = await session.execute(
                select(
                    Signal.signal_type,
                    func.count(Signal.id).label("count"),
                ).group_by(Signal.signal_type)
            )
            counts_by_type = {
                row.signal_type: row.count for row in signal_counts.all()
            }

            # Count signals by conviction
            conviction_counts = await session.execute(
                select(
                    Signal.conviction,
                    func.count(Signal.id).label("count"),
                ).group_by(Signal.conviction)
            )
            counts_by_conviction = {
                row.conviction: row.count for row in conviction_counts.all()
            }

            # Average composite scores
            avg_score = await session.execute(
                select(func.avg(Signal.composite_score))
            )
            avg_composite = avg_score.scalar()

            # Total signals generated
            total_signals = await session.execute(
                select(func.count(Signal.id))
            )
            total = total_signals.scalar() or 0

            # Recent briefings count
            briefing_count = await session.execute(
                select(func.count(AgentBriefing.id))
            )
            total_briefings = briefing_count.scalar() or 0

        return {
            "total_signals_generated": total,
            "total_briefings": total_briefings,
            "signals_by_type": counts_by_type,
            "signals_by_conviction": counts_by_conviction,
            "avg_composite_score": round(float(avg_composite), 4) if avg_composite else None,
            "note": "Performance tracking improves with more historical data. Signal accuracy requires price outcome tracking.",
        }
    except Exception as exc:
        logger.error("Failed to get performance metrics: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
