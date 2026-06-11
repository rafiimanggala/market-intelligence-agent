"""
Research Agent — AI brain that orchestrates all 4 data services.

Calls WhaleTracker, InsiderScanner, FactorEngine, and PatternEngine,
feeds data to Claude (or Groq fallback, or rule-based fallback),
and produces ranked, actionable investment signals with reasoning.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.config import settings
from backend.core.database import async_session
from backend.models.signal import AgentBriefing, Signal
from backend.services.factor_engine import FactorEngine, Quintile
from backend.services.insider_scanner import InsiderScanner
from backend.services.pattern_engine import PatternEngine
from backend.services.whale_tracker import WhaleTracker

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Composite weights
# ---------------------------------------------------------------------------

WHALE_WEIGHT = 0.25
INSIDER_WEIGHT = 0.25
FACTOR_WEIGHT = 0.30
PATTERN_WEIGHT = 0.20

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class TickerSignal:
    """Scored signal for a single ticker."""

    ticker: str
    composite_score: float = 0.0
    whale_score: float = 0.0
    insider_score: float = 0.0
    factor_score: float = 0.0
    pattern_score: float = 0.0
    action: str = "HOLD"  # BUY / HOLD / SELL
    conviction: str = "LOW"  # HIGH / MEDIUM / LOW
    ai_reasoning: str = ""
    data_sources: dict = field(default_factory=dict)


@dataclass
class PerformanceRecord:
    """Past signal vs actual outcome."""

    ticker: str
    signal_date: str
    signal_type: str
    composite_score: float
    price_at_signal: Optional[float] = None
    price_now: Optional[float] = None
    return_pct: Optional[float] = None
    days_held: int = 0


# ---------------------------------------------------------------------------
# AI provider abstraction
# ---------------------------------------------------------------------------


class _AIProvider:
    """Unified interface to Claude / Groq / rule-based fallback."""

    def __init__(self) -> None:
        self._anthropic_client: Any = None
        self._groq_client: Any = None
        self._provider: str = "none"

    async def init(self) -> str:
        """Initialize best available AI provider. Returns provider name."""
        # Try Anthropic first
        if settings.ANTHROPIC_API_KEY:
            try:
                import anthropic

                self._anthropic_client = anthropic.AsyncAnthropic(
                    api_key=settings.ANTHROPIC_API_KEY,
                )
                self._provider = "anthropic"
                logger.info("AI provider: Anthropic Claude")
                return self._provider
            except ImportError:
                logger.warning("anthropic SDK not installed")
            except Exception as exc:
                logger.warning("Anthropic init failed: %s", exc)

        # Try Groq fallback
        if settings.GROQ_API_KEY:
            try:
                from groq import AsyncGroq

                self._groq_client = AsyncGroq(api_key=settings.GROQ_API_KEY)
                self._provider = "groq"
                logger.info("AI provider: Groq (fallback)")
                return self._provider
            except ImportError:
                logger.warning("groq SDK not installed")
            except Exception as exc:
                logger.warning("Groq init failed: %s", exc)

        self._provider = "rule_based"
        logger.warning("No AI provider available — using rule-based scoring only")
        return self._provider

    async def analyze(self, system_prompt: str, user_prompt: str) -> str:
        """Send prompt and return response text."""
        if self._provider == "anthropic" and self._anthropic_client:
            return await self._call_anthropic(system_prompt, user_prompt)
        if self._provider == "groq" and self._groq_client:
            return await self._call_groq(system_prompt, user_prompt)
        return ""

    async def _call_anthropic(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = await self._anthropic_client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=4096,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text
        except Exception as exc:
            logger.error("Anthropic API call failed: %s", exc)
            return ""

    async def _call_groq(self, system_prompt: str, user_prompt: str) -> str:
        MAX_PROMPT_CHARS = 24_000
        if len(user_prompt) > MAX_PROMPT_CHARS:
            user_prompt = user_prompt[:MAX_PROMPT_CHARS] + "\n\n[DATA TRUNCATED — analyze what's provided above]"
            logger.warning("Groq prompt truncated from %d to %d chars", len(user_prompt), MAX_PROMPT_CHARS)
        try:
            response = await self._groq_client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=4096,
                temperature=0.3,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            logger.error("Groq API call failed: %s", exc)
            return ""

    @property
    def available(self) -> bool:
        return self._provider in ("anthropic", "groq")

    @property
    def provider_name(self) -> str:
        return self._provider


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a senior equity research analyst AI for a Market Intelligence Agent.
Your job is to analyze data from 4 quantitative sources and produce actionable investment signals.

You MUST respond with valid JSON only — no markdown, no commentary outside the JSON.

Data sources:
1. Whale Tracker — institutional 13F filings from top hedge funds
2. Insider Scanner — SEC Form 4 insider buying clusters
3. Factor Engine — Value, Momentum, Quality factor scoring
4. Pattern Engine — Technical pattern backtesting (5 proven patterns)

Your analysis framework:
- Identify the STRONGEST convergent signals (multiple sources agreeing)
- Explain WHY a signal is strong (not just what the data shows)
- Assess RISK for each pick (what could go wrong)
- Assign conviction: HIGH (>= 0.8 composite), MEDIUM (0.6-0.8), LOW (< 0.6)
- Be contrarian when data supports it — don't just follow the crowd
- Flag any red flags or conflicting signals"""

DAILY_SCAN_PROMPT = """Analyze the following data from all 4 sources and produce a ranked list of investment signals.

## Whale Tracker Data
{whale_data}

## Insider Scanner Data
{insider_data}

## Factor Engine Data
{factor_data}

## Pattern Engine Data
{pattern_data}

Respond with this exact JSON structure:
{{
  "top_signals": [
    {{
      "ticker": "AAPL",
      "action": "BUY",
      "conviction": "HIGH",
      "reasoning": "3 mega funds added positions, insider cluster buying ($2.1M), top quintile on value+quality factors, 4/5 patterns bullish",
      "risk": "Tech sector rotation risk, elevated P/E vs historical",
      "catalyst": "Upcoming earnings + new product cycle"
    }}
  ],
  "risk_alerts": [
    {{
      "ticker": "TSLA",
      "alert": "Multiple funds reducing positions while insiders selling",
      "severity": "HIGH"
    }}
  ],
  "market_observations": "Brief summary of overall market signals from the data"
}}"""

TICKER_DEEP_DIVE_PROMPT = """Deep dive analysis for {ticker}.

## Whale Tracker Data
{whale_data}

## Insider Scanner Data
{insider_data}

## Factor Engine Data
{factor_data}

## Pattern Engine Data
{pattern_data}

Respond with this exact JSON structure:
{{
  "ticker": "{ticker}",
  "overall_assessment": "BULLISH/BEARISH/NEUTRAL with explanation",
  "composite_conviction": "HIGH/MEDIUM/LOW",
  "whale_analysis": "What are the smart money moves telling us?",
  "insider_analysis": "What do insider transactions signal?",
  "factor_analysis": "How does it score on value, momentum, quality?",
  "pattern_analysis": "Which technical patterns are working?",
  "key_risks": ["risk1", "risk2"],
  "catalysts": ["catalyst1", "catalyst2"],
  "recommendation": "Clear action recommendation with timeframe"
}}"""

MORNING_BRIEF_PROMPT = """Generate a concise morning briefing from the following data.

## Whale Tracker Data
{whale_data}

## Insider Scanner Data
{insider_data}

## Factor Engine Data
{factor_data}

## Pattern Engine Data
{pattern_data}

Respond with this exact JSON structure:
{{
  "headline": "One-line market summary",
  "top_3_signals": [
    {{
      "ticker": "AAPL",
      "signal": "BUY",
      "one_liner": "Why in one sentence"
    }}
  ],
  "risk_watch": ["Key risk to monitor today"],
  "sector_rotation": "Any notable sector shifts from whale data",
  "action_items": ["Specific things to do today"]
}}"""

WEEKLY_REPORT_PROMPT = """Generate a weekly intelligence report from the following data.

## Whale Tracker Data
{whale_data}

## Insider Scanner Data
{insider_data}

## Factor Engine Data
{factor_data}

## Pattern Engine Data
{pattern_data}

## Past Performance (if available)
{performance_data}

Respond with this exact JSON structure:
{{
  "week_summary": "Overall market intelligence summary",
  "new_whale_positions": ["Notable new institutional positions"],
  "insider_clusters": ["Notable insider buying clusters"],
  "factor_shifts": ["Notable factor score changes"],
  "pattern_triggers": ["Patterns that triggered this week"],
  "top_picks_update": [
    {{
      "ticker": "AAPL",
      "status": "NEW/MAINTAINED/UPGRADED/DOWNGRADED/REMOVED",
      "notes": "Why"
    }}
  ],
  "performance_review": "How past recommendations performed",
  "next_week_focus": ["What to watch next week"]
}}"""


# ---------------------------------------------------------------------------
# Score computation helpers
# ---------------------------------------------------------------------------


def _compute_whale_score(whale_summary: dict, ticker: str) -> float:
    """Score 0-1 based on fund ownership and conviction signals."""
    score = 0.0

    # Check consensus picks
    for pick in whale_summary.get("consensus_picks", []):
        if pick.get("ticker", "").upper() == ticker.upper():
            fund_count = pick.get("fund_count", 0)
            score += min(fund_count / 10.0, 0.5)  # max 0.5 from consensus
            break

    # Check high conviction signals
    for signal in whale_summary.get("high_conviction_signals", []):
        if signal.get("ticker", "").upper() == ticker.upper():
            score += 0.3
            break

    # Check new positions
    for pos in whale_summary.get("new_positions", []):
        if pos.get("ticker", "").upper() == ticker.upper():
            score += 0.2
            break

    # Penalize if in notable exits
    for exit_pos in whale_summary.get("notable_exits", []):
        if exit_pos.get("ticker", "").upper() == ticker.upper():
            score -= 0.3
            break

    return max(0.0, min(1.0, score))


def _compute_insider_score(insider_summary: dict, ticker: str) -> float:
    """Score 0-1 based on insider cluster buying."""
    for cluster in insider_summary.get("cluster_signals", []):
        if cluster.get("ticker", "").upper() == ticker.upper():
            return min(cluster.get("signal_score", 0.0), 1.0)

    # Check if any individual large purchase
    for purchase in insider_summary.get("top_purchases", []):
        if purchase.get("ticker", "").upper() == ticker.upper():
            return 0.3  # single purchase, weaker signal
    return 0.0


def _compute_factor_score(factor_summary: dict, ticker: str) -> float:
    """Score 0-1 based on factor quintile (quintile / 5)."""
    for score_entry in factor_summary.get("all_scores", []):
        if score_entry.get("ticker", "").upper() == ticker.upper():
            quintile = score_entry.get("quintile")
            if quintile is not None:
                return quintile / 5.0
            # Fallback to z-score normalization
            z = score_entry.get("final_z")
            if z is not None:
                # Map z-score (-3, 3) to (0, 1)
                return max(0.0, min(1.0, (z + 3.0) / 6.0))
    return 0.5  # neutral if no data


def _compute_pattern_score(pattern_summary: dict, ticker: str) -> float:
    """Score 0-1 based on how many patterns are bullish."""
    ticker_results = pattern_summary.get("by_ticker", {}).get(ticker.upper(), [])
    if not ticker_results:
        return 0.5  # neutral

    bullish = 0
    total = 0
    for result in ticker_results:
        if result.get("errors"):
            continue
        total += 1
        excess = result.get("excess_return_pct")
        sharpe = result.get("sharpe_ratio")
        if excess is not None and excess > 0 and sharpe is not None and sharpe > 0:
            bullish += 1

    return bullish / total if total > 0 else 0.5


def _compute_composite(
    whale: float,
    insider: float,
    factor: float,
    pattern: float,
) -> float:
    """Weighted composite score."""
    return (
        whale * WHALE_WEIGHT
        + insider * INSIDER_WEIGHT
        + factor * FACTOR_WEIGHT
        + pattern * PATTERN_WEIGHT
    )


def _score_to_action(composite: float) -> str:
    if composite >= 0.6:
        return "BUY"
    if composite >= 0.4:
        return "HOLD"
    return "SELL"


def _score_to_conviction(composite: float) -> str:
    if composite >= 0.8:
        return "HIGH"
    if composite >= 0.6:
        return "MEDIUM"
    return "LOW"


def _parse_ai_json(text: str) -> dict:
    """Extract JSON from AI response, handling markdown code fences."""
    if not text:
        return {}
    cleaned = text.strip()
    # Strip markdown code fences
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        # Remove first and last lines if they are fences
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("Failed to parse AI response as JSON")
        return {}


# ---------------------------------------------------------------------------
# Main Research Agent
# ---------------------------------------------------------------------------


class ResearchAgent:
    """AI brain that orchestrates all 4 data services and produces signals."""

    def __init__(
        self,
        whale_tracker: Optional[WhaleTracker] = None,
        insider_scanner: Optional[InsiderScanner] = None,
        factor_engine: Optional[FactorEngine] = None,
        pattern_engine: Optional[PatternEngine] = None,
    ) -> None:
        self._whale = whale_tracker or WhaleTracker()
        self._insider = insider_scanner or InsiderScanner()
        self._factor = factor_engine or FactorEngine()
        self._pattern = pattern_engine or PatternEngine()
        self._ai = _AIProvider()
        self._initialized = False

    async def initialize(self) -> None:
        """Initialize AI provider. Call once at startup."""
        if self._initialized:
            return
        await self._ai.init()
        self._initialized = True

    # ------------------------------------------------------------------
    # Data gathering
    # ------------------------------------------------------------------

    async def _gather_all_data(
        self,
        tickers: Optional[list[str]] = None,
    ) -> tuple[dict, dict, dict, dict]:
        """Fetch data from all 4 services concurrently."""
        target_tickers = tickers or settings.UNIVERSE_TICKERS

        async def _whale_data() -> dict:
            try:
                return await self._whale.get_summary()
            except Exception as exc:
                logger.error("Whale tracker failed: %s", exc)
                return {"error": str(exc)}

        async def _insider_data() -> dict:
            try:
                return await self._insider.get_summary()
            except Exception as exc:
                logger.error("Insider scanner failed: %s", exc)
                return {"error": str(exc)}

        async def _factor_data() -> dict:
            try:
                ranking = await self._factor.score_universe(target_tickers)
                return await self._factor.summarize(ranking)
            except Exception as exc:
                logger.error("Factor engine failed: %s", exc)
                return {"error": str(exc)}

        async def _pattern_data() -> dict:
            try:
                report = await self._pattern.run_universe(target_tickers)
                return await self._pattern.summarize(report)
            except Exception as exc:
                logger.error("Pattern engine failed: %s", exc)
                return {"error": str(exc)}

        whale, insider, factor, pattern = await asyncio.gather(
            _whale_data(),
            _insider_data(),
            _factor_data(),
            _pattern_data(),
        )
        return whale, insider, factor, pattern

    async def _gather_ticker_data(
        self, ticker: str
    ) -> tuple[dict, dict, dict, dict]:
        """Fetch data from all 4 services for a single ticker."""
        ticker = ticker.upper().strip()

        async def _whale_data() -> dict:
            try:
                summary = await self._whale.get_summary()
                # Filter to relevant ticker
                relevant = {
                    "consensus_picks": [
                        p
                        for p in summary.get("consensus_picks", [])
                        if p.get("ticker", "").upper() == ticker
                    ],
                    "high_conviction_signals": [
                        s
                        for s in summary.get("high_conviction_signals", [])
                        if s.get("ticker", "").upper() == ticker
                    ],
                    "new_positions": [
                        p
                        for p in summary.get("new_positions", [])
                        if p.get("ticker", "").upper() == ticker
                    ],
                    "notable_exits": [
                        e
                        for e in summary.get("notable_exits", [])
                        if e.get("ticker", "").upper() == ticker
                    ],
                    "tracked_funds": summary.get("tracked_funds", []),
                }
                return relevant
            except Exception as exc:
                logger.error("Whale tracker failed for %s: %s", ticker, exc)
                return {"error": str(exc)}

        async def _insider_data() -> dict:
            try:
                purchases = await self._insider.get_purchases_for_ticker(ticker)
                clusters = await self._insider.detect_clusters()
                ticker_clusters = [
                    {
                        "ticker": c.ticker,
                        "signal_score": c.signal_score,
                        "signal_strength": c.signal_strength.value,
                        "insider_count": len(c.insiders),
                        "insiders": c.insiders,
                        "total_buy_value": c.total_buy_value,
                    }
                    for c in clusters
                    if c.ticker.upper() == ticker
                ]
                return {
                    "purchases": purchases,
                    "cluster_signals": ticker_clusters,
                }
            except Exception as exc:
                logger.error("Insider scanner failed for %s: %s", ticker, exc)
                return {"error": str(exc)}

        async def _factor_data() -> dict:
            try:
                score = await self._factor.score_single(ticker)
                return {
                    "ticker": score.ticker,
                    "value_z": score.value.z_score,
                    "momentum_z": score.momentum.z_score,
                    "quality_z": score.quality.z_score,
                    "final_z": score.final_z,
                    "quintile": score.quintile.value if score.quintile else None,
                    "value_details": [
                        {
                            "name": d.name,
                            "raw": d.raw_value,
                            "z": d.z_score,
                        }
                        for d in score.value.details
                    ],
                    "momentum_details": [
                        {
                            "name": d.name,
                            "raw": d.raw_value,
                            "z": d.z_score,
                        }
                        for d in score.momentum.details
                    ],
                    "quality_details": [
                        {
                            "name": d.name,
                            "raw": d.raw_value,
                            "z": d.z_score,
                        }
                        for d in score.quality.details
                    ],
                    "errors": score.errors,
                }
            except Exception as exc:
                logger.error("Factor engine failed for %s: %s", ticker, exc)
                return {"error": str(exc)}

        async def _pattern_data() -> dict:
            try:
                report = await self._pattern.run_all_patterns(ticker)
                return await self._pattern.summarize(report)
            except Exception as exc:
                logger.error("Pattern engine failed for %s: %s", ticker, exc)
                return {"error": str(exc)}

        whale, insider, factor, pattern = await asyncio.gather(
            _whale_data(),
            _insider_data(),
            _factor_data(),
            _pattern_data(),
        )
        return whale, insider, factor, pattern

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def _score_ticker(
        self,
        ticker: str,
        whale_data: dict,
        insider_data: dict,
        factor_data: dict,
        pattern_data: dict,
    ) -> TickerSignal:
        """Compute composite score for a ticker from all data sources."""
        ws = _compute_whale_score(whale_data, ticker)
        ins = _compute_insider_score(insider_data, ticker)
        fs = _compute_factor_score(factor_data, ticker)
        ps = _compute_pattern_score(pattern_data, ticker)
        composite = _compute_composite(ws, ins, fs, ps)

        return TickerSignal(
            ticker=ticker.upper(),
            composite_score=round(composite, 4),
            whale_score=round(ws, 4),
            insider_score=round(ins, 4),
            factor_score=round(fs, 4),
            pattern_score=round(ps, 4),
            action=_score_to_action(composite),
            conviction=_score_to_conviction(composite),
        )

    def _score_all_tickers(
        self,
        tickers: list[str],
        whale_data: dict,
        insider_data: dict,
        factor_data: dict,
        pattern_data: dict,
    ) -> list[TickerSignal]:
        """Score all tickers and return sorted list."""
        signals = [
            self._score_ticker(t, whale_data, insider_data, factor_data, pattern_data)
            for t in tickers
        ]
        signals.sort(key=lambda s: s.composite_score, reverse=True)
        return signals

    # ------------------------------------------------------------------
    # AI enrichment
    # ------------------------------------------------------------------

    async def _enrich_with_ai(
        self,
        prompt_template: str,
        whale_data: dict,
        insider_data: dict,
        factor_data: dict,
        pattern_data: dict,
        extra_kwargs: Optional[dict] = None,
    ) -> dict:
        """Send data to AI and parse structured response."""
        if not self._ai.available:
            return {}

        def _compact_json(data: dict, max_chars: int = 5000) -> str:
            raw = json.dumps(data, default=str, separators=(",", ":"))
            if len(raw) <= max_chars:
                return raw
            return raw[:max_chars] + "..."

        kwargs = {
            "whale_data": _compact_json(whale_data),
            "insider_data": _compact_json(insider_data),
            "factor_data": _compact_json(factor_data),
            "pattern_data": _compact_json(pattern_data),
        }
        if extra_kwargs:
            kwargs.update(extra_kwargs)

        user_prompt = prompt_template.format(**kwargs)
        raw_response = await self._ai.analyze(SYSTEM_PROMPT, user_prompt)
        return _parse_ai_json(raw_response)

    # ------------------------------------------------------------------
    # DB persistence
    # ------------------------------------------------------------------

    async def _save_signals(self, signals: list[TickerSignal]) -> None:
        """Persist signals to database."""
        try:
            async with async_session() as session:
                for sig in signals:
                    db_signal = Signal(
                        ticker=sig.ticker,
                        signal_type=sig.action,
                        composite_score=sig.composite_score,
                        whale_score=sig.whale_score,
                        insider_score=sig.insider_score,
                        factor_score=sig.factor_score,
                        pattern_score=sig.pattern_score,
                        ai_reasoning=sig.ai_reasoning or None,
                        conviction=sig.conviction,
                    )
                    session.add(db_signal)
                await session.commit()
                logger.info("Saved %d signals to database", len(signals))
        except Exception as exc:
            logger.error("Failed to save signals: %s", exc)

    async def _save_briefing(
        self,
        briefing_type: str,
        content: str,
        top_picks: Optional[dict] = None,
        risk_alerts: Optional[dict] = None,
    ) -> None:
        """Persist briefing to database."""
        try:
            async with async_session() as session:
                briefing = AgentBriefing(
                    briefing_type=briefing_type,
                    content=content,
                    top_picks=top_picks,
                    risk_alerts=risk_alerts,
                )
                session.add(briefing)
                await session.commit()
                logger.info("Saved %s briefing to database", briefing_type)
        except Exception as exc:
            logger.error("Failed to save briefing: %s", exc)

    async def _load_past_signals(
        self,
        days_back: int = 30,
    ) -> list[dict]:
        """Load past signals for performance tracking."""
        try:
            async with async_session() as session:
                cutoff = datetime.now(timezone.utc).replace(
                    hour=0, minute=0, second=0, microsecond=0
                )
                from datetime import timedelta

                cutoff = cutoff - timedelta(days=days_back)

                stmt = (
                    select(Signal)
                    .where(Signal.created_at >= cutoff)
                    .order_by(Signal.created_at.desc())
                )
                result = await session.execute(stmt)
                rows = result.scalars().all()
                return [
                    {
                        "ticker": r.ticker,
                        "signal_type": r.signal_type,
                        "composite_score": r.composite_score,
                        "conviction": r.conviction,
                        "created_at": r.created_at.isoformat(),
                    }
                    for r in rows
                ]
        except Exception as exc:
            logger.error("Failed to load past signals: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Public API: run_daily_scan
    # ------------------------------------------------------------------

    async def run_daily_scan(
        self,
        tickers: Optional[list[str]] = None,
    ) -> dict:
        """
        Full pipeline: all 4 data sources → scoring → AI analysis → ranked signals.

        Returns dict with:
        - signals: ranked list of TickerSignal dicts
        - ai_analysis: structured AI insights (if available)
        - meta: timestamps, provider info
        """
        await self.initialize()
        start_time = time.monotonic()
        target_tickers = tickers or settings.UNIVERSE_TICKERS

        logger.info("Running daily scan for %d tickers", len(target_tickers))

        # Gather data from all services
        whale_data, insider_data, factor_data, pattern_data = (
            await self._gather_all_data(target_tickers)
        )

        # Score all tickers
        signals = self._score_all_tickers(
            target_tickers, whale_data, insider_data, factor_data, pattern_data
        )

        # AI enrichment
        ai_analysis = await self._enrich_with_ai(
            DAILY_SCAN_PROMPT,
            whale_data,
            insider_data,
            factor_data,
            pattern_data,
        )

        # Merge AI reasoning into signals
        ai_signals = ai_analysis.get("top_signals", [])
        ai_by_ticker = {s["ticker"].upper(): s for s in ai_signals if "ticker" in s}
        for sig in signals:
            ai_info = ai_by_ticker.get(sig.ticker)
            if ai_info:
                sig.ai_reasoning = ai_info.get("reasoning", "")

        # Save to DB
        await self._save_signals(signals)

        elapsed = time.monotonic() - start_time
        logger.info(
            "Daily scan complete: %d signals in %.1fs (AI: %s)",
            len(signals),
            elapsed,
            self._ai.provider_name,
        )

        return {
            "signals": [
                {
                    "ticker": s.ticker,
                    "composite_score": s.composite_score,
                    "whale_score": s.whale_score,
                    "insider_score": s.insider_score,
                    "factor_score": s.factor_score,
                    "pattern_score": s.pattern_score,
                    "action": s.action,
                    "conviction": s.conviction,
                    "ai_reasoning": s.ai_reasoning,
                }
                for s in signals
            ],
            "ai_analysis": ai_analysis,
            "meta": {
                "tickers_scanned": len(target_tickers),
                "signals_generated": len(signals),
                "buy_signals": sum(1 for s in signals if s.action == "BUY"),
                "high_conviction": sum(
                    1 for s in signals if s.conviction == "HIGH"
                ),
                "ai_provider": self._ai.provider_name,
                "elapsed_seconds": round(elapsed, 1),
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

    # ------------------------------------------------------------------
    # Public API: analyze_ticker
    # ------------------------------------------------------------------

    async def analyze_ticker(self, ticker: str) -> dict:
        """
        Deep dive into a single stock: all 4 sources + AI reasoning.

        Returns dict with scores, AI analysis, raw data snippets.
        """
        await self.initialize()
        ticker = ticker.upper().strip()

        logger.info("Deep dive analysis for %s", ticker)

        whale_data, insider_data, factor_data, pattern_data = (
            await self._gather_ticker_data(ticker)
        )

        # Score
        signal = self._score_ticker(
            ticker, whale_data, insider_data, factor_data, pattern_data
        )

        # AI deep dive
        ai_analysis = await self._enrich_with_ai(
            TICKER_DEEP_DIVE_PROMPT,
            whale_data,
            insider_data,
            factor_data,
            pattern_data,
            extra_kwargs={"ticker": ticker},
        )

        if ai_analysis:
            signal.ai_reasoning = ai_analysis.get("recommendation", "")

        return {
            "ticker": ticker,
            "scores": {
                "composite": signal.composite_score,
                "whale": signal.whale_score,
                "insider": signal.insider_score,
                "factor": signal.factor_score,
                "pattern": signal.pattern_score,
            },
            "action": signal.action,
            "conviction": signal.conviction,
            "ai_analysis": ai_analysis,
            "raw_data": {
                "whale": whale_data,
                "insider": insider_data,
                "factor": factor_data,
                "pattern": pattern_data,
            },
            "meta": {
                "ai_provider": self._ai.provider_name,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

    # ------------------------------------------------------------------
    # Public API: generate_morning_brief
    # ------------------------------------------------------------------

    async def generate_morning_brief(self) -> dict:
        """
        Daily morning briefing: overnight changes, top signals, risk alerts.
        """
        await self.initialize()

        logger.info("Generating morning briefing")

        whale_data, insider_data, factor_data, pattern_data = (
            await self._gather_all_data()
        )

        # Score top tickers
        signals = self._score_all_tickers(
            settings.UNIVERSE_TICKERS,
            whale_data,
            insider_data,
            factor_data,
            pattern_data,
        )
        top_signals = [s for s in signals if s.action == "BUY"][:10]

        # AI briefing
        ai_brief = await self._enrich_with_ai(
            MORNING_BRIEF_PROMPT,
            whale_data,
            insider_data,
            factor_data,
            pattern_data,
        )

        # Compose result
        result = {
            "headline": ai_brief.get("headline", "Market Intelligence Morning Brief"),
            "top_signals": [
                {
                    "ticker": s.ticker,
                    "composite_score": s.composite_score,
                    "action": s.action,
                    "conviction": s.conviction,
                    "one_liner": ai_brief.get("top_3_signals", [{}])[i].get(
                        "one_liner", ""
                    )
                    if i < len(ai_brief.get("top_3_signals", []))
                    else "",
                }
                for i, s in enumerate(top_signals[:5])
            ],
            "risk_watch": ai_brief.get("risk_watch", []),
            "sector_rotation": ai_brief.get("sector_rotation", ""),
            "action_items": ai_brief.get("action_items", []),
            "stats": {
                "total_buy": sum(1 for s in signals if s.action == "BUY"),
                "total_hold": sum(1 for s in signals if s.action == "HOLD"),
                "total_sell": sum(1 for s in signals if s.action == "SELL"),
                "high_conviction_count": sum(
                    1 for s in signals if s.conviction == "HIGH"
                ),
            },
            "meta": {
                "ai_provider": self._ai.provider_name,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

        # Save briefing
        await self._save_briefing(
            "DAILY",
            json.dumps(result, default=str),
            top_picks={"signals": result["top_signals"]},
            risk_alerts={"alerts": result["risk_watch"]},
        )

        return result

    # ------------------------------------------------------------------
    # Public API: generate_weekly_report
    # ------------------------------------------------------------------

    async def generate_weekly_report(self) -> dict:
        """
        Weekly summary: new whale positions, insider clusters,
        factor shifts, pattern triggers, performance review.
        """
        await self.initialize()

        logger.info("Generating weekly report")

        whale_data, insider_data, factor_data, pattern_data = (
            await self._gather_all_data()
        )

        # Load past signals for performance review
        past_signals = await self._load_past_signals(days_back=7)

        # AI weekly report
        ai_report = await self._enrich_with_ai(
            WEEKLY_REPORT_PROMPT,
            whale_data,
            insider_data,
            factor_data,
            pattern_data,
            extra_kwargs={
                "performance_data": json.dumps(past_signals, default=str),
            },
        )

        # Current signals for comparison
        signals = self._score_all_tickers(
            settings.UNIVERSE_TICKERS,
            whale_data,
            insider_data,
            factor_data,
            pattern_data,
        )

        result = {
            "week_summary": ai_report.get("week_summary", ""),
            "new_whale_positions": ai_report.get("new_whale_positions", []),
            "insider_clusters": ai_report.get("insider_clusters", []),
            "factor_shifts": ai_report.get("factor_shifts", []),
            "pattern_triggers": ai_report.get("pattern_triggers", []),
            "top_picks_update": ai_report.get("top_picks_update", []),
            "performance_review": ai_report.get("performance_review", ""),
            "next_week_focus": ai_report.get("next_week_focus", []),
            "current_top_10": [
                {
                    "ticker": s.ticker,
                    "composite_score": s.composite_score,
                    "action": s.action,
                    "conviction": s.conviction,
                }
                for s in signals[:10]
            ],
            "past_signals_count": len(past_signals),
            "meta": {
                "ai_provider": self._ai.provider_name,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

        # Save briefing
        await self._save_briefing(
            "WEEKLY",
            json.dumps(result, default=str),
            top_picks={"top_10": result["current_top_10"]},
        )

        return result

    # ------------------------------------------------------------------
    # Public API: get_top_picks
    # ------------------------------------------------------------------

    async def get_top_picks(self, n: int = 10) -> dict:
        """
        Ranked list of top N picks with composite scores and AI reasoning.
        """
        await self.initialize()

        whale_data, insider_data, factor_data, pattern_data = (
            await self._gather_all_data()
        )

        signals = self._score_all_tickers(
            settings.UNIVERSE_TICKERS,
            whale_data,
            insider_data,
            factor_data,
            pattern_data,
        )
        top = signals[:n]

        # AI reasoning for top picks
        if self._ai.available and top:
            for sig in top:
                ticker_whale, ticker_insider, ticker_factor, ticker_pattern = (
                    await self._gather_ticker_data(sig.ticker)
                )
                ai_result = await self._enrich_with_ai(
                    TICKER_DEEP_DIVE_PROMPT,
                    ticker_whale,
                    ticker_insider,
                    ticker_factor,
                    ticker_pattern,
                    extra_kwargs={"ticker": sig.ticker},
                )
                sig.ai_reasoning = ai_result.get("recommendation", "")

        return {
            "top_picks": [
                {
                    "rank": i + 1,
                    "ticker": s.ticker,
                    "composite_score": s.composite_score,
                    "whale_score": s.whale_score,
                    "insider_score": s.insider_score,
                    "factor_score": s.factor_score,
                    "pattern_score": s.pattern_score,
                    "action": s.action,
                    "conviction": s.conviction,
                    "ai_reasoning": s.ai_reasoning,
                }
                for i, s in enumerate(top)
            ],
            "meta": {
                "universe_size": len(settings.UNIVERSE_TICKERS),
                "ai_provider": self._ai.provider_name,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

    # ------------------------------------------------------------------
    # Public API: track_performance
    # ------------------------------------------------------------------

    async def track_performance(self, days_back: int = 30) -> dict:
        """
        Compare past recommendations vs actual returns.

        Loads past signals from DB, fetches current prices,
        computes hit rate and average return.
        """
        import yfinance as yf

        past_signals = await self._load_past_signals(days_back=days_back)
        if not past_signals:
            return {
                "message": "No past signals found",
                "days_back": days_back,
            }

        # Deduplicate: keep latest signal per ticker
        latest_by_ticker: dict[str, dict] = {}
        for sig in past_signals:
            tkr = sig["ticker"]
            if tkr not in latest_by_ticker:
                latest_by_ticker[tkr] = sig

        # Fetch current prices
        records: list[dict] = []
        tickers_to_check = list(latest_by_ticker.keys())

        for ticker in tickers_to_check:
            sig = latest_by_ticker[ticker]
            try:
                yf_ticker = yf.Ticker(ticker)
                hist = yf_ticker.history(period="1d")
                if hist.empty:
                    continue
                current_price = float(hist["Close"].iloc[-1])

                # Get price at signal time
                signal_date = sig["created_at"][:10]
                signal_hist = yf_ticker.history(
                    start=signal_date,
                    end=signal_date,
                )
                if signal_hist.empty:
                    # Use earliest available
                    signal_hist = yf_ticker.history(period=f"{days_back}d")
                    if signal_hist.empty:
                        continue
                    price_at_signal = float(signal_hist["Close"].iloc[0])
                else:
                    price_at_signal = float(signal_hist["Close"].iloc[0])

                return_pct = (
                    ((current_price - price_at_signal) / price_at_signal) * 100
                    if price_at_signal > 0
                    else 0.0
                )

                records.append(
                    {
                        "ticker": ticker,
                        "signal_type": sig["signal_type"],
                        "composite_score": sig["composite_score"],
                        "conviction": sig["conviction"],
                        "signal_date": signal_date,
                        "price_at_signal": round(price_at_signal, 2),
                        "current_price": round(current_price, 2),
                        "return_pct": round(return_pct, 2),
                    }
                )
            except Exception as exc:
                logger.debug("Failed to get price for %s: %s", ticker, exc)
                continue

        if not records:
            return {
                "message": "Could not fetch prices for past signals",
                "days_back": days_back,
                "signals_found": len(past_signals),
            }

        # Compute stats
        buy_records = [r for r in records if r["signal_type"] == "BUY"]
        buy_returns = [r["return_pct"] for r in buy_records]

        hits = sum(1 for r in buy_returns if r > 0)
        hit_rate = (hits / len(buy_returns) * 100) if buy_returns else 0.0
        avg_return = sum(buy_returns) / len(buy_returns) if buy_returns else 0.0

        best = max(records, key=lambda r: r["return_pct"]) if records else None
        worst = min(records, key=lambda r: r["return_pct"]) if records else None

        return {
            "performance": {
                "total_signals_tracked": len(records),
                "buy_signals": len(buy_records),
                "hit_rate_pct": round(hit_rate, 1),
                "avg_return_pct": round(avg_return, 2),
                "best_call": best,
                "worst_call": worst,
            },
            "details": sorted(
                records, key=lambda r: r["return_pct"], reverse=True
            ),
            "meta": {
                "days_back": days_back,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }
