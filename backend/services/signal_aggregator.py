"""
Signal Aggregator — Combines all signals into a final ranked watchlist.

Takes outputs from WhaleTracker, InsiderScanner, FactorEngine, and
PatternEngine, produces a unified ranked list with composite scores,
conviction levels, and actionable recommendations.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.core.database import async_session
from backend.models.signal import Signal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Composite weights (match research_agent.py)
# ---------------------------------------------------------------------------

WHALE_WEIGHT = 0.25
INSIDER_WEIGHT = 0.25
FACTOR_WEIGHT = 0.30
PATTERN_WEIGHT = 0.20

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

HIGH_CONVICTION_THRESHOLD = 0.8
MEDIUM_CONVICTION_THRESHOLD = 0.6
HOLD_THRESHOLD = 0.4


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class AggregatedSignal:
    """Single aggregated signal with all component scores."""

    ticker: str
    composite_score: float = 0.0
    whale_score: float = 0.0
    insider_score: float = 0.0
    factor_score: float = 0.0
    pattern_score: float = 0.0
    action: str = "HOLD"  # BUY / HOLD / SELL
    conviction: str = "LOW"  # HIGH / MEDIUM / LOW
    reasoning: str = ""
    sources_contributing: list[str] = field(default_factory=list)
    is_new: bool = False
    is_changed: bool = False
    previous_action: Optional[str] = None


@dataclass
class SignalChange:
    """Tracks signal changes between runs."""

    ticker: str
    change_type: str  # NEW / UPGRADED / DOWNGRADED / REMOVED / UNCHANGED
    current_score: float = 0.0
    previous_score: float = 0.0
    current_action: str = ""
    previous_action: str = ""
    score_delta: float = 0.0


# ---------------------------------------------------------------------------
# Score computation helpers
# ---------------------------------------------------------------------------


def _compute_whale_score(whale_data: dict, ticker: str) -> float:
    """Score 0-1 based on fund ownership and conviction signals."""
    ticker_upper = ticker.upper()
    score = 0.0

    for pick in whale_data.get("consensus_picks", []):
        if pick.get("ticker", "").upper() == ticker_upper:
            fund_count = pick.get("fund_count", 0)
            score += min(fund_count / 10.0, 0.5)
            break

    for signal in whale_data.get("high_conviction_signals", []):
        if signal.get("ticker", "").upper() == ticker_upper:
            score += 0.3
            break

    for pos in whale_data.get("new_positions", []):
        if pos.get("ticker", "").upper() == ticker_upper:
            score += 0.2
            break

    for exit_pos in whale_data.get("notable_exits", []):
        if exit_pos.get("ticker", "").upper() == ticker_upper:
            score -= 0.3
            break

    return max(0.0, min(1.0, score))


def _compute_insider_score(insider_data: dict, ticker: str) -> float:
    """Score 0-1 based on insider cluster buying."""
    ticker_upper = ticker.upper()

    for cluster in insider_data.get("cluster_signals", []):
        if cluster.get("ticker", "").upper() == ticker_upper:
            return min(cluster.get("signal_score", 0.0), 1.0)

    for purchase in insider_data.get("top_purchases", []):
        if purchase.get("ticker", "").upper() == ticker_upper:
            return 0.3
    return 0.0


def _compute_factor_score(factor_data: dict, ticker: str) -> float:
    """Score 0-1 based on factor quintile."""
    ticker_upper = ticker.upper()

    for entry in factor_data.get("all_scores", []):
        if entry.get("ticker", "").upper() == ticker_upper:
            quintile = entry.get("quintile")
            if quintile is not None:
                return quintile / 5.0
            z = entry.get("final_z")
            if z is not None:
                return max(0.0, min(1.0, (z + 3.0) / 6.0))
    return 0.5


def _compute_pattern_score(pattern_data: dict, ticker: str) -> float:
    """Score 0-1 based on bullish pattern ratio."""
    ticker_upper = ticker.upper()
    ticker_results = pattern_data.get("by_ticker", {}).get(ticker_upper, [])
    if not ticker_results:
        return 0.5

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
    return (
        whale * WHALE_WEIGHT
        + insider * INSIDER_WEIGHT
        + factor * FACTOR_WEIGHT
        + pattern * PATTERN_WEIGHT
    )


def _classify_action(composite: float) -> str:
    if composite >= MEDIUM_CONVICTION_THRESHOLD:
        return "BUY"
    if composite >= HOLD_THRESHOLD:
        return "HOLD"
    return "SELL"


def _classify_conviction(composite: float) -> str:
    if composite >= HIGH_CONVICTION_THRESHOLD:
        return "HIGH"
    if composite >= MEDIUM_CONVICTION_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def _identify_contributing_sources(
    whale: float,
    insider: float,
    factor: float,
    pattern: float,
    threshold: float = 0.3,
) -> list[str]:
    """Identify which data sources contribute significantly to the signal."""
    sources: list[str] = []
    if whale >= threshold:
        sources.append("whale_tracker")
    if insider >= threshold:
        sources.append("insider_scanner")
    if factor >= 0.6:
        sources.append("factor_engine")
    if pattern >= 0.6:
        sources.append("pattern_engine")
    return sources


def _build_reasoning(
    ticker: str,
    whale: float,
    insider: float,
    factor: float,
    pattern: float,
    sources: list[str],
) -> str:
    """Build a concise reasoning string from scores."""
    parts: list[str] = []

    if whale >= 0.5:
        parts.append(f"strong institutional conviction ({whale:.0%})")
    elif whale >= 0.3:
        parts.append(f"moderate fund interest ({whale:.0%})")

    if insider >= 0.7:
        parts.append(f"cluster insider buying ({insider:.0%})")
    elif insider >= 0.3:
        parts.append(f"insider purchases detected ({insider:.0%})")

    if factor >= 0.8:
        parts.append(f"top quintile factor scores ({factor:.0%})")
    elif factor >= 0.6:
        parts.append(f"above-average factor profile ({factor:.0%})")
    elif factor < 0.4:
        parts.append(f"weak factor scores ({factor:.0%})")

    if pattern >= 0.8:
        parts.append(f"most patterns bullish ({pattern:.0%})")
    elif pattern >= 0.6:
        parts.append(f"some patterns supportive ({pattern:.0%})")
    elif pattern < 0.4:
        parts.append(f"patterns mostly bearish ({pattern:.0%})")

    if not parts:
        return f"{ticker}: neutral signal, no strong indicators"

    convergence = len(sources)
    prefix = {
        0: "Weak signal",
        1: "Single-source signal",
        2: "Dual-source convergence",
        3: "Strong 3-source convergence",
        4: "Full 4-source convergence",
    }.get(convergence, f"{convergence}-source convergence")

    return f"{prefix}: {', '.join(parts)}"


# ---------------------------------------------------------------------------
# Main aggregator
# ---------------------------------------------------------------------------


class SignalAggregator:
    """Combines all data source outputs into a ranked, actionable watchlist."""

    def __init__(self) -> None:
        self._previous_signals: dict[str, AggregatedSignal] = {}
        self._current_signals: dict[str, AggregatedSignal] = {}

    # ------------------------------------------------------------------
    # Core aggregation
    # ------------------------------------------------------------------

    def aggregate_signals(
        self,
        whale_data: dict,
        insider_data: dict,
        factor_data: dict,
        pattern_data: dict,
        tickers: Optional[list[str]] = None,
    ) -> list[AggregatedSignal]:
        """
        Combine all 4 data inputs into scored AggregatedSignal list.

        Args:
            whale_data: output from WhaleTracker.get_summary()
            insider_data: output from InsiderScanner.get_summary()
            factor_data: output from FactorEngine.summarize()
            pattern_data: output from PatternEngine.summarize()
            tickers: explicit ticker list; if None, inferred from data

        Returns:
            List of AggregatedSignal sorted by composite_score desc
        """
        # Infer tickers from all data sources if not provided
        if tickers is None:
            tickers = self._extract_tickers(
                whale_data, insider_data, factor_data, pattern_data
            )

        # Snapshot previous state
        self._previous_signals = dict(self._current_signals)
        self._current_signals.clear()

        signals: list[AggregatedSignal] = []

        for ticker in tickers:
            ws = _compute_whale_score(whale_data, ticker)
            ins = _compute_insider_score(insider_data, ticker)
            fs = _compute_factor_score(factor_data, ticker)
            ps = _compute_pattern_score(pattern_data, ticker)
            composite = _compute_composite(ws, ins, fs, ps)

            sources = _identify_contributing_sources(ws, ins, fs, ps)
            reasoning = _build_reasoning(ticker, ws, ins, fs, ps, sources)

            action = _classify_action(composite)
            conviction = _classify_conviction(composite)

            # Check if this is a new or changed signal
            prev = self._previous_signals.get(ticker.upper())
            is_new = prev is None
            is_changed = False
            previous_action = None
            if prev is not None:
                previous_action = prev.action
                is_changed = prev.action != action

            signal = AggregatedSignal(
                ticker=ticker.upper(),
                composite_score=round(composite, 4),
                whale_score=round(ws, 4),
                insider_score=round(ins, 4),
                factor_score=round(fs, 4),
                pattern_score=round(ps, 4),
                action=action,
                conviction=conviction,
                reasoning=reasoning,
                sources_contributing=sources,
                is_new=is_new,
                is_changed=is_changed,
                previous_action=previous_action,
            )
            signals.append(signal)
            self._current_signals[ticker.upper()] = signal

        signals.sort(key=lambda s: s.composite_score, reverse=True)
        logger.info(
            "Aggregated %d signals: %d BUY, %d HOLD, %d SELL",
            len(signals),
            sum(1 for s in signals if s.action == "BUY"),
            sum(1 for s in signals if s.action == "HOLD"),
            sum(1 for s in signals if s.action == "SELL"),
        )
        return signals

    # ------------------------------------------------------------------
    # Ranking & filtering
    # ------------------------------------------------------------------

    def rank_by_composite(
        self,
        signals: Optional[list[AggregatedSignal]] = None,
    ) -> list[AggregatedSignal]:
        """Sort signals by composite score descending."""
        source = signals or list(self._current_signals.values())
        return sorted(source, key=lambda s: s.composite_score, reverse=True)

    def filter_high_conviction(
        self,
        threshold: float = 0.7,
        signals: Optional[list[AggregatedSignal]] = None,
    ) -> list[AggregatedSignal]:
        """Return only signals above the composite threshold."""
        source = signals or list(self._current_signals.values())
        filtered = [s for s in source if s.composite_score >= threshold]
        filtered.sort(key=lambda s: s.composite_score, reverse=True)
        logger.info(
            "High conviction filter (>= %.2f): %d / %d signals",
            threshold,
            len(filtered),
            len(source),
        )
        return filtered

    # ------------------------------------------------------------------
    # Change detection
    # ------------------------------------------------------------------

    def detect_signal_changes(self) -> list[SignalChange]:
        """
        Compare current vs previous run.
        Flags NEW, UPGRADED, DOWNGRADED, REMOVED signals.
        """
        changes: list[SignalChange] = []

        all_tickers = set(self._current_signals.keys()) | set(
            self._previous_signals.keys()
        )

        for ticker in sorted(all_tickers):
            current = self._current_signals.get(ticker)
            previous = self._previous_signals.get(ticker)

            if current and not previous:
                changes.append(
                    SignalChange(
                        ticker=ticker,
                        change_type="NEW",
                        current_score=current.composite_score,
                        previous_score=0.0,
                        current_action=current.action,
                        previous_action="",
                        score_delta=current.composite_score,
                    )
                )
            elif previous and not current:
                changes.append(
                    SignalChange(
                        ticker=ticker,
                        change_type="REMOVED",
                        current_score=0.0,
                        previous_score=previous.composite_score,
                        current_action="",
                        previous_action=previous.action,
                        score_delta=-previous.composite_score,
                    )
                )
            elif current and previous:
                delta = current.composite_score - previous.composite_score
                if current.action != previous.action:
                    action_rank = {"BUY": 3, "HOLD": 2, "SELL": 1}
                    curr_rank = action_rank.get(current.action, 0)
                    prev_rank = action_rank.get(previous.action, 0)
                    change_type = (
                        "UPGRADED" if curr_rank > prev_rank else "DOWNGRADED"
                    )
                elif abs(delta) < 0.01:
                    change_type = "UNCHANGED"
                elif delta > 0:
                    change_type = "UPGRADED"
                else:
                    change_type = "DOWNGRADED"

                if change_type != "UNCHANGED":
                    changes.append(
                        SignalChange(
                            ticker=ticker,
                            change_type=change_type,
                            current_score=current.composite_score,
                            previous_score=previous.composite_score,
                            current_action=current.action,
                            previous_action=previous.action,
                            score_delta=round(delta, 4),
                        )
                    )

        changes.sort(key=lambda c: abs(c.score_delta), reverse=True)
        logger.info(
            "Signal changes: %d NEW, %d UPGRADED, %d DOWNGRADED, %d REMOVED",
            sum(1 for c in changes if c.change_type == "NEW"),
            sum(1 for c in changes if c.change_type == "UPGRADED"),
            sum(1 for c in changes if c.change_type == "DOWNGRADED"),
            sum(1 for c in changes if c.change_type == "REMOVED"),
        )
        return changes

    # ------------------------------------------------------------------
    # Final actionable output
    # ------------------------------------------------------------------

    def get_actionable_signals(
        self,
        signals: Optional[list[AggregatedSignal]] = None,
    ) -> list[dict]:
        """
        Final output ready for API response, Telegram, or dashboard.

        Returns list of dicts with: ticker, action, composite_score,
        conviction, reasoning, is_new, sources.
        """
        source = signals or self.rank_by_composite()

        # Only include signals with a clear action (BUY or SELL or strong HOLD)
        actionable: list[dict] = []
        for sig in source:
            # Skip weak HOLDs — only include HOLD if previously recommended
            if (
                sig.action == "HOLD"
                and sig.composite_score < HOLD_THRESHOLD + 0.05
                and not sig.is_changed
            ):
                continue

            entry = {
                "ticker": sig.ticker,
                "action": sig.action,
                "composite_score": sig.composite_score,
                "conviction": sig.conviction,
                "reasoning": sig.reasoning,
                "scores": {
                    "whale": sig.whale_score,
                    "insider": sig.insider_score,
                    "factor": sig.factor_score,
                    "pattern": sig.pattern_score,
                },
                "sources_contributing": sig.sources_contributing,
                "is_new": sig.is_new,
                "is_changed": sig.is_changed,
                "previous_action": sig.previous_action,
            }
            actionable.append(entry)

        return actionable

    # ------------------------------------------------------------------
    # Output formatters
    # ------------------------------------------------------------------

    def format_for_telegram(
        self,
        signals: Optional[list[AggregatedSignal]] = None,
        max_signals: int = 10,
    ) -> str:
        """Format top signals as a Telegram-friendly message."""
        actionable = self.get_actionable_signals(signals)[:max_signals]

        if not actionable:
            return "No actionable signals detected."

        lines: list[str] = [
            f"📊 *Market Intelligence — {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')} UTC*",
            "",
        ]

        for i, sig in enumerate(actionable, 1):
            emoji = {"BUY": "🟢", "HOLD": "🟡", "SELL": "🔴"}.get(
                sig["action"], "⚪"
            )
            conviction_emoji = {
                "HIGH": "🔥",
                "MEDIUM": "👀",
                "LOW": "💤",
            }.get(sig["conviction"], "")

            new_badge = " 🆕" if sig["is_new"] else ""
            changed_badge = " ⚡" if sig["is_changed"] else ""

            lines.append(
                f"{i}. {emoji} *{sig['ticker']}* — {sig['action']} "
                f"({sig['conviction']}) {conviction_emoji}"
                f"{new_badge}{changed_badge}"
            )
            lines.append(f"   Score: {sig['composite_score']:.2f}")
            lines.append(f"   _{sig['reasoning']}_")
            lines.append("")

        lines.append(
            f"_Sources: W={WHALE_WEIGHT:.0%} I={INSIDER_WEIGHT:.0%} "
            f"F={FACTOR_WEIGHT:.0%} P={PATTERN_WEIGHT:.0%}_"
        )
        return "\n".join(lines)

    def format_for_api(
        self,
        signals: Optional[list[AggregatedSignal]] = None,
    ) -> dict:
        """Format full output for API response."""
        ranked = self.rank_by_composite(signals)
        actionable = self.get_actionable_signals(ranked)
        changes = self.detect_signal_changes()

        buy_signals = [s for s in ranked if s.action == "BUY"]
        hold_signals = [s for s in ranked if s.action == "HOLD"]
        sell_signals = [s for s in ranked if s.action == "SELL"]

        return {
            "signals": actionable,
            "summary": {
                "total_signals": len(ranked),
                "buy_count": len(buy_signals),
                "hold_count": len(hold_signals),
                "sell_count": len(sell_signals),
                "high_conviction_count": sum(
                    1 for s in ranked if s.conviction == "HIGH"
                ),
                "new_signals": sum(1 for s in ranked if s.is_new),
                "changed_signals": sum(1 for s in ranked if s.is_changed),
            },
            "changes": [
                {
                    "ticker": c.ticker,
                    "change_type": c.change_type,
                    "current_score": c.current_score,
                    "previous_score": c.previous_score,
                    "current_action": c.current_action,
                    "previous_action": c.previous_action,
                    "score_delta": c.score_delta,
                }
                for c in changes
            ],
            "weights": {
                "whale": WHALE_WEIGHT,
                "insider": INSIDER_WEIGHT,
                "factor": FACTOR_WEIGHT,
                "pattern": PATTERN_WEIGHT,
            },
            "thresholds": {
                "high_conviction": HIGH_CONVICTION_THRESHOLD,
                "medium_conviction": MEDIUM_CONVICTION_THRESHOLD,
                "hold": HOLD_THRESHOLD,
            },
            "meta": {
                "generated_at": datetime.now(timezone.utc).isoformat(),
            },
        }

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    async def load_previous_signals_from_db(self) -> None:
        """Load most recent signals from DB as baseline for change detection."""
        try:
            async with async_session() as session:
                stmt = (
                    select(Signal)
                    .order_by(Signal.created_at.desc())
                    .limit(200)
                )
                result = await session.execute(stmt)
                rows = result.scalars().all()

                # Deduplicate: keep latest per ticker
                seen: set[str] = set()
                for row in rows:
                    ticker = row.ticker.upper()
                    if ticker in seen:
                        continue
                    seen.add(ticker)
                    self._previous_signals[ticker] = AggregatedSignal(
                        ticker=ticker,
                        composite_score=row.composite_score,
                        whale_score=row.whale_score or 0.0,
                        insider_score=row.insider_score or 0.0,
                        factor_score=row.factor_score or 0.0,
                        pattern_score=row.pattern_score or 0.0,
                        action=row.signal_type,
                        conviction=row.conviction,
                    )

                logger.info(
                    "Loaded %d previous signals from DB", len(self._previous_signals)
                )
        except Exception as exc:
            logger.error("Failed to load previous signals: %s", exc)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_tickers(
        whale_data: dict,
        insider_data: dict,
        factor_data: dict,
        pattern_data: dict,
    ) -> list[str]:
        """Extract unique tickers from all data sources."""
        tickers: set[str] = set()

        # Whale data
        for pick in whale_data.get("consensus_picks", []):
            t = pick.get("ticker", "")
            if t:
                tickers.add(t.upper())
        for sig in whale_data.get("high_conviction_signals", []):
            t = sig.get("ticker", "")
            if t:
                tickers.add(t.upper())
        for pos in whale_data.get("new_positions", []):
            t = pos.get("ticker", "")
            if t:
                tickers.add(t.upper())

        # Insider data
        for cluster in insider_data.get("cluster_signals", []):
            t = cluster.get("ticker", "")
            if t:
                tickers.add(t.upper())
        for purchase in insider_data.get("top_purchases", []):
            t = purchase.get("ticker", "")
            if t:
                tickers.add(t.upper())

        # Factor data
        for score in factor_data.get("all_scores", []):
            t = score.get("ticker", "")
            if t:
                tickers.add(t.upper())

        # Pattern data
        for ticker_key in pattern_data.get("by_ticker", {}).keys():
            tickers.add(ticker_key.upper())

        return sorted(tickers)
