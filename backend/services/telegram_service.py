"""
Telegram notification service — send alerts, briefs, and reports.

Gracefully handles missing TELEGRAM_BOT_TOKEN by logging instead of crashing.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Max Telegram message length
MAX_MESSAGE_LENGTH = 4096


class TelegramService:
    """Send formatted messages to Telegram via python-telegram-bot."""

    def __init__(self, bot_token: str = "", chat_id: str = "") -> None:
        self._bot_token = bot_token
        self._chat_id = chat_id
        self._bot = None
        self._enabled = bool(bot_token and chat_id)

        if not self._enabled:
            logger.warning(
                "Telegram disabled — TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID not set"
            )

    def _ensure_bot(self):
        """Lazy-init the bot instance."""
        if self._bot is not None:
            return
        if not self._enabled:
            return

        try:
            from telegram import Bot

            self._bot = Bot(token=self._bot_token)
            logger.info("Telegram bot initialized")
        except ImportError:
            logger.error("python-telegram-bot not installed — pip install python-telegram-bot")
            self._enabled = False
        except Exception as exc:
            logger.error("Failed to initialize Telegram bot: %s", exc)
            self._enabled = False

    async def _send(self, text: str, parse_mode: str = "HTML") -> bool:
        """Send a message to the configured chat. Returns True on success."""
        if not self._enabled:
            logger.info("[Telegram DISABLED] Would send:\n%s", text[:200])
            return False

        self._ensure_bot()
        if self._bot is None:
            return False

        try:
            # Split long messages
            chunks = _split_message(text, MAX_MESSAGE_LENGTH)
            for chunk in chunks:
                await self._bot.send_message(
                    chat_id=self._chat_id,
                    text=chunk,
                    parse_mode=parse_mode,
                )
            logger.info("Telegram message sent (%d chars, %d chunks)", len(text), len(chunks))
            return True
        except Exception as exc:
            logger.error("Failed to send Telegram message: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    async def send_morning_brief(self, brief_data: dict) -> bool:
        """Send formatted daily morning briefing."""
        message = _format_morning_brief(brief_data)
        return await self._send(message)

    async def send_signal_alert(self, signal: dict) -> bool:
        """Send real-time alert for a new high-conviction signal."""
        message = format_signal_message(signal)
        return await self._send(message)

    async def send_weekly_report(self, report_data: dict) -> bool:
        """Send formatted weekly summary report."""
        message = _format_weekly_report(report_data)
        return await self._send(message)

    async def send_raw(self, text: str) -> bool:
        """Send a raw text message (for custom notifications)."""
        return await self._send(text)


# ------------------------------------------------------------------
# Message formatters
# ------------------------------------------------------------------


def format_signal_message(signal: dict) -> str:
    """Format a signal as a readable Telegram message with emoji indicators."""
    ticker = signal.get("ticker", "???")
    score = signal.get("composite_score", 0)
    conviction = signal.get("conviction", "MEDIUM")
    signal_type = signal.get("signal_type", "HOLD")

    # Conviction emoji
    if conviction == "HIGH":
        conviction_emoji = "🔴"
        conviction_label = "HIGH"
    elif conviction == "MEDIUM":
        conviction_emoji = "🟡"
        conviction_label = "MEDIUM"
    else:
        conviction_emoji = "⚪"
        conviction_label = "LOW"

    # Signal type emoji
    type_emoji = {"BUY": "🟢", "SELL": "🔻", "HOLD": "➖"}.get(signal_type, "➖")

    lines = [
        f"🔔 <b>NEW SIGNAL: {ticker}</b>",
        f"{type_emoji} Type: {signal_type}",
        f"Score: {score:.2f} ({conviction_emoji} {conviction_label})",
        "",
    ]

    # Whale data
    whale_score = signal.get("whale_score")
    whale_detail = signal.get("whale_detail", "")
    if whale_score is not None:
        lines.append(f"🐋 Whale: {whale_detail}" if whale_detail else f"🐋 Whale Score: {whale_score:.2f}")

    # Insider data
    insider_score = signal.get("insider_score")
    insider_detail = signal.get("insider_detail", "")
    if insider_score is not None:
        lines.append(f"👤 Insider: {insider_detail}" if insider_detail else f"👤 Insider Score: {insider_score:.2f}")

    # Factor data
    factor_score = signal.get("factor_score")
    factor_detail = signal.get("factor_detail", "")
    if factor_score is not None:
        lines.append(f"📊 Factor: {factor_detail}" if factor_detail else f"📊 Factor Score: {factor_score:.2f}")

    # Pattern data
    pattern_score = signal.get("pattern_score")
    pattern_detail = signal.get("pattern_detail", "")
    if pattern_score is not None:
        lines.append(f"📈 Pattern: {pattern_detail}" if pattern_detail else f"📈 Pattern Score: {pattern_score:.2f}")

    # AI reasoning
    ai_reasoning = signal.get("ai_reasoning", "")
    if ai_reasoning:
        lines.append(f"")
        lines.append(f"💡 <i>{ai_reasoning[:200]}</i>")

    return "\n".join(lines)


def _format_morning_brief(brief_data: dict) -> str:
    """Format morning briefing for Telegram."""
    lines = [
        "☀️ <b>MORNING BRIEF</b>",
        f"📅 {brief_data.get('date', 'Today')}",
        "",
    ]

    # Market overview
    overview = brief_data.get("market_overview", "")
    if overview:
        lines.append(f"📋 <b>Market Overview</b>")
        lines.append(str(overview)[:500])
        lines.append("")

    # Top picks
    top_picks = brief_data.get("top_picks", [])
    if top_picks:
        lines.append("🏆 <b>Top Picks</b>")
        for i, pick in enumerate(top_picks[:5], 1):
            ticker = pick.get("ticker", "???")
            score = pick.get("score", 0)
            reason = pick.get("reason", "")
            lines.append(f"  {i}. <b>{ticker}</b> ({score:.2f}) — {reason[:80]}")
        lines.append("")

    # Risk alerts
    risk_alerts = brief_data.get("risk_alerts", [])
    if risk_alerts:
        lines.append("⚠️ <b>Risk Alerts</b>")
        for alert in risk_alerts[:3]:
            lines.append(f"  • {alert[:100]}")
        lines.append("")

    # New signals
    new_signals = brief_data.get("new_signals", [])
    if new_signals:
        lines.append(f"🔔 <b>New Signals ({len(new_signals)})</b>")
        for sig in new_signals[:5]:
            ticker = sig.get("ticker", "???")
            score = sig.get("composite_score", 0)
            signal_type = sig.get("signal_type", "HOLD")
            lines.append(f"  • {ticker}: {signal_type} ({score:.2f})")

    return "\n".join(lines)


def _format_weekly_report(report_data: dict) -> str:
    """Format weekly report for Telegram."""
    lines = [
        "📊 <b>WEEKLY REPORT</b>",
        f"📅 Week of {report_data.get('week', 'N/A')}",
        "",
    ]

    # Performance
    performance = report_data.get("performance", {})
    if performance:
        lines.append("📈 <b>Performance</b>")
        total_signals = performance.get("total_signals", 0)
        hit_rate = performance.get("hit_rate", 0)
        avg_return = performance.get("avg_return", 0)
        lines.append(f"  Signals: {total_signals} | Hit Rate: {hit_rate:.0%} | Avg Return: {avg_return:.1%}")
        lines.append("")

    # Top performers
    top_performers = report_data.get("top_performers", [])
    if top_performers:
        lines.append("🏆 <b>Top Performers</b>")
        for perf in top_performers[:5]:
            ticker = perf.get("ticker", "???")
            ret = perf.get("return_pct", 0)
            lines.append(f"  • {ticker}: +{ret:.1%}")
        lines.append("")

    # Summary
    summary = report_data.get("summary", "")
    if summary:
        lines.append("📝 <b>Summary</b>")
        lines.append(str(summary)[:800])

    # Brief data (from the daily brief within weekly)
    brief = report_data.get("brief", {})
    if isinstance(brief, dict):
        top_picks = brief.get("top_picks", [])
        if top_picks:
            lines.append("")
            lines.append("🎯 <b>Current Top Picks</b>")
            for pick in top_picks[:5]:
                if isinstance(pick, dict):
                    ticker = pick.get("ticker", "???")
                    lines.append(f"  • {ticker}")

    return "\n".join(lines)


def _split_message(text: str, max_length: int) -> list[str]:
    """Split a long message into chunks that fit Telegram's limit."""
    if len(text) <= max_length:
        return [text]

    chunks: list[str] = []
    while text:
        if len(text) <= max_length:
            chunks.append(text)
            break

        # Find a good split point (newline before limit)
        split_at = text.rfind("\n", 0, max_length)
        if split_at == -1:
            split_at = max_length

        chunks.append(text[:split_at])
        text = text[split_at:].lstrip("\n")

    return chunks
