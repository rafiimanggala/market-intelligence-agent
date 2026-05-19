"""
APScheduler service — periodic data refresh, briefings, and alerts.

Schedule:
- Daily 07:00 WIB (00:00 UTC): full scan + morning brief + Telegram
- Weekly Monday 07:00 WIB (00:00 UTC): weekly report + Telegram
- Every 4 hours: refresh insider scan (Form 4 filings)
- Weekly Sunday 00:00 UTC: refresh 13F whale data
- On startup: initial scan if no data exists
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Optional

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

if TYPE_CHECKING:
    from backend.services.insider_scanner import InsiderScanner
    from backend.services.telegram_service import TelegramService
    from backend.services.whale_tracker import WhaleTracker

logger = logging.getLogger(__name__)


class SchedulerService:
    """Manages periodic data refresh and notification jobs."""

    def __init__(
        self,
        whale_tracker: Optional[Any] = None,
        insider_scanner: Optional[Any] = None,
        factor_engine: Optional[Any] = None,
        pattern_engine: Optional[Any] = None,
        research_agent: Optional[Any] = None,
        signal_aggregator: Optional[Any] = None,
        telegram: Optional[Any] = None,
        app: Optional[Any] = None,
    ) -> None:
        self._whale_tracker = whale_tracker
        self._insider_scanner = insider_scanner
        self._factor_engine = factor_engine
        self._pattern_engine = pattern_engine
        self._research_agent = research_agent
        self._signal_aggregator = signal_aggregator
        self._telegram = telegram
        self._app = app
        self._scheduler = AsyncIOScheduler(timezone="UTC")
        self._running = False

    def start(self) -> None:
        """Register all jobs and start the scheduler."""
        if self._running:
            logger.warning("Scheduler already running")
            return

        # Daily morning scan + brief: 00:00 UTC = 07:00 WIB
        self._scheduler.add_job(
            self._daily_scan_and_brief,
            trigger=CronTrigger(hour=0, minute=0),
            id="daily_scan",
            name="Daily full scan + morning brief",
            replace_existing=True,
            misfire_grace_time=3600,
        )

        # Weekly Monday report: 00:00 UTC Monday = 07:00 WIB Monday
        self._scheduler.add_job(
            self._weekly_report,
            trigger=CronTrigger(day_of_week="mon", hour=0, minute=0),
            id="weekly_report",
            name="Weekly report",
            replace_existing=True,
            misfire_grace_time=7200,
        )

        # Every 4 hours: insider scan refresh
        self._scheduler.add_job(
            self._refresh_insider_scan,
            trigger=IntervalTrigger(hours=4),
            id="insider_refresh",
            name="Insider scan refresh (4h)",
            replace_existing=True,
            misfire_grace_time=1800,
        )

        # Weekly Sunday: 13F whale data refresh
        self._scheduler.add_job(
            self._refresh_whale_data,
            trigger=CronTrigger(day_of_week="sun", hour=0, minute=0),
            id="whale_refresh",
            name="Weekly 13F whale data refresh",
            replace_existing=True,
            misfire_grace_time=7200,
        )

        self._scheduler.start()
        self._running = True
        logger.info(
            "Scheduler started — %d jobs registered",
            len(self._scheduler.get_jobs()),
        )

        # Log job schedule
        for job in self._scheduler.get_jobs():
            logger.info("  Job: %s — next run: %s", job.name, job.next_run_time)

    def stop(self) -> None:
        """Gracefully shut down the scheduler."""
        if self._running:
            self._scheduler.shutdown(wait=False)
            self._running = False
            logger.info("Scheduler stopped")

    async def run_initial_scan(self) -> None:
        """Run an initial scan on startup if no data exists."""
        logger.info("Running initial startup scan...")

        try:
            # Whale data
            if self._whale_tracker is not None:
                logger.info("Initial whale scan...")
                await self._whale_tracker.fetch_all_funds()
                logger.info("Initial whale scan complete")

            # Insider data
            if self._insider_scanner is not None:
                logger.info("Initial insider scan...")
                await self._insider_scanner.detect_clusters()
                logger.info("Initial insider scan complete")

            # Factor scoring
            if self._factor_engine is not None:
                logger.info("Initial factor scoring...")
                from backend.core.config import settings

                ranking = await self._factor_engine.score_universe(
                    settings.UNIVERSE_TICKERS
                )
                summary = await self._factor_engine.summarize(ranking)
                if self._app is not None:
                    self._app.state.factor_ranking_cache = summary
                logger.info("Initial factor scoring complete")

            # Morning brief
            if self._research_agent is not None:
                logger.info("Initial morning brief...")
                brief = await self._research_agent.generate_morning_brief()

                if self._telegram is not None:
                    await self._telegram.send_morning_brief(brief)

                logger.info("Initial morning brief complete")

            logger.info("Startup scan complete")

        except Exception as exc:
            logger.error("Initial scan failed (non-fatal): %s", exc)

    # ------------------------------------------------------------------
    # Job implementations
    # ------------------------------------------------------------------

    async def _daily_scan_and_brief(self) -> None:
        """Full daily scan: refresh all data, generate brief, send alerts."""
        logger.info("Starting daily scan...")

        try:
            # Refresh insider data
            if self._insider_scanner is not None:
                self._insider_scanner.invalidate_cache()
                await self._insider_scanner.detect_clusters()

            # Refresh factor scores
            if self._factor_engine is not None:
                from backend.core.config import settings

                ranking = await self._factor_engine.score_universe(
                    settings.UNIVERSE_TICKERS
                )
                summary = await self._factor_engine.summarize(ranking)
                if self._app is not None:
                    self._app.state.factor_ranking_cache = summary

            # Run research agent daily scan
            if self._research_agent is not None:
                await self._research_agent.run_daily_scan()

            # Aggregate signals
            if self._signal_aggregator is not None:
                signals = await self._signal_aggregator.aggregate_signals()
                actionable = await self._signal_aggregator.get_actionable_signals()

                # Send alerts for high-conviction signals
                if self._telegram is not None:
                    for signal in actionable[:5]:
                        if signal.get("conviction") == "HIGH":
                            await self._telegram.send_signal_alert(signal)

            # Generate and send morning brief
            if self._research_agent is not None:
                brief = await self._research_agent.generate_morning_brief()
                if self._telegram is not None:
                    await self._telegram.send_morning_brief(brief)

            logger.info("Daily scan complete")

        except Exception as exc:
            logger.error("Daily scan failed: %s", exc)

    async def _weekly_report(self) -> None:
        """Generate and send weekly report."""
        logger.info("Generating weekly report...")

        try:
            report_data: dict = {"type": "WEEKLY"}

            if self._research_agent is not None:
                brief = await self._research_agent.generate_morning_brief()
                top_picks = await self._research_agent.get_top_picks()
                report_data["brief"] = brief
                report_data["top_picks"] = top_picks

            if self._telegram is not None:
                await self._telegram.send_weekly_report(report_data)

            logger.info("Weekly report sent")

        except Exception as exc:
            logger.error("Weekly report failed: %s", exc)

    async def _refresh_insider_scan(self) -> None:
        """Refresh insider transaction data (Form 4 filings)."""
        if self._insider_scanner is None:
            return

        logger.info("Refreshing insider scan...")
        try:
            self._insider_scanner.invalidate_cache()
            clusters = await self._insider_scanner.detect_clusters()

            # Alert on new strong clusters
            if self._telegram is not None:
                for cluster in clusters:
                    if cluster.signal_strength.value == "STRONG":
                        alert = {
                            "ticker": cluster.ticker,
                            "composite_score": cluster.signal_score,
                            "conviction": "HIGH",
                            "signal_type": "BUY",
                            "insider_score": cluster.signal_score,
                            "insider_detail": (
                                f"Cluster buy ({len(cluster.insiders)} insiders, "
                                f"${cluster.total_buy_value:,.0f})"
                            ),
                        }
                        await self._telegram.send_signal_alert(alert)

            logger.info("Insider scan refresh complete — %d clusters", len(clusters))

        except Exception as exc:
            logger.error("Insider scan refresh failed: %s", exc)

    async def _refresh_whale_data(self) -> None:
        """Refresh 13F whale data from SEC EDGAR."""
        if self._whale_tracker is None:
            return

        logger.info("Refreshing 13F whale data...")
        try:
            self._whale_tracker.invalidate_cache()
            snapshots = await self._whale_tracker.fetch_all_funds()
            logger.info(
                "Whale data refresh complete — %d funds loaded", len(snapshots)
            )
        except Exception as exc:
            logger.error("Whale data refresh failed: %s", exc)

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def get_status(self) -> dict:
        """Return scheduler status and next run times."""
        jobs = []
        if self._running:
            for job in self._scheduler.get_jobs():
                jobs.append({
                    "id": job.id,
                    "name": job.name,
                    "next_run": str(job.next_run_time) if job.next_run_time else None,
                })

        return {
            "running": self._running,
            "job_count": len(jobs),
            "jobs": jobs,
        }
