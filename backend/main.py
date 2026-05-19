import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    stream=sys.stdout,
)

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.api import all_routers
from backend.core.config import settings
from backend.core.database import engine, init_db
from backend.services.factor_engine import FactorEngine
from backend.services.insider_scanner import InsiderScanner
from backend.services.pattern_engine import PatternEngine
from backend.services.scheduler_service import SchedulerService
from backend.services.telegram_service import TelegramService
from backend.services.whale_tracker import WhaleTracker

logger = logging.getLogger("mia")


def _validate_startup_config() -> None:
    """Check required config at startup, log warnings for missing keys."""
    if not settings.DATABASE_URL:
        logger.error("DATABASE_URL is not set — database will not work")

    if not settings.ANTHROPIC_API_KEY:
        logger.warning(
            "ANTHROPIC_API_KEY not set — will use Claude CLI fallback"
        )

    if not settings.GROQ_API_KEY:
        logger.warning("GROQ_API_KEY not set — Groq fallback unavailable")

    if not settings.FINNHUB_API_KEY:
        logger.warning("FINNHUB_API_KEY not set — Finnhub data unavailable")

    if not settings.TELEGRAM_BOT_TOKEN:
        logger.warning("TELEGRAM_BOT_TOKEN not set — Telegram alerts disabled")

    logger.info(
        "Config validated: universe=%d tickers, refresh=%dh, TCC=%s",
        len(settings.UNIVERSE_TICKERS),
        settings.REFRESH_INTERVAL_HOURS,
        settings.TCC_API_URL,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------
    logger.info("Market Intelligence Agent starting up...")

    _validate_startup_config()

    await init_db()
    logger.info("Database initialized")

    # ------------------------------------------------------------------
    # Initialize service singletons
    # ------------------------------------------------------------------
    whale_tracker = WhaleTracker()
    insider_scanner = InsiderScanner(finnhub_api_key=settings.FINNHUB_API_KEY or None)
    factor_engine = FactorEngine()
    pattern_engine = PatternEngine()

    telegram = TelegramService(
        bot_token=settings.TELEGRAM_BOT_TOKEN,
        chat_id=settings.TELEGRAM_CHAT_ID,
    )

    # ResearchAgent and SignalAggregator — import at runtime (built in parallel)
    research_agent = None
    signal_aggregator = None
    try:
        from backend.services.research_agent import ResearchAgent

        research_agent = ResearchAgent(
            whale_tracker=whale_tracker,
            insider_scanner=insider_scanner,
            factor_engine=factor_engine,
            pattern_engine=pattern_engine,
        )
        logger.info("ResearchAgent initialized")
    except ImportError:
        logger.warning("ResearchAgent not yet available — briefing routes will return 503")

    try:
        from backend.services.signal_aggregator import SignalAggregator

        signal_aggregator = SignalAggregator(
            whale_tracker=whale_tracker,
            insider_scanner=insider_scanner,
            factor_engine=factor_engine,
            pattern_engine=pattern_engine,
        )
        logger.info("SignalAggregator initialized")
    except ImportError:
        logger.warning("SignalAggregator not yet available — signal routes will return 503")

    # Store services in app.state for route access
    app.state.whale_tracker = whale_tracker
    app.state.insider_scanner = insider_scanner
    app.state.factor_engine = factor_engine
    app.state.pattern_engine = pattern_engine
    app.state.telegram = telegram
    app.state.research_agent = research_agent
    app.state.signal_aggregator = signal_aggregator
    app.state.factor_ranking_cache = None
    app.state.previous_signals = None

    # ------------------------------------------------------------------
    # Start scheduler
    # ------------------------------------------------------------------
    scheduler = SchedulerService(
        whale_tracker=whale_tracker,
        insider_scanner=insider_scanner,
        factor_engine=factor_engine,
        pattern_engine=pattern_engine,
        research_agent=research_agent,
        signal_aggregator=signal_aggregator,
        telegram=telegram,
        app=app,
    )
    scheduler.start()
    app.state.scheduler = scheduler

    logger.info("MIA ready — tracking %d tickers", len(settings.UNIVERSE_TICKERS))

    yield

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    logger.info("MIA shutting down...")
    scheduler.stop()
    await engine.dispose()
    logger.info("MIA shutdown complete")


app = FastAPI(
    title="Market Intelligence Agent",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

for api_router in all_routers:
    app.include_router(api_router)

frontend_dir = Path(__file__).parent.parent / "frontend"


@app.get("/health")
async def health_check():
    scheduler = getattr(app.state, "scheduler", None)
    return {
        "status": "ok",
        "service": "market-intelligence-agent",
        "universe_size": len(settings.UNIVERSE_TICKERS),
        "scheduler": scheduler.get_status() if scheduler else None,
    }


@app.get("/")
async def root():
    index_path = frontend_dir / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {
        "message": "Market Intelligence Agent API",
        "docs": "/docs",
        "universe": len(settings.UNIVERSE_TICKERS),
    }


if frontend_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")
