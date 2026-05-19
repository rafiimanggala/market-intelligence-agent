from backend.api.briefing import router as briefing_router
from backend.api.factors import router as factors_router
from backend.api.insiders import router as insiders_router
from backend.api.patterns import router as patterns_router
from backend.api.signals import router as signals_router
from backend.api.whales import router as whales_router

all_routers = [
    whales_router,
    insiders_router,
    factors_router,
    patterns_router,
    signals_router,
    briefing_router,
]

__all__ = ["all_routers"]
