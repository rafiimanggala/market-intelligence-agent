from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    DATABASE_URL: str = (
        "postgresql+asyncpg://postgres:postgres@localhost:5432/market_intelligence"
    )

    ANTHROPIC_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    FINNHUB_API_KEY: str = ""

    TELEGRAM_BOT_TOKEN: str = ""
    TELEGRAM_CHAT_ID: str = ""

    SEC_USER_AGENT: str = "MarketIntelligenceAgent rafiimanggala3@gmail.com"

    UNIVERSE_TICKERS: list[str] = [
        "AAPL", "MSFT", "NVDA", "AMZN", "META",
        "GOOGL", "GOOG", "BRK-B", "LLY", "AVGO",
        "JPM", "TSLA", "UNH", "XOM", "V",
        "MA", "PG", "JNJ", "COST", "HD",
        "ABBV", "MRK", "WMT", "NFLX", "CRM",
        "BAC", "CVX", "KO", "AMD", "PEP",
        "LIN", "TMO", "ORCL", "ACN", "MCD",
        "CSCO", "ADBE", "ABT", "WFC", "DHR",
        "TXN", "PM", "NEE", "AMGN", "INTC",
        "CMCSA", "DIS", "PFE", "VZ", "IBM",
    ]

    REFRESH_INTERVAL_HOURS: int = 24
    TCC_API_URL: str = "http://localhost:8000"

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
    }


settings = Settings()
